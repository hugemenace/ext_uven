//
//     ▗ ▐▖  ▂▏  ▃▅ ▄▇▛▀▔
//    ▕█▁█▏▟▘▓▌▗▓▀▁ █▙▅▏
//    ▟█▜▓▕█▕█▘▓▘▝▒▏█▒▃▄▖ ▂           ▁  ▂▂▃▅▆▇▛
//    ▟▌▟▌▕█▓▀ ▜▅▆▛ ▀▀▔▔ ▟▓▏  ▅▅   ▄▇█▓▀▐██▛▀▀▔
//    ▔▏▓▘▕▃   ▁▂▂▄▄ ▃  ▗█▛  ▟█▓ ▕██▀▔  ▓█▂▃▖
//   ▗▆▖  ▓█▏▗▇█▒▛▀▔▐█▙ ▟▓▏ ▟█▜█▂▟█▏    ██▀▀▔
//   ███▏▟██▏▟█▒▂▂  ▓██▌█▛▗▆███▒▛▜█▄▂▂▃▃█▙▄▄▄▄▏
//  ▗██▒▓███▏██▓▛▘ ▕█████▌▐█▀▔▐█▙ ▀▜▓▛▀▔▀▀▀▀▔▔
//  ▟█▘██▛▓█▏█▙▂▂▃▃▕██░██▏▝▘  ▕██
//  █▌ ▝▘ ██▏▜▛▛▀▀▔ ▔▔ ▐█▏
//  ▝▏    ▜█▖
//        ▝█▏
//
// UVen: GPU UV packing and hardware ray-traced texture baking
// Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
// ~~~

// The bake end to end: raster, projection and resolve for one tile, then the same fixtures through
// `job::bake`, which adds the tiles, the loop over the map set, the image on the host, dilation and encoding.
//
// Every expected value is computed from the fixture. A bake that produced a plausible map from the wrong
// buffer would pass a test that only checks something was written, but not a test that checks the value.
//
// A machine with no capable card skips with a printed reason, as in `gpu_device.rs`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

use _native::bake::cage::Cage;
use _native::bake::exposure::{self, ExposureMode, Hull};
use _native::bake::input::{BakeGroupInput, BakeMeshInput, BakeSettings};
use _native::bake::job::{self, BakeOutcome};
use _native::bake::maps::{self, AxisConvention, MapKind, MapOptions, Space};
use _native::bake::normal::NormalConvention;
use _native::bake::paint::{self, PaintMap};
use _native::bake::scene::Residency;
use _native::bake::select::HitSelection;
use _native::geom::mesh::BakeMesh;
use _native::gpu::device::{self, Device};
use _native::gpu::vulkan::project::{self, PaintSurfaces, RayCounts, RaySettings};
use _native::gpu::vulkan::raster;
use _native::gpu::vulkan::resolve::{self, Accumulators, HullBuffers, Palettes, ResolvedTile};
use _native::math::aabb::Aabb3;
use _native::math::affine::Affine;
use _native::math::vec2::Vec2;
use _native::math::vec3::Vec3;
use _native::progress::Progress;
use _native::raster::texel::{RasterSettings, Tile};

// Well past the tilted fixture's ±0.25, so every ray reaches the high-poly,
// and the test is about the encoding and not about a cage that was too tight.
const FRONTAL: f32 = 1.0;
const REAR: f32 = 1.0;

// A quad over the whole UV square, split along the 0-2 diagonal. `normal` is written to every corner and every vertex,
// so the high-poly's interpolated normal is exactly that value, and the expected encoding is arithmetic and not a
// single sample. The low-poly's tangent is +X with a positive bitangent sign, which puts the basis on the world axes.
fn plane(corners: [Vec3; 4], normal: Vec3) -> BakeMesh {
    let uvs = [
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.0, 1.0),
    ];

    BakeMesh {
        vertex_positions: corners.to_vec(),
        triangle_vertices: vec![[0, 1, 2], [0, 2, 3]],
        triangle_loops: vec![[0, 1, 2], [3, 4, 5]],
        triangle_polygons: vec![0, 1],
        corner_uvs: vec![uvs[0], uvs[1], uvs[2], uvs[0], uvs[2], uvs[3]],
        corner_normals: vec![normal; 6],
        corner_tangents: vec![Vec3::new(1.0, 0.0, 0.0); 6],
        bitangent_signs: vec![1.0; 6],
        vertex_averaged_normals: vec![normal; 4],
        ..Default::default()
    }
}

fn flat(z: f32) -> BakeMesh {
    plane(
        [
            Vec3::new(0.0, 0.0, z),
            Vec3::new(1.0, 0.0, z),
            Vec3::new(1.0, 1.0, z),
            Vec3::new(0.0, 1.0, z),
        ],
        Vec3::new(0.0, 0.0, 1.0),
    )
}

// A high-poly tilted about X by `height` on either side of the surface, with the normal that
// plane really has. It gives the map content for a test that is not about the normal itself.
fn tilted(height: f32) -> BakeMesh {
    plane(
        [
            Vec3::new(0.0, 0.0, height),
            Vec3::new(1.0, 0.0, height),
            Vec3::new(1.0, 1.0, -height),
            Vec3::new(0.0, 1.0, -height),
        ],
        Vec3::new(0.0, 2.0 * height, 1.0).normalised(),
    )
}

fn bake(
    low: &BakeMesh,
    highs: &[&BakeMesh],
    settings: &RasterSettings,
    convention: NormalConvention,
) -> Option<ResolvedTile> {
    bake_map(
        low,
        highs,
        settings,
        MapKind::NormalTangent,
        &MapOptions {
            convention,
            ..Default::default()
        },
    )
}

fn bake_map(
    low: &BakeMesh,
    highs: &[&BakeMesh],
    settings: &RasterSettings,
    kind: MapKind,
    options: &MapOptions,
) -> Option<ResolvedTile> {
    let Ok(_) = device::survey() else {
        println!("skipped — {}", device::problem().unwrap_or("no capable device"));

        return None;
    };

    let mut device = Device::open().expect("the survey said this card is capable");
    let mut residency = Residency::default();
    let mut keys = Vec::new();

    for high in highs {
        keys.push(
            residency
                .structure(&mut device, &high.vertex_positions, &high.triangle_vertices, &keys)
                .expect("the bottom-level structure"),
        );
    }

    let indices: Vec<u32> = (0..keys.len() as u32).collect();
    let scene = residency
        .top_level(&mut device, &keys, &indices)
        .expect("the group's top-level structure");
    let placements = residency.placements(&keys).expect("the placements");

    let tile = Tile::full(settings.width, settings.height);
    let uv = raster::upload(&mut device, &low.corner_uvs, &low.triangle_loops, settings).expect("the UV triangles");
    let visibility = raster::rasterise(&mut device, &uv, tile).expect("the visibility buffer");
    let surface = project::upload_low(&mut device, low).expect("the low poly");
    let attributes =
        project::upload_high(&mut device, highs, &placements, kind.needs_attribute()).expect("the high poly");
    let painted = PaintSurfaces::open(&mut device, None, None).expect("the neutral paint maps");
    let counts = RayCounts::open(&mut device).expect("the ray counters");
    let cage = Cage::uniform(FRONTAL, REAR);
    let projections = project::project(
        &mut device,
        &scene,
        &surface,
        &attributes,
        &painted,
        &visibility,
        &counts,
        &RaySettings {
            grid: settings,
            cage: &cage,
            selection: &HitSelection::default(),
            wants_surface: kind.needs_surface(),
            max_ray_distance: 0.0,
        },
    )
    .expect("the projection pass");
    // Sized from the fixture and not from the set, which is what `job.rs` does
    // with the real palette: a slot with no colour still gets the generated hue.
    let slots = highs
        .iter()
        .flat_map(|high| high.polygon_materials.iter())
        .fold(options.material_colours.len(), |slots, material| {
            slots.max((*material).max(0) as usize + 1)
        });
    let palettes = Palettes::open(
        &mut device,
        &(0..slots)
            .map(|slot| maps::id_colour(options, slot))
            .collect::<Vec<_>>(),
        &(0..highs.len()).map(maps::hue_colour).collect::<Vec<_>>(),
    )
    .expect("the ID palettes");
    let hull = (kind == MapKind::Exposure).then(|| HullBuffers::open(&mut device, &Hull::of(highs)).expect("the hull"));
    let accumulators = Accumulators {
        projections: &projections,
        high: Some(&attributes),
        palettes: Some(&palettes),
        occlusions: None,
        bent: None,
        thicknesses: None,
        hull: hull.as_ref(),
    };
    let resolved =
        resolve::resolve(&mut device, &surface, &visibility, &accumulators, kind, options).expect("the resolve");

    if let Some(hull) = hull {
        hull.free(&mut device);
    }

    palettes.free(&mut device);
    projections.free(&mut device);
    counts.free(&mut device);
    painted.free(&mut device);
    attributes.free(&mut device);
    surface.free(&mut device);
    visibility.free(&mut device);
    uv.free(&mut device);
    scene.destroy(&mut device);
    residency.clear(&mut device);

    Some(resolved)
}

// A high-poly parallel to the low-poly is a surface with no detail on it, and a
// tangent-space normal map of no detail is the flat normal: not approximately, but exactly
// the float the encoding produces from a vector already on the basis's own Z axis.
#[test]
fn a_coplanar_high_poly_bakes_to_exactly_the_flat_normal() {
    let settings = RasterSettings::new(16, 16, 2);

    let Some(resolved) = bake(&flat(0.0), &[&flat(0.0)], &settings, NormalConvention::OPEN_GL) else {
        return;
    };

    for y in 0..16 {
        for x in 0..16 {
            assert!(resolved.is_valid(x, y), "texel ({x}, {y}) found no surface");
            assert_eq!(resolved.texel(x, y), [0.5, 0.5, 1.0, 1.0], "texel ({x}, {y})");
        }
    }
}

// The other half of that: a constant tilted high-poly, so the map has a value that the flat
// case could not have produced by chance. The plane through (0, 0, ¼) and (0, 1, −¼) contains
// (1, 0, 0) and (0, 1, −½), so its normal is (0, ½, 1) normalised. The low-poly's basis is the
// world axes, so the tangent-space normal is that same vector, and the encoding is `n × ½ + ½`.
#[test]
fn a_tilted_high_poly_bakes_to_its_own_normal() {
    let height = 0.25;
    let normal = Vec3::new(0.0, 2.0 * height, 1.0).normalised();
    let high = plane(
        [
            Vec3::new(0.0, 0.0, height),
            Vec3::new(1.0, 0.0, height),
            Vec3::new(1.0, 1.0, -height),
            Vec3::new(0.0, 1.0, -height),
        ],
        normal,
    );
    let settings = RasterSettings::new(16, 16, 2);

    let Some(resolved) = bake(&flat(0.0), &[&high], &settings, NormalConvention::OPEN_GL) else {
        return;
    };

    let expected = [normal.x * 0.5 + 0.5, normal.y * 0.5 + 0.5, normal.z * 0.5 + 0.5];

    // Interior texels only. A border texel's samples are clamped onto the triangle and
    // weighted by a partial coverage, which is correct, but not what this test is about.
    for y in 1..15 {
        for x in 1..15 {
            let texel = resolved.texel(x, y);

            for channel in 0..3 {
                assert!(
                    (texel[channel] - expected[channel]).abs() < 1e-5,
                    "texel ({x}, {y}) channel {channel}: {} against {}",
                    texel[channel],
                    expected[channel]
                );
            }
        }
    }
}

// The engine profiles are only channel flips on the encoded result. Green is the channel that
// differs between OpenGL and DirectX, so the fixture is tilted about X to give it a value to flip.
#[test]
fn the_directx_profile_flips_green_and_leaves_the_rest() {
    let height = 0.25;
    let normal = Vec3::new(0.0, 2.0 * height, 1.0).normalised();
    let corners = [
        Vec3::new(0.0, 0.0, height),
        Vec3::new(1.0, 0.0, height),
        Vec3::new(1.0, 1.0, -height),
        Vec3::new(0.0, 1.0, -height),
    ];
    let high = plane(corners, normal);
    let settings = RasterSettings::new(16, 16, 2);

    let Some(open_gl) = bake(&flat(0.0), &[&high], &settings, NormalConvention::OPEN_GL) else {
        return;
    };
    let direct_x = bake(&flat(0.0), &[&high], &settings, NormalConvention::DIRECT_X).expect("the card is capable");

    for y in 1..15 {
        for x in 1..15 {
            let left = open_gl.texel(x, y);
            let right = direct_x.texel(x, y);

            assert_eq!(left[0], right[0], "red moved at ({x}, {y})");
            assert_eq!(left[2], right[2], "blue moved at ({x}, {y})");
            assert!(
                (left[1] + right[1] - 1.0).abs() < 1e-6,
                "green did not mirror at ({x}, {y}): {} and {}",
                left[1],
                right[1]
            );

            // The value must also have had something to flip, or this would pass with 0.5 against 0.5.
            assert!((left[1] - 0.5).abs() > 0.1, "the fixture is not tilted at ({x}, {y})");
        }
    }
}

#[test]
fn texels_whose_rays_find_nothing_are_invalid_rather_than_flat() {
    // The high-poly covers only the left half of the surface, so no low-poly point with x > ½ has anything under
    // it. The UVs still span the whole square, which puts the boundary inside the image and not at its edge.
    let mut high = flat(0.0);

    high.vertex_positions[1].x = 0.5;
    high.vertex_positions[2].x = 0.5;

    let settings = RasterSettings::new(16, 16, 2);

    let Some(resolved) = bake(&flat(0.0), &[&high], &settings, NormalConvention::OPEN_GL) else {
        return;
    };

    for y in 0..16 {
        // Column 7 is across the boundary at x = ½ of a 16-wide image, so it is left out: some of
        // its samples hit and some do not, which makes it a partial texel and not either case.
        for x in 0..7 {
            assert!(resolved.is_valid(x, y), "({x}, {y}) is under the high poly");
            assert_eq!(resolved.texel(x, y)[3], 1.0, "({x}, {y}) alpha");
        }

        for x in 9..16 {
            assert!(!resolved.is_valid(x, y), "({x}, {y}) has nothing under it");

            // Transparent and not black, with the flat normal underneath, so the map can be read before dilation runs.
            assert_eq!(resolved.texel(x, y), [0.5, 0.5, 1.0, 0.0], "({x}, {y})");
        }
    }
}

#[test]
fn texels_outside_the_islands_are_invalid() {
    // The island is the middle half of the image in both axes, so there is uncovered image all around it.
    let mut low = flat(0.0);

    for uv in &mut low.corner_uvs {
        *uv = Vec2::new(0.25 + uv.x * 0.5, 0.25 + uv.y * 0.5);
    }

    let settings = RasterSettings::new(16, 16, 2);

    let Some(resolved) = bake(&low, &[&flat(0.0)], &settings, NormalConvention::OPEN_GL) else {
        return;
    };

    for y in 0..16 {
        for x in 0..16 {
            let inside = (4..12).contains(&x) && (4..12).contains(&y);

            assert_eq!(resolved.is_valid(x, y), inside, "({x}, {y})");
        }
    }

    // The island itself still bakes to the flat normal, so the fixture moved the UVs and did not break the bake.
    assert_eq!(resolved.texel(8, 8), [0.5, 0.5, 1.0, 1.0]);
}

#[test]
fn two_high_poly_instances_each_contribute_their_own_normal() {
    // Two coplanar halves, tilted in opposite directions. Nothing overlaps, so a texel's position decides which half it
    // reads, and reading the wrong instance's base would give it the other half's normal, or a triangle out of range.
    let tilt = 0.25;
    let left_normal = Vec3::new(2.0 * tilt, 0.0, 1.0).normalised();
    let right_normal = Vec3::new(-2.0 * tilt, 0.0, 1.0).normalised();

    let left = plane(
        [
            Vec3::new(0.0, 0.0, -tilt),
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(0.5, 1.0, 0.0),
            Vec3::new(0.0, 1.0, -tilt),
        ],
        left_normal,
    );
    let right = plane(
        [
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(1.0, 0.0, -tilt),
            Vec3::new(1.0, 1.0, -tilt),
            Vec3::new(0.5, 1.0, 0.0),
        ],
        right_normal,
    );
    let settings = RasterSettings::new(16, 16, 2);

    let Some(resolved) = bake(&flat(0.0), &[&left, &right], &settings, NormalConvention::OPEN_GL) else {
        return;
    };

    let expected_left = left_normal.x * 0.5 + 0.5;
    let expected_right = right_normal.x * 0.5 + 0.5;

    assert!(
        expected_left > 0.6 && expected_right < 0.4,
        "the two halves lean opposite ways"
    );

    for y in 1..15 {
        assert!(
            (resolved.texel(3, y)[0] - expected_left).abs() < 1e-5,
            "the left half at row {y}: {}",
            resolved.texel(3, y)[0]
        );
        assert!(
            (resolved.texel(12, y)[0] - expected_right).abs() < 1e-5,
            "the right half at row {y}: {}",
            resolved.texel(12, y)[0]
        );
    }
}

// The height at a texel is computed from the fixture: `tilted` runs from +h at v = 0 to −h at
// v = 1, so a texel centred at v reads h × (1 − 2v). The resolve writes it raw, in scene units
// and not 0-1, because the fit belongs to the whole image and runs once the image exists.
#[test]
fn a_tilted_high_poly_reads_its_own_signed_distance_as_the_height() {
    let tilt = 0.25;
    let settings = RasterSettings::new(8, 8, 2);
    let options = MapOptions::default();

    let Some(resolved) = bake_map(&flat(0.0), &[&tilted(tilt)], &settings, MapKind::Height, &options) else {
        return;
    };

    for y in 0..8 {
        let v = (y as f32 + 0.5) / 8.0;
        let expected = tilt * (1.0 - 2.0 * v);

        assert!(
            (resolved.texel(3, y)[0] - expected).abs() < 1e-5,
            "row {y}: {} rather than {expected}",
            resolved.texel(3, y)[0]
        );
        assert!(resolved.is_valid(3, y));
    }
}

// A coplanar high-poly is level with the low-poly everywhere, and level is exactly zero and not
// nearly zero: the ray leaves at the cage offset and stops at it, so the two floats cancel.
#[test]
fn a_coplanar_high_poly_reads_a_height_of_exactly_zero() {
    let settings = RasterSettings::new(8, 8, 1);
    let options = MapOptions::default();

    let Some(resolved) = bake_map(&flat(0.0), &[&flat(0.0)], &settings, MapKind::Height, &options) else {
        return;
    };

    for y in 0..8 {
        for x in 0..8 {
            assert_eq!(resolved.texel(x, y)[0], 0.0, "texel ({x}, {y})");
        }
    }
}

#[test]
fn an_object_space_normal_in_world_space_is_the_hit_normal_encoded() {
    let tilt = 0.25;
    let high = tilted(tilt);
    let normal = Vec3::new(0.0, 2.0 * tilt, 1.0).normalised();
    let settings = RasterSettings::new(8, 8, 2);
    let options = MapOptions {
        normal_space: Space::World,
        ..Default::default()
    };

    let Some(resolved) = bake_map(&flat(0.0), &[&high], &settings, MapKind::NormalObject, &options) else {
        return;
    };

    let expected = [normal.x * 0.5 + 0.5, normal.y * 0.5 + 0.5, normal.z * 0.5 + 0.5];

    for (channel, expected) in expected.iter().enumerate() {
        assert!(
            (resolved.texel(4, 4)[channel] - expected).abs() < 1e-5,
            "channel {channel}: {} rather than {expected}",
            resolved.texel(4, 4)[channel]
        );
    }
}

// The frame and the axis convention, both tested against a transform that really changes the result. A quarter turn
// about Z sends +Y to +X, so a normal leaning along Y comes out leaning along X, and the Y-up swizzle then sends
// the object frame's Z to the map's Y. A transform read as anything but twelve consecutive floats gives neither.
#[test]
fn an_object_space_normal_takes_the_objects_frame_and_the_axis_convention() {
    let tilt = 0.25;
    let high = tilted(tilt);
    let normal = Vec3::new(0.0, 2.0 * tilt, 1.0).normalised();
    let settings = RasterSettings::new(8, 8, 2);
    // The transpose of a quarter turn about Z, which is what `object_transforms` gives the bake for
    // an object rotated that way: a direction comes back through the transpose of the linear part.
    let options = MapOptions {
        normal_space: Space::Object,
        axis: AxisConvention::YUp,
        object_normals_from_world: Affine {
            rows: [[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        },
        ..Default::default()
    };

    let Some(resolved) = bake_map(&flat(0.0), &[&high], &settings, MapKind::NormalObject, &options) else {
        return;
    };

    // (0, ny, nz) through the transpose is (ny, 0, nz), and Y-up then maps (x, y, z) to (x, z, −y).
    let framed = Vec3::new(normal.y, normal.z, 0.0);
    let expected = [framed.x * 0.5 + 0.5, framed.y * 0.5 + 0.5, 0.5];

    for (channel, expected) in expected.iter().enumerate() {
        assert!(
            (resolved.texel(4, 4)[channel] - expected).abs() < 1e-5,
            "channel {channel}: {} rather than {expected}",
            resolved.texel(4, 4)[channel]
        );
    }
}

// The position map's whole behaviour in one fixture: a unit plane at the origin has a cube of side
// one centred on (½, ½, 0), so a texel's red and green are its own UV, and blue is the middle of
// the channel. Anything that lost the centring or the scale reads a different value at every texel.
#[test]
fn a_unit_plane_bakes_its_own_uv_as_the_position() {
    let settings = RasterSettings::new(8, 8, 2);
    let mut bounds = Aabb3::empty();

    bounds.expand(Vec3::new(0.0, 0.0, 0.0));
    bounds.expand(Vec3::new(1.0, 1.0, 0.0));

    let options = MapOptions {
        position_space: Space::World,
        position_bounds: bounds,
        ..Default::default()
    };

    let Some(resolved) = bake_map(&flat(0.0), &[&flat(0.0)], &settings, MapKind::Position, &options) else {
        return;
    };

    for y in 0..8 {
        for x in 0..8 {
            let texel = resolved.texel(x, y);
            let expected = [(x as f32 + 0.5) / 8.0, (y as f32 + 0.5) / 8.0, 0.5];

            for (channel, expected) in expected.iter().enumerate() {
                assert!(
                    (texel[channel] - expected).abs() < 1e-5,
                    "texel ({x}, {y}) channel {channel}: {} rather than {expected}",
                    texel[channel]
                );
            }
        }
    }
}

// Wider than one 512² tile and a multiple of neither 512 nor two, so the grid is 2 ×
// 2, with the last column 88 wide and the last row 88 tall. A bake that placed its
// tiles correctly only by chance, and not by their origins, fails on an uneven grid.
const RAGGED: u32 = 600;

// The quadrant fixture's boundary, and a margin on either side of it. Two high-poly quads meet
// along that line, so which one a ray there hits depends on a float comparison, and is not fixed.
const MARGIN: u32 = 2;

fn scratch(name: &str) -> PathBuf {
    let mut path = std::env::temp_dir();

    path.push(format!("uven-gpu-bake-{}-{name}.png", std::process::id()));

    path
}

// Every field, because `BakeSettings` is the pyclass Blender fills in, and it has no `Default`
// that could drift. The fields that matter are named in the tests that change them, and the
// others are set to values with no effect for a map set of tangent normals and ambient occlusion.
fn settings(maps: Vec<MapKind>, paths: Vec<PathBuf>, resolution: u32, ssaa: u32) -> BakeSettings {
    BakeSettings {
        maps,
        map_paths: paths.iter().map(|path| path.to_string_lossy().into_owned()).collect(),
        resolution_x: resolution,
        resolution_y: resolution,
        ssaa,
        // The cage distances belong to the group, and `group` below sets them well
        // past a coplanar fixture on either side, so every ray reaches the high-poly,
        // and the test is about the assembly and not about a cage that was too tight.
        cage_map: None,
        occluders: Vec::new(),
        average_sources: false,
        skew_map: None,
        hit_policy: 0,
        // A half turn accepts every hit, which is the default of `HitSelection::default`
        // and of Blender. Zero here would reject every hit that is not perfectly square.
        max_hit_angle: std::f32::consts::PI,
        cull_backfaces: false,
        max_ray_distance: 0.0,
        flip_x: false,
        flip_y: false,
        flip_z: false,
        axis: 0,
        normal_space: 0,
        position_space: 0,
        height_extent: None,
        wireframe_thickness: 0.0,
        curvature_scale: None,
        position_scale: None,
        derivative_scale: 1.0,
        id_source: 0,
        material_colours: Vec::new(),
        object_from_world: Affine::IDENTITY,
        object_normals_from_world: Affine::IDENTITY,
        bent_tangent_space: false,
        bent_hemisphere: false,
        occlusion_rays: 16,
        // Zero asks the bake to derive the distance from the high-poly's own size. `occlude` rejects
        // a zero, so an occlusion bake that reaches it unresolved fails and does not write white.
        occlusion_distance: 0.0,
        // The half-angle of the gather's cone. π/2 is the full hemisphere, which is Blender's own
        // default and the only setting at which a bent normal reads the same way as in an engine.
        occlusion_cone: std::f32::consts::FRAC_PI_2,
        occlusion_bias: 0.001,
        occlusion_cull_backfaces: false,
        thickness_distance: 0.0,
        exposure_mode: 0,
        exposure_falloff: 0.0,
        exposure_spread: 15f32.to_radians(),
        seam_dilation: false,
        smooth_dilation: false,
        bit_depth: 16,
        thread_count: 1,
    }
}

fn group(low: BakeMesh, highs: Vec<BakeMesh>) -> BakeGroupInput {
    BakeGroupInput {
        low: BakeMeshInput { mesh: Arc::new(low) },
        highs: highs
            .into_iter()
            .map(|mesh| BakeMeshInput { mesh: Arc::new(mesh) })
            .collect(),
        // Well past a coplanar fixture on either side, so every ray reaches the high-poly.
        cage_minimum: 1.0,
        cage_maximum: 1.0,
        cage_inward: 1.0,
        bevel_radius: 0.0,
        bevel_samples: 0,
        bevel_convex_only: false,
        isolate: false,
    }
}

// `timing` is one set of process-wide atomics, and `job::bake` resets it at the start, so two bakes at once
// would record each other's phases. The harness runs these tests in parallel, so every test that calls `bake`
// takes this lock first, and the test that reads the phases back holds it across both the bake and the read.
static BAKING: Mutex<()> = Mutex::new(());

fn baking() -> MutexGuard<'static, ()> {
    BAKING.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn run(groups: &[BakeGroupInput], settings: &BakeSettings) -> Option<Result<BakeOutcome, String>> {
    if device::survey().is_err() {
        println!("skipped — {}", device::problem().unwrap_or("no capable device"));

        return None;
    }

    let _held = baking();

    Some(job::bake(groups, settings, &Progress::default()))
}

// The written file, decoded back to 0-1 floats in image order. The encoder writes the
// image's last row first (`encode.rs`), so the flip is undone here: reading a map upside
// down would pass every test whose fixture is symmetric, and none of the ones that matter.
fn decoded(path: &PathBuf) -> (u32, u32, usize, Vec<f32>) {
    let file = std::fs::File::open(path).expect("the bake wrote its map");
    let mut reader = png::Decoder::new(std::io::BufReader::new(file))
        .read_info()
        .expect("the file is a PNG");
    let mut raw = vec![0u8; reader.output_buffer_size().expect("the frame fits in memory")];
    let info = reader.next_frame(&mut raw).expect("the frame decodes");

    assert_eq!(info.bit_depth, png::BitDepth::Sixteen, "the set bakes at sixteen bits");

    let channels = match info.color_type {
        png::ColorType::Rgba => 4,
        png::ColorType::GrayscaleAlpha => 2,
        other => panic!("unexpected colour type {other:?}"),
    };
    let row = info.width as usize * channels;
    let mut pixels = vec![0.0; info.width as usize * info.height as usize * channels];

    for y in 0..info.height as usize {
        let source = (info.height as usize - 1 - y) * row * 2;

        for x in 0..row {
            let value = u16::from_be_bytes([raw[source + x * 2], raw[source + x * 2 + 1]]);

            pixels[y * row + x] = f32::from(value) / f32::from(u16::MAX);
        }
    }

    std::fs::remove_file(path).ok();

    (info.width, info.height, channels, pixels)
}

// A quad over one quadrant of the unit square, with a normal of its own. Four of
// them tile the square the low-poly's UVs span, so a texel's UV says which normal
// it must have read, which makes a tile placed at the wrong origin fail visibly.
fn quadrant(x: (f32, f32), y: (f32, f32), normal: Vec3) -> BakeMesh {
    plane(
        [
            Vec3::new(x.0, y.0, 0.0),
            Vec3::new(x.1, y.0, 0.0),
            Vec3::new(x.1, y.1, 0.0),
            Vec3::new(x.0, y.1, 0.0),
        ],
        normal,
    )
}

// Four different directions, none of them the flat normal and none a permutation of
// another, so a quadrant read from the wrong source cannot encode to the same texel.
fn corners() -> [Vec3; 4] {
    [
        Vec3::new(0.4, 0.0, 1.0).normalised(),
        Vec3::new(0.0, 0.4, 1.0).normalised(),
        Vec3::new(-0.4, 0.0, 1.0).normalised(),
        Vec3::new(0.0, -0.4, 1.0).normalised(),
    ]
}

// The flat plane case again, through the whole bake and over a grid of tiles: the passes
// were each tested for one tile above, and none of that shows that the tiles are placed
// where they belong. The fixture gives each quadrant of the image its own normal, so a tile
// written at the wrong origin, in the wrong order or with its rows transposed fails here.
#[test]
fn a_tiled_bake_puts_every_tile_where_its_own_texels_belong() {
    let path = scratch("quadrants");
    let normals = corners();
    let highs = vec![
        quadrant((0.0, 0.5), (0.0, 0.5), normals[0]),
        quadrant((0.5, 1.0), (0.0, 0.5), normals[1]),
        quadrant((0.5, 1.0), (0.5, 1.0), normals[2]),
        quadrant((0.0, 0.5), (0.5, 1.0), normals[3]),
    ];
    let groups = [group(flat(0.0), highs)];
    let settings = settings(vec![MapKind::NormalTangent], vec![path.clone()], RAGGED, 2);

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    let outcome = outcome.expect("the bake");

    assert_eq!((outcome.resolution_x, outcome.resolution_y), (RAGGED, RAGGED));
    assert_eq!(
        outcome.stats.valid_texels,
        (RAGGED * RAGGED) as usize,
        "the plane covers the sheet"
    );

    let (width, height, channels, pixels) = decoded(&path);

    assert_eq!((width, height, channels), (RAGGED, RAGGED, 4));

    let middle = RAGGED / 2;

    for y in 0..RAGGED {
        for x in 0..RAGGED {
            if x.abs_diff(middle) < MARGIN || y.abs_diff(middle) < MARGIN {
                continue;
            }

            // The low-poly's basis is the world axes, so the tangent-space normal
            // is the high-poly's own normal, and the encoding is `n × ½ + ½`.
            let normal = normals[match (x < middle, y < middle) {
                (true, true) => 0,
                (false, true) => 1,
                (false, false) => 2,
                (true, false) => 3,
            }];
            let expected = [normal.x * 0.5 + 0.5, normal.y * 0.5 + 0.5, normal.z * 0.5 + 0.5];
            let texel = &pixels[(y * RAGGED + x) as usize * channels..];

            for channel in 0..3 {
                assert!(
                    (texel[channel] - expected[channel]).abs() < 1e-3,
                    "texel ({x}, {y}) channel {channel}: {} against {}",
                    texel[channel],
                    expected[channel]
                );
            }
        }
    }
}

// An unoccluded convex surface is open in every direction and must come out at exactly 1.0. Through the
// whole bake, it also shows that the zero distance was derived: `occlude` rejects a zero, so an unresolved
// distance is an error here, and not an all-white image that nobody could tell from a correct one.
#[test]
fn an_unoccluded_surface_bakes_to_white_through_the_whole_chain() {
    let path = scratch("open-sky");
    let groups = [group(flat(0.0), vec![flat(0.0)])];
    let settings = settings(vec![MapKind::AmbientOcclusion], vec![path.clone()], 64, 2);

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the bake");

    let (width, height, channels, pixels) = decoded(&path);

    assert_eq!(
        (width, height, channels),
        (64, 64, 2),
        "a scalar map is grey plus alpha"
    );

    for (index, texel) in pixels.chunks(channels).enumerate() {
        assert_eq!(texel[0], 1.0, "texel {index} is not open sky");
        assert_eq!(texel[1], 1.0, "texel {index} is not valid");
    }
}

// The lid is not any group's high-poly, so it only reaches the gather as one of the set's occluders. The test above is
// the same fixture with the list empty, which checks for exactly 1.0, so this test is measured against a known value.
#[test]
fn an_occluder_that_is_nobody_high_poly_still_casts_onto_the_set() {
    let path = scratch("occluder-lid");
    let groups = [group(flat(0.0), vec![flat(0.0)])];
    let mut settings = settings(vec![MapKind::AmbientOcclusion], vec![path.clone()], 64, 2);

    settings.occluders = vec![BakeMeshInput {
        mesh: Arc::new(flat(0.25)),
    }];
    // The gather's distance comes from the group's own high-poly, a unit square, so it is √2, and the lid
    // is well inside it. There are enough rays that a texel's mean is a measurement and not a sample.
    settings.occlusion_rays = 256;

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the bake");

    let (_, _, channels, pixels) = decoded(&path);
    let occlusions: Vec<f32> = pixels.chunks(channels).map(|texel| texel[0]).collect();
    let mean = occlusions.iter().sum::<f32>() / occlusions.len() as f32;

    assert!(mean < 0.9, "a lid over the whole sheet left it at a mean of {mean}");
    assert!(
        occlusions.iter().all(|value| *value < 1.0),
        "some texel under the lid still reads open sky",
    );
}

// The other half of the same rule, and the exact half: Isolate Group means the group gathers
// as if it were alone, so the set's occluders are left out of its sky, along with every other
// group's high-poly. The lid is identical to the test above, and only the flag changes.
#[test]
fn an_isolated_group_ignores_the_sets_occluders() {
    let path = scratch("occluder-isolated");
    let mut groups = [group(flat(0.0), vec![flat(0.0)])];
    let mut settings = settings(vec![MapKind::AmbientOcclusion], vec![path.clone()], 64, 2);

    groups[0].isolate = true;
    settings.occluders = vec![BakeMeshInput {
        mesh: Arc::new(flat(0.25)),
    }];
    settings.occlusion_rays = 256;

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the bake");

    let (_, _, channels, pixels) = decoded(&path);

    for (index, texel) in pixels.chunks(channels).enumerate() {
        assert_eq!(
            texel[0], 1.0,
            "texel {index} saw an occluder an isolated group is out of"
        );
    }
}

#[test]
fn two_maps_come_out_of_one_trace() {
    let normal_path = scratch("set-normal");
    let occlusion_path = scratch("set-occlusion");
    let groups = [group(flat(0.0), vec![flat(0.0)])];
    let settings = settings(
        vec![MapKind::NormalTangent, MapKind::AmbientOcclusion],
        vec![normal_path.clone(), occlusion_path.clone()],
        64,
        2,
    );

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    let outcome = outcome.expect("the bake");

    assert_eq!(
        outcome.output_paths.len(),
        2,
        "one path per map, in the order asked for"
    );

    let (_, _, normal_channels, normals) = decoded(&normal_path);
    let (_, _, occlusion_channels, occlusions) = decoded(&occlusion_path);

    // Checked with a tolerance and not exactly, because a sixteen-bit file cannot hold
    // a half: the nearest code to 0.5 decodes to 0.50000763. The tests of single passes
    // above check the exact float, because they read the resolve and not the file.
    for texel in normals.chunks(normal_channels) {
        assert!(
            (texel[0] - 0.5).abs() < 1e-4 && (texel[1] - 0.5).abs() < 1e-4,
            "the flat normal"
        );
        assert_eq!(texel[2], 1.0, "the flat normal's blue");
    }

    for texel in occlusions.chunks(occlusion_channels) {
        assert_eq!(texel[0], 1.0, "open sky");
    }
}

#[test]
fn a_cancelled_bake_stops_without_writing() {
    let path = scratch("cancelled");
    let groups = [group(flat(0.0), vec![flat(0.0)])];
    let settings = settings(vec![MapKind::NormalTangent], vec![path.clone()], 64, 2);

    if device::survey().is_err() {
        println!("skipped — {}", device::problem().unwrap_or("no capable device"));

        return;
    }

    let progress = Progress::default();

    progress.cancelled.store(true, std::sync::atomic::Ordering::Relaxed);

    let _held = baking();
    let message = job::bake(&groups, &settings, &progress).expect_err("a cancelled bake");

    assert_eq!(message, "cancelled");
    assert!(!path.exists(), "a cancelled bake wrote a file");
}

// The last stage a finished bake reports is the last map being written, after every tile was traced.
#[test]
fn a_finished_bake_reports_writing_its_last_map() {
    let paths = vec![scratch("stage_normal"), scratch("stage_occlusion")];
    let groups = [group(flat(0.0), vec![flat(0.0)])];
    let settings = settings(vec![MapKind::NormalTangent, MapKind::AmbientOcclusion], paths, 64, 2);

    if device::survey().is_err() {
        println!("skipped — {}", device::problem().unwrap_or("no capable device"));

        return;
    }

    let progress = Progress::default();
    let _held = baking();

    job::bake(&groups, &settings, &progress).expect("the bake");

    let done = progress.done.load(std::sync::atomic::Ordering::Relaxed);
    let total = progress.total.load(std::sync::atomic::Ordering::Relaxed);

    assert_eq!(progress.stage(), (job::STAGE_WRITING, 1));
    assert!(total > 0 && done == total, "{done} of {total} tiles");
}

#[test]
fn every_map_in_the_catalogue_bakes_in_one_set() {
    let kinds = [
        MapKind::NormalTangent,
        MapKind::NormalObject,
        MapKind::Position,
        MapKind::Height,
        MapKind::MaterialId,
        MapKind::ObjectId,
        MapKind::Wireframe,
        MapKind::AmbientOcclusion,
        MapKind::Thickness,
        MapKind::BentNormal,
        MapKind::Curvature,
        MapKind::Convexity,
        MapKind::Concavity,
        MapKind::Derivative,
        MapKind::Transfer,
        MapKind::Exposure,
    ];
    let paths: Vec<PathBuf> = (0..kinds.len())
        .map(|index| scratch(&format!("every-{index}")))
        .collect();
    let mut barrel = barrel(1.0, 0.3, 256);

    barrel.polygon_materials = vec![1; barrel.triangle_count()];
    barrel.attribute = vec![[0.1, 0.2, 0.3, 1.0]; barrel.vertex_positions.len()];

    let groups = [group(
        flat(0.0),
        vec![barrel, patch((0.0, 1.0), (0.0, 1.0), 0, [0.5; 4])],
    )];
    let mut settings = settings(kinds.to_vec(), paths.clone(), 64, 2);

    settings.thickness_distance = 1.0;

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    let outcome = outcome.expect("every map in the catalogue");

    assert_eq!(outcome.output_paths.len(), kinds.len());

    for (path, kind) in paths.iter().zip(kinds) {
        assert!(path.exists(), "{kind:?} wrote no file");

        std::fs::remove_file(path).ok();
    }
}

#[test]
fn a_neutral_pair_of_maps_bakes_exactly_as_no_maps_at_all() {
    let bare_path = scratch("bare-maps");
    let neutral_path = scratch("neutral-maps");
    let groups = [group(flat(0.0), vec![tilted(0.25)])];

    let Some(outcome) = run(
        &groups,
        &settings(vec![MapKind::NormalTangent], vec![bare_path.clone()], 64, 2),
    ) else {
        return;
    };

    outcome.expect("the bake with no maps");

    let mut with_maps = settings(vec![MapKind::NormalTangent], vec![neutral_path.clone()], 64, 2);

    with_maps.cage_map = Some(Arc::new(PaintMap::new(2, 2, vec![paint::NEUTRAL; 4]).expect("map")));
    with_maps.skew_map = Some(Arc::new(PaintMap::new(2, 2, vec![paint::NEUTRAL; 4]).expect("map")));

    run(&groups, &with_maps)
        .expect("the card is capable")
        .expect("the bake with a neutral pair");

    let (_, _, channels, bare) = decoded(&bare_path);
    let (_, _, _, neutral) = decoded(&neutral_path);

    assert_eq!(bare, neutral, "a neutral pair of maps changed the bake");

    // The map must also have content, so the comparison is not between two images of the flat normal.
    assert!(
        bare.chunks(channels).any(|texel| (texel[1] - 0.5).abs() > 0.1),
        "the fixture is not tilted"
    );
}

// The image size these tests bake at, and why it is also the painted maps' width: a subtexel centre
// of a 32-wide image at one sample is `(x + ½)/32`, exactly the centre of texel `x` of a 32-wide map.
// So a hard split in the map is a hard split on the image, with no bilinear ramp between the halves.
const PAINTED: usize = 32 * 32;
const HALF: usize = PAINTED / 2;

// A map that is `low` over the left half of the image and `high` over the
// right, at the one width that puts a texel centre under every subtexel centre.
fn split_map(low: f32, high: f32) -> Arc<PaintMap> {
    let values = (0..32).map(|x| if x < 16 { low } else { high }).collect();

    Arc::new(PaintMap::new(32, 1, values).expect("map"))
}

fn counts(stats: &_native::bake::target::BakeStats) -> (usize, usize, usize, usize) {
    (stats.hits, stats.recovered, stats.nearest, stats.misses)
}

// The cage lookup, as the one thing a painted map can do that a single value could not: two halves of one
// image tracing from two different heights. The high-poly is 0.4 above the low-poly and the group's range
// is 0.1 to 0.9, so a black texel's ray starts below the high-poly and a white texel's starts above it.
// No uniform cage does this: at 0.9 everywhere every ray hits, and at 0.1 everywhere none does.
//
// The short half is not recovered either. The first fallback doubles the distance to 0.2, which still ends below the
// high-poly. The three normals all point the same way on a flat quad, and the fan's radius is the cage's own 0.1.
#[test]
fn a_painted_cage_map_traces_each_half_of_the_sheet_from_its_own_height() {
    let path = scratch("painted-cage");
    let mut with_map = settings(vec![MapKind::NormalTangent], vec![path.clone()], 32, 1);

    with_map.cage_map = Some(split_map(0.0, paint::NEUTRAL));

    let mut groups = [group(flat(0.0), vec![flat(0.4)])];

    groups[0].cage_minimum = 0.1;
    groups[0].cage_maximum = 0.9;
    groups[0].cage_inward = 0.0;

    let Some(outcome) = run(&groups, &with_map) else {
        return;
    };

    let stats = outcome.expect("the bake").stats;

    assert_eq!(
        counts(&stats),
        (HALF, 0, 0, HALF),
        "the two halves did not trace from their own heights"
    );

    std::fs::remove_file(&path).ok();
}

// The skew blend and its polarity: white is no correction, and black is full correction. The low-poly is a flat
// quad whose averaged normal is tilted 45° off the face, so the averaged and geometric normals are two different
// directions everywhere on it. The high-poly is a patch of ceiling offset in Y that only the leaning ray reaches.
//
// All three maps are baked, because a reversed polarity passes any one of them on
// its own. The split map shows that the lookup is per sample and not per bake.
//
// The corrected half comes out recovered and not missed, which is the fallbacks working as intended:
// the second fallback is the averaged normal, the direction the correction turned away from.
#[test]
fn the_skew_map_blends_between_the_face_normal_and_the_cage_normal() {
    let mut low = flat(0.0);

    // 45° off the face, toward +Y. The geometric normal stays +Z.
    low.vertex_averaged_normals = vec![Vec3::new(0.0, 1.0, 1.0).normalised(); 4];

    // A patch of ceiling at z = 1.1, over y ∈ [1.1, 2.1], past the low-poly, which spans y ∈ [0, 1]. A ray
    // leaving along the averaged normal from an offset of 2.0 hits it at y + 1.1, inside the patch, for every
    // point of the low-poly. A ray leaving straight out from the face stays at its own y and never reaches it.
    let ceiling = plane(
        [
            Vec3::new(0.0, 1.1, 1.1),
            Vec3::new(1.0, 1.1, 1.1),
            Vec3::new(1.0, 2.1, 1.1),
            Vec3::new(0.0, 2.1, 1.1),
        ],
        Vec3::new(0.0, 0.0, 1.0),
    );

    for (label, map, expected) in [
        ("white", split_map(paint::NEUTRAL, paint::NEUTRAL), (PAINTED, 0, 0, 0)),
        ("black", split_map(0.0, 0.0), (0, PAINTED, 0, 0)),
        ("split", split_map(0.0, paint::NEUTRAL), (HALF, HALF, 0, 0)),
    ] {
        let path = scratch(&format!("skew-{label}"));
        let mut with_map = settings(vec![MapKind::NormalTangent], vec![path.clone()], 32, 1);

        with_map.skew_map = Some(map);

        let mut groups = [group(low.clone(), vec![ceiling.clone()])];

        groups[0].cage_minimum = 2.0;
        groups[0].cage_maximum = 2.0;
        groups[0].cage_inward = 0.0;

        let Some(outcome) = run(&groups, &with_map) else {
            return;
        };

        let stats = outcome.expect("the bake").stats;

        assert_eq!(counts(&stats), expected, "the {label} skew map");

        std::fs::remove_file(&path).ok();
    }
}

#[test]
fn a_neutral_skew_map_leaves_the_rays_on_the_cage_normal() {
    let bare_path = scratch("bare-skew");
    let white_path = scratch("white-skew");
    let mut low = flat(0.0);

    low.vertex_averaged_normals = vec![Vec3::new(0.0, 1.0, 1.0).normalised(); 4];

    let groups = [group(low, vec![tilted(0.25)])];

    let Some(outcome) = run(
        &groups,
        &settings(vec![MapKind::NormalTangent], vec![bare_path.clone()], 32, 1),
    ) else {
        return;
    };

    outcome.expect("the bake with no skew map");

    let mut with_map = settings(vec![MapKind::NormalTangent], vec![white_path.clone()], 32, 1);

    with_map.skew_map = Some(Arc::new(PaintMap::new(4, 4, vec![paint::NEUTRAL; 16]).expect("map")));

    run(&groups, &with_map)
        .expect("the card is capable")
        .expect("the bake with a white skew map");

    let (_, _, _, bare) = decoded(&bare_path);
    let (_, _, _, white) = decoded(&white_path);

    assert_eq!(bare, white, "a white skew map corrected something");
}

#[test]
fn a_texel_two_groups_both_claim_is_counted_once_and_kept_by_the_first() {
    let path = scratch("stacked");
    let first = corners()[0];
    let second = corners()[2];
    let groups = [
        group(flat(0.0), vec![plane(square(0.0), first)]),
        group(flat(0.0), vec![plane(square(0.0), second)]),
    ];
    let settings = settings(vec![MapKind::NormalTangent], vec![path.clone()], 64, 2);

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    let outcome = outcome.expect("the bake");

    assert_eq!(
        outcome.stats.shared_texels,
        64 * 64,
        "every texel of the second group was claimed"
    );

    let (_, _, channels, pixels) = decoded(&path);
    let expected = first.x * 0.5 + 0.5;

    for (index, texel) in pixels.chunks(channels).enumerate() {
        assert!(
            (texel[0] - expected).abs() < 1e-3,
            "texel {index} came from the second group: {} against {expected}",
            texel[0]
        );
    }
}

fn square(z: f32) -> [Vec3; 4] {
    [
        Vec3::new(0.0, 0.0, z),
        Vec3::new(1.0, 0.0, z),
        Vec3::new(1.0, 1.0, z),
        Vec3::new(0.0, 1.0, z),
    ]
}

// The high-poly covers only the left half of the surface, so the image divides into rays that
// find it and rays that do not. At 16 texels and 2× AA, the subtexel centres are at (i + ½)/32,
// so columns 0–15 are under it and 16–31 are not: 512 rays each way, with no ray on the boundary.
fn half_covered() -> BakeMesh {
    let mut high = flat(0.0);

    high.vertex_positions[1].x = 0.5;
    high.vertex_positions[2].x = 0.5;

    high
}

// The count is per trace and not per map, which is why the counts are added in `project.slang` and not in the
// resolve shaders. The resolve runs once per map, so a two-map set would report every ray twice, but the
// projection pass runs once per tile, whatever the set asks for. Baking the same fixture both ways checks that.
#[test]
fn rays_are_counted_once_per_trace_rather_than_once_per_map() {
    let one = scratch("counted-one-map");
    let settings_one = settings(vec![MapKind::NormalTangent], vec![one.clone()], 16, 2);

    let Some(outcome) = run(&[group(flat(0.0), vec![half_covered()])], &settings_one) else {
        return;
    };

    let single = outcome.expect("the one-map bake").stats;

    assert_eq!(
        (single.hits, single.misses),
        (512, 512),
        "half the sheet's rays find the high poly"
    );

    let normal = scratch("counted-two-normal");
    let occlusion = scratch("counted-two-occlusion");
    let settings_two = settings(
        vec![MapKind::NormalTangent, MapKind::AmbientOcclusion],
        vec![normal.clone(), occlusion.clone()],
        16,
        2,
    );

    let Some(outcome) = run(&[group(flat(0.0), vec![half_covered()])], &settings_two) else {
        return;
    };

    let double = outcome.expect("the two-map bake").stats;

    assert_eq!(
        (double.hits, double.misses),
        (single.hits, single.misses),
        "a second map in the set traced no second set of rays"
    );

    for path in [one, normal, occlusion] {
        std::fs::remove_file(&path).ok();
    }
}

#[test]
fn the_sheet_outside_the_islands_is_neither_a_hit_nor_a_miss() {
    // The island is the middle half of the image in both axes, so there is uncovered image
    // all around it, and a high-poly directly under the island, so no ray should miss.
    let mut low = flat(0.0);

    for uv in &mut low.corner_uvs {
        *uv = Vec2::new(0.25 + uv.x * 0.5, 0.25 + uv.y * 0.5);
    }

    let path = scratch("counted-margin");
    let settings = settings(vec![MapKind::NormalTangent], vec![path.clone()], 16, 2);

    let Some(outcome) = run(&[group(low, vec![flat(0.0)])], &settings) else {
        return;
    };

    let stats = outcome.expect("the bake").stats;

    assert_eq!(stats.misses, 0, "the margin was counted as rays that missed");
    assert!(stats.hits > 0, "the island itself was never counted");
    assert!(
        stats.hits < 32 * 32,
        "the margin was counted as rays that hit: {}",
        stats.hits
    );

    std::fs::remove_file(&path).ok();
}

#[test]
fn the_bake_reports_a_phase_for_every_stage_it_ran() {
    let normal_path = scratch("phases-normal");
    let occlusion_path = scratch("phases-occlusion");
    let groups = [group(flat(0.0), vec![flat(0.0)])];
    let settings = settings(
        vec![MapKind::NormalTangent, MapKind::AmbientOcclusion],
        vec![normal_path.clone(), occlusion_path.clone()],
        64,
        2,
    );

    if device::survey().is_err() {
        println!("skipped — {}", device::problem().unwrap_or("no capable device"));

        return;
    }

    // Held across both the bake and the read, which is the purpose of the lock.
    let _held = baking();

    job::bake(&groups, &settings, &Progress::default()).expect("the bake");

    let reported: Vec<String> = _native::timing::phases().into_iter().map(|(label, ..)| label).collect();

    for expected in [
        "blas.build",
        "tlas.build",
        "gpu.upload",
        "gpu.raster",
        "gpu.project",
        "gpu.occlude",
        "gpu.resolve",
        "tile.place",
        "encode.png",
    ] {
        assert!(
            reported.iter().any(|label| label == expected),
            "{expected} was never timed: {reported:?}"
        );
    }

    std::fs::remove_file(&normal_path).ok();
    std::fs::remove_file(&occlusion_path).ok();
}

// The part of the height map that only exists once the whole image does: the fit. The
// tilted fixture reaches ±¼, so the extent it reports is ¼, and the encoding puts the
// low-poly's own surface at exactly grey, whatever that number turned out to be.
#[test]
fn an_auto_fitted_height_map_reports_its_extent_and_puts_the_surface_at_grey() {
    let path = scratch("height-fit");
    let tilt = 0.25;
    let groups = [group(flat(0.0), vec![tilted(tilt)])];
    let settings = settings(vec![MapKind::Height], vec![path.clone()], 64, 2);

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    let outcome = outcome.expect("the height bake");

    // The fit is over the texels, whose centres are half a texel inside the image, so a
    // fixture reaching ±tilt at the edge reads slightly less than that. The value is
    // computed from the resolution, and is not a tolerance around the fixture's own number.
    let reached = tilt * (1.0 - 1.0 / 64.0);

    assert!((outcome.height_extent.expect("an auto fit reports its extent") - reached).abs() < 1e-5);

    let (width, height, channels, pixels) = decoded(&path);

    assert_eq!(channels, 2, "a scalar map is written grey plus alpha");

    // The fixture is linear in v and symmetric about the middle, so the two rows on either side
    // of the middle are the same distance from grey, and the ends reach the ends of the range.
    let value = |x: u32, y: u32| pixels[(y as usize * width as usize + x as usize) * channels];
    let middle = height / 2;

    assert!((value(32, middle) + value(32, middle - 1) - 1.0).abs() < 1e-3);
    assert!(
        value(32, 0) > 0.99,
        "the top row is the far end of the range: {}",
        value(32, 0)
    );
    assert!(
        value(32, height - 1) < 0.01,
        "the bottom row is the other: {}",
        value(32, height - 1)
    );
}

// The position map through the whole bake, which is where the cube it normalises to is measured. A unit plane's
// cube is one unit on a side, and the reported value is the one that reproduces the bake when entered manually.
#[test]
fn a_position_bake_measures_its_cube_off_the_high_poly_and_reports_it() {
    let path = scratch("position-scale");
    // Two units across and one deep, so the reported scale is the
    // longest axis, and not whichever axis was measured first.
    let high = plane(
        [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
            Vec3::new(2.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ],
        Vec3::new(0.0, 0.0, 1.0),
    );
    let groups = [group(flat(0.0), vec![high])];
    let settings = settings(vec![MapKind::Position], vec![path.clone()], 64, 2);

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    let outcome = outcome.expect("the position bake");

    assert_eq!(outcome.position_scale, Some(2.0));

    // The low-poly spans x ∈ [0, 1] of a cube two wide centred on x = 1, so red runs from 0 to ½ across the image and
    // does not fill it: the map is a position in the high-poly's box, and half of that box has no low-poly over it.
    let (width, _, channels, pixels) = decoded(&path);
    let red = |x: u32, y: u32| pixels[(y as usize * width as usize + x as usize) * channels];
    let expected = |x: u32| ((x as f32 + 0.5) / 64.0 - 1.0) / 2.0 + 0.5;

    assert!((red(0, 32) - expected(0)).abs() < 1e-3, "the left edge: {}", red(0, 32));
    assert!(
        (red(63, 32) - expected(63)).abs() < 1e-3,
        "the right edge: {}",
        red(63, 32)
    );
}

// A half-barrel over the low-poly: a cylinder of the given radius, lying along +Y and tessellated at
// uniform x, so a vertical ray from the low-poly at u hits the surface at x = u. Its mean curvature
// is 1/2r everywhere, with one principal curvature of 1/r around the barrel and the other zero along
// it, which gives the bake a number to be checked against, and not only a shape to look at.
//
// `apex` is how far above the low-poly the top of the barrel is, and
// it must stay inside the group's cage, or the rays stop short of it.
fn barrel(radius: f32, apex: f32, segments: u32) -> BakeMesh {
    let mut positions = Vec::new();
    let mut normals = Vec::new();

    for row in 0..2 {
        for column in 0..=segments {
            let x = column as f32 / segments as f32;
            let offset = x - 0.5;
            let up = (radius * radius - offset * offset).sqrt();

            positions.push(Vec3::new(x, row as f32, apex - radius + up));
            normals.push(Vec3::new(offset / radius, 0.0, up / radius));
        }
    }

    let mut triangle_vertices = Vec::new();
    let mut triangle_loops = Vec::new();
    let mut corner_normals = Vec::new();
    let mut corner_uvs = Vec::new();
    let stride = segments + 1;

    for column in 0..segments {
        for triangle in [
            [column, column + 1, stride + column + 1],
            [column, stride + column + 1, stride + column],
        ] {
            let base = corner_normals.len() as u32;

            triangle_vertices.push(triangle);
            triangle_loops.push([base, base + 1, base + 2]);

            for vertex in triangle {
                let position = positions[vertex as usize];

                corner_normals.push(normals[vertex as usize]);
                corner_uvs.push(Vec2::new(position.x, position.y));
            }
        }
    }

    let triangles = triangle_vertices.len();

    BakeMesh {
        vertex_positions: positions,
        triangle_vertices,
        triangle_loops,
        triangle_polygons: (0..triangles as u32).collect(),
        corner_normals,
        corner_uvs,
        ..Default::default()
    }
}

#[test]
fn a_flat_high_poly_has_no_curvature_to_encode() {
    let paths = ["curvature-flat", "convexity-flat", "concavity-flat"].map(scratch);
    let groups = [group(flat(0.0), vec![flat(0.0)])];
    let mut settings = settings(
        vec![MapKind::Curvature, MapKind::Convexity, MapKind::Concavity],
        paths.to_vec(),
        64,
        2,
    );

    settings.curvature_scale = Some(1.0);

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the curvature bake");

    for (path, expected) in paths.iter().zip([0.5, 0.0, 0.0]) {
        let (width, _, channels, pixels) = decoded(path);

        for y in 2..62 {
            for x in 2..62 {
                let value = pixels[(y * width as usize + x) * channels];

                assert!(
                    (value - expected).abs() < 1e-3,
                    "{} at ({x}, {y}): {value} rather than {expected}",
                    path.display()
                );
            }
        }
    }
}

// The measurement is a real quantity in inverse scene units, so a barrel of radius
// r reads a mean curvature of 1/2r. At a manual scale of one, that encodes to 0.5
// + 1/4r, which is computed from the fixture and not read from a previous run.
//
// It bakes at a resolution the tiles do not divide, so the field crosses tile boundaries: a curvature
// computed per tile would put a seam along every boundary, and one computed over the whole image cannot.
#[test]
fn a_barrel_reads_the_mean_curvature_of_its_own_radius() {
    let radius = 1.0;
    let paths = ["curvature-barrel", "convexity-barrel", "concavity-barrel"].map(scratch);
    let groups = [group(flat(0.0), vec![barrel(radius, 0.3, 1024)])];
    let mut settings = settings(
        vec![MapKind::Curvature, MapKind::Convexity, MapKind::Concavity],
        paths.to_vec(),
        RAGGED,
        2,
    );

    settings.curvature_scale = Some(1.0);

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the curvature bake");

    let curvature = 1.0 / (2.0 * radius);
    let expected = [curvature * 0.5 + 0.5, curvature, 0.0];

    for (path, expected) in paths.iter().zip(expected) {
        let (width, height, channels, pixels) = decoded(path);
        let value = |x: usize, y: usize| pixels[(y * width as usize + x) * channels];

        // The interior, and a row on either side of the middle: the barrel's curvature
        // is the same at every one of them, which a single texel could not show.
        for x in (8..width as usize - 8).step_by(37) {
            for y in [8, height as usize / 2, height as usize - 9] {
                assert!(
                    (value(x, y) - expected).abs() < 0.02,
                    "{} at ({x}, {y}): {} rather than {expected}",
                    path.display(),
                    value(x, y)
                );
            }
        }
    }
}

// Two low-poly quads whose UV islands are side by side on the image with nothing between them, and
// whose surfaces are a hundredth of a unit apart in world space. The left island covers u ∈ [0, ½]
// and the right one the rest, so the texels on either side of the middle column are neighbours by
// every world-space measure. The hundredth is a real gap, so the two quads share no edge and so no
// chart, which is the only thing that can reject the step (`geom::adjacency::chart_ids`).
fn paired_islands() -> BakeMesh {
    let corners = [
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(GAP + 1.0, 0.0, 0.0),
        Vec3::new(GAP + 2.0, 0.0, 0.0),
        Vec3::new(GAP + 2.0, 1.0, 0.0),
        Vec3::new(GAP + 1.0, 1.0, 0.0),
    ];
    let uvs = [
        Vec2::new(0.0, 0.0),
        Vec2::new(0.5, 0.0),
        Vec2::new(0.5, 1.0),
        Vec2::new(0.0, 1.0),
        Vec2::new(0.5, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.5, 1.0),
    ];
    let normal = Vec3::new(0.0, 0.0, 1.0);
    let mut triangle_vertices = Vec::new();
    let mut triangle_loops = Vec::new();
    let mut corner_uvs = Vec::new();

    for quad in 0..2 {
        let base = quad * 4;

        for triple in [[0, 1, 2], [0, 2, 3]] {
            triangle_loops.push([
                corner_uvs.len() as u32,
                corner_uvs.len() as u32 + 1,
                corner_uvs.len() as u32 + 2,
            ]);
            triangle_vertices.push(triple.map(|corner| base + corner));
            corner_uvs.extend(triple.map(|corner| uvs[(base + corner) as usize]));
        }
    }

    BakeMesh {
        vertex_positions: corners.to_vec(),
        triangle_vertices,
        triangle_loops,
        triangle_polygons: vec![0, 1, 2, 3],
        corner_uvs,
        corner_normals: vec![normal; 12],
        corner_tangents: vec![Vec3::new(1.0, 0.0, 0.0); 12],
        bitangent_signs: vec![1.0; 12],
        vertex_averaged_normals: vec![normal; 8],
        ..Default::default()
    }
}

// The world-space gap between the two islands' quads, and the reason they are two charts: at a
// hundredth of a unit, they are neighbours by any distance test, and separate by connectivity.
const GAP: f32 = 0.01;

// Where the barrel's rim is, which is where the flat island beside it is placed, so the two surfaces
// meet at nearly the same height: `apex - radius + sqrt(radius² - ¼)` at the barrel's own edge.
const RIM: f32 = 0.3 - 1.0 + 0.866_025_4;

// Curvature across two islands packed against each other. The left island's high-poly is a barrel and the right
// island's is flat, so the two read 1/2r and zero, and the seam between them is a 30° turn in the normal over
// about one texel, which differentiated as curvature is an order of magnitude more than either surface has. That
// is the bright rim along every island edge, and the chart ID removes it. The turn is inside the crease check's
// 60° on purpose, so this test fails if the chart check stops working, even though another check exists.
#[test]
fn a_neighbouring_island_does_not_put_a_rim_on_this_one() {
    let path = scratch("curvature-paired-islands");
    let flat_high = plane(
        [
            Vec3::new(GAP + 1.0, 0.0, RIM),
            Vec3::new(GAP + 2.0, 0.0, RIM),
            Vec3::new(GAP + 2.0, 1.0, RIM),
            Vec3::new(GAP + 1.0, 1.0, RIM),
        ],
        Vec3::new(0.0, 0.0, 1.0),
    );
    let groups = [group(paired_islands(), vec![barrel(1.0, 0.3, 256), flat_high])];
    let mut settings = settings(vec![MapKind::Curvature], vec![path.clone()], 64, 2);

    settings.curvature_scale = Some(1.0);

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the curvature bake");

    let (width, _, channels, pixels) = decoded(&path);
    let value = |x: usize, y: usize| pixels[(y * width as usize + x) * channels];

    // 1/2r at a manual scale of one encodes to 0.75, and no curvature to 0.5.
    for y in 8..56 {
        let barrel = value(31, y);
        let flat = value(32, y);

        assert!(
            (barrel - 0.75).abs() < 0.02,
            "the island beside it leaked in at row {y}: {barrel}"
        );
        assert!(
            (flat - 0.5).abs() < 0.02,
            "the island beside it leaked out at row {y}: {flat}"
        );
    }
}

// A wall in the x = 0 plane, `height` tall and spanning the whole image in y. It is vertical, so the projection's
// own rays run parallel to it and never hit it. What it changes is the hemisphere, which is the point.
fn wall(height: f32) -> BakeMesh {
    plane(
        [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, height),
            Vec3::new(0.0, 0.0, height),
        ],
        Vec3::new(1.0, 0.0, 0.0),
    )
}

// A slab of the given depth below the low-poly, which is what an inward gather finds.
// It is not a `plane`, because it is never a projection target, so it has no UVs.
fn floor(depth: f32, half: f32) -> BakeMesh {
    BakeMesh {
        vertex_positions: vec![
            Vec3::new(-half, -half, -depth),
            Vec3::new(half, -half, -depth),
            Vec3::new(half, half, -depth),
            Vec3::new(-half, half, -depth),
        ],
        triangle_vertices: vec![[0, 1, 2], [0, 2, 3]],
        triangle_loops: vec![[0, 1, 2], [0, 2, 3]],
        triangle_polygons: vec![0, 1],
        corner_normals: vec![Vec3::new(0.0, 0.0, 1.0); 4],
        ..Default::default()
    }
}

#[test]
fn an_unoccluded_surface_bends_along_its_own_normal() {
    let path = scratch("bent-open");
    let groups = [group(flat(0.0), vec![flat(0.0)])];
    let mut settings = settings(vec![MapKind::BentNormal], vec![path.clone()], 64, 2);

    settings.occlusion_rays = 256;

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the bent normal bake");

    let (width, _, channels, pixels) = decoded(&path);

    assert_eq!(channels, 4, "a bent normal is a direction, not a scalar");

    for y in [8, 32, 56] {
        for x in [8, 32, 56] {
            let texel = (y * width as usize + x) * channels;

            for (channel, expected) in [0.5, 0.5, 1.0].iter().enumerate() {
                assert!(
                    (pixels[texel + channel] - expected).abs() < 0.02,
                    "({x}, {y}) channel {channel}: {} rather than {expected}",
                    pixels[texel + channel]
                );
            }
        }
    }
}

// This shows that the map comes from the gather's directions: a wall along one edge blocks the
// hemisphere on that side, so the mean unblocked direction leans away from it. The wall is vertical
// and so are the projection rays, so nothing about the hit moved, and only the gather changed.
#[test]
fn a_bent_normal_leans_away_from_what_blocks_the_sky() {
    let path = scratch("bent-wall");
    let groups = [group(flat(0.0), vec![flat(0.0), wall(0.5)])];
    let mut settings = settings(vec![MapKind::BentNormal], vec![path.clone()], 64, 2);

    settings.occlusion_rays = 256;
    settings.occlusion_distance = 2.0;

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the bent normal bake");

    let (width, _, channels, pixels) = decoded(&path);
    let red = |x: usize, y: usize| pixels[(y * width as usize + x) * channels];

    // The wall is at x = 0 and the tangent runs along +X, so a normal bent away from the wall reads
    // above the midpoint, and the far edge of the image, half a unit away from the wall, reads flat.
    assert!(red(0, 32) > 0.6, "beside the wall: {}", red(0, 32));
    assert!(
        red(2, 32) > red(10, 32),
        "the lean falls off with distance from the wall"
    );
    assert!((red(63, 32) - 0.5).abs() < 0.02, "the far edge: {}", red(63, 32));
}

// `bent_hemisphere`: a bent normal is the mean direction over the whole cosine hemisphere, whatever the
// occlusion Spread is narrowed to, because that is the distribution an engine assumes it was baked with.
// If an occlusion map shares the gather, the two cannot agree, so the bent normal takes a second set of
// rays. Baking it beside a narrowed occlusion map and on its own must give the same map both times.
#[test]
fn a_narrowed_spread_does_not_narrow_the_bent_normal() {
    let alone = scratch("bent-alone");
    let paths = [scratch("bent-shared"), scratch("ao-shared")];
    let groups = [group(flat(0.0), vec![flat(0.0), wall(0.5)])];
    let mut settings = settings(vec![MapKind::BentNormal], vec![alone.clone()], 64, 2);

    settings.occlusion_rays = 256;
    settings.occlusion_distance = 2.0;
    settings.occlusion_cone = std::f32::consts::FRAC_PI_2 * 0.4;

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the bent normal alone");

    let (_, _, channels, apart) = decoded(&alone);

    settings.maps = vec![MapKind::BentNormal, MapKind::AmbientOcclusion];
    settings.map_paths = paths.iter().map(|path| path.to_string_lossy().into_owned()).collect();

    run(&groups, &settings).expect("the card is capable").expect("the pair");

    let (_, _, shared_channels, shared) = decoded(&paths[0]);

    std::fs::remove_file(&paths[1]).ok();

    assert_eq!(channels, shared_channels);
    assert_eq!(
        apart, shared,
        "the bent normal changed when an occlusion map was baked beside it"
    );
}

// Thickness, as the one value the fixture makes exact. Over a cosine-weighted hemisphere, the mean
// distance to a plane `depth` below is exactly 2 × depth, because the 1/cos of the slant and the cos
// of the weighting cancel. So the gather reads 2 × depth / reach, and the map is one minus that. Dark
// is thick, which is the convention in Marmoset and Substance, so a shallow floor reads near white.
#[test]
fn a_floor_at_a_known_depth_reads_twice_that_over_the_reach() {
    let path = scratch("thickness-floor");
    let depth = 0.05;
    let reach = 1.0;
    let groups = [group(flat(0.0), vec![flat(0.0), floor(depth, 50.0)])];
    let mut settings = settings(vec![MapKind::Thickness], vec![path.clone()], 64, 2);

    settings.occlusion_rays = 1024;
    settings.thickness_distance = reach;

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the thickness bake");

    let (width, _, channels, pixels) = decoded(&path);
    let expected = 1.0 - 2.0 * depth / reach;

    assert_eq!(channels, 2, "a scalar map is written grey plus alpha");

    for y in [8, 32, 56] {
        for x in [8, 32, 56] {
            let value = pixels[(y * width as usize + x) * channels];

            assert!(
                (value - expected).abs() < 0.03,
                "({x}, {y}): {value} rather than {expected}"
            );
        }
    }
}

#[test]
fn a_surface_with_no_far_side_inside_the_reach_reads_thickest() {
    let path = scratch("thickness-open");
    let groups = [group(flat(0.0), vec![flat(0.0)])];
    let mut settings = settings(vec![MapKind::Thickness], vec![path.clone()], 64, 2);

    settings.thickness_distance = 1.0;

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the thickness bake");

    let (width, _, channels, pixels) = decoded(&path);

    for y in [8, 32, 56] {
        let value = pixels[(y * width as usize + 32) * channels];

        assert!(value < 0.01, "(32, {y}): {value} rather than black");
    }
}

// A quadrant of the unit square with its own material slot, and an attribute value to go with it. Four of them
// tile the square the low-poly's UVs span, so a texel's UV says which slot and which value it must have read.
fn patch(x: (f32, f32), y: (f32, f32), material: i32, value: [f32; 4]) -> BakeMesh {
    let mut mesh = plane(
        [
            Vec3::new(x.0, y.0, 0.0),
            Vec3::new(x.1, y.0, 0.0),
            Vec3::new(x.1, y.1, 0.0),
            Vec3::new(x.0, y.1, 0.0),
        ],
        Vec3::new(0.0, 0.0, 1.0),
    );

    mesh.polygon_materials = vec![material, material];
    mesh.attribute = vec![value; 4];
    mesh.attribute_corners = false;

    mesh
}

#[test]
fn two_materials_bake_to_their_own_generated_hues() {
    let path = scratch("material-id");
    let left = patch((0.0, 0.5), (0.0, 1.0), 0, [0.0; 4]);
    let right = patch((0.5, 1.0), (0.0, 1.0), 1, [0.0; 4]);
    let groups = [group(flat(0.0), vec![left, right])];
    let settings = settings(vec![MapKind::MaterialId], vec![path.clone()], 64, 2);

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the material ID bake");

    let (width, _, channels, pixels) = decoded(&path);
    let texel = |x: usize, y: usize| &pixels[(y * width as usize + x) * channels..][..3];
    let expected = [maps::hue_colour(0), maps::hue_colour(1)];

    assert_ne!(expected[0], expected[1], "two slots must not share a hue");

    for (x, expected) in [(8, expected[0]), (55, expected[1])] {
        for y in [8, 32, 56] {
            for (channel, expected) in expected.iter().enumerate() {
                assert!(
                    (texel(x, y)[channel] - expected).abs() < 1e-3,
                    "({x}, {y}) channel {channel}: {} rather than {expected}",
                    texel(x, y)[channel]
                );
            }
        }
    }

    // The boundary is sharp: the two texels on either side of it are the two slot colours and
    // nothing between them, which is the reason the resolve uses the mode and not the mean.
    for texel in [texel(31, 32), texel(32, 32)] {
        let matches = expected
            .iter()
            .any(|slot| (0..3).all(|channel| (texel[channel] - slot[channel]).abs() < 1e-3));

        assert!(matches, "the boundary blended into {texel:?}");
    }
}

#[test]
fn the_viewport_source_bakes_blenders_own_material_colours() {
    let path = scratch("material-id-viewport");
    let left = patch((0.0, 0.5), (0.0, 1.0), 0, [0.0; 4]);
    let right = patch((0.5, 1.0), (0.0, 1.0), 1, [0.0; 4]);
    let groups = [group(flat(0.0), vec![left, right])];
    let mut settings = settings(vec![MapKind::MaterialId], vec![path.clone()], 64, 2);

    settings.id_source = 1;
    settings.material_colours = vec![[0.25, 0.5, 0.75], [0.75, 0.25, 0.5]];

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the material ID bake");

    let (width, _, channels, pixels) = decoded(&path);
    let texel = |x: usize, y: usize| &pixels[(y * width as usize + x) * channels..][..3];

    for (x, expected) in [(8, [0.25, 0.5, 0.75]), (55, [0.75, 0.25, 0.5])] {
        for (channel, expected) in expected.iter().enumerate() {
            assert!(
                (texel(x, 32)[channel] - expected).abs() < 1e-3,
                "({x}, 32) channel {channel}: {} rather than {expected}",
                texel(x, 32)[channel]
            );
        }
    }
}

#[test]
fn two_objects_sharing_a_material_still_bake_to_two_colours() {
    let path = scratch("object-id");
    let left = patch((0.0, 0.5), (0.0, 1.0), 0, [0.0; 4]);
    let right = patch((0.5, 1.0), (0.0, 1.0), 0, [0.0; 4]);
    let groups = [group(flat(0.0), vec![left, right])];
    let settings = settings(vec![MapKind::ObjectId], vec![path.clone()], 64, 2);

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the object ID bake");

    let (width, _, channels, pixels) = decoded(&path);
    let texel = |x: usize, y: usize| &pixels[(y * width as usize + x) * channels..][..3];

    for (x, expected) in [(8, maps::hue_colour(0)), (55, maps::hue_colour(1))] {
        for (channel, expected) in expected.iter().enumerate() {
            assert!(
                (texel(x, 32)[channel] - expected).abs() < 1e-3,
                "({x}, 32) channel {channel}: {} rather than {expected}",
                texel(x, 32)[channel]
            );
        }
    }
}

#[test]
fn a_marshalled_attribute_lands_on_the_low_polys_layout() {
    let path = scratch("transfer");
    let left = patch((0.0, 0.5), (0.0, 1.0), 0, [0.2, 0.4, 0.6, 1.0]);
    let right = patch((0.5, 1.0), (0.0, 1.0), 1, [0.8, 0.6, 0.1, 1.0]);
    let groups = [group(flat(0.0), vec![left, right])];
    let settings = settings(vec![MapKind::Transfer], vec![path.clone()], 64, 1);

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the transfer bake");

    let (width, _, channels, pixels) = decoded(&path);
    let texel = |x: usize, y: usize| &pixels[(y * width as usize + x) * channels..][..3];

    for (x, expected) in [(8, [0.2, 0.4, 0.6]), (55, [0.8, 0.6, 0.1])] {
        for y in [8, 32, 56] {
            for (channel, expected) in expected.iter().enumerate() {
                assert!(
                    (texel(x, y)[channel] - expected).abs() < 1e-3,
                    "({x}, {y}) channel {channel}: {} rather than {expected}",
                    texel(x, y)[channel]
                );
            }
        }
    }
}

// The wireframe width is a distance in scene units, not barycentric units, and the fixture
// makes that exact: `plane` is a unit square split along the 0-2 diagonal, so a texel on that
// diagonal is on an edge, and the middle of either triangle is a quarter of the way from it.
// A line 0.02 wide draws the diagonal and the border, and leaves everything else black.
#[test]
fn the_wireframe_draws_the_low_polys_own_edges_at_a_width_in_scene_units() {
    let path = scratch("wireframe");
    let groups = [group(flat(0.0), vec![flat(0.0)])];
    let mut settings = settings(vec![MapKind::Wireframe], vec![path.clone()], 64, 2);

    settings.wireframe_thickness = 0.02;

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the wireframe bake");

    let (width, _, channels, pixels) = decoded(&path);
    let value = |x: usize, y: usize| pixels[(y * width as usize + x) * channels];

    // The diagonal runs from (0, 0) to (1, 1) in UV, so a texel on it has x == y.
    assert!(value(32, 32) > 0.9, "the diagonal: {}", value(32, 32));
    assert!(value(1, 1) > 0.9, "the corner the diagonal starts at: {}", value(1, 1));

    // A quarter of the way into a triangle is 0.176 of a unit from the nearest edge,
    // nine times the line width, so it is far off the line, and not only by a rounding.
    assert!(value(48, 16) < 0.01, "inside the lower triangle: {}", value(48, 16));
    assert!(value(16, 48) < 0.01, "inside the upper triangle: {}", value(16, 48));
}

// The derivative is the tangent normal read as a slope, (∂h/∂s, ∂h/∂t) = (−x/z, −y/z), converted by
// `normal::slope_from_normal`, the same function the seam fill decodes back through. The check is the tangent
// normal bake put through that function, which shows there is one implementation of the conversion and not two.
#[test]
fn a_derivative_is_its_own_tangent_normal_read_as_a_slope() {
    let tilt = 0.25;
    let paths = [scratch("derivative"), scratch("derivative-normal")];
    let groups = [group(flat(0.0), vec![tilted(tilt)])];
    let mut settings = settings(vec![MapKind::Derivative, MapKind::NormalTangent], paths.to_vec(), 64, 2);

    settings.derivative_scale = 2.0;

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the derivative bake");

    let (width, _, channels, slopes) = decoded(&paths[0]);
    let (_, _, normal_channels, normals) = decoded(&paths[1]);

    for y in [8, 32, 56] {
        let texel = (y * width as usize + 32) * normal_channels;
        let encoded = [normals[texel], normals[texel + 1], normals[texel + 2]];
        let expected = _native::bake::normal::slope_from_normal(encoded, settings.derivative_scale);
        let slope = (y * width as usize + 32) * channels;

        for (channel, expected) in expected.iter().enumerate() {
            assert!(
                (slopes[slope + channel] - expected).abs() < 1e-3,
                "(32, {y}) channel {channel}: {} rather than {expected}",
                slopes[slope + channel]
            );
        }
    }

    // It must also not be the normal map again: the fixture tilts about
    // X, so green changes, and the slope it becomes runs the other way.
    let flat_channel = (32 * width as usize + 32) * channels;

    assert!(
        (slopes[flat_channel] - 0.5).abs() < 1e-3,
        "red is flat across an X tilt"
    );
    assert!(slopes[flat_channel + 2] == 0.0, "blue is unused by a derivative");
}

// A 90° convex edge along x = 0.5, flat-shaded on both sides, which is the boolean
// model the bevel exists for. The split normals are the point: a smooth-shaded
// high-poly has already averaged them, and there would be nothing left to round.
fn roof() -> BakeMesh {
    let left = Vec3::new(-1.0, 0.0, 1.0).normalised();
    let right = Vec3::new(1.0, 0.0, 1.0).normalised();

    BakeMesh {
        vertex_positions: vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.5, 0.0, 0.5),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.5, 1.0, 0.5),
            Vec3::new(1.0, 1.0, 0.0),
        ],
        triangle_vertices: vec![[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]],
        triangle_loops: vec![[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]],
        triangle_polygons: vec![0, 0, 1, 1],
        corner_normals: vec![
            left, left, left, left, left, left, right, right, right, right, right, right,
        ],
        ..Default::default()
    }
}

// The flat low-poly over the ridge, with its island in one half of the image and not
// over all of it. Two of these are a set of two groups that share an image and touch
// none of each other's texels, which is what a per-group setting must be tested with.
fn half(right: bool) -> BakeMesh {
    let mut mesh = flat(0.0);
    let (low, high) = match right {
        true => (0.5, 1.0),
        false => (0.0, 0.5),
    };

    mesh.corner_uvs = vec![
        Vec2::new(low, 0.0),
        Vec2::new(high, 0.0),
        Vec2::new(high, 1.0),
        Vec2::new(low, 0.0),
        Vec2::new(high, 1.0),
        Vec2::new(low, 1.0),
    ];

    mesh
}

fn middle_row(path: &PathBuf) -> Vec<f32> {
    let (width, height, channels, pixels) = decoded(path);
    let y = height as usize / 2;

    (0..width as usize)
        .map(|x| pixels[(y * width as usize + x) * channels])
        .collect()
}

// The three curvature maps come from a pass over the resolved object-space normals, so rounded normals
// give rounded curvature by construction. Nothing in the curvature code knows about the bevel.
//
// A sharp ridge saturates the two texels on either side of it and leaves every other texel at the flat midpoint.
// Rounded, the same edge reads as a gradient several texels wide, which is the difference between a crease and a
// chamfer, and the shoulder texels being strictly between the two values shows that it is a ramp and not a wider step.
#[test]
fn curvature_reads_the_bevel_without_the_curvature_code_knowing_it_exists() {
    let sharp_path = scratch("curvature-sharp-ridge");
    let rounded_path = scratch("curvature-rounded-ridge");
    let mut sharp_settings = settings(vec![MapKind::Curvature], vec![sharp_path.clone()], 32, 2);
    let mut rounded_settings = settings(vec![MapKind::Curvature], vec![rounded_path.clone()], 32, 2);

    sharp_settings.curvature_scale = Some(1.0);
    rounded_settings.curvature_scale = Some(1.0);

    let sharp_groups = [group(flat(0.0), vec![roof()])];
    let mut rounded_groups = [group(flat(0.0), vec![roof()])];

    rounded_groups[0].bevel_radius = 0.15;
    rounded_groups[0].bevel_samples = 64;

    let Some(outcome) = run(&sharp_groups, &sharp_settings) else {
        return;
    };

    outcome.expect("the sharp bake");
    run(&rounded_groups, &rounded_settings)
        .expect("the card is capable")
        .expect("the rounded bake");

    let sharp = middle_row(&sharp_path);
    let rounded = middle_row(&rounded_path);

    // The sharp edge is two texels wide, and nothing on either side of it has any curvature.
    for texel in (0..32).filter(|texel| !(15..=16).contains(texel)) {
        assert!(
            (sharp[texel] - 0.5).abs() < 1e-3,
            "the sharp ridge spread to texel {texel}: {}",
            sharp[texel]
        );
    }

    // The bevel's edge is wider, and both shoulders are partway up and not
    // at either end: a ramp across the rounding, and not a step that moved.
    let widened = (0..32).filter(|texel| (rounded[*texel] - 0.5).abs() > 1e-3).count();

    assert!(widened >= 6, "the bevelled ridge is only {widened} texels wide");

    for shoulder in [12, 19] {
        assert!(
            rounded[shoulder] > 0.5 + 1e-3 && rounded[shoulder] < 1.0 - 1e-3,
            "texel {shoulder} is not on the ramp: {}",
            rounded[shoulder]
        );
    }
}

// The per-group path, which no single-group test can reach. Two groups share one image, one bevelled and one not,
// and the unbevelled half must come out of that bake exactly as it does from a bake with no bevel. Both groups are
// on the same ridge in world space and differ only in which half of the image their island covers, so anything
// that leaked from one group's settings into the other's pass would show as the rounded edge appearing twice.
#[test]
fn a_group_at_no_radius_is_untouched_by_a_bevelled_group_beside_it() {
    let mixed_path = scratch("bevel-mixed-set");
    let plain_path = scratch("bevel-plain-set");
    let mut mixed = [group(half(false), vec![roof()]), group(half(true), vec![roof()])];
    let plain = [group(half(false), vec![roof()]), group(half(true), vec![roof()])];

    mixed[1].bevel_radius = 0.15;
    mixed[1].bevel_samples = 64;

    let Some(outcome) = run(
        &mixed,
        &settings(vec![MapKind::NormalObject], vec![mixed_path.clone()], 64, 2),
    ) else {
        return;
    };

    outcome.expect("the mixed bake");
    run(
        &plain,
        &settings(vec![MapKind::NormalObject], vec![plain_path.clone()], 64, 2),
    )
    .expect("the card is capable")
    .expect("the plain bake");

    let mixed_row = middle_row(&mixed_path);
    let plain_row = middle_row(&plain_path);

    // The left half is the group that asked for no bevel. The tolerance covers the sixteen-bit quantisation
    // of the file, not the bake: two bakes of the same geometry with the same settings write the same file.
    for texel in 0..32 {
        assert!(
            (mixed_row[texel] - plain_row[texel]).abs() < 1e-4,
            "texel {texel} of the unbevelled group moved: {} rather than {}",
            mixed_row[texel],
            plain_row[texel]
        );
    }

    // And the right half is the group that asked for a bevel, so the ridge down the middle
    // of its island, at texel 48 of 64, is rounded where the plain bake's is sharp.
    let turned = (32..64)
        .filter(|texel| (mixed_row[*texel] - plain_row[*texel]).abs() > 1e-3)
        .count();

    assert!(turned > 0, "the bevelled group baked the same map as the plain one");
}

// What the bevel's order in the chain exists to ensure: an open convex edge reads 1.0, rounded or not. A modelled
// chamfer on such an edge is the most exposed part of the object, with every direction in its hemisphere leading
// away from the solid, so a bevel that darkens it reports occlusion that a real chamfer would not have.
//
// A bevelled normal tilts the hemisphere the gather is built around, and part of a tilted hemisphere
// points below the face the hit is on. Those rays go into the solid and come back blocked. Running
// the bevel after the gather avoids this, and this test checks that the order holds.
#[test]
fn ambient_occlusion_across_a_bevelled_convex_edge_is_still_exactly_one() {
    let path = scratch("bevel-convex-occlusion");
    let mut groups = [group(flat(0.0), vec![roof()])];
    let mut settings = settings(vec![MapKind::AmbientOcclusion], vec![path.clone()], 32, 2);

    groups[0].bevel_radius = 0.3;
    groups[0].bevel_samples = 64;
    settings.occlusion_rays = 256;

    let Some(outcome) = run(&groups, &settings) else {
        return;
    };

    outcome.expect("the occlusion bake");

    for (texel, value) in middle_row(&path).iter().enumerate() {
        assert_eq!(*value, 1.0, "texel {texel} of an open convex edge is occluded");
    }
}

// Two ridges along Y over the low-poly, 0.1 high at x = ¼ and x = ¾, and level with it at x = 0, ½ and 1. The
// outer slopes are on the hull. The inner slopes are inside it, except where they meet the ridges and the valley.
const RIDGES: [(f32, f32); 5] = [(0.0, 0.0), (0.25, 0.1), (0.5, 0.0), (0.75, 0.1), (1.0, 0.0)];

fn ridge_height(x: f32) -> f32 {
    let segment = RIDGES.windows(2).find(|pair| x <= pair[1].0).unwrap_or(&RIDGES[3..]);
    let ((x0, z0), (x1, z1)) = (segment[0], segment[1]);

    z0 + (z1 - z0) * (x - x0) / (x1 - x0)
}

fn ridges() -> BakeMesh {
    let mut mesh = BakeMesh::default();

    for pair in RIDGES.windows(2) {
        let ((x0, z0), (x1, z1)) = (pair[0], pair[1]);
        let normal = Vec3::new(-(z1 - z0) / (x1 - x0), 0.0, 1.0).normalised();
        let base = mesh.vertex_positions.len() as u32;
        let corners = [
            Vec3::new(x0, 0.0, z0),
            Vec3::new(x1, 0.0, z1),
            Vec3::new(x1, 1.0, z1),
            Vec3::new(x0, 1.0, z0),
        ];

        mesh.vertex_positions.extend(corners);

        for triangle in [[0, 1, 2], [0, 2, 3]] {
            let loop_base = mesh.corner_normals.len() as u32;

            mesh.triangle_vertices.push(triangle.map(|corner| base + corner));
            mesh.triangle_loops.push([loop_base, loop_base + 1, loop_base + 2]);
            mesh.triangle_polygons.push(mesh.triangle_polygons.len() as u32);

            for corner in triangle {
                let position = corners[corner as usize];

                mesh.corner_normals.push(normal);
                mesh.corner_uvs.push(Vec2::new(position.x, position.y));
            }
        }
    }

    mesh
}

// Both modes, texel by texel, against `Hull`'s own measurement of the point each texel's ray hits. With
// one sample per texel, the ray from the flat low-poly hits the ridges straight above the texel's centre.
#[test]
fn the_exposure_resolve_matches_the_hull_measured_on_the_host() {
    let high = ridges();
    let hull = Hull::of(&[&high]);
    let settings = RasterSettings::new(32, 32, 1);
    let spread = 15f32.to_radians();
    let falloff = 0.02;
    let corner = exposure::corner_contact(spread);

    for mode in [ExposureMode::Distance, ExposureMode::Contact] {
        let options = MapOptions {
            exposure_mode: mode,
            exposure_falloff: falloff,
            exposure_spread: spread,
            exposure_corner: corner,
            ..Default::default()
        };

        let Some(resolved) = bake_map(&flat(0.0), &[&high], &settings, MapKind::Exposure, &options) else {
            return;
        };

        for y in 0..32 {
            for x in 0..32 {
                let u = (x as f32 + 0.5) / 32.0;
                let point = Vec3::new(u, (y as f32 + 0.5) / 32.0, ridge_height(u));
                let near = 1.0 - (hull.depth(point) / falloff).clamp(0.0, 1.0);
                let expected = match mode {
                    ExposureMode::Distance => near,
                    ExposureMode::Contact => (near * hull.contact(point, spread) / corner).min(1.0),
                };
                let texel = resolved.texel(x, y);

                assert!(resolved.is_valid(x, y), "texel ({x}, {y}) is not valid");
                assert!(
                    (texel[0] - expected).abs() < 1e-3,
                    "{mode:?} texel ({x}, {y}): {} rather than {expected}",
                    texel[0]
                );
            }
        }

        // The outer slope is on the hull, and the middle of the inner slope is 0.05 inside it.
        if mode == ExposureMode::Distance {
            assert!(resolved.texel(4, 16)[0] > 0.999, "{}", resolved.texel(4, 16)[0]);
            assert_eq!(resolved.texel(12, 16)[0], 0.0);
        }
    }
}

// A low-poly over the unit square at `x`, unwrapped into one half of the sheet, so two groups do not share texels.
fn side_by_side(x: f32, right: bool) -> BakeMesh {
    let mut mesh = plane(
        [
            Vec3::new(x, 0.0, 0.0),
            Vec3::new(x + 1.0, 0.0, 0.0),
            Vec3::new(x + 1.0, 1.0, 0.0),
            Vec3::new(x, 1.0, 0.0),
        ],
        Vec3::new(0.0, 0.0, 1.0),
    );
    let offset = if right { 0.5 } else { 0.0 };

    for uv in &mut mesh.corner_uvs {
        uv.x = uv.x * 0.5 + offset;
    }

    mesh
}

// The second group's high-poly is two squares, above and below the low-poly, two units
// along X. The set's hull spans both groups, so the first group's flat square is inside
// it. Isolated, the square is its own flat hull, and every point of it is on that hull.
#[test]
fn an_isolated_group_measures_exposure_against_its_own_hull() {
    let mut outcomes = Vec::new();

    for isolate in [false, true] {
        let path = scratch(&format!("exposure-isolated-{isolate}"));
        let mut first = group(side_by_side(0.0, false), vec![flat(0.0)]);
        let mut above = flat(0.5);
        let mut below = flat(-0.5);

        for position in above
            .vertex_positions
            .iter_mut()
            .chain(below.vertex_positions.iter_mut())
        {
            position.x += 2.0;
        }

        first.isolate = isolate;

        let groups = [first, group(side_by_side(2.0, true), vec![above, below])];
        let mut settings = settings(vec![MapKind::Exposure], vec![path.clone()], 64, 2);

        settings.exposure_mode = 1;
        settings.exposure_falloff = 0.01;

        let Some(outcome) = run(&groups, &settings) else {
            return;
        };

        outcome.expect("the exposure bake");

        let (width, _, channels, pixels) = decoded(&path);
        let left: Vec<f32> = (8..56)
            .flat_map(|y| (4..28).map(move |x| (x, y)))
            .map(|(x, y)| pixels[(y * width as usize + x) * channels])
            .collect();

        outcomes.push(left);
    }

    assert!(
        outcomes[0].iter().all(|value| *value == 0.0),
        "the shared hull left the square exposed"
    );
    assert!(
        outcomes[1].iter().all(|value| *value == 1.0),
        "the isolated square is not on its own hull"
    );
}
