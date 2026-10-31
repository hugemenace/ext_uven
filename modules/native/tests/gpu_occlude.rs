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

// The occlusion pass and the Sobol' sampler, resolved into an ambient occlusion map.
//
// The last test is the most important: `the_gather_agrees_with_the_host_sampler_ray_for_ray` computes
// a whole tile's gather again with `bake::sampling` and `Triangle::intersect`, and checks the device
// against it. A Slang copy of the sampler that differed by one bit would aim its rays somewhere else,
// and the occluded count would show it, which is the only thing that makes copying the sampler safe.
//
// A machine with no capable card skips with a printed reason, as in `gpu_device.rs`.

use _native::bake::cage::Cage;
use _native::bake::maps::{MapKind, MapOptions};
use _native::bake::occlusion::OcclusionSettings;
use _native::bake::sampling::{self, Sampler};
use _native::bake::scene::Residency;
use _native::bake::select::HitSelection;
use _native::geom::mesh::BakeMesh;
use _native::geom::triangle::{Ray, Triangle};
use _native::gpu::device::{self, Device};
use _native::gpu::vulkan::MISS;
use _native::gpu::vulkan::occlude::{self, NO_SAMPLE};
use _native::gpu::vulkan::project::{self, PaintSurfaces, Projection, RayCounts, RaySettings};
use _native::gpu::vulkan::raster::{self, RasterSample};
use _native::gpu::vulkan::resolve::{self, Accumulators, ResolvedTile};
use _native::math::vec2::Vec2;
use _native::math::vec3::Vec3;
use _native::raster::texel::{RasterSettings, Tile};

// Well clear of every fixture here, so the projection always hits, and
// the test is about the gather and not about a cage that was too tight.
const FRONTAL: f32 = 1.0;
const REAR: f32 = 1.0;

// A quad over the whole UV square, split along the 0-2 diagonal, with `normal` written
// to every corner. It is the same fixture `gpu_bake.rs` builds: the low-poly's tangent
// is +X with a positive bitangent sign, which puts the basis on the world axes.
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

// A slab spanning `x` and `y` at height `z`, facing down toward the surface below it. It is not a
// `plane`, because it is never a group's high-poly, so it has no UVs, and only the global tier has it. It
// is wound so its geometric normal points along −Z, which is front-facing to a ray coming up from below:
// `Triangle::intersect`'s own convention, and the winding the backface culling flag was checked against.
fn slab(x: (f32, f32), y: (f32, f32), z: f32, facing_down: bool) -> BakeMesh {
    let corners = vec![
        Vec3::new(x.0, y.0, z),
        Vec3::new(x.1, y.0, z),
        Vec3::new(x.1, y.1, z),
        Vec3::new(x.0, y.1, z),
    ];
    let triangles = if facing_down {
        vec![[0, 2, 1], [0, 3, 2]]
    } else {
        vec![[0, 1, 2], [0, 2, 3]]
    };

    BakeMesh {
        vertex_positions: corners,
        triangle_loops: triangles.clone(),
        triangle_vertices: triangles,
        triangle_polygons: vec![0, 1],
        corner_normals: vec![Vec3::new(0.0, 0.0, -1.0); 4],
        ..Default::default()
    }
}

fn gather(rays: u32, distance: f32) -> OcclusionSettings {
    OcclusionSettings {
        rays,
        distance,
        ..Default::default()
    }
}

// Everything one tile's ambient occlusion comes from, kept together because the reference needs the same
// buffers as the resolve: the raster's coverage, the projection's hit, and the gather's result per AA sample.
struct Baked {
    ambient: ResolvedTile,
    samples: Vec<RasterSample>,
    projections: Vec<Projection>,
    occlusions: Vec<f32>,
    ssaa: u32,
}

// The whole chain for one tile, through to ambient occlusion: raster, project, occlude and resolve.
//
// `highs` is the group's high-poly, which the projection traces against. `occluders` is everything
// else in the scene, which only the global tier holds. That split makes a contact shadow between
// two parts of an asset possible at all, since a gather within the group would never see the slab.
fn bake(
    low: &BakeMesh,
    highs: &[&BakeMesh],
    occluders: &[&BakeMesh],
    settings: &RasterSettings,
    occlusion: &OcclusionSettings,
) -> Option<Baked> {
    let Ok(_) = device::survey() else {
        println!("skipped — {}", device::problem().unwrap_or("no capable device"));

        return None;
    };

    let mut device = Device::open().expect("the survey said this card is capable");
    let mut residency = Residency::default();
    let mut group_keys = Vec::new();

    for mesh in highs {
        group_keys.push(
            residency
                .structure(
                    &mut device,
                    &mesh.vertex_positions,
                    &mesh.triangle_vertices,
                    &group_keys,
                )
                .expect("the bottom-level structure"),
        );
    }

    // The global tier: every occluder in the scene, including the group's own high-poly.
    let mut global_keys = group_keys.clone();

    for mesh in occluders {
        global_keys.push(
            residency
                .structure(
                    &mut device,
                    &mesh.vertex_positions,
                    &mesh.triangle_vertices,
                    &global_keys,
                )
                .expect("the occluder's bottom-level structure"),
        );
    }

    let group_indices: Vec<u32> = (0..group_keys.len() as u32).collect();
    let global_indices: Vec<u32> = (0..global_keys.len() as u32).collect();
    let group = residency
        .top_level(&mut device, &group_keys, &group_indices)
        .expect("the group's top-level structure");
    let global = residency
        .top_level(&mut device, &global_keys, &global_indices)
        .expect("the global top-level structure");
    let placements = residency.placements(&group_keys).expect("the group's placements");

    let tile = Tile::full(settings.width, settings.height);
    let uv = raster::upload(&mut device, &low.corner_uvs, &low.triangle_loops, settings).expect("the UV triangles");
    let visibility = raster::rasterise(&mut device, &uv, tile).expect("the visibility buffer");
    let surface = project::upload_low(&mut device, low).expect("the low poly");
    let attributes = project::upload_high(&mut device, highs, &placements, false).expect("the high poly");
    let painted = PaintSurfaces::open(&mut device, None, None).expect("the neutral paint maps");
    let counts = RayCounts::open(&mut device).expect("the ray counters");
    let cage = Cage::uniform(FRONTAL, REAR);
    let projections = project::project(
        &mut device,
        &group,
        &surface,
        &attributes,
        &painted,
        &visibility,
        &counts,
        &RaySettings {
            grid: settings,
            cage: &cage,
            selection: &HitSelection::default(),
            wants_surface: false,
            max_ray_distance: 0.0,
        },
    )
    .expect("the projection pass");
    let occlusions = occlude::occlude(&mut device, &global, &visibility, &projections, occlusion, false)
        .expect("the occlusion pass");

    let read_samples = raster::read_back(&mut device, &visibility).expect("the visibility samples");
    let read_projections = project::read_back(&mut device, &projections).expect("the projections");
    let read_occlusions = occlude::read_back(&mut device, &occlusions).expect("the gather");

    let accumulators = Accumulators {
        projections: &projections,
        high: None,
        palettes: None,
        occlusions: Some(&occlusions),
        bent: None,
        thicknesses: None,
        hull: None,
    };
    let ambient = resolve::resolve(
        &mut device,
        &surface,
        &visibility,
        &accumulators,
        MapKind::AmbientOcclusion,
        &MapOptions::default(),
    )
    .expect("the occlusion resolve");

    occlusions.free(&mut device);
    projections.free(&mut device);
    counts.free(&mut device);
    painted.free(&mut device);
    attributes.free(&mut device);
    surface.free(&mut device);
    visibility.free(&mut device);
    uv.free(&mut device);
    global.destroy(&mut device);
    group.destroy(&mut device);
    residency.clear(&mut device);

    Some(Baked {
        ambient,
        samples: read_samples,
        projections: read_projections,
        occlusions: read_occlusions,
        ssaa: settings.ssaa,
    })
}

// Nothing is above the surface, so every ray of every sample escapes, and the map is white, not approximately, but
// exactly the float one minus nothing gives. A cosine-weighted direction always has a positive component along the
// normal, and the rays start a bias above the plane, so none of them can hit the surface they left either.
#[test]
fn an_unoccluded_surface_bakes_to_exactly_one() {
    let settings = RasterSettings::new(16, 16, 2);

    let Some(baked) = bake(&flat(0.0), &[&flat(0.0)], &[], &settings, &gather(64, 100.0)) else {
        return;
    };

    for y in 0..16 {
        for x in 0..16 {
            assert!(baked.ambient.is_valid(x, y), "texel ({x}, {y}) found no surface");
            assert_eq!(baked.ambient.texel(x, y), [1.0, 1.0, 1.0, 1.0], "texel ({x}, {y})");
        }
    }
}

#[test]
fn a_slab_nobody_owns_still_casts_its_shadow() {
    let settings = RasterSettings::new(8, 8, 2);
    let ceiling = slab((-50.0, 50.0), (-50.0, 50.0), 0.5, true);

    let Some(baked) = bake(&flat(0.0), &[&flat(0.0)], &[&ceiling], &settings, &gather(64, 100.0)) else {
        return;
    };

    for y in 0..8 {
        for x in 0..8 {
            assert!(baked.ambient.is_valid(x, y), "texel ({x}, {y}) found no surface");
            assert!(
                baked.ambient.texel(x, y)[0] < 0.01,
                "texel ({x}, {y}): {}",
                baked.ambient.texel(x, y)[0]
            );
        }
    }
}

#[test]
fn the_search_distance_decides_how_far_occlusion_reaches() {
    let settings = RasterSettings::new(8, 8, 2);
    let ceiling = slab((-500.0, 500.0), (-500.0, 500.0), 2.0, true);

    let Some(near) = bake(&flat(0.0), &[&flat(0.0)], &[&ceiling], &settings, &gather(64, 1.0)) else {
        return;
    };
    let far = bake(&flat(0.0), &[&flat(0.0)], &[&ceiling], &settings, &gather(64, 100.0)).expect("the card is capable");

    assert_eq!(
        near.ambient.texel(4, 4),
        [1.0, 1.0, 1.0, 1.0],
        "a ray shorter than the gap reaches nothing"
    );
    assert!(far.ambient.texel(4, 4)[0] < 0.01, "{}", far.ambient.texel(4, 4)[0]);
}

// Ignore Backfaces: a ray that leaves the surface and meets the back of something is inside geometry
// and not under it, and on an open shell, such as a leaf card or a single-sided wall, counting those
// rays darkens the whole map. The slab here is wound to face away, so every ray meets its back.
#[test]
fn ignoring_backfaces_stops_a_shell_occluding_itself() {
    let settings = RasterSettings::new(8, 8, 2);
    let shell = slab((-50.0, 50.0), (-50.0, 50.0), 0.5, false);

    let mut culled = gather(64, 100.0);
    culled.cull_backfaces = true;

    let Some(kept) = bake(&flat(0.0), &[&flat(0.0)], &[&shell], &settings, &gather(64, 100.0)) else {
        return;
    };
    let ignored = bake(&flat(0.0), &[&flat(0.0)], &[&shell], &settings, &culled).expect("the card is capable");

    assert!(kept.ambient.texel(4, 4)[0] < 0.01, "{}", kept.ambient.texel(4, 4)[0]);
    assert_eq!(
        ignored.ambient.texel(4, 4),
        [1.0, 1.0, 1.0, 1.0],
        "a back face is not an occluder"
    );
}

#[test]
fn texels_with_no_surface_under_them_are_invalid_and_open() {
    // The high-poly covers only the left half, so no low-poly point past x = ½ has anything
    // under it. The UVs still span the whole square, which puts the boundary inside the image.
    let mut high = flat(0.0);

    high.vertex_positions[1].x = 0.5;
    high.vertex_positions[2].x = 0.5;

    let settings = RasterSettings::new(16, 16, 2);

    let Some(baked) = bake(&flat(0.0), &[&high], &[], &settings, &gather(64, 100.0)) else {
        return;
    };

    for y in 0..16 {
        for x in 9..16 {
            assert!(!baked.ambient.is_valid(x, y), "({x}, {y}) has nothing under it");
            assert_eq!(baked.ambient.texel(x, y), [1.0, 1.0, 1.0, 0.0], "({x}, {y})");
        }
    }
}

// This is why the sampler is safe to copy. Every AA sample's gather is computed again here
// with `bake::sampling` and `Triangle::intersect`, with the same scramble, the same slice of
// the same sequence and the same cosine-weighted cone, and the device is checked against it.
//
// The fixture is a slab over part of the image and not all of it, so the results span the
// whole range, instead of being 0 and 1, where any two implementations agree by chance.
#[test]
fn the_gather_agrees_with_the_host_sampler_ray_for_ray() {
    let settings = RasterSettings::new(16, 16, 2);
    let occlusion = gather(64, 100.0);
    let ceiling = slab((0.5, 20.0), (-20.0, 20.0), 0.3, true);

    let Some(baked) = bake(&flat(0.0), &[&flat(0.0)], &[&ceiling], &settings, &occlusion) else {
        return;
    };

    let occluders: Vec<Triangle> = triangles(&flat(0.0)).into_iter().chain(triangles(&ceiling)).collect();
    let share = occlude::ray_share(occlusion.rays, baked.ssaa);
    let stride = settings.width * baked.ssaa;
    // On the development card, the two agree exactly, on every ray of every sample. The tolerance below allows for
    // other drivers and is not needed here: a boolean result comes from the same float comparisons as a distance,
    // so a ray grazing the edge of the slab can go either way, and one ray of the share is what that is worth.
    let tolerance = 1.0 / share as f32 + 1e-6;
    let mut graded = 0;

    for slot in 0..baked.occlusions.len() {
        let sample = baked.samples[slot];
        let projection = baked.projections[slot];
        let answer = baked.occlusions[slot];

        if !sample.is_covered() || projection.distance >= MISS {
            assert_eq!(answer, NO_SAMPLE, "slot {slot} had no surface and should say so");

            continue;
        }

        let sub_x = slot as u32 % stride;
        let sub_y = slot as u32 / stride;
        let sampler = Sampler::new(sub_x / baked.ssaa, sub_y / baked.ssaa);
        let first = ((sub_y % baked.ssaa) * baked.ssaa + (sub_x % baked.ssaa)) * share;
        let origin = projection.position + projection.normal * occlusion.bias;
        let mut blocked = 0;

        for offset in 0..share {
            let direction =
                sampling::cosine_cone(projection.normal, sampler.point(first + offset), occlusion.cone_cosine);
            let ray = Ray::new(origin, direction);

            if occluders
                .iter()
                .any(|triangle| triangle.intersect(&ray, 0.0, occlusion.distance).is_some())
            {
                blocked += 1;
            }
        }

        let expected = blocked as f32 / share as f32;

        assert!(
            (answer - expected).abs() <= tolerance,
            "slot {slot}: the card said {answer} where the host sampler says {expected}"
        );

        if answer > 0.05 && answer < 0.95 {
            graded += 1;
        }
    }

    // The fixture must also really split the hemisphere, or every check above would have passed with 0 against 0.
    assert!(
        graded > 100,
        "only {graded} samples were partly occluded — the fixture is not a test"
    );
}

fn triangles(mesh: &BakeMesh) -> Vec<Triangle> {
    mesh.triangle_vertices
        .iter()
        .map(|vertices| {
            Triangle::new(
                mesh.vertex_positions[vertices[0] as usize],
                mesh.vertex_positions[vertices[1] as usize],
                mesh.vertex_positions[vertices[2] as usize],
            )
        })
        .collect()
}
