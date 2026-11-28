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
// UVen: Ray-traced map and texture baker with fast GPU UV packing
// Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
// ~~~

// The projection pass on its own: the cage lookup against the host sampler that wrote it, the
// four hit policies against a stack of shells that a ray crosses in a known order, and the
// fallbacks against surfaces placed exactly where each fallback reaches and no earlier one does.
//
// The projection buffer is what these tests read. `gpu_bake.rs` reads written files, and a
// written file cannot show any of this: dilation fills every invalid texel and marks it valid,
// and every shell here is flat, so the encoded normal is the same whichever shell a ray hit.
// What separates them is the distance, which `read_back` returns, and the four ray counts.
//
// The shells are stacked full-width quads at known heights, so which shell a ray hit
// is a float computed from the fixture, and not a picture someone has to look at.
//
// A machine with no capable card skips with a printed reason, as in `gpu_device.rs`.

use std::sync::{Arc, Mutex};

use _native::bake::bevel::Bevel;
use _native::bake::cage::Cage;
use _native::bake::paint::{self, PaintMap};
use _native::bake::scene::Residency;
use _native::bake::select::{HitPolicy, HitSelection};
use _native::geom::mesh::BakeMesh;
use _native::gpu::bevel;
use _native::gpu::project::{self, PaintSurfaces, Projection, RayCounts, RaySettings};
use _native::gpu::raster;
use _native::gpu::{Device, device};
use _native::math::vec2::Vec2;
use _native::math::vec3::Vec3;
use _native::raster::texel::{RasterSettings, Tile};

// Small, because every test here is about which surface a ray chose and not about
// coverage, and an 8 × 8 image at one sample is 64 rays that all test the same thing.
const SIDE: u32 = 8;
const RAYS: u32 = SIDE * SIDE;

// The cage every stacked-shell test traces with: the ray leaves from 1.0 above the low-poly and
// travels 1.0, so it ends exactly on the surface, and the shells below are at their own depth.
const OUTWARD: f32 = 1.0;

// A unit quad over the whole UV square, split along the 0-2 diagonal, at height `z`. `reversed` winds it the other
// way, which makes it back-facing to a ray coming down at it. `normal` goes on every corner and every vertex, so
// an interpolated normal is exactly that value, and a test of the alignment is arithmetic and not a single sample.
fn shell(z: f32, normal: Vec3, material: i32, reversed: bool) -> BakeMesh {
    let square = [
        Vec3::new(0.0, 0.0, z),
        Vec3::new(1.0, 0.0, z),
        Vec3::new(1.0, 1.0, z),
        Vec3::new(0.0, 1.0, z),
    ];
    let corners = match reversed {
        true => [square[3], square[2], square[1], square[0]],
        false => square,
    };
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
        polygon_materials: match material {
            -1 => Vec::new(),
            slot => vec![slot, slot],
        },
        corner_uvs: vec![uvs[0], uvs[1], uvs[2], uvs[0], uvs[2], uvs[3]],
        corner_normals: vec![normal; 6],
        corner_tangents: vec![Vec3::new(1.0, 0.0, 0.0); 6],
        bitangent_signs: vec![1.0; 6],
        vertex_averaged_normals: vec![normal; 4],
        ..Default::default()
    }
}

// The low-poly of every test here: a flat quad at z = 0 whose three normals
// all point along +Z, so only the cage and the policy decide where a ray goes.
fn low(material: i32) -> BakeMesh {
    shell(0.0, Vec3::new(0.0, 0.0, 1.0), material, false)
}

fn trace(
    low: &BakeMesh,
    highs: &[&BakeMesh],
    cage: &Cage,
    selection: &HitSelection,
    max_ray_distance: f32,
    cage_map: Option<&PaintMap>,
) -> Option<(Vec<Projection>, [u32; 4])> {
    trace_bevelled(low, highs, cage, selection, max_ray_distance, cage_map, &Bevel::none())
}

// Each test opens its own device and builds acceleration structures on it. If several tests
// build them at once, the driver can report "Out of memory" even for a small structure. The
// harness runs these tests in parallel, so every trace takes this lock first.
static TRACING: Mutex<()> = Mutex::new(());

#[allow(clippy::too_many_arguments)]
fn trace_bevelled(
    low: &BakeMesh,
    highs: &[&BakeMesh],
    cage: &Cage,
    selection: &HitSelection,
    max_ray_distance: f32,
    cage_map: Option<&PaintMap>,
    bevel: &Bevel,
) -> Option<(Vec<Projection>, [u32; 4])> {
    trace_in(
        Residency::default(),
        low,
        highs,
        cage,
        selection,
        max_ray_distance,
        cage_map,
        bevel,
    )
}

#[allow(clippy::too_many_arguments)]
fn trace_in(
    mut residency: Residency,
    low: &BakeMesh,
    highs: &[&BakeMesh],
    cage: &Cage,
    selection: &HitSelection,
    max_ray_distance: f32,
    cage_map: Option<&PaintMap>,
    bevel: &Bevel,
) -> Option<(Vec<Projection>, [u32; 4])> {
    let _held = TRACING.lock().unwrap_or_else(|poisoned| poisoned.into_inner());

    if let Some(problem) = device::problem() {
        println!("skipped — {problem}");

        return None;
    }

    let grid = RasterSettings::new(SIDE, SIDE, 1);
    let mut device = Device::open().expect("the survey said this card is capable");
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
        .expect("the top-level structure");
    let placements = residency.placements(&keys).expect("the placements");

    let uv = raster::upload(&mut device, &low.corner_uvs, &low.triangle_loops, &grid).expect("the UV triangles");
    let visibility = raster::rasterise(&mut device, &uv, Tile::full(SIDE, SIDE)).expect("the visibility buffer");
    let surface = project::upload_low(&mut device, low).expect("the low poly");
    let attributes = project::upload_high(&mut device, highs, &placements, false).expect("the high poly");
    let painted = PaintSurfaces::open(&mut device, cage_map, None).expect("the paint maps");
    let counts = RayCounts::open(&mut device).expect("the ray counters");
    let projections = project::project(
        &mut device,
        &scene,
        &surface,
        &attributes,
        &painted,
        &visibility,
        &counts,
        &RaySettings {
            grid: &grid,
            cage,
            selection,
            wants_surface: false,
            max_ray_distance,
        },
    )
    .expect("the projection pass");

    if bevel.is_wanted() {
        bevel::bevel(&mut device, &scene, &attributes, &visibility, &projections, bevel).expect("the bevel pass");
    }

    let answers = project::read_back(&mut device, &projections).expect("the projections");
    let tally = counts.read(&mut device).expect("the ray counts");

    projections.free(&mut device);
    counts.free(&mut device);
    painted.free(&mut device);
    attributes.free(&mut device);
    surface.free(&mut device);
    visibility.free(&mut device);
    uv.free(&mut device);
    scene.destroy(&mut device);
    residency.clear(&mut device);

    Some((answers, tally))
}

fn every_ray_landed_at(answers: &[Projection], expected: f32) {
    for (index, answer) in answers.iter().enumerate() {
        assert!(answer.is_hit(), "ray {index} found nothing at all");
        assert!(
            (answer.distance - expected).abs() < 1e-5,
            "ray {index} landed at {} rather than {expected}",
            answer.distance
        );
    }
}

fn selection(policy: HitPolicy) -> HitSelection {
    HitSelection {
        policy,
        ..Default::default()
    }
}

// The copied sampler, checked as `gpu_occlude.rs` checks the Sobol' one: the cage lookup in `project.slang`
// is a copy of `PaintMap::sample`, and only a test that computes it again shows that the two still agree.
//
// The projection's own distance is what this reads. With the high-poly coplanar with the low-poly, a ray
// leaving from `outward` above hits at exactly `outward`, so every subtexel's result is the value the shader
// sampled: no threshold and no tolerance band, one float per ray against `Cage::outward` at the same UV.
//
// The map's resolution is 37 × 5, which is neither the image's resolution nor a multiple of
// it, so every bilinear weight in the sampler is tested, and not only the texel centres.
#[test]
fn the_cage_lookup_agrees_with_the_host_sampler() {
    let width = 37u32;
    let height = 5u32;
    let values: Vec<f32> = (0..width * height)
        .map(|index| ((index % width) as f32 / (width - 1) as f32 + (index / width) as f32 * 0.25) % 1.0)
        .collect();
    let map = Arc::new(PaintMap::new(width, height, values).expect("map"));
    // A short inward distance, so the ray ends just past the surface and not exactly on it:
    // a hit at exactly `TMax` is the one float comparison this test should not depend on.
    let cage = Cage::painted(Arc::clone(&map), 0.2, 0.9, 0.01);
    let grid = RasterSettings::new(SIDE, SIDE, 1);

    let Some((answers, tally)) = trace(
        &low(-1),
        &[&shell(0.0, Vec3::new(0.0, 0.0, 1.0), -1, false)],
        &cage,
        &selection(HitPolicy::Closest),
        0.0,
        Some(&map),
    ) else {
        return;
    };

    assert_eq!(tally, [RAYS, 0, 0, 0], "a coplanar high poly is a hit for every ray");

    for y in 0..SIDE {
        for x in 0..SIDE {
            let answer = answers[(y * SIDE + x) as usize];
            let expected = cage.outward(grid.subtexel_uv(x, y));

            assert!(
                (answer.distance - expected).abs() < 1e-5,
                "({x}, {y}) traced from {} where the host sampler says {expected}",
                answer.distance
            );
        }
    }

    // The map must also vary across the image, or this would pass with one number repeated 64 times.
    let first = answers[0].distance;

    assert!(
        answers.iter().any(|answer| (answer.distance - first).abs() > 0.05),
        "the fixture is flat"
    );
}

// The default policy, and the one thing a closest hit alone could not do: the nearest shell is
// back-facing, so `FrontFacing` passes it and `Closest` does not. Both policies are tested against one
// fixture, because a test of either one alone cannot tell a working policy from a broken traversal.
#[test]
fn front_facing_walks_past_a_backface_where_closest_stops_on_it() {
    let up = Vec3::new(0.0, 0.0, 1.0);
    let near = shell(0.75, up, -1, true);
    let far = shell(0.5, up, -1, false);
    let highs = [&near, &far];
    let cage = Cage::uniform(OUTWARD, 0.0);

    let Some((closest, _)) = trace(&low(-1), &highs, &cage, &selection(HitPolicy::Closest), 0.0, None) else {
        return;
    };

    every_ray_landed_at(&closest, 0.25);

    let (front, tally) =
        trace(&low(-1), &highs, &cage, &selection(HitPolicy::FrontFacing), 0.0, None).expect("the card is capable");

    every_ray_landed_at(&front, 0.5);
    assert_eq!(
        tally,
        [RAYS, 0, 0, 0],
        "walking past the backface was counted as a fallback"
    );
}

// The other way to skip the same shell, and why it is a different mechanism: `cull_backfaces`
// is the hardware's `CULL_BACK_FACING` ray flag, and it applies whatever the policy is.
#[test]
fn culling_backfaces_skips_the_shell_for_a_policy_that_would_have_taken_it() {
    let up = Vec3::new(0.0, 0.0, 1.0);
    let near = shell(0.75, up, -1, true);
    let far = shell(0.5, up, -1, false);
    let culling = HitSelection {
        policy: HitPolicy::Closest,
        cull_backfaces: true,
        ..Default::default()
    };

    let Some((answers, _)) = trace(
        &low(-1),
        &[&near, &far],
        &Cage::uniform(OUTWARD, 0.0),
        &culling,
        0.0,
        None,
    ) else {
        return;
    };

    every_ray_landed_at(&answers, 0.5);
}

// `BestAligned` is the only policy not decided by distance: the nearest shell leans
// away from the ray and the middle one faces it directly, so the middle one is chosen.
// `Closest` against the same fixture shows that the policy chose, and not the geometry.
#[test]
fn best_aligned_takes_the_squarest_shell_rather_than_the_nearest() {
    let leaning = shell(0.75, Vec3::new(0.6, 0.0, 0.8), -1, false);
    let square = shell(0.5, Vec3::new(0.0, 0.0, 1.0), -1, false);
    let highs = [&leaning, &square];
    let cage = Cage::uniform(OUTWARD, 0.0);

    let Some((aligned, _)) = trace(&low(-1), &highs, &cage, &selection(HitPolicy::BestAligned), 0.0, None) else {
        return;
    };

    every_ray_landed_at(&aligned, 0.5);

    let (closest, _) =
        trace(&low(-1), &highs, &cage, &selection(HitPolicy::Closest), 0.0, None).expect("the card is capable");

    every_ray_landed_at(&closest, 0.25);
}

// `MatchId`: the low-poly has material 3 and so does the far shell, so the ray passes through
// a nearer surface of another material to reach it. The two sides are numbered against one
// table in Python, which is why a low-poly slot can be compared with a high-poly slot at all.
#[test]
fn match_id_prefers_the_shell_wearing_the_low_polys_material() {
    let up = Vec3::new(0.0, 0.0, 1.0);
    let other = shell(0.75, up, 1, false);
    let matching = shell(0.5, up, 3, false);
    let highs = [&other, &matching];
    let cage = Cage::uniform(OUTWARD, 0.0);

    let Some((matched, _)) = trace(&low(3), &highs, &cage, &selection(HitPolicy::MatchId), 0.0, None) else {
        return;
    };

    every_ray_landed_at(&matched, 0.5);

    // A low-poly with a material that neither shell has falls back to front-facing, which on
    // this fixture is the nearest shell: the same result as `Closest`, and the correct one.
    let (unmatched, _) =
        trace(&low(7), &highs, &cage, &selection(HitPolicy::MatchId), 0.0, None).expect("the card is capable");

    every_ray_landed_at(&unmatched, 0.25);
}

// The maximum hit angle exists to reject a grazing hit on a badly fitted cage, and not to do the
// work of `cull_backfaces`. The nearest shell leans 36.9° off the ray, and the far one faces it
// directly, so a 20° limit takes the far shell, and the default half turn takes the near one.
#[test]
fn a_hit_further_off_the_ray_than_the_maximum_angle_is_rejected() {
    // 0.8 is the cosine of 36.87°, so this shell is outside a 20° limit and inside the default.
    let grazing = shell(0.75, Vec3::new(0.6, 0.0, 0.8), -1, false);
    let square = shell(0.5, Vec3::new(0.0, 0.0, 1.0), -1, false);
    let highs = [&grazing, &square];
    let cage = Cage::uniform(OUTWARD, 0.0);
    let limited = HitSelection {
        policy: HitPolicy::Closest,
        max_angle: 20.0_f32.to_radians(),
        cull_backfaces: false,
    };

    let Some((restricted, _)) = trace(&low(-1), &highs, &cage, &limited, 0.0, None) else {
        return;
    };

    every_ray_landed_at(&restricted, 0.5);

    let (unrestricted, _) =
        trace(&low(-1), &highs, &cage, &selection(HitPolicy::Closest), 0.0, None).expect("the card is capable");

    every_ray_landed_at(&unrestricted, 0.25);
}

// The first fallback: the cage was aimed correctly but is too short. The shell is 0.3 below the low-poly
// and the cage only reaches the surface, so the first ray stops above the shell, and the doubled ray
// reaches it. That is a recovered ray and not a hit, which is why there are two separate counts.
#[test]
fn a_longer_ray_recovers_what_the_cage_stopped_short_of() {
    let under = shell(-0.3, Vec3::new(0.0, 0.0, 1.0), -1, false);

    let Some((answers, tally)) = trace(
        &low(-1),
        &[&under],
        &Cage::uniform(OUTWARD, 0.0),
        &selection(HitPolicy::Closest),
        0.0,
        None,
    ) else {
        return;
    };

    assert_eq!(
        tally,
        [0, RAYS, 0, 0],
        "the shell below the surface was reached by the cage or not at all"
    );

    // From 1.0 above, down through zero to −0.3.
    every_ray_landed_at(&answers, 1.3);
}

// The last fallback. Every direction the other fallbacks try points the same way on a flat quad, and all of
// them go down, so a shell within the cage's radius but above where the ray started is one that no other
// fallback can reach. The fan is centred on the surface point and not on the cage, so it finds the shell.
//
// The distance is not 0.6, and it is not the same for every ray: none of the fan's directions is
// straight up, so each one meets the shell a little further along than a vertical ray would. Near a
// corner of the image, the most vertical direction hits past the edge of the shell, so the ray that
// wins is slightly more slanted. The hit height is the same for every ray, and it is exactly 0.6.
#[test]
fn the_fan_finds_a_surface_the_whole_chain_walked_past() {
    let above = shell(0.6, Vec3::new(0.0, 0.0, 1.0), -1, false);

    let Some((answers, tally)) = trace(
        &low(-1),
        &[&above],
        // The ray starts 0.2 up and runs 1.0, so it covers z = 0.2 down to −0.8, and never reaches
        // 0.6. The fan's radius is that same 1.0, measured from the surface, which does reach it.
        &Cage::uniform(0.2, 0.8),
        &selection(HitPolicy::Closest),
        0.0,
        None,
    ) else {
        return;
    };

    assert_eq!(tally, [0, 0, RAYS, 0], "the fan was not what found it");

    for (index, answer) in answers.iter().enumerate() {
        assert!(answer.is_hit(), "ray {index} found nothing");
        assert!(
            (answer.position.z - 0.6).abs() < 1e-5,
            "ray {index} landed at {}",
            answer.position.z
        );
        assert!(
            answer.distance >= 0.6,
            "ray {index} reached the shell in less than the height of it"
        );
    }
}

#[test]
fn nothing_within_reach_in_any_direction_is_a_miss() {
    let distant = shell(4.0, Vec3::new(0.0, 0.0, 1.0), -1, false);

    let Some((answers, tally)) = trace(
        &low(-1),
        &[&distant],
        &Cage::uniform(0.2, 0.2),
        &selection(HitPolicy::Closest),
        0.0,
        None,
    ) else {
        return;
    };

    assert_eq!(
        tally,
        [0, 0, 0, RAYS],
        "something was found four units away with a cage of 0.4"
    );
    assert!(answers.iter().all(|answer| !answer.is_hit()), "a miss wrote a surface");
}

// The hard limit on ray length, and the part of it that is easy to leave out: it must also limit
// the fallbacks, or a cage the user limited would lose its limit as soon as a ray misses. The
// shell is 0.75 above the surface and the cage starts three units up, so an unlimited bake hits it
// directly. A limit of 1.0 leaves both the cage ray and the doubled ray ending two units short.
//
// What is left is the fan, which measures its radius from the surface and not from the cage,
// so the limited bake comes out as `nearest`, and is not lost, which is the correct result.
#[test]
fn the_maximum_ray_distance_clamps_the_cage_and_the_chain_with_it() {
    let ceiling = shell(0.75, Vec3::new(0.0, 0.0, 1.0), -1, false);
    let cage = Cage::uniform(3.0, 0.0);

    let Some((reaching, tally)) = trace(&low(-1), &[&ceiling], &cage, &selection(HitPolicy::Closest), 0.0, None) else {
        return;
    };

    assert_eq!(tally, [RAYS, 0, 0, 0], "the unclamped cage did not reach the shell");
    every_ray_landed_at(&reaching, 2.25);

    let (_, clamped) =
        trace(&low(-1), &[&ceiling], &cage, &selection(HitPolicy::Closest), 1.0, None).expect("the card is capable");

    assert_eq!(clamped, [0, 0, RAYS, 0], "the clamp did not reach the fallback chain");
}

#[test]
fn a_neutral_cage_map_traces_from_the_maximum() {
    let target = shell(0.0, Vec3::new(0.0, 0.0, 1.0), -1, false);
    let unpainted = PaintMap::new(4, 4, vec![paint::NEUTRAL; 16]).expect("map");
    let cage = Cage::painted(
        Arc::new(PaintMap::new(4, 4, vec![paint::NEUTRAL; 16]).expect("map")),
        0.2,
        0.9,
        0.01,
    );

    let Some((answers, _)) = trace(
        &low(-1),
        &[&target],
        &cage,
        &selection(HitPolicy::Closest),
        0.0,
        Some(&unpainted),
    ) else {
        return;
    };

    every_ray_landed_at(&answers, 0.9);
}

// A 90° convex ridge along x = 0.5, flat-shaded on both sides: one face rises to it at 45° and the other falls
// away at 45°, and every corner has its own face's normal, so the shading normal steps across the edge and does
// not turn. That step is what the bevel exists to round, and why a smooth-shaded fixture would prove nothing here.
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

fn identical(left: Vec3, right: Vec3) -> bool {
    left.x.to_bits() == right.x.to_bits()
        && left.y.to_bits() == right.y.to_bits()
        && left.z.to_bits() == right.z.to_bits()
}

fn across(answers: &[Projection]) -> Vec<Vec3> {
    answers[..SIDE as usize].iter().map(|answer| answer.normal).collect()
}

#[test]
fn a_bevel_of_no_radius_leaves_the_pass_byte_for_byte() {
    let cage = Cage::uniform(OUTWARD, OUTWARD);
    let unbevelled = Bevel::none();
    let idle = Bevel {
        radius: 0.0,
        samples: 16,
        convex_only: false,
    };

    let Some((plain, _)) = trace_bevelled(
        &low(-1),
        &[&roof()],
        &cage,
        &selection(HitPolicy::Closest),
        0.0,
        None,
        &unbevelled,
    ) else {
        return;
    };

    let (zeroed, _) = trace_bevelled(
        &low(-1),
        &[&roof()],
        &cage,
        &selection(HitPolicy::Closest),
        0.0,
        None,
        &idle,
    )
    .expect("the card is capable");

    for (index, (left, right)) in plain.iter().zip(&zeroed).enumerate() {
        assert!(identical(left.normal, right.normal), "ray {index}'s normal moved");
        assert!(identical(left.position, right.position), "ray {index}'s hit moved");
        assert_eq!(
            left.distance.to_bits(),
            right.distance.to_bits(),
            "ray {index}'s distance moved"
        );
        assert_eq!(
            left.height.to_bits(),
            right.height.to_bits(),
            "ray {index}'s height moved"
        );
    }
}

// The bevel itself. The eight texel centres are at |x − 0.5| of 0.4375, 0.3125, 0.1875 and
// 0.0625, which on a 45° face is 0.619, 0.442, 0.265 and 0.088 of surface away from the ridge. So
// a radius of 0.3 reaches the far face from the inner two texels of each pair, and from neither
// of the outer two. That is the whole check: the normal turns monotonically from one face's
// normal to the other's, and the turn stops at the radius, and does not spread across the island.
//
// The profile is not a ball with a hard edge. Cycles' (R − r)³ falls away steeply, so a crossing
// at 0.88 of the radius has less than two thousandths of the weight of one at the centre. So the
// turn is confined well inside the radius, which makes a bevel look like a chamfer and not a
// smudge, and is why the inner pair moves and the pair outside it barely does.
//
// The sample count is high because this checks the estimator's converged result: it is
// Cycles' stochastic estimator, and a real bake also averages it over the AA grid, with
// the texel's sequence sliced per subtexel, and not over one ray at one subtexel as here.
#[test]
fn a_bevel_turns_the_normal_across_the_edge_and_stops_where_its_radius_does() {
    let cage = Cage::uniform(OUTWARD, OUTWARD);
    let bevel = Bevel {
        radius: 0.3,
        samples: 512,
        convex_only: false,
    };

    let Some((sharp, _)) = trace_bevelled(
        &low(-1),
        &[&roof()],
        &cage,
        &selection(HitPolicy::Closest),
        0.0,
        None,
        &Bevel::none(),
    ) else {
        return;
    };

    let (rounded, _) = trace_bevelled(
        &low(-1),
        &[&roof()],
        &cage,
        &selection(HitPolicy::Closest),
        0.0,
        None,
        &bevel,
    )
    .expect("the card is capable");

    let before = across(&sharp);
    let after = across(&rounded);

    // Unchanged, because the ball never reaches the other face from here. Within a millionth and
    // not bitwise, since the sum is the same vector many times over, and `normalize` rounds.
    for texel in [0, 1, 6, 7] {
        let moved = (after[texel] - before[texel]).length();

        assert!(moved < 1e-5, "texel {texel} turned by {moved} outside the radius");
    }

    // The pair on either side of the ridge, which is where the chamfer's own facet would be. Both
    // turn a long way toward the far face, and do not only move away from where they started.
    assert!(
        after[3].x > before[3].x + 0.2,
        "the texel left of the ridge did not round: {}",
        after[3].x
    );
    assert!(
        after[4].x < before[4].x - 0.2,
        "the texel right of the ridge did not round: {}",
        after[4].x
    );

    for texel in 1..SIDE as usize {
        assert!(
            after[texel].x >= after[texel - 1].x - 1e-5,
            "the turn reversed at texel {texel}: {} after {}",
            after[texel].x,
            after[texel - 1].x
        );
    }

    // The fixture is symmetric about the ridge and the estimator is unbiased, so the converged result
    // is symmetric too. This is the check that would catch a weight that no longer matches Cycles': a
    // lopsided weight still turns the normal, and still turns it monotonically, but not to this result.
    let lopsided = (after[3].x + after[4].x).abs();

    assert!(lopsided < 0.02, "the two sides of the ridge disagree by {lopsided}");
}

#[test]
fn the_bevel_does_not_move_the_hit_point() {
    let cage = Cage::uniform(OUTWARD, OUTWARD);
    let bevel = Bevel {
        radius: 0.3,
        samples: 32,
        convex_only: false,
    };

    let Some((sharp, _)) = trace_bevelled(
        &low(-1),
        &[&roof()],
        &cage,
        &selection(HitPolicy::Closest),
        0.0,
        None,
        &Bevel::none(),
    ) else {
        return;
    };

    let (rounded, _) = trace_bevelled(
        &low(-1),
        &[&roof()],
        &cage,
        &selection(HitPolicy::Closest),
        0.0,
        None,
        &bevel,
    )
    .expect("the card is capable");

    for (index, (before, after)) in sharp.iter().zip(&rounded).enumerate() {
        assert!(identical(before.position, after.position), "ray {index}'s hit moved");
        assert_eq!(
            before.distance.to_bits(),
            after.distance.to_bits(),
            "ray {index}'s distance moved"
        );
        assert_eq!(
            before.height.to_bits(),
            after.height.to_bits(),
            "ray {index}'s height moved"
        );
    }
}

#[test]
fn restricting_the_bevel_to_convex_edges_keeps_a_convex_one() {
    let cage = Cage::uniform(OUTWARD, OUTWARD);
    let both = Bevel {
        radius: 0.3,
        samples: 512,
        convex_only: false,
    };
    let convex = Bevel {
        convex_only: true,
        ..both
    };

    let Some((rounded, _)) = trace_bevelled(
        &low(-1),
        &[&roof()],
        &cage,
        &selection(HitPolicy::Closest),
        0.0,
        None,
        &both,
    ) else {
        return;
    };

    let (restricted, _) = trace_bevelled(
        &low(-1),
        &[&roof()],
        &cage,
        &selection(HitPolicy::Closest),
        0.0,
        None,
        &convex,
    )
    .expect("the card is capable");

    for (texel, (left, right)) in across(&rounded).iter().zip(&across(&restricted)).enumerate() {
        let moved = (*right - *left).length();

        assert!(
            moved < 1e-5,
            "texel {texel} lost {moved} of its rounding on a convex edge"
        );
    }
}

// The faceted grid's quads along each side. Odd, so no texel centre of the 8 × 8 image is on a quad's edge,
// where the two triangles beside it tie, and a tie broken differently would fail the test for no reason.
const DIVISIONS: u32 = 13;

// Small enough to split each of the two objects below into several chunks.
const CHUNK_TRIANGLES: usize = 40;

// How far the grid is moved along x, in quads. Unmoved, the rays at (i, i) land on the diagonals of
// the quads they cross, where two triangles tie on distance and the traversal order decides which
// is kept. That order can differ between a whole structure and a chunked one. The fraction of a
// quad is not a multiple of an eighth, so no ray of the 8 × 8 grid lands on a diagonal or an edge.
const SHIFT: f32 = 0.3;

// Columns `columns` of a flat grid of `DIVISIONS` × `DIVISIONS` quads over the unit square,
// moved by `SHIFT`, at height `z`, with each triangle shaded flat with a normal of its own.
// A ray that read another triangle's normal reads a different value, so the normal shows
// which triangle the attributes were looked up for, and not only that something was hit.
fn faceted(columns: std::ops::Range<u32>, z: f32, salt: u32) -> BakeMesh {
    let side = DIVISIONS as f32;
    let width = columns.end - columns.start;
    let vertex = |column: u32, row: u32| row * (width + 1) + column - columns.start;
    let vertex_positions = (0..=DIVISIONS)
        .flat_map(|row| {
            (columns.start..=columns.end)
                .map(move |column| Vec3::new((column as f32 + SHIFT) / side, row as f32 / side, z))
        })
        .collect();
    let triangle_vertices: Vec<[u32; 3]> = (0..DIVISIONS)
        .flat_map(|row| {
            columns.clone().flat_map(move |column| {
                let corners = [
                    vertex(column, row),
                    vertex(column + 1, row),
                    vertex(column + 1, row + 1),
                    vertex(column, row + 1),
                ];

                [
                    [corners[0], corners[1], corners[2]],
                    [corners[0], corners[2], corners[3]],
                ]
            })
        })
        .collect();
    let count = triangle_vertices.len() as u32;
    // A golden-angle turn per triangle, tilted about 11°, so no two triangles nearby share a normal.
    let corner_normals = (0..count)
        .flat_map(|triangle| {
            let angle = (triangle + salt * count) as f32 * 2.399_963;

            [Vec3::new(0.2 * angle.cos(), 0.2 * angle.sin(), 1.0).normalised(); 3]
        })
        .collect();

    BakeMesh {
        vertex_positions,
        triangle_loops: (0..count)
            .map(|triangle| [triangle * 3, triangle * 3 + 1, triangle * 3 + 2])
            .collect(),
        triangle_polygons: (0..count).collect(),
        triangle_vertices,
        corner_normals,
        ..Default::default()
    }
}

// Each chunk is an instance of its own, and a wrong base for any of them reads another triangle's normal. There
// are two objects, so the second object's bases start after all of the first object's chunks and not after one.
#[test]
fn a_high_poly_built_in_chunks_projects_exactly_as_it_does_whole() {
    let depth = 0.25;
    let left = faceted(0..7, -depth, 0);
    let right = faceted(7..DIVISIONS, -depth, 1);
    let cage = Cage::uniform(OUTWARD, OUTWARD);
    let policy = selection(HitPolicy::Closest);
    let highs = [&left, &right];

    let Some((whole, _)) = trace_in(
        Residency::default(),
        &low(-1),
        &highs,
        &cage,
        &policy,
        0.0,
        None,
        &Bevel::none(),
    ) else {
        return;
    };
    let (chunked, _) = trace_in(
        Residency::chunked(CHUNK_TRIANGLES),
        &low(-1),
        &highs,
        &cage,
        &policy,
        0.0,
        None,
        &Bevel::none(),
    )
    .expect("the card traced once already");

    every_ray_landed_at(&whole, OUTWARD + depth);

    // Without this, a fixture whose normals were all the same would pass whatever the bases were.
    let normals: std::collections::HashSet<[u32; 3]> = whole
        .iter()
        .map(|answer| {
            [
                answer.normal.x.to_bits(),
                answer.normal.y.to_bits(),
                answer.normal.z.to_bits(),
            ]
        })
        .collect();

    assert!(
        normals.len() > RAYS as usize / 2,
        "only {} distinct normals",
        normals.len()
    );

    for (index, (whole, chunked)) in whole.iter().zip(&chunked).enumerate() {
        assert!(
            identical(whole.normal, chunked.normal),
            "ray {index} read {:?} whole and {:?} in chunks",
            whole.normal,
            chunked.normal
        );
        assert_eq!(whole.distance.to_bits(), chunked.distance.to_bits(), "ray {index}");
    }
}
