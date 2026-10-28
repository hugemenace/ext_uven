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

// Geometry is uploaded to the card, a structure is built and compacted, both top-level tiers are built over it, and
// a ray finds what the geometry says is there, at a distance, a barycentric and a position that are each checked.
//
// Every expected value here is computed from the fixture, and not recorded from a run. A test
// that only checks that something was hit passes on a structure built from the wrong buffer.
//
// A machine with no capable card skips with a printed reason, as in `gpu_device.rs`.

use _native::bake::scene::Residency;
use _native::gpu::device::{self, Device};
use _native::gpu::vulkan::MISS;
use _native::gpu::vulkan::trace::{self, TraceRay};
use _native::math::vec3::Vec3;

// A unit quad in the z = 0 plane, wound counter-clockwise seen from +z, split into two triangles
// along the y = x diagonal: triangle 0 is the half below it, and triangle 1 the half above.
//
// The sample points below are off that diagonal on purpose. A point
// exactly on it is a tie that the driver may break either way.
fn quad() -> (Vec<Vec3>, Vec<[u32; 3]>) {
    (
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ],
        vec![[0, 1, 2], [0, 2, 3]],
    )
}

// A second quad, a metre above the first, so a ray crossing both can tell a closest-hit
// search from an any-hit search, and a global structure from a per-group one.
fn raised_quad(height: f32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let (positions, triangles) = quad();

    (
        positions
            .iter()
            .map(|point| Vec3::new(point.x, point.y, point.z + height))
            .collect(),
        triangles,
    )
}

fn down_at(x: f32, y: f32, from: f32) -> TraceRay {
    TraceRay::closest(Vec3::new(x, y, from), Vec3::new(0.0, 0.0, -1.0), 100.0)
}

#[test]
fn a_structure_is_built_compacted_and_answers_a_ray() {
    let Ok(_) = device::survey() else {
        println!("skipped — {}", device::problem().unwrap_or("no capable device"));

        return;
    };

    let mut device = Device::open().expect("the survey said this card is capable");
    let mut residency = Residency::default();
    let (positions, triangles) = quad();

    let key = residency
        .structure(&mut device, &positions, &triangles)
        .expect("the bottom-level structure");

    assert_eq!(residency.len(), 1);
    assert_eq!(residency.tally(), (0, 1), "the first ask is a miss");

    // Compaction, which is required and not an optimisation. A structure over two triangles is small, so the
    // check is that the compacted size is plausible, and not that it shrank as much as a dense asset's does.
    let bytes = residency.bytes();

    assert!(bytes > 0, "a built structure occupies something");
    println!("two triangles compacted to {bytes} bytes");

    let tlas = residency
        .top_level(&mut device, &[key], &[0])
        .expect("the top-level structure");

    // One ray into each half, from a metre up. The quad is at z = 0, so each distance is exactly 1,
    // and each hit position is that ray's own (x, y) at z = 0. The triangle each ray hits shows
    // that the structure indexes the geometry it was built from, and does not only hold some of it.
    let rays = [down_at(0.6, 0.2, 1.0), down_at(0.2, 0.6, 1.0)];
    let hits = trace::trace(&mut device, &tlas, &rays).expect("the trace");

    assert_eq!(hits.len(), 2);

    for (hit, (x, y)) in hits.iter().zip([(0.6f32, 0.2f32), (0.2, 0.6)]) {
        assert!(hit.is_hit(), "the quad is directly under ({x}, {y})");
        assert!((hit.distance - 1.0).abs() < 1e-5, "distance {}", hit.distance);
        assert_eq!(hit.instance, 0, "one instance, custom index 0");
        assert_eq!(hit.front_facing, 1, "the quad winds counter-clockwise seen from +z");

        // The barycentrics, applied to the fixture's own corners, give the ray's (x, y). A structure
        // built from the wrong buffer can still report the right distance over a flat quad.
        let corners = triangles[hit.triangle as usize].map(|vertex| positions[vertex as usize]);
        let [u, v] = hit.bary;
        let position = corners[0] * (1.0 - u - v) + corners[1] * u + corners[2] * v;

        assert!((position.x - x).abs() < 1e-5, "position {position:?}");
        assert!((position.y - y).abs() < 1e-5, "position {position:?}");
        assert!(position.z.abs() < 1e-5, "position {position:?}");
    }

    assert_eq!(hits[0].triangle, 0, "(0.6, 0.2) is below the y = x diagonal");
    assert_eq!(hits[1].triangle, 1, "(0.2, 0.6) is above it");

    tlas.destroy(&mut device);
    residency.clear(&mut device);
}

#[test]
fn a_ray_that_misses_says_so_rather_than_returning_a_stale_hit() {
    let Ok(_) = device::survey() else {
        println!("skipped — {}", device::problem().unwrap_or("no capable device"));

        return;
    };

    let mut device = Device::open().expect("the survey said this card is capable");
    let mut residency = Residency::default();
    let (positions, triangles) = quad();
    let key = residency
        .structure(&mut device, &positions, &triangles)
        .expect("the bottom-level structure");
    let tlas = residency
        .top_level(&mut device, &[key], &[0])
        .expect("the top-level structure");

    // One hit and one miss in the same batch, in that order, so a miss that reported the
    // previous ray's result would fail, where a test with only misses would pass it.
    let rays = [down_at(0.6, 0.2, 1.0), down_at(5.0, 5.0, 1.0)];
    let hits = trace::trace(&mut device, &tlas, &rays).expect("the trace");

    assert!(hits[0].is_hit());
    assert!(!hits[1].is_hit(), "nothing is under (5, 5)");
    assert_eq!(hits[1].distance, MISS);
    assert_eq!(hits[1].triangle, u32::MAX);

    // A ray pointing away from the quad, from the same origin as the hit
    // above. The geometry is there, and only the direction makes it a miss.
    let away = TraceRay::closest(Vec3::new(0.6, 0.2, 1.0), Vec3::new(0.0, 0.0, 1.0), 100.0);
    let hits = trace::trace(&mut device, &tlas, &[away]).expect("the trace");

    assert!(!hits[0].is_hit());

    tlas.destroy(&mut device);
    residency.clear(&mut device);
}

#[test]
fn the_two_top_level_tiers_see_different_geometry() {
    let Ok(_) = device::survey() else {
        println!("skipped — {}", device::problem().unwrap_or("no capable device"));

        return;
    };

    let mut device = Device::open().expect("the survey said this card is capable");
    let mut residency = Residency::default();

    let (floor_positions, floor_triangles) = quad();
    let (lid_positions, lid_triangles) = raised_quad(1.0);

    let floor = residency
        .structure(&mut device, &floor_positions, &floor_triangles)
        .expect("the floor");
    let lid = residency
        .structure(&mut device, &lid_positions, &lid_triangles)
        .expect("the lid");

    assert_eq!(residency.len(), 2, "two different meshes are two structures");

    let global = residency
        .top_level(&mut device, &[floor, lid], &[0, 1])
        .expect("the global structure");
    let floor_only = residency
        .top_level(&mut device, &[floor], &[0])
        .expect("the group structure");

    // From well above both quads, straight down. The global structure returns the lid at z =
    // 1. The structure with only the floor cannot see the lid, and returns the floor at z = 0.
    let ray = [down_at(0.6, 0.2, 3.0)];

    let seen_by_global = trace::trace(&mut device, &global, &ray).expect("the trace");
    let seen_by_group = trace::trace(&mut device, &floor_only, &ray).expect("the trace");

    assert!(
        (seen_by_global[0].distance - 2.0).abs() < 1e-5,
        "the lid is 2 below the ray origin"
    );
    assert_eq!(seen_by_global[0].instance, 1, "the lid's own custom index");

    assert!(
        (seen_by_group[0].distance - 3.0).abs() < 1e-5,
        "the floor is 3 below the ray origin"
    );
    assert_eq!(seen_by_group[0].instance, 0, "the floor's own custom index");

    floor_only.destroy(&mut device);
    global.destroy(&mut device);
    residency.clear(&mut device);
}

#[test]
fn an_unchanged_mesh_is_not_rebuilt_and_a_changed_one_is() {
    let Ok(_) = device::survey() else {
        println!("skipped — {}", device::problem().unwrap_or("no capable device"));

        return;
    };

    let mut device = Device::open().expect("the survey said this card is capable");
    let mut residency = Residency::default();
    let (positions, triangles) = quad();

    let first = residency
        .structure(&mut device, &positions, &triangles)
        .expect("the first build");
    let again = residency
        .structure(&mut device, &positions, &triangles)
        .expect("the second ask");

    assert_eq!(first, again, "the same mesh keys the same structure");
    assert_eq!(residency.tally(), (1, 1), "one miss, then one hit");
    assert_eq!(residency.len(), 1, "and one structure, not two");

    // A vertex moved by a millionth. The key is a hash of the whole position buffer, so this
    // is a different mesh and a different structure. A cache keyed only by the counts would
    // return the first structure, and the bake would trace geometry that is no longer there.
    let mut sculpted = positions.clone();
    sculpted[2].z = 1e-6;

    let moved = residency
        .structure(&mut device, &sculpted, &triangles)
        .expect("the rebuild");

    assert_ne!(first, moved);
    assert_eq!(residency.len(), 2);
    assert_eq!(residency.tally(), (1, 2));

    assert_eq!(residency.clear(&mut device), 2, "and both are freed together");
    assert!(residency.is_empty());
}
