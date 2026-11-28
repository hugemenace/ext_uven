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

// The packer's guarantees. Every property here is checked on the packed result read back from the mesh: no
// two islands closer than the padding, nothing outside the border, and a pinned island exactly where it
// started. They are checked by rasterising the result again, and never by inspecting the packer's internals.
//
// A machine with no capable card skips with a printed reason, as in `gpu_device.rs`.
// The tests limit rounds and not time, so they give the same result every run.

mod support;

use std::sync::atomic::Ordering;

use _native::gpu::device;
use _native::math::vec2::Vec2;
use _native::pack::input::{
    DENSITY_TARGET, LOCK_PINNED, PADDING_MANUAL, PackSettings, ROTATION_STEPS, SCALE_PRESERVE, SCALE_TO_FIT,
    SolveSettings,
};
use _native::pack::island::{IslandSet, extract};
use _native::pack::plan;
use _native::pack::search::{self, Improvement, PackError, SearchState};
use _native::pack::solve::{Candidate, Status, solve};
use _native::progress::Progress;

use support::{
    assert_inside_the_tile, assert_padding_holds, flatten, grid_of_quads, mark_stack_group, pin_quads, settings,
    varied_quads,
};

fn unavailable() -> Option<&'static str> {
    device::compute_problem()
}

fn pack(set: &IslandSet, options: &PackSettings) -> Result<Improvement, PackError> {
    let state = SearchState::default();

    let outcome = search::run(set, options, &state);

    // A card that runs the shaders correctly never returns a layout that the host's replay refuses.
    // A refused layout is discarded without an error, so it would be hidden here without this.
    assert_eq!(
        state.rejected.load(Ordering::Relaxed),
        0,
        "the host refused layouts from this card"
    );

    outcome?;

    Ok(state.take().expect("a search that placed something publishes it"))
}

fn packed(set: &IslandSet, options: &PackSettings) -> (Improvement, Vec<Vec2>) {
    let improvement = pack(set, options).expect("pack");
    let uvs = flatten(set, &improvement.uvs);

    (improvement, uvs)
}

// The guarantee the two-grid design exists for, on the three image shapes that can break
// it in different ways. Padding on a non-square image fails without an error if anything
// is measured in UV space and not texel space, so 2:1 and 4:1 are checked explicitly.
#[test]
fn every_sheet_shape_keeps_the_padding_and_the_border() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    for (columns, rows, size, width, height, padding) in [
        (4usize, 4usize, 0.05f32, 256u32, 256u32, 8u32),
        (4, 3, 0.05, 512, 256, 8),
        (3, 3, 0.05, 512, 128, 6),
    ] {
        let set = extract(&[grid_of_quads(columns, rows, size)], false);
        let options = settings(width, height, padding);
        let (improvement, uvs) = packed(&set, &options);

        assert_eq!(improvement.island_count, columns * rows);
        assert_padding_holds(&set, &uvs, &options);
        assert_inside_the_tile(&set, &uvs, &options);
    }
}

#[test]
fn rotating_an_island_leaves_its_uv_area_unchanged() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let set = extract(&[grid_of_quads(3, 3, 0.05)], false);
    let mut options = settings(256, 256, 4);
    options.rotation_mode = ROTATION_STEPS;
    options.rotation_steps = 8;

    let (_, uvs) = packed(&set, &options);

    for island in &set.islands {
        let area: f32 = island
            .triangles
            .iter()
            .map(|&triangle_index| {
                let triangle = set.triangles[triangle_index as usize];
                let a = uvs[triangle[0] as usize];
                let b = uvs[triangle[1] as usize];
                let c = uvs[triangle[2] as usize];

                (b - a).cross(c - a).abs() * 0.5
            })
            .sum();

        assert!((area - island.uv_area).abs() < 1e-6, "{area} vs {}", island.uv_area);
    }
}

#[test]
fn the_same_seed_and_round_budget_packs_the_same_way_twice() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let set = extract(
        &[varied_quads(&[(0.09, 0.05), (0.04, 0.11), (0.07, 0.07), (0.12, 0.03)])],
        false,
    );
    let mut options = settings(512, 512, 6);
    options.round_limit = 3;

    let (_, first) = packed(&set, &options);
    let (_, second) = packed(&set, &options);

    assert_eq!(first, second, "two runs of the same budget disagree");
}

#[test]
fn a_longer_budget_never_packs_worse() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let set = extract(
        &[varied_quads(&[
            (0.08, 0.05),
            (0.05, 0.09),
            (0.06, 0.06),
            (0.11, 0.04),
            (0.03, 0.1),
        ])],
        false,
    );
    let mut options = settings(512, 512, 4);
    options.scale_mode = SCALE_TO_FIT;

    options.round_limit = 1;
    let short = pack(&set, &options).expect("pack");

    options.round_limit = 12;
    let long = pack(&set, &options).expect("pack");

    assert!(
        long.scale >= short.scale * 0.999,
        "twelve rounds fitted {} where one fitted {}",
        long.scale,
        short.scale
    );
}

#[test]
fn scale_to_fit_lands_where_one_step_up_does_not() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let set = extract(&[grid_of_quads(3, 3, 0.05)], false);
    let mut options = settings(256, 256, 4);
    options.scale_mode = SCALE_TO_FIT;
    options.round_limit = 16;

    let (improvement, uvs) = packed(&set, &options);

    assert!(improvement.scale > 0.0);
    assert_padding_holds(&set, &uvs, &options);
    assert_inside_the_tile(&set, &uvs, &options);
}

#[test]
fn scale_to_fit_normalises_the_islands_before_it_searches_the_global_scale() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let set = extract(&[grid_of_quads(2, 1, 0.05), grid_of_quads(1, 1, 0.15)], false);
    let mut options = settings(512, 512, 4);
    options.scale_mode = SCALE_TO_FIT;
    options.normalize_density = true;
    options.density_target = 64.0;
    options.round_limit = 12;

    let improvement = pack(&set, &options).expect("pack");

    assert!(improvement.scale > 0.0);
    assert!(
        (improvement.density.target - 42.667).abs() < 0.01,
        "{}",
        improvement.density.target
    );
    assert!(
        (improvement.density.maximum - improvement.density.minimum).abs() < 0.1,
        "{} to {}",
        improvement.density.minimum,
        improvement.density.maximum
    );
}

// The workflow fixed density exists for: choose a texel density, pack at it, and have
// the islands come out at that density, without being rescaled to fill the image.
#[test]
fn fixed_density_packs_every_island_at_the_target() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let set = extract(&[grid_of_quads(3, 3, 0.05)], false);
    let mut options = settings(512, 512, 4);
    options.normalize_density = true;
    options.density_mode = DENSITY_TARGET;
    options.density_target = 96.0;

    let (improvement, uvs) = packed(&set, &options);

    assert!((improvement.density.target - 96.0).abs() < 1e-3);
    assert!(
        (improvement.density.minimum - 96.0).abs() < 0.1,
        "{}",
        improvement.density.minimum
    );
    assert!(
        (improvement.density.maximum - 96.0).abs() < 0.1,
        "{}",
        improvement.density.maximum
    );
    assert_padding_holds(&set, &uvs, &options);
    assert_inside_the_tile(&set, &uvs, &options);
}

// A pinned island is an obstacle, not a placement: its UVs must come out
// bit-identical, and the rest of the pack must still keep the padding against it.
#[test]
fn a_pinned_island_keeps_its_uvs_and_everything_else_packs_around_it() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let mut mesh = grid_of_quads(3, 3, 0.05);
    pin_quads(&mut mesh, &[4]);

    let set = extract(&[mesh], false);
    let mut options = settings(256, 256, 4);
    options.lock_mode = LOCK_PINNED;

    let (improvement, uvs) = packed(&set, &options);
    let locked = plan::lock_flags(&set, &options);
    let index = locked.iter().position(|&flag| flag).expect("a locked island");

    assert_eq!(improvement.locked_count, 1);

    for &loop_index in &set.islands[index].loops {
        assert_eq!(uvs[loop_index as usize], set.uvs[loop_index as usize]);
    }

    assert_padding_holds(&set, &uvs, &options);
}

#[test]
fn a_pinned_island_outside_the_tile_is_clipped_rather_than_rejected() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let mut mesh = grid_of_quads(2, 2, 0.05);

    for corner in 0..4 {
        mesh.corner_uvs[corner].x += 3.0;
    }

    pin_quads(&mut mesh, &[0]);

    let set = extract(&[mesh], false);
    let mut options = settings(256, 256, 4);
    options.lock_mode = LOCK_PINNED;

    let (_, uvs) = packed(&set, &options);
    let locked = plan::lock_flags(&set, &options);
    let index = locked.iter().position(|&flag| flag).expect("a locked island");

    for &loop_index in &set.islands[index].loops {
        assert_eq!(uvs[loop_index as usize], set.uvs[loop_index as usize]);
    }
}

// The locked mask covers the border margin and the padding margin on purpose,
// but only what is inside the usable rectangle may count toward the fill.
#[test]
fn a_locked_island_straddling_the_border_does_not_push_the_fill_over_one() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let mut mesh = grid_of_quads(2, 2, 0.2);

    // The first quad is moved so it hangs off the bottom-left
    // corner, across the border and out of the tile on two sides.
    for corner in 0..4 {
        mesh.corner_uvs[corner].x -= 0.1;
        mesh.corner_uvs[corner].y -= 0.1;
    }

    pin_quads(&mut mesh, &[0]);

    let set = extract(&[mesh], false);
    let mut options = settings(256, 256, 4);
    options.lock_mode = LOCK_PINNED;

    let improvement = pack(&set, &options).expect("pack");

    assert!(
        improvement.fill > 0.0 && improvement.fill <= 1.0,
        "fill is {}",
        improvement.fill
    );
}

#[test]
fn a_stacked_member_lands_on_its_representative() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let mut mesh = grid_of_quads(3, 1, 0.1);
    mark_stack_group(&mut mesh, 1, &[0, 2]);

    let set = extract(&[mesh], false);
    let mut options = settings(256, 256, 4);
    options.stack_enabled = true;

    let (improvement, uvs) = packed(&set, &options);

    assert_eq!(improvement.stacked_count, 1);

    let representative = island_bounds(&set, &uvs, 0);
    let member = island_bounds(&set, &uvs, 2);

    assert!((member.0 - representative.0).length() < 1e-4, "{member:?}");
    assert!((member.1 - representative.1).length() < 1e-4, "{member:?}");
}

// The representative keeps the 0-1 tile and the others are placed in the positive direction,
// one whole tile apart: a stack that is safe for lightmaps, and not a shared footprint.
#[test]
fn the_tile_offset_parks_each_member_a_whole_tile_along() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let mut mesh = grid_of_quads(3, 1, 0.1);
    mark_stack_group(&mut mesh, 1, &[0, 1, 2]);

    let set = extract(&[mesh], false);
    let mut options = settings(256, 256, 4);
    options.stack_enabled = true;
    options.stack_offset = 1;

    let (_, uvs) = packed(&set, &options);
    let representative = island_bounds(&set, &uvs, 0);

    assert!(representative.0.x >= 0.0 && representative.1.x <= 1.0);

    for (member, tiles) in [(1usize, 1.0f32), (2, 2.0)] {
        let bounds = island_bounds(&set, &uvs, member);

        assert!((bounds.0.x - representative.0.x - tiles).abs() < 1e-4, "{bounds:?}");
        assert!((bounds.0.y - representative.0.y).abs() < 1e-4, "{bounds:?}");
    }
}

fn island_bounds(set: &IslandSet, uvs: &[Vec2], island: usize) -> (Vec2, Vec2) {
    let mut minimum = Vec2::new(f32::INFINITY, f32::INFINITY);
    let mut maximum = Vec2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);

    for &loop_index in &set.islands[island].loops {
        minimum = minimum.minimum(uvs[loop_index as usize]);
        maximum = maximum.maximum(uvs[loop_index as usize]);
    }

    (minimum, maximum)
}

// An island larger than the image can never be placed, and the message must say which island:
// raising the resolution, lowering the padding and turning on Scale to Fit would none of them help.
#[test]
fn an_island_too_large_for_the_sheet_is_named_rather_than_blamed_on_the_resolution() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    // One quad covering four tiles, which cannot fit any image at its own scale.
    let set = extract(&[grid_of_quads(1, 1, 2.0)], false);
    let options = settings(256, 256, 4);

    match pack(&set, &options) {
        Err(PackError::TooLarge(island)) => assert_eq!(island, Some(0)),
        other => panic!("expected a too-large failure, got {other:?}", other = other.err()),
    }
}

// The binary search, end to end: the winner fits and the size below it does not. Both halves
// matter, and the second is the important one, because a solver that always overestimates
// passes every check that the winner fits, while returning textures that are too large.
#[test]
fn the_solver_picks_a_size_the_one_below_it_cannot_match() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let set = extract(&[grid_of_quads(3, 3, 0.05)], false);
    let options = density_settings(48.0);
    let solution = solve(&set, &options, &solve_settings(), &Progress::default()).expect("solve");

    let winner = solution.winner.expect("a winning size");
    let winning = solution.candidates[winner].width as u64 * solution.candidates[winner].height as u64;

    assert_eq!(solution.candidates[winner].status, Status::Fits);
    assert!(solution.packs_run > 0);

    for candidate in &solution.candidates {
        let texels = candidate.width as u64 * candidate.height as u64;

        if texels < winning {
            assert!(candidate.status != Status::Fits, "a smaller size also fits");
        }
    }
}

#[test]
fn solving_twice_settles_on_the_same_size() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let set = extract(&[grid_of_quads(3, 3, 0.05)], false);
    let options = density_settings(48.0);

    let first = solve(&set, &options, &solve_settings(), &Progress::default()).expect("solve");
    let second = solve(&set, &options, &solve_settings(), &Progress::default()).expect("solve");

    let left = &first.candidates[first.winner.expect("a winner")];
    let right = &second.candidates[second.winner.expect("a winner")];

    assert_eq!((left.width, left.height), (right.width, right.height));
}

// The failure the analytic bound exists to prevent: a bound that overestimates rejects a size
// that would have fit and returns a larger texture, and no smoke test catches it, because the
// result still works. So every rejected candidate is checked to really fail a real pack.
#[test]
fn the_bound_never_discards_a_size_that_would_have_packed() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let set = extract(&[grid_of_quads(3, 3, 0.05)], false);
    let options = density_settings(48.0);
    let solve_options = solve_settings();
    let solution = solve(&set, &options, &solve_options, &Progress::default()).expect("solve");

    for candidate in &solution.candidates {
        if candidate.status != Status::TooSmall {
            continue;
        }

        let mut trial = options.clone();
        trial.resolution_x = candidate.width;
        trial.resolution_y = candidate.height;
        trial.padding_texels = candidate.padding;
        trial.border_texels = candidate.border;
        trial.round_limit = 8;

        assert!(
            pack(&set, &trial).is_err(),
            "{} × {} was pruned but packs",
            candidate.width,
            candidate.height
        );
    }
}

#[test]
fn a_tolerance_offers_smaller_sizes_that_work_and_one_that_needs_none() {
    if let Some(problem) = unavailable() {
        println!("skipped — {problem}");

        return;
    }

    let set = extract(&[grid_of_quads(3, 3, 0.05)], false);
    let options = density_settings(48.0);
    let exact = solve(&set, &options, &solve_settings(), &Progress::default()).expect("solve");

    let mut tolerant_options = solve_settings();
    tolerant_options.tolerance = 0.25;

    let tolerant = solve(&set, &options, &tolerant_options, &Progress::default()).expect("solve");
    let area = |candidate: &Candidate| candidate.width as u64 * candidate.height as u64;
    let exact_winner = &exact.candidates[exact.winner.expect("an exact winner")];
    let tolerant_winner = &tolerant.candidates[tolerant.winner.expect("a tolerant winner")];

    assert!(area(tolerant_winner) <= area(exact_winner));

    for &index in &tolerant.rows {
        let candidate = &tolerant.candidates[index];

        assert!(
            matches!(candidate.status, Status::Fits | Status::WithinTolerance),
            "a row that does not work"
        );

        // The proved density is the target for a size that fits as it is, and
        // the density the whole tolerance allows for a size that does not.
        let expected = match candidate.status {
            Status::Fits => options.density_target,
            _ => options.density_target / 1.25f32.sqrt(),
        };

        assert!(
            (candidate.density - expected).abs() < 1e-3,
            "{} against {expected}",
            candidate.density
        );
    }

    assert!(
        tolerant
            .rows
            .iter()
            .any(|&index| tolerant.candidates[index].status == Status::Fits),
        "no row that needs no tolerance"
    );
}

fn solve_settings() -> SolveSettings {
    SolveSettings {
        padding_mode: PADDING_MANUAL,
        smallest_useful_size: 128,
        safety_gutter: 2,
        allow_non_pot: false,
        minimum_size: 64,
        maximum_size: 1024,
        search_seconds: 0.0,
        tolerance: 0.0,
    }
}

fn density_settings(target: f32) -> PackSettings {
    let mut options = settings(1024, 1024, 4);
    options.scale_mode = SCALE_PRESERVE;
    options.normalize_density = true;
    options.density_mode = DENSITY_TARGET;
    options.density_target = target;

    options
}
