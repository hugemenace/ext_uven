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

// The searched tier on the card. The card may choose a different placement from the host's, so
// what is checked is validity: every island is on free cells and inside its region, the card's
// map is exactly the one its placements build, and no candidate gives up on an island that fits.
//
// Every batch here runs with a submit limit and a deadline, so a regression fails the test and does not
// hold the card. A machine with no capable card skips with a printed reason, as in `gpu_device.rs`.

use std::time::{Duration, Instant};

use _native::gpu::device;
use _native::gpu::vulkan::pack::scan::{
    self, Arena, Budget, CandidatePlan, CandidateState, STATUS_FAILED, STATUS_RUNNING, Shapes, Step, column_map,
};
use _native::pack::atlas::Atlas;
use _native::pack::grid::Limits;
use _native::pack::mask::BitMask;
use _native::pack::shape::Shape;

fn pseudo_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;

    *state
}

fn blob(state: &mut u64, radius: u32) -> Shape {
    let width = 1 + (pseudo_random(state) % 40) as u32;
    let height = 1 + (pseudo_random(state) % 30) as u32;
    let mut core = BitMask::new(width + radius * 2, height + radius * 2);

    for y in 0..height {
        for x in 0..width {
            if !pseudo_random(state).is_multiple_of(5) || x == 0 || y == 0 {
                core.set(x + radius, y + radius);
            }
        }
    }

    Shape::from_mask(&core, radius, 0, 0)
}

// A C shape opening to the right: a spine and two arms. Turned, it opens the other way.
fn letter_c(radius: u32, size: u32, thickness: u32, opens_right: bool) -> Shape {
    let mut core = BitMask::new(size + radius * 2, size + radius * 2);

    for y in 0..size {
        for x in 0..size {
            let spine = if opens_right {
                x < thickness
            } else {
                x >= size - thickness
            };

            if spine || y < thickness || y >= size - thickness {
                core.set(x + radius, y + radius);
            }
        }
    }

    Shape::from_mask(&core, radius, 0, 0)
}

fn core_is_free(atlas: &Atlas, shape: &Shape, x: u32, y: u32) -> bool {
    (0..shape.core_height).all(|row| {
        shape
            .core_row(row)
            .iter()
            .all(|run| (run.start..run.start + run.length).all(|column| !atlas.get(x + column, y + row)))
    })
}

fn any_fit(atlas: &Atlas, shapes: &[Option<&Shape>], orientations: usize, slot: u32, limits: &Limits) -> bool {
    (0..orientations).any(|orientation| {
        shapes[slot as usize * orientations + orientation]
            .is_some_and(|shape| atlas.bottom_left(shape, limits, (0, 0)).is_some())
    })
}

type Batch = (Vec<CandidateState>, Vec<(Vec<Step>, Vec<u32>, Vec<u32>)>, u64);

fn run_batch(
    shapes: &[Option<&Shape>],
    orientations: usize,
    base: &Atlas,
    orders: &[u32],
    plans: &[CandidatePlan],
    target: Duration,
) -> Batch {
    let candidates = plans.len() as u32;
    let steps = (orders.len() / plans.len()) as u32;

    let outcome = device::with_device(|device| {
        let pipeline = scan::pipeline(device)?;
        let uploaded = Shapes::upload(device, shapes, orientations as u32)?;
        let mut arena = Arena::open(device, candidates, steps, orientations as u32, base)?;

        scan::warm_up(device, &pipeline, &uploaded, &arena)?;

        let mut budget = Budget::new(target);
        budget.limit = Some(Duration::from_millis(250));
        budget.deadline = Some(Instant::now() + Duration::from_secs(30));

        let result =
            scan::run(device, &pipeline, &uploaded, &mut arena, orders, plans, &mut budget).and_then(|states| {
                let mut read = Vec::new();

                for candidate in 0..candidates {
                    read.push((
                        arena.read_steps(device, candidate)?,
                        arena.read_cells(device, candidate)?,
                        arena.read_coarse_cells(device, candidate)?,
                    ));
                }

                Ok((states, read, budget.submits))
            });

        arena.free(device);
        uploaded.free(device);
        pipeline.destroy(device);

        result
    });

    outcome.expect("the batch runs inside its limits")
}

fn assert_valid(
    batch: &Batch,
    base: &Atlas,
    shapes: &[Option<&Shape>],
    orientations: usize,
    orders: &[u32],
    limits: &[Limits],
) {
    let (states, read, _) = batch;
    let slots = orders.len() / states.len();

    for (candidate, state) in states.iter().enumerate() {
        let order = &orders[candidate * slots..(candidate + 1) * slots];
        let limit = &limits[candidate];
        let (steps, cells, coarse_cells) = &read[candidate];
        let mut atlas = base.clone();

        for step in 0..state.placed as usize {
            let placed = steps[step];
            let shape = shapes[order[step] as usize * orientations + placed.orientation as usize]
                .unwrap_or_else(|| panic!("candidate {candidate}, step {step}: an orientation the island lacks"));

            assert!(
                placed.x >= limit.low_x
                    && placed.y >= limit.low_y
                    && placed.x + shape.core_width <= limit.high_x
                    && placed.y + shape.core_height <= limit.high_y,
                "candidate {candidate}, step {step}: {placed:?} is outside the region"
            );
            assert!(
                core_is_free(&atlas, shape, placed.x, placed.y),
                "candidate {candidate}, step {step}: {placed:?} lands on blocked cells"
            );

            atlas.commit(shape, placed.x, placed.y);
        }

        match state.status {
            STATUS_RUNNING => assert_eq!(state.placed as usize, slots, "candidate {candidate}"),
            STATUS_FAILED => {
                assert_eq!(state.placed, state.failed_step, "candidate {candidate}");
                assert!(
                    !any_fit(&atlas, shapes, orientations, order[state.failed_step as usize], limit),
                    "candidate {candidate} gave up on an island that fits"
                );
            }
            other => panic!("candidate {candidate}: unknown status {other}"),
        }

        assert!(
            coarse_cells == &column_map(&atlas.coarsened(scan::COARSE)),
            "candidate {candidate}: the card's coarse map is not the coarsened fine map"
        );

        let expected = column_map(&atlas);

        if cells != &expected {
            let stride = (atlas.height().div_ceil(4) * 4) as usize;
            let bytes = |words: &[u32]| -> Vec<u8> { words.iter().flat_map(|word| word.to_le_bytes()).collect() };
            let (got, want) = (bytes(cells), bytes(&expected));
            let index = got.iter().zip(&want).position(|(left, right)| left != right).unwrap();

            panic!(
                "candidate {candidate}: the card's map differs first at column {}, row {}: {:#04x}, expected {:#04x}",
                index / stride,
                index % stride,
                got[index],
                want[index]
            );
        }
    }
}

fn plan(candidate: u32, steps: u32, limits: &Limits) -> CandidatePlan {
    CandidatePlan {
        order_offset: candidate * steps,
        entry_base: 0,
        low_x: limits.low_x,
        low_y: limits.low_y,
        high_x: limits.high_x,
        high_y: limits.high_y,
        ..CandidatePlan::default()
    }
}

#[test]
fn every_candidate_packs_validly_however_the_batch_is_split() {
    if let Some(reason) = device::compute_problem() {
        println!("skipped: {reason}");
        return;
    }

    let mut state = 0x5eed_1234_abcd_ef01u64;
    // Taller than one capped run, so the search must read past the cap.
    let (width, height) = (230u32, 300u32);
    let radius = 3;
    let orientations = 2usize;
    let slots = 24usize;
    let owned: Vec<Shape> = (0..slots * orientations).map(|_| blob(&mut state, radius)).collect();
    let mut shapes: Vec<Option<&Shape>> = owned.iter().map(Some).collect();

    // One island with no second orientation, like a real island at a scale that rules one out.
    shapes[5 * orientations + 1] = None;

    let mut base = Atlas::sized(width, height);
    let pinned = Shape::rectangle(30, 12, radius, 0, 0);
    base.block(&pinned, 90, 60);
    base.block(&pinned, -10, 150);

    let candidates = 12u32;
    let mut orders: Vec<u32> = Vec::new();
    let mut plans = Vec::new();
    let mut limits = Vec::new();

    for candidate in 0..candidates {
        let mut order: Vec<u32> = (0..slots as u32).collect();

        for index in (1..order.len()).rev() {
            order.swap(index, (pseudo_random(&mut state) % (index as u64 + 1)) as usize);
        }

        // The last candidate's region is too small for everything, so it must fail partway.
        let region = if candidate == candidates - 1 {
            0.3
        } else {
            1.0 - candidate as f32 * 0.03
        };
        let limit = Limits {
            low_x: 2,
            low_y: 1,
            high_x: (width as f32 * region) as u32,
            high_y: (height as f32 * region * 0.6) as u32,
        };

        plans.push(plan(candidate, slots as u32, &limit));
        orders.extend_from_slice(&order);
        limits.push(limit);
    }

    // A very small target, so the batch is many submits, and every step is split across candidate ranges.
    let batch = run_batch(
        &shapes,
        orientations,
        &base,
        &orders,
        &plans,
        Duration::from_micros(100),
    );

    assert!(
        batch.2 > 20,
        "the tiny target should have split the batch, got {} submits",
        batch.2
    );
    assert!(batch.0.iter().any(|state| state.status == STATUS_FAILED));
    assert!(batch.0.iter().any(|state| state.status == STATUS_RUNNING));

    assert_valid(&batch, &base, &shapes, orientations, &orders, &limits);

    // The same batch in one submit is just as valid, and gives the same results.
    let whole = run_batch(&shapes, orientations, &base, &orders, &plans, Duration::from_secs(1));

    assert_valid(&whole, &base, &shapes, orientations, &orders, &limits);
    assert_eq!(
        whole.1.iter().map(|read| &read.0).collect::<Vec<_>>(),
        batch.1.iter().map(|read| &read.0).collect::<Vec<_>>()
    );
}

// Two C shapes in a region that only holds them interlocked, with the second one's arm inside the
// first one's opening. Side by side or stacked, they need 30 cells, and interlocked, 17 × 17.
#[test]
fn c_shapes_interlock_where_nothing_else_fits() {
    if let Some(reason) = device::compute_problem() {
        println!("skipped: {reason}");
        return;
    }

    let radius = 1;
    let (size, thickness) = (14u32, 2u32);
    let right = letter_c(radius, size, thickness, true);
    let left = letter_c(radius, size, thickness, false);
    let slots = 2usize;
    let orientations = 2usize;
    let shapes: Vec<Option<&Shape>> = (0..slots).flat_map(|_| [Some(&right), Some(&left)]).collect();

    let limits = Limits {
        low_x: 0,
        low_y: 0,
        high_x: 20,
        high_y: 20,
    };
    let base = Atlas::sized(20, 20);
    let orders: Vec<u32> = (0..slots as u32).collect();
    let plans = vec![plan(0, slots as u32, &limits)];

    let batch = run_batch(&shapes, orientations, &base, &orders, &plans, Duration::from_millis(30));
    let steps = &batch.1[0].0;

    assert_eq!(batch.0[0].status, STATUS_RUNNING, "both Cs were placed");
    assert_eq!(batch.0[0].placed, 2);
    assert_eq!(
        steps[0].orientation,
        1 - steps[1].orientation,
        "the second C faces the first"
    );
    assert_valid(&batch, &base, &shapes, orientations, &orders, &[limits]);
}
