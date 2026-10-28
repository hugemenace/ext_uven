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

// Replays a pack dump and measures the result.
//
//   cargo run --release --no-default-features --example pack_bench -- <dump> [options]
//
//   --search <s>      Search Time, default the dump's
//   --stall <s>       Stall Time, default the dump's
//   --mode <m>        preserve | fit, default the dump's
//   --uv-scale <f>    shrink every island by this factor first
//   --rotation <n>    0 for none, or 4 / 8 steps
//   --grid <f>        cells per texel for the search, 0 for the automatic choice
//   --input           pack nothing; measure the UVs as they are
//   --cpu             one bottom-left pack of every island on the CPU, no search
//   --cells <n>       the CPU and GPU packs' grid, in cells on the long axis
//   --gpu <n>         batches of n searched-tier candidates on the card, no search

use std::path::Path;
use std::time::{Duration, Instant};

use _native::gpu::device;
use _native::gpu::vulkan::pack::{NONE, scan, shelf};
use _native::math::vec2::Vec2;
use _native::pack::atlas::Atlas;
use _native::pack::density;
use _native::pack::dump;
use _native::pack::fill;
use _native::pack::gap;
use _native::pack::grid::{PackGrid, STARTING_LONG_AXIS};
use _native::pack::input::{PackSettings, ROTATION_NONE, ROTATION_STEPS, SCALE_PRESERVE, SCALE_TO_FIT};
use _native::pack::island::{IslandSet, extract};
use _native::pack::plan::{self, PackPlan, Placement};
use _native::pack::search::{self, SearchState};
use _native::pack::tier;

// One candidate's shelf run: the steps it took and the placements they produced.
type CandidateBatch = (Vec<scan::Step>, Vec<u32>);

struct Options {
    path: String,
    search: Option<f32>,
    stall: Option<f32>,
    mode: Option<u8>,
    uv_scale: f32,
    rotation: Option<u32>,
    grid: Option<f32>,
    input: bool,
    cpu: bool,
    cells: u32,
    gpu: Option<u32>,
    shelves: Option<u32>,
}

fn options() -> Options {
    let mut arguments = std::env::args().skip(1);
    let mut options = Options {
        path: String::new(),
        search: None,
        stall: None,
        mode: None,
        uv_scale: 1.0,
        rotation: None,
        grid: None,
        input: false,
        cpu: false,
        cells: STARTING_LONG_AXIS,
        gpu: None,
        shelves: None,
    };

    while let Some(argument) = arguments.next() {
        let mut value = || arguments.next().unwrap_or_else(|| panic!("{argument} needs a value"));

        match argument.as_str() {
            "--search" => options.search = Some(value().parse().expect("seconds")),
            "--stall" => options.stall = Some(value().parse().expect("seconds")),
            "--mode" => {
                options.mode = Some(match value().as_str() {
                    "preserve" => SCALE_PRESERVE,
                    "fit" => SCALE_TO_FIT,
                    other => panic!("unknown mode {other}"),
                })
            }
            "--uv-scale" => options.uv_scale = value().parse().expect("a factor"),
            "--rotation" => options.rotation = Some(value().parse().expect("0, 4 or 8")),
            "--grid" => options.grid = Some(value().parse().expect("cells per texel")),
            "--input" => options.input = true,
            "--cpu" => options.cpu = true,
            "--cells" => options.cells = value().parse().expect("a cell count"),
            "--gpu" => options.gpu = Some(value().parse().expect("a candidate count")),
            "--shelves" => options.shelves = Some(value().parse().expect("a candidate count")),
            path if options.path.is_empty() && !path.starts_with("--") => options.path = path.to_string(),
            other => panic!("unknown argument {other}"),
        }
    }

    if options.path.is_empty() {
        eprintln!("usage: pack_bench <dump> [--search s] [--stall s] [--mode preserve|fit] [--uv-scale f]");
        eprintln!("                          [--rotation 0|4|8] [--input] [--cpu] [--cells n] [--gpu n]");
        std::process::exit(2);
    }

    options
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * fraction) as usize]
}

fn report_tiers(set: &IslandSet, settings: &PackSettings, blueprint: &PackPlan, island_scales: &[f32], scale: f64) {
    let footprints = tier::footprints(set, settings, island_scales, blueprint.order());
    let tiers = tier::assign(&footprints, settings, scale, set.islands.len());
    let padding = settings.padding_texels as f64;
    let total: f64 = footprints
        .iter()
        .map(|footprint| footprint.padded_area(scale, padding))
        .sum();
    let searched: f64 = footprints
        .iter()
        .filter(|footprint| tiers.searched.contains(&footprint.island))
        .map(|footprint| footprint.padded_area(scale, padding))
        .sum();
    let shaped = tiers.filled.iter().filter(|&&island| tiers.shaped[island]).count();
    let usable = (settings.resolution_x.saturating_sub(settings.border_texels * 2) as f64)
        * (settings.resolution_y.saturating_sub(settings.border_texels * 2) as f64);

    println!(
        "  padded area     {:.1}% of the usable sheet at scale {scale:.4}",
        total / usable * 100.0
    );
    println!(
        "  tiers           searched {} ({:.1}% of padded area), filled {} ({shaped} shaped, {} boxed)",
        tiers.searched.len(),
        searched / total * 100.0,
        tiers.filled.len(),
        tiers.filled.len() - shaped
    );

    let mut short_sides: Vec<f64> = footprints
        .iter()
        .map(|footprint| footprint.short_side * scale)
        .collect();
    short_sides.sort_by(f64::total_cmp);

    println!(
        "  short side px   p10 {:.1}, p50 {:.1}, p90 {:.1}, max {:.1}",
        percentile(&short_sides, 0.1),
        percentile(&short_sides, 0.5),
        percentile(&short_sides, 0.9),
        percentile(&short_sides, 1.0)
    );

    if settings.scale_mode == SCALE_PRESERVE {
        println!(
            "  region bound    {:.4}",
            tier::region_bound(&footprints, settings, scale)
        );
    } else {
        println!("  scale bound     {:.4}", tier::scale_bound(&footprints, settings));
    }
}

fn tightness(set: &IslandSet, settings: &PackSettings, uvs: &[Vec2], blueprint: &PackPlan) -> f32 {
    let mut minimum = Vec2::new(f32::INFINITY, f32::INFINITY);
    let mut maximum = Vec2::new(f32::NEG_INFINITY, f32::NEG_INFINITY);

    for &island in blueprint.order() {
        for &loop_index in &set.islands[island].loops {
            minimum = minimum.minimum(uvs[loop_index as usize]);
            maximum = maximum.maximum(uvs[loop_index as usize]);
        }
    }

    let border = settings.border_texels as f32;
    let usable_width = settings.resolution_x as f32 - border * 2.0;
    let usable_height = settings.resolution_y as f32 - border * 2.0;
    let box_width = (maximum.x - minimum.x) * settings.resolution_x as f32;
    let box_height = (maximum.y - minimum.y) * settings.resolution_y as f32;

    (box_width / usable_width).max(box_height / usable_height)
}

// Stacked members share a footprint by design. Every other island, including pinned islands, must keep the padding.
fn report_gaps(set: &IslandSet, settings: &PackSettings, uvs: &[Vec2], blueprint: &PackPlan) {
    let include: Vec<bool> = (0..set.islands.len())
        .map(|index| blueprint.stacks[index].is_none())
        .collect();
    let padding = settings.padding_texels as f64;
    let measured = Instant::now();
    let gaps = gap::measure(
        set,
        uvs,
        &include,
        settings.resolution_x,
        settings.resolution_y,
        padding * 4.0 + 4.0,
    );
    let measure_ms = measured.elapsed().as_secs_f64() * 1000.0;

    let mut nearest: Vec<f64> = gaps.nearest.iter().copied().filter(|value| value.is_finite()).collect();
    nearest.sort_by(f64::total_cmp);

    println!(
        "  gaps            minimum {:.2} px, {} overlapping pairs, border minimum {:.2} px, {measure_ms:.0} ms",
        gaps.minimum,
        gaps.overlapping.len(),
        gaps.border
    );

    if !nearest.is_empty() {
        let below = nearest.iter().filter(|&&value| value < padding - 1e-3).count();
        let within = nearest
            .iter()
            .filter(|&&value| value >= padding - 1e-3 && value <= padding * 1.125 + 1e-3)
            .count();

        println!(
            "  nearest         p10 {:.2}, p50 {:.2}, p90 {:.2} px; {below} below, {within}/{} in {padding}–{:.1}",
            percentile(&nearest, 0.1),
            percentile(&nearest, 0.5),
            percentile(&nearest, 0.9),
            nearest.len(),
            padding * 1.125
        );
    }
}

fn cpu_pack(
    set: &IslandSet,
    settings: &PackSettings,
    blueprint: &PackPlan,
    island_scales: &[f32],
    cells: u32,
) -> Option<Vec<Vec2>> {
    let grid = PackGrid::new(settings, cells);
    let footprints = tier::footprints(set, settings, island_scales, blueprint.order());
    let tiers = tier::assign(&footprints, settings, 1.0, set.islands.len());

    println!(
        "  grid            {} × {} cells of {:.2} px, disc radius {}",
        grid.width,
        grid.height,
        grid.cell_texels(),
        grid.radius
    );

    let built = Instant::now();
    let mut choices = fill::choices(
        set,
        settings,
        &grid,
        &tiers.searched,
        island_scales,
        &tiers.shaped,
        true,
    );
    choices.extend(fill::choices(
        set,
        settings,
        &grid,
        &tiers.filled,
        island_scales,
        &tiers.shaped,
        false,
    ));
    let shape_ms = built.elapsed().as_secs_f64() * 1000.0;
    let runs: usize = choices
        .iter()
        .flat_map(|choice| &choice.shapes)
        .map(|shape| shape.dilated_runs.len())
        .sum();

    println!("  shapes          {:.0} ms, {runs} dilated runs", shape_ms);

    let placed_at = Instant::now();
    let mut atlas = Atlas::new(&grid);
    let mut placed = Vec::new();

    fill::stamp_locked(&mut atlas, set, &grid, &blueprint.locked);

    let searched = tiers.searched.len();
    let (first, rest) = choices.split_at(searched);
    let outcome = fill::place(&mut atlas, &grid.limits(1.0), first, &mut placed);
    let searched_ms = placed_at.elapsed().as_secs_f64() * 1000.0;
    let outcome = outcome.and_then(|()| fill::place(&mut atlas, &grid.limits(1.0), rest, &mut placed));
    let place_ms = placed_at.elapsed().as_secs_f64() * 1000.0;

    println!("  placement       {searched_ms:.0} ms searched tier, {place_ms:.0} ms in all");

    if let Err(island) = outcome {
        println!(
            "  FAILED          island {island} has nowhere to go after {} placements",
            placed.len()
        );

        return None;
    }

    let placements: Vec<Placement> = placed.iter().map(|item| item.placement(set, &grid, 1.0)).collect();

    Some(plan::apply(set, &placements, &blueprint.stacks, settings))
}

// Complete candidates on the card: the searched and shaped islands
// through the scan, then the boxes on shelves over the same maps.
fn gpu_shelves(
    set: &IslandSet,
    settings: &PackSettings,
    blueprint: &PackPlan,
    island_scales: &[f32],
    cells: u32,
    candidates: u32,
) {
    let grid = PackGrid::new(settings, cells);
    let footprints = tier::footprints(set, settings, island_scales, blueprint.order());
    let tiers = tier::assign(&footprints, settings, 1.0, set.islands.len());
    let mut choices = fill::choices(
        set,
        settings,
        &grid,
        &tiers.searched,
        island_scales,
        &tiers.shaped,
        true,
    );
    let filled = fill::choices(set, settings, &grid, &tiers.filled, island_scales, &tiers.shaped, false);
    let (boxed, shaped): (Vec<fill::Choice>, Vec<fill::Choice>) = filled.into_iter().partition(|choice| choice.boxed);
    let limits = grid.limits(1.0);
    let mut base = Atlas::new(&grid);
    fill::stamp_locked(&mut base, set, &grid, &blueprint.locked);

    choices.extend(shaped);

    // Each box lying flat, then grouped by height and width, tallest and widest first.
    let flat: Vec<(usize, u32, u32)> = boxed
        .iter()
        .map(|choice| {
            (0..choice.shapes.len())
                .map(|index| (index, choice.shapes[index].core_width, choice.shapes[index].core_height))
                .min_by_key(|&(_, width, height)| (height, std::cmp::Reverse(width)))
                .unwrap()
        })
        .collect();
    let mut order: Vec<usize> = (0..boxed.len()).collect();
    order.sort_by_key(|&item| (std::cmp::Reverse(flat[item].2), std::cmp::Reverse(flat[item].1)));

    let mut classes: Vec<shelf::ShelfClass> = Vec::new();

    for (position, &item) in order.iter().enumerate() {
        let (_, width, height) = flat[item];

        match classes.last_mut() {
            Some(class) if class.width == width && class.height == height => class.count += 1,
            _ => {
                let bucket = match classes.last() {
                    Some(class) if class.height == height => class.bucket,
                    Some(class) => class.bucket + 1,
                    None => 0,
                };

                classes.push(shelf::ShelfClass {
                    width,
                    height,
                    count: 1,
                    item_base: position as u32,
                    bucket,
                });
            }
        }
    }

    let buckets = classes.last().map_or(0, |class| class.bucket + 1) as usize;

    if buckets > shelf::MAX_HEIGHTS {
        println!("  {buckets} box heights, more than the shader takes");

        return;
    }

    let orientations = choices
        .iter()
        .map(|choice| choice.shapes.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let slots = choices.len();
    let mut shapes: Vec<Option<&_native::pack::shape::Shape>> = Vec::with_capacity(slots * orientations);

    for choice in &choices {
        for index in 0..orientations {
            shapes.push(choice.shapes.get(index));
        }
    }

    let mut random = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;

        random
    };
    let mut orders: Vec<u32> = Vec::new();
    let mut plans = Vec::new();

    for candidate in 0..candidates {
        let mut steps: Vec<u32> = (0..slots as u32).collect();

        if candidate > 0 {
            for index in 0..steps.len() {
                let target = (index + (next() % 6) as usize).min(steps.len() - 1);
                steps.swap(index, target);
            }
        }

        orders.extend_from_slice(&steps);
        plans.push(scan::CandidatePlan {
            order_offset: candidate * slots as u32,
            entry_base: 0,
            low_x: limits.low_x,
            low_y: limits.low_y,
            high_x: limits.high_x,
            high_y: limits.high_y,
            ..scan::CandidatePlan::default()
        });
    }

    let offsets: Vec<u32> = (0..candidates as usize * shelf::MAX_HEIGHTS)
        .map(|index| if index < shelf::MAX_HEIGHTS { 0 } else { next() as u32 })
        .collect();
    let kernel = grid.kernel();
    let batch = shelf::ShelfBatch {
        classes: &classes,
        items: order.len() as u32,
        offsets: &offsets,
        kernel: &kernel,
        limits,
    };

    println!(
        "  complete        {} × {} cells, {slots} scanned islands × {orientations} orientations, {} boxes in {} sizes \
         and {buckets} heights, {candidates} candidates",
        grid.width,
        grid.height,
        order.len(),
        classes.len()
    );

    let outcome = device::with_device(|device| {
        let scan_pipeline = scan::pipeline(device)?;
        let shelf_pipeline = match shelf::pipeline(device) {
            Ok(pipeline) => pipeline,
            Err(error) => {
                scan_pipeline.destroy(device);

                return Err(error);
            }
        };
        let uploaded = scan::Shapes::upload(device, &shapes, orientations as u32)?;
        let mut arena = scan::Arena::open(device, candidates, slots as u32, orientations as u32, &base)?;

        scan::warm_up(device, &scan_pipeline, &uploaded, &arena)?;

        // The bench fails instead of holding the card.
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut scan_budget = scan::Budget::new(scan::SUBMIT_TARGET);
        let mut clocks = shelf::Clocks::new(scan::SUBMIT_TARGET, Some(Duration::from_millis(100)), Some(deadline));

        scan_budget.limit = Some(Duration::from_millis(100));
        scan_budget.deadline = Some(deadline);

        let mut batches = || -> Result<Vec<CandidateBatch>, String> {
            let mut placements = Vec::new();

            for round in 0..3 {
                let started = Instant::now();
                let states = scan::run(
                    device,
                    &scan_pipeline,
                    &uploaded,
                    &mut arena,
                    &orders,
                    &plans,
                    &mut scan_budget,
                )?;
                let scanned = started.elapsed().as_secs_f64() * 1000.0;
                let feasible = states
                    .iter()
                    .filter(|state| state.status == scan::STATUS_RUNNING)
                    .count();
                let started = Instant::now();

                placements = shelf::run(device, &shelf_pipeline, &arena, candidates, &batch, &mut clocks)?;

                let shelved = started.elapsed().as_secs_f64() * 1000.0;

                println!(
                    "  batch {round}         scan {scanned:.0} ms + shelves {shelved:.0} ms = {:.2} ms a candidate, \
                     {feasible} feasible; longest submit scan {:.1} ms, shelves {:.1} ms ({} submits)",
                    (scanned + shelved) / f64::from(candidates),
                    scan_budget.longest.as_secs_f64() * 1000.0,
                    clocks.bands.longest.max(clocks.sizes.longest).as_secs_f64() * 1000.0,
                    clocks.bands.submits + clocks.sizes.submits
                );
            }

            let items = order.len();

            (0..candidates as usize)
                .map(|candidate| {
                    let steps = arena.read_steps(device, candidate as u32)?;

                    Ok((
                        steps,
                        placements[candidate * items * 2..(candidate + 1) * items * 2].to_vec(),
                    ))
                })
                .collect()
        };

        let outcome = batches();

        arena.free(device);
        uploaded.free(device);
        shelf_pipeline.destroy(device);
        scan_pipeline.destroy(device);

        outcome
    });

    let results = match outcome {
        Ok(results) => results,
        Err(error) => {
            println!("  FAILED          {error}");

            return;
        }
    };

    // Every candidate replayed on the host: each island and box must be on free cells of the exact map.
    let mut invalid = 0;
    let mut unplaced = 0;
    let mut heights = Vec::new();

    for (candidate, (steps, placements)) in results.iter().enumerate() {
        let steps_order = &orders[candidate * slots..(candidate + 1) * slots];
        let mut atlas = base.clone();
        let mut top = 0;
        let mut valid = true;
        let mut fits = |atlas: &mut Atlas, shape: &_native::pack::shape::Shape, x: u32, y: u32| {
            let core = shape.core_mask();

            valid &= x + shape.core_width <= limits.high_x
                && y + shape.core_height <= limits.high_y
                && (0..shape.core_height).all(|row| {
                    (0..shape.core_width).all(|column| !core.get(column, row) || !atlas.get(x + column, y + row))
                });
            atlas.commit(shape, x, y);
            top = top.max(y + shape.core_height);
        };

        for (step, placed) in steps.iter().enumerate() {
            match shapes[steps_order[step] as usize * orientations + placed.orientation as usize] {
                Some(shape) if placed.x != NONE => fits(&mut atlas, shape, placed.x, placed.y),
                _ => unplaced += 1,
            }
        }

        for (position, &item) in order.iter().enumerate() {
            let (x, y) = (placements[position * 2], placements[position * 2 + 1]);

            if x == NONE {
                unplaced += 1;
                continue;
            }

            fits(&mut atlas, &boxed[item].shapes[flat[item].0], x, y);
        }

        if !valid {
            invalid += 1;
        }

        heights.push(top);
    }

    heights.sort();

    println!(
        "  result          {invalid} invalid candidates, {unplaced} unplaced; top row best {}, median {}, worst {}",
        heights[0],
        heights[heights.len() / 2],
        heights[heights.len() - 1]
    );

    let started = Instant::now();
    let mut atlas = base.clone();
    let mut placed = Vec::new();
    let fitted = fill::place(&mut atlas, &limits, &choices, &mut placed).is_ok()
        && fill::place(&mut atlas, &limits, &boxed, &mut placed).is_ok();
    let blocked = (0..atlas.height())
        .rev()
        .find(|&y| (0..atlas.width()).any(|x| atlas.get(x, y)))
        .map_or(0, |y| y + 1);
    let top = blocked.saturating_sub(grid.radius);

    println!(
        "  cpu             {:.1} ms for the same pack exactly on one core{}; top row {top}",
        started.elapsed().as_secs_f64() * 1000.0,
        if fitted { "" } else { " (failed)" }
    );
}

fn gpu_batches(
    set: &IslandSet,
    settings: &PackSettings,
    blueprint: &PackPlan,
    island_scales: &[f32],
    cells: u32,
    candidates: u32,
) {
    let grid = PackGrid::new(settings, cells);
    let footprints = tier::footprints(set, settings, island_scales, blueprint.order());
    let tiers = tier::assign(&footprints, settings, 1.0, set.islands.len());
    let mut choices = fill::choices(
        set,
        settings,
        &grid,
        &tiers.searched,
        island_scales,
        &tiers.shaped,
        true,
    );

    if std::env::var("SHAPED_TOO").is_ok() {
        choices.extend(
            fill::choices(set, settings, &grid, &tiers.filled, island_scales, &tiers.shaped, false)
                .into_iter()
                .filter(|choice| !choice.boxed),
        );
    }

    let orientations = choices
        .iter()
        .map(|choice| choice.shapes.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let slots = choices.len();
    let mut shapes: Vec<Option<&_native::pack::shape::Shape>> = Vec::with_capacity(slots * orientations);

    for choice in &choices {
        for index in 0..orientations {
            shapes.push(choice.shapes.get(index));
        }
    }

    let mut base = Atlas::new(&grid);
    fill::stamp_locked(&mut base, set, &grid, &blueprint.locked);

    let limits = grid.limits(1.0);
    let mut orders: Vec<u32> = Vec::new();
    let mut plans = Vec::new();
    let mut random = 0x2545_f491_4f6c_dd1du64;

    for candidate in 0..candidates {
        let mut order: Vec<u32> = (0..slots as u32).collect();

        if candidate > 0 {
            for index in 0..order.len() {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;

                let target = (index + (random % 6) as usize).min(order.len() - 1);
                order.swap(index, target);
            }
        }

        orders.extend_from_slice(&order);
        plans.push(scan::CandidatePlan {
            order_offset: candidate * slots as u32,
            entry_base: 0,
            low_x: limits.low_x,
            low_y: limits.low_y,
            high_x: limits.high_x,
            high_y: limits.high_y,
            ..scan::CandidatePlan::default()
        });
    }

    println!(
        "  gpu             {} × {} cells, {slots} islands × {orientations} orientations, {candidates} candidates",
        grid.width, grid.height
    );

    let outcome = device::with_device(|device| {
        let pipeline = scan::pipeline(device)?;
        let uploaded = scan::Shapes::upload(device, &shapes, orientations as u32)?;
        let mut arena = scan::Arena::open(device, candidates, slots as u32, orientations as u32, &base)?;

        scan::warm_up(device, &pipeline, &uploaded, &arena)?;

        // The bench fails instead of holding the card.
        let mut budget = scan::Budget::new(scan::SUBMIT_TARGET);
        budget.limit = Some(Duration::from_millis(100));
        budget.deadline = Some(Instant::now() + Duration::from_secs(60));

        let mut batches = || -> Result<(), String> {
            for batch in 0..3 {
                let started = Instant::now();
                let states = scan::run(device, &pipeline, &uploaded, &mut arena, &orders, &plans, &mut budget)?;
                let elapsed = started.elapsed().as_secs_f64() * 1000.0;
                let feasible = states
                    .iter()
                    .filter(|state| state.status == scan::STATUS_RUNNING)
                    .count();

                println!(
                    "  batch {batch}         {elapsed:.0} ms ({:.2} ms a candidate), {feasible} feasible, \
                     {} submits so far, longest {:.1} ms",
                    elapsed / candidates as f64,
                    budget.submits,
                    budget.longest.as_secs_f64() * 1000.0
                );
            }

            // The last batch, replayed on the host: every island must be on free cells,
            // and both of the card's maps must be the ones its placements build.
            let mut heights = Vec::new();
            let mut invalid = 0;
            // What the choice between orientations cost. Core cells barely change under rotation, so
            // the bounding box is the measure that shows an orientation blocking room it did not need.
            let mut chosen_by_orientation = vec![0u64; orientations];
            let mut tightest_by_orientation = vec![0u64; orientations];
            let mut excess_box = 0i64;
            let mut tightest_box_total = 0i64;

            for candidate in 0..candidates {
                let steps = arena.read_steps(device, candidate)?;
                let cells = arena.read_cells(device, candidate)?;
                let coarse_cells = arena.read_coarse_cells(device, candidate)?;
                let order = &orders[candidate as usize * slots..(candidate as usize + 1) * slots];
                let mut atlas = base.clone();
                let mut top = 0;
                let mut valid = true;

                for (step, placed) in steps.iter().enumerate() {
                    let shape = shapes[order[step] as usize * orientations + placed.orientation as usize]
                        .ok_or("a placement in an orientation the island lacks")?;
                    let core = shape.core_mask();

                    let box_of = |index: usize| {
                        shapes[order[step] as usize * orientations + index]
                            .map(|other| other.core_width as u64 * other.core_height as u64)
                    };
                    let tightest_index = (0..orientations)
                        .filter(|&index| box_of(index).is_some())
                        .min_by_key(|&index| box_of(index).expect("a shape"))
                        .unwrap_or(0);
                    let tightest_box = box_of(tightest_index).unwrap_or(1);

                    chosen_by_orientation[placed.orientation as usize] += 1;
                    tightest_by_orientation[tightest_index] += 1;
                    excess_box += shape.core_width as i64 * shape.core_height as i64 - tightest_box as i64;
                    tightest_box_total += tightest_box as i64;

                    valid &= (0..shape.core_height).all(|y| {
                        (0..shape.core_width).all(|x| !core.get(x, y) || !atlas.get(placed.x + x, placed.y + y))
                    });
                    atlas.commit(shape, placed.x, placed.y);
                    top = top.max(placed.y + shape.core_height);
                }

                valid &= cells == scan::column_map(&atlas);
                valid &= coarse_cells == scan::column_map(&atlas.coarsened(scan::COARSE));

                if !valid {
                    invalid += 1;
                }

                heights.push(top);
            }

            heights.sort();

            println!(
                "  valid           {}/{candidates}; box height best {}, median {}, worst {} cells",
                candidates - invalid,
                heights[0],
                heights[heights.len() / 2],
                heights[heights.len() - 1]
            );

            println!(
                "  orientation     chosen {chosen_by_orientation:?}, tightest would be {tightest_by_orientation:?}"
            );
            println!(
                "  box             {:.1}% more bounding box than the tightest orientation",
                excess_box as f64 / tightest_box_total.max(1) as f64 * 100.0
            );

            Ok(())
        };

        let outcome = batches();

        arena.free(device);
        uploaded.free(device);
        pipeline.destroy(device);

        outcome
    });

    if let Err(error) = outcome {
        println!("  FAILED          {error}");

        return;
    }

    let started = Instant::now();
    let mut atlas = base.clone();
    let mut placed = Vec::new();
    let _ = fill::place(&mut atlas, &limits, &choices, &mut placed);

    println!(
        "  cpu             {:.1} ms for one exact pack on one core",
        started.elapsed().as_secs_f64() * 1000.0
    );
}

fn main() {
    let options = options();

    let (mut meshes, mut settings) = match dump::read(Path::new(&options.path)) {
        Ok(read) => read,
        Err(error) => {
            eprintln!("could not read {}: {error}", options.path);
            std::process::exit(1);
        }
    };

    settings.search_seconds = options.search.unwrap_or(settings.search_seconds);
    settings.stall_seconds = options.stall.unwrap_or(settings.stall_seconds);
    settings.scale_mode = options.mode.unwrap_or(settings.scale_mode);

    if let Some(factor) = options.grid {
        settings.grid_factor = factor;
    }

    match options.rotation {
        Some(0) => settings.rotation_mode = ROTATION_NONE,
        Some(steps) => {
            settings.rotation_mode = ROTATION_STEPS;
            settings.rotation_steps = steps;
        }
        None => {}
    }

    if options.uv_scale != 1.0 {
        for mesh in &mut meshes {
            for uv in &mut mesh.corner_uvs {
                *uv = *uv * options.uv_scale;
            }
        }
    }

    let extracted = Instant::now();
    let set = extract(&meshes, settings.selected_faces_only);
    let extract_ms = extracted.elapsed().as_secs_f64() * 1000.0;
    let blueprint = plan::plan(&set, &settings);
    let (island_scales, _) = density::island_scales(&set, &settings, &blueprint.excluded);
    let mode = if settings.scale_mode == SCALE_TO_FIT {
        "scale to fit"
    } else {
        "preserve"
    };

    println!("{}", options.path);
    println!(
        "  sheet           {} × {}, padding {} px, border {} px, {mode}, rotation mode {} ({} steps), uv scale {}",
        settings.resolution_x,
        settings.resolution_y,
        settings.padding_texels,
        settings.border_texels,
        settings.rotation_mode,
        settings.rotation_steps,
        options.uv_scale
    );
    println!(
        "  islands         {} ({} placed, {} locked, {} stacked), {} triangles, extracted in {extract_ms:.1} ms",
        set.islands.len(),
        blueprint.order().len(),
        blueprint.locked_count,
        blueprint.stacked_count,
        set.triangles.len()
    );

    if options.input || options.cpu || settings.scale_mode == SCALE_PRESERVE {
        report_tiers(&set, &settings, &blueprint, &island_scales, 1.0);
    }

    if options.input {
        report_gaps(&set, &settings, &set.uvs, &blueprint);

        return;
    }

    if let Some(candidates) = options.shelves {
        gpu_shelves(&set, &settings, &blueprint, &island_scales, options.cells, candidates);

        return;
    }

    if let Some(candidates) = options.gpu {
        gpu_batches(&set, &settings, &blueprint, &island_scales, options.cells, candidates);

        return;
    }

    if options.cpu {
        if let Some(uvs) = cpu_pack(&set, &settings, &blueprint, &island_scales, options.cells) {
            println!(
                "  result          tightness {:.4}",
                tightness(&set, &settings, &uvs, &blueprint)
            );
            report_gaps(&set, &settings, &uvs, &blueprint);
        }

        return;
    }

    println!(
        "  budget          search {} s, stall {} s",
        settings.search_seconds, settings.stall_seconds
    );

    let state = SearchState::default();
    let started = Instant::now();
    let outcome = search::run(&set, &settings, &state);
    let duration = started.elapsed().as_secs_f64();

    let outcome = match outcome {
        Ok(outcome) => outcome,
        Err(error) => {
            println!(
                "  FAILED          {} (island {:?}) {:?}",
                error.code(),
                error.island(),
                error.detail()
            );
            std::process::exit(1);
        }
    };

    let Some(improvement) = state.take() else {
        println!("  FAILED          the search published nothing");
        std::process::exit(1);
    };

    println!(
        "  search          {:.2} s, {} packs ({:.0}/s), best at {:.0} ms, {} improvements",
        duration,
        outcome.packs_tried,
        outcome.packs_tried as f64 / duration,
        outcome.time_to_best_ms,
        state.improvements.load(std::sync::atomic::Ordering::Relaxed)
    );

    if settings.scale_mode == SCALE_TO_FIT {
        report_tiers(&set, &settings, &blueprint, &island_scales, improvement.scale as f64);
    }

    let uvs: Vec<Vec2> = improvement
        .uvs
        .iter()
        .flat_map(|flat| flat.as_chunks::<2>().0.iter().map(|pair| Vec2::new(pair[0], pair[1])))
        .collect();

    println!(
        "  result          scale {:.4}, fill {:.1}%, tightness {:.4}, density mean {:.1} px/m",
        improvement.scale,
        improvement.fill * 100.0,
        tightness(&set, &settings, &uvs, &blueprint),
        improvement.density.mean
    );

    if let Some(failure) = &improvement.settle_failure {
        println!("  settle failed   {failure}");
    }

    report_gaps(&set, &settings, &uvs, &blueprint);
}
