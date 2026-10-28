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

use std::time::{Duration, Instant};

use crate::gpu::device::Device;
use crate::gpu::shaders;
use crate::gpu::vulkan::WORKGROUP;
use crate::gpu::vulkan::pack::scan::{Arena, Budget};
use crate::gpu::vulkan::pack::{WORD_BYTES, barrier, read_back};
use crate::gpu::vulkan::pipelines::{Binding, Compute};
use crate::pack::grid::Limits;

const MODE_COUNT: u32 = 0;
const MODE_FIRST: u32 = 1;
const MODE_WRITE: u32 = 2;
const MODE_CAPACITY: u32 = 3;
const MODE_PLACE: u32 = 4;
const MODE_ROOM: u32 = 5;
const MODE_COMMIT: u32 = 6;

// The shader's `MAX_HEIGHTS`, and how many intervals a candidate may have at one height.
pub const MAX_HEIGHTS: usize = 32;
pub const MAX_INTERVALS: u32 = 8192;

// Each candidate's intervals are followed by this many slots of its own, as in `pack_shelf.slang`.
pub const SLOTS_PAST_INTERVALS: u32 = 3;

// An `Interval` in `pack_shelf.slang` is four `uint`s.
const INTERVAL_BYTES: u64 = 4 * WORD_BYTES;

// A placement is a `uint` for each of its two coordinates.
const PLACEMENT_WORDS: usize = 2;

// `MODE_COUNT` and `MODE_WRITE` each run a thread for every row.
const PER_ROW_PASSES: f64 = 2.0;

// A commit is priced as reaching this many bands past the ones its box covers.
const REACH_MARGIN: f64 = 3.0;

// A size is priced at one unit, plus one for each this many boxes.
const BOXES_PER_UNIT: f64 = 256.0;

const SHELF_BINDINGS: [Binding; 7] = [Binding::Storage; 7];

// What `bytes_per_candidate` allows for each item.
const ESTIMATED_ITEM_BYTES: u64 = 16;

// The memory one candidate's shelves take: its intervals and their totals, its bands, and its items.
pub fn bytes_per_candidate(height: u32, items: usize) -> u64 {
    u64::from(MAX_INTERVALS + SLOTS_PAST_INTERVALS) * (INTERVAL_BYTES + WORD_BYTES)
        + u64::from(height + 1) * WORD_BYTES
        + items as u64 * ESTIMATED_ITEM_BYTES
}

#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ShelfSettings {
    mode: u32,
    candidate_first: u32,
    candidate_end: u32,
    width: u32,
    height: u32,
    words_per_row: u32,
    low_x: u32,
    low_y: u32,
    high_x: u32,
    high_y: u32,
    box_width: u32,
    box_height: u32,
    count: u32,
    item_base: u32,
    items: u32,
    radius: u32,
    gap: u32,
    bucket: u32,
    max_intervals: u32,
    narrowest: u32,
}

pub fn pipeline(device: &Device) -> Result<Compute, String> {
    Compute::new(
        device,
        shaders::PACK_SHELF,
        &SHELF_BINDINGS,
        size_of::<ShelfSettings>() as u32,
    )
}

// Boxes of one size: `count` of them, whose placements start at `item_base`. Classes
// come tallest first and, within a height, widest first; `bucket` numbers the heights.
#[derive(Clone, Copy, Debug)]
pub struct ShelfClass {
    pub width: u32,
    pub height: u32,
    pub count: u32,
    pub item_base: u32,
    pub bucket: u32,
}

pub struct ShelfBatch<'a> {
    pub classes: &'a [ShelfClass],
    pub items: u32,
    // `candidates × MAX_HEIGHTS` band phases.
    pub offsets: &'a [u32],
    pub kernel: &'a [u32],
    pub limits: Limits,
}

// The shelves' two submit budgets: one for the passes over rows, priced
// in words read, and one for the passes per box size, priced in sizes.
pub struct Clocks {
    pub bands: Budget,
    pub sizes: Budget,
}

impl Clocks {
    pub fn new(target: Duration, limit: Option<Duration>, deadline: Option<Instant>) -> Clocks {
        let mut clocks = Clocks {
            bands: Budget::new(target),
            sizes: Budget::new(target),
        };

        for budget in [&mut clocks.bands, &mut clocks.sizes] {
            budget.limit = limit;
            budget.deadline = deadline;
        }

        clocks
    }
}

fn groups(invocations: u64) -> u32 {
    invocations.div_ceil(u64::from(WORKGROUP)).max(1) as u32
}

// Fills the boxes into the first `candidates` maps of `arena`, and returns each candidate's x and y per box.
pub fn run(
    device: &mut Device,
    pipeline: &Compute,
    arena: &Arena,
    candidates: u32,
    batch: &ShelfBatch,
    clocks: &mut Clocks,
) -> Result<Vec<u32>, String> {
    if candidates == 0 || candidates > arena.capacity || batch.offsets.len() < candidates as usize * MAX_HEIGHTS {
        return Err("a shelf batch does not match its arena".to_string());
    }

    let (width, height) = (arena.width, arena.height);
    let words_per_row = width.div_ceil(u32::BITS);
    let usage = ash::vk::BufferUsageFlags::STORAGE_BUFFER;
    let count = u64::from(arena.capacity);
    let mut buffers = vec![device.upload(
        "shelf-offsets",
        bytemuck::cast_slice(&batch.offsets[..candidates as usize * MAX_HEIGHTS]),
        usage,
    )?];
    let made = device
        .upload("shelf-kernel", bytemuck::cast_slice(batch.kernel), usage)
        .and_then(|kernel| {
            buffers.push(kernel);

            device.storage(&[
                (
                    "shelf-intervals",
                    count * u64::from(MAX_INTERVALS + SLOTS_PAST_INTERVALS) * INTERVAL_BYTES,
                ),
                ("shelf-bands", count * u64::from(height + 1) * WORD_BYTES),
                (
                    "shelf-totals",
                    count * u64::from(MAX_INTERVALS + SLOTS_PAST_INTERVALS) * WORD_BYTES,
                ),
                (
                    "shelf-placements",
                    count * u64::from(batch.items.max(1)) * PLACEMENT_WORDS as u64 * WORD_BYTES,
                ),
            ])
        });
    let made = match made {
        Ok(made) => made,
        Err(error) => {
            for buffer in buffers {
                device.free(buffer);
            }

            return Err(error);
        }
    };

    buffers.extend(made);

    let [offsets, kernel, intervals, bands, totals, placements] = buffers.as_slice() else {
        unreachable!("two uploads and four buffers were asked for");
    };
    let bindings = [offsets, kernel, arena.row_bits(), intervals, bands, totals, placements];

    for (binding, buffer) in bindings.into_iter().enumerate() {
        pipeline.bind_storage(device, binding as u32, buffer);
    }

    let template = ShelfSettings {
        width,
        height,
        words_per_row,
        low_x: batch.limits.low_x,
        low_y: batch.limits.low_y,
        high_x: batch.limits.high_x,
        high_y: batch.limits.high_y,
        items: batch.items,
        radius: batch.kernel.len() as u32 - 1,
        gap: batch.kernel[0],
        max_intervals: MAX_INTERVALS,
        ..ShelfSettings::default()
    };

    let submit = |device: &mut Device, items: &[(ShelfSettings, u64)], units: f64, budget: &mut Budget| {
        let started = Instant::now();

        device.submit(|inner, command| {
            for (settings, threads) in items {
                pipeline.dispatch(device, command, bytemuck::bytes_of(settings), groups(*threads));
                barrier(inner, command);
            }
        })?;

        budget.learn(units, started.elapsed())
    };

    // Passes over rows run candidates in ranges priced by the words they read. A size's
    // passes are limited by how many intervals one candidate reads, not by how many
    // candidates there are, so every candidate runs at once, and the sizes are split instead.
    let rows = |device: &mut Device, level: ShelfSettings, modes: &[(u32, bool)], price: f64, budget: &mut Budget| {
        let mut first = 0;

        while first < candidates {
            // Before the budget is calibrated, a range is one candidate,
            // so the first measurement comes from a short submit.
            let range = ((budget.allowance(1.0) / price) as u32).clamp(1, candidates - first);
            let ranged = ShelfSettings {
                candidate_first: first,
                candidate_end: first + range,
                ..level
            };
            let items: Vec<(ShelfSettings, u64)> = modes
                .iter()
                .map(|&(mode, per_row)| {
                    let threads = u64::from(range) * if per_row { u64::from(height) } else { 1 };

                    (ShelfSettings { mode, ..ranged }, threads)
                })
                .collect();

            submit(device, &items, f64::from(range) * price, budget)?;
            first += range;
        }

        Ok::<(), String>(())
    };

    let outcome = (|| -> Result<(), String> {
        let mut index = 0;

        while index < batch.classes.len() {
            let bucket = batch.classes[index].bucket;
            let end = index
                + batch.classes[index..]
                    .iter()
                    .take_while(|class| class.bucket == bucket)
                    .count();
            let classes = &batch.classes[index..end];
            let box_height = classes[0].height;
            let level = ShelfSettings {
                candidate_end: candidates,
                bucket,
                box_height,
                box_width: classes[0].width,
                narrowest: classes.iter().map(|class| class.width).min().unwrap_or(0),
                ..template
            };
            let words = f64::from(words_per_row);
            let pitch = f64::from(box_height + template.radius);
            let bands = f64::from(height) / pitch + 1.0;
            let reach = f64::from(2 * template.radius + box_height) / pitch + REACH_MARGIN;

            rows(
                device,
                level,
                &[(MODE_COUNT, true), (MODE_FIRST, false), (MODE_WRITE, true)],
                PER_ROW_PASSES * bands * words * f64::from(box_height) + f64::from(height),
                &mut clocks.bands,
            )?;

            let mut next = 0;

            while next < classes.len() {
                let allowed = clocks.sizes.allowance(1.0);
                let mut last = next;
                let mut units = 0.0;

                // A size costs about as much as reading the live intervals, whatever its box count.
                let price = |class: &ShelfClass| 1.0 + f64::from(class.count) / BOXES_PER_UNIT;

                while last < classes.len() && (last == next || units + price(&classes[last]) <= allowed) {
                    units += price(&classes[last]);
                    last += 1;

                    if allowed == 0.0 {
                        break;
                    }
                }

                let mut items = Vec::new();

                for class in &classes[next..last] {
                    let sized = ShelfSettings {
                        box_width: class.width,
                        count: class.count,
                        item_base: class.item_base,
                        ..level
                    };
                    let all = u64::from(candidates);

                    items.push((
                        ShelfSettings {
                            mode: MODE_CAPACITY,
                            ..sized
                        },
                        all,
                    ));
                    items.push((
                        ShelfSettings {
                            mode: MODE_PLACE,
                            ..sized
                        },
                        all * u64::from(class.count),
                    ));
                    items.push((
                        ShelfSettings {
                            mode: MODE_ROOM,
                            ..sized
                        },
                        all,
                    ));
                }

                submit(device, &items, units, &mut clocks.sizes)?;
                next = last;
            }

            rows(
                device,
                level,
                &[(MODE_COMMIT, true)],
                f64::from(height) * (words * reach + 1.0),
                &mut clocks.bands,
            )?;
            index = end;
        }

        Ok(())
    })();

    let result = outcome.and_then(|()| {
        read_back(
            device,
            placements,
            0,
            candidates as usize * batch.items as usize * PLACEMENT_WORDS,
        )
    });

    for buffer in buffers {
        device.free(buffer);
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::reflect::{self, Reflection};

    #[test]
    fn the_shelf_shader_agrees_with_its_pipeline() {
        let shader = Reflection::of(shaders::PACK_SHELF);

        assert_eq!(shader.push_constant_bytes, size_of::<ShelfSettings>());
        assert_eq!(shader.bindings, SHELF_BINDINGS);

        for (name, value) in [
            ("MODE_COUNT", MODE_COUNT),
            ("MODE_FIRST", MODE_FIRST),
            ("MODE_WRITE", MODE_WRITE),
            ("MODE_CAPACITY", MODE_CAPACITY),
            ("MODE_PLACE", MODE_PLACE),
            ("MODE_ROOM", MODE_ROOM),
            ("MODE_COMMIT", MODE_COMMIT),
            ("MAX_HEIGHTS", MAX_HEIGHTS as u32),
            ("SLOTS_PAST_INTERVALS", SLOTS_PAST_INTERVALS),
            ("PLACEMENT_WORDS", PLACEMENT_WORDS as u32),
        ] {
            assert_eq!(reflect::constant("pack_shelf.slang", name), f64::from(value), "{name}");
        }
    }

    #[test]
    fn the_settings_are_what_the_shader_declares() {
        assert_eq!(size_of::<ShelfSettings>(), 80);
    }
}
