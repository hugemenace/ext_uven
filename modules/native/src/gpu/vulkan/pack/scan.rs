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

use ash::vk;
use gpu_allocator::MemoryLocation;

use crate::gpu::alloc::Buffer;
use crate::gpu::device::Device;
use crate::gpu::shaders;
use crate::gpu::vulkan::WORKGROUP;
use crate::gpu::vulkan::pack::{NONE, WORD_BYTES, barrier, read_back};
use crate::gpu::vulkan::pipelines::{Binding, Compute};
use crate::pack::atlas::Atlas;
use crate::pack::shape::Shape;
use crate::timing;

const MODE_INIT: u32 = 0;
const MODE_PRUNE: u32 = 1;
const MODE_FLOOR: u32 = 2;
const MODE_SEARCH: u32 = 3;
const MODE_CHECK: u32 = 4;
const MODE_PICK: u32 = 5;
const MODE_COMMIT: u32 = 6;
const MODE_ROWS: u32 = 7;
const MODE_REDUCE: u32 = 8;
const MODE_HANDOFF: u32 = 9;
const MODE_COARSE_COMMIT: u32 = 10;
const MODE_COARSE_ROWS: u32 = 11;

// The shader's `COARSE`: each step first searches a map this many times coarser, then
// searches the fine map only within `LOCAL_SPAN` columns of the coarse result, in its
// orientation and no higher. The coarse windows start lower, because they are in coarse rows.
pub const COARSE: u32 = 4;
const LOCAL_SPAN: u32 = 129;
const COARSE_FIRST_WINDOW: u32 = 16;

const ROUTE_LOCAL: u32 = 0;
const ROUTE_FALLBACK: u32 = 1;
const ROUTE_ANY: u32 = 2;

// The first search window's height, in rows above the floor. Each later window doubles,
// so no column climbs much past the result, and a step still ends after a few windows.
const FIRST_WINDOW: u32 = 32;

pub const STATUS_RUNNING: u32 = 0;
pub const STATUS_FAILED: u32 = 1;

// The shader's `SEARCH_CHUNK` and `PRUNE_BLOCK`.
const SEARCH_CHUNK: u32 = 16;
const PRUNE_BLOCK: u32 = 32;

const BLOCKED: u8 = 0x80;
const CAPPED: u32 = 127;

// A cell is one byte, so a `uint` word holds four, as in `pack_scan.slang`.
const CELLS_PER_WORD: u32 = size_of::<u32>() as u32;

const SCAN_BINDINGS: [Binding; 12] = [Binding::Storage; 12];

// A dilated run in the shape words is its start and length, as `pack_scan.slang` reads it.
const DILATED_RUN_WORDS: u32 = 2;

// The time one submit aims for. A dispatch aims for half of it.
pub const SUBMIT_TARGET: Duration = Duration::from_millis(30);

// A submit may do at most this many times the work of the one before it.
const GROWTH_LIMIT: f64 = 2.0;

// A new batch starts at this fraction of the last batch's work.
const RESTART_SHARE: f64 = 0.125;

// A lower measured price moves the learned price this far towards it.
const PRICE_LEARNING: f64 = 0.3;

// The smallest price a unit of work is given, in nanoseconds.
const MINIMUM_PRICE: f64 = 1e-3;

// The prunes, the pick and the commits cost about this many of the island's rows and columns each.
const OVERHEAD_ROWS: f64 = 4.0;

#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct ShapeEntry {
    pub valid: u32,
    pub core_width: u32,
    pub core_height: u32,
    pub radius: u32,
    pub runs: u32,
    pub run_count: u32,
    pub dilated_columns: u32,
    pub dilated_width: u32,
    pub cells: u32,
    pub rows: u32,
    pub row_count: u32,
    pub longest: u32,
    pub dilated_rows: u32,
    pub dilated_height: u32,
    pub pad0: u32,
    pub pad1: u32,
}

// A candidate: where its island order starts, which scale block it reads, and its region's limits.
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct CandidatePlan {
    pub order_offset: u32,
    pub entry_base: u32,
    pub low_x: u32,
    pub low_y: u32,
    pub high_x: u32,
    pub high_y: u32,
    pub pad0: u32,
    pub pad1: u32,
}

#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct CandidateState {
    pub status: u32,
    pub failed_step: u32,
    pub placing: u32,
    pub x: u32,
    pub y: u32,
    pub orientation: u32,
    pub placed: u32,
    pub floor: u32,
    pub box_min_x: u32,
    pub box_min_y: u32,
    pub box_max_x: u32,
    pub box_max_y: u32,
    pub route: u32,
    pub cap: u32,
    pub center: u32,
    pub only: u32,
}

#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ScanSettings {
    mode: u32,
    candidate_first: u32,
    candidate_end: u32,
    orientations: u32,
    step: u32,
    step_count: u32,
    width: u32,
    height: u32,
    column_cells: u32,
    dilated_width: u32,
    dilated_height: u32,
    words_per_row: u32,
    window: u32,
    window_previous: u32,
    capacity: u32,
    span: u32,
    route: u32,
    cells_offset: u32,
    rows_offset: u32,
    bits_offset: u32,
    lows_offset: u32,
    results_offset: u32,
    base_offset: u32,
    entry_offset: u32,
}

// One placed island as the shader recorded it: the orientation index and the core's cell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct Step {
    pub orientation: u32,
    pub x: u32,
    pub y: u32,
}

pub fn pipeline(device: &Device) -> Result<Compute, String> {
    Compute::new(
        device,
        shaders::PACK_SCAN,
        &SCAN_BINDINGS,
        size_of::<ScanSettings>() as u32,
    )
}

// A mask's column runs as (column, bottom, length), bottom-up within each column.
fn column_runs(width: u32, height: u32, get: impl Fn(u32, u32) -> bool) -> Vec<Vec<(u32, u32)>> {
    (0..width)
        .map(|x| {
            let mut runs = Vec::new();
            let mut y = 0;

            while y < height {
                if !get(x, y) {
                    y += 1;
                    continue;
                }

                let bottom = y;

                while y < height && get(x, y) {
                    y += 1;
                }

                runs.push((bottom, y - bottom));
            }

            runs
        })
        .collect()
}

fn dilated_mask(shape: &Shape) -> Vec<bool> {
    let width = shape.dilated_width();
    let mut mask = vec![false; (width * shape.dilated_height()) as usize];

    for row in 0..shape.dilated_height() {
        for run in shape.dilated_row(row) {
            for x in run.start..run.start + run.length {
                mask[(row * width + x) as usize] = true;
            }
        }
    }

    mask
}

// Every shape a batch can place, laid out `[block][slot][orientation]` so a candidate's
// scale block is one offset and an island's orientations are the next few entries.
pub struct Shapes {
    entries: Buffer,
    words: Buffer,
    // The fine entries, then the same layout again for the coarse shapes.
    pub table: Vec<ShapeEntry>,
    pub coarse_offset: u32,
    pub orientations: u32,
    pub dilated_width: u32,
    pub dilated_height: u32,
}

impl Shapes {
    // `shapes` holds `orientations` entries for each slot of each block; `None` is an orientation that island lacks.
    pub fn upload(device: &mut Device, shapes: &[Option<&Shape>], orientations: u32) -> Result<Shapes, String> {
        let mut table = Vec::with_capacity(shapes.len() * 2);
        let mut words: Vec<u32> = Vec::new();
        let mut dilated_width = 1;
        let mut dilated_height = 1;
        let coarse: Vec<Option<Shape>> = shapes
            .iter()
            .map(|shape| shape.map(|shape| shape.coarsened(COARSE)))
            .collect();

        for (index, shape) in shapes
            .iter()
            .copied()
            .chain(coarse.iter().map(Option::as_ref))
            .enumerate()
        {
            let Some(shape) = shape else {
                table.push(ShapeEntry::default());
                continue;
            };

            let core = shape.core_mask();
            let mut runs: Vec<(u32, u32, u32)> =
                column_runs(shape.core_width, shape.core_height, |x, y| core.get(x, y))
                    .into_iter()
                    .enumerate()
                    .flat_map(|(column, runs)| {
                        runs.into_iter()
                            .map(move |(bottom, length)| (column as u32, bottom, length))
                    })
                    .collect();

            runs.sort_by(|left, right| {
                right
                    .2
                    .cmp(&left.2)
                    .then(left.0.cmp(&right.0))
                    .then(left.1.cmp(&right.1))
            });

            let mut entry = ShapeEntry {
                valid: 1,
                core_width: shape.core_width,
                core_height: shape.core_height,
                radius: shape.radius,
                cells: shape.cells.min(u32::MAX as u64) as u32,
                runs: words.len() as u32,
                run_count: runs.len() as u32,
                dilated_width: shape.dilated_width(),
                ..ShapeEntry::default()
            };

            words.extend(
                runs.iter()
                    .flat_map(|&(column, bottom, length)| [column, bottom, length]),
            );

            entry.rows = words.len() as u32;
            entry.row_count = shape.order.len() as u32;
            words.extend_from_slice(&shape.order);

            entry.longest = words.len() as u32;
            words.extend_from_slice(&shape.longest);

            let dilated = dilated_mask(shape);
            let width = shape.dilated_width();
            let columns = column_runs(width, shape.dilated_height(), |x, y| dilated[(y * width + x) as usize]);

            entry.dilated_columns = words.len() as u32;

            let mut offset = entry.dilated_columns + columns.len() as u32 + 1;

            for column in &columns {
                words.push(offset);
                offset += column.len() as u32 * DILATED_RUN_WORDS;
            }

            words.push(offset);
            words.extend(columns.iter().flatten().flat_map(|&(bottom, length)| [bottom, length]));

            entry.dilated_height = shape.dilated_height();
            entry.dilated_rows = words.len() as u32;

            let runs_start = entry.dilated_rows + shape.dilated_rows.len() as u32;

            words.extend(
                shape
                    .dilated_rows
                    .iter()
                    .map(|&row| runs_start + row * DILATED_RUN_WORDS),
            );
            words.extend(shape.dilated_runs.iter().flat_map(|run| [run.start, run.length]));

            if index < shapes.len() {
                dilated_width = dilated_width.max(width);
                dilated_height = dilated_height.max(shape.dilated_height());
            }

            table.push(entry);
        }

        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let entries = device.upload("pack-shapes", bytemuck::cast_slice(&table), usage)?;
        let words = match device.upload("pack-shape-words", bytemuck::cast_slice(&words), usage) {
            Ok(words) => words,
            Err(error) => {
                device.free(entries);

                return Err(error);
            }
        };

        let coarse_offset = shapes.len() as u32;

        Ok(Shapes {
            entries,
            words,
            table,
            coarse_offset,
            orientations,
            dilated_width,
            dilated_height,
        })
    }

    pub fn free(self, device: &mut Device) {
        device.free(self.words);
        device.free(self.entries);
    }
}

fn search_chunks(width: u32) -> u64 {
    u64::from(width.div_ceil(SEARCH_CHUNK))
}

fn low_slots(height: u32) -> u64 {
    u64::from(height.div_ceil(PRUNE_BLOCK)) + 1
}

fn column_cells(height: u32) -> u32 {
    height.next_multiple_of(CELLS_PER_WORD)
}

// A blocked map as the shader's run lengths: one byte a cell, a column stride per column.
// The words the base buffer holds are these followed by the rows' longest free runs.
pub fn column_map(atlas: &Atlas) -> Vec<u32> {
    let width = atlas.width();
    let height = atlas.height();
    let stride = column_cells(height) as usize;
    let mut bytes = vec![0u8; width as usize * stride];

    for x in 0..width {
        let column = &mut bytes[x as usize * stride..x as usize * stride + height as usize];
        let mut free_count = 0u32;
        let mut blocked_count = 0u32;

        for y in (0..height).rev() {
            if atlas.get(x, y) {
                blocked_count = (blocked_count + 1).min(CAPPED);
                free_count = 0;
                column[y as usize] = BLOCKED | blocked_count as u8;
            } else {
                free_count = (free_count + 1).min(CAPPED);
                blocked_count = 0;
                column[y as usize] = free_count as u8;
            }
        }
    }

    bytes
        .as_chunks::<{ CELLS_PER_WORD as usize }>()
        .0
        .iter()
        .map(|&chunk| u32::from_le_bytes(chunk))
        .collect()
}

// A population's maps, for one grid and one step count. Reused across batches: a batch
// changes only the orders and the plans, which are host-visible and rewritten in place.
pub struct Arena {
    cells: Buffer,
    results: Buffer,
    row_free: Buffer,
    lows: Buffer,
    row_bits: Buffer,
    states: Buffer,
    placements: Buffer,
    orders: Buffer,
    plans: Buffer,
    base: Buffer,
    pub capacity: u32,
    pub steps: u32,
    pub orientations: u32,
    pub width: u32,
    pub height: u32,
    pub coarse_width: u32,
    pub coarse_height: u32,
    // Where the coarse map starts in the base buffer.
    base_offset: u32,
}

impl Arena {
    fn level_bytes(width: u32, height: u32, orientations: u32) -> u64 {
        u64::from(width) * u64::from(column_cells(height))
            + u64::from(orientations) * (u64::from(width) + search_chunks(width) + low_slots(height)) * WORD_BYTES
            + u64::from(height) * WORD_BYTES
            + u64::from(width.div_ceil(u32::BITS)) * u64::from(height) * WORD_BYTES
    }

    pub fn bytes_per_candidate(width: u32, height: u32, orientations: u32, steps: u32) -> u64 {
        Arena::level_bytes(width, height, orientations)
            + Arena::level_bytes(width / COARSE, height / COARSE, orientations)
            + size_of::<CandidateState>() as u64
            + u64::from(steps) * (size_of::<Step>() as u64 + WORD_BYTES)
            + size_of::<CandidatePlan>() as u64
    }

    // `base` is the blocked map every candidate starts from — the pinned islands, or nothing.
    pub fn open(
        device: &mut Device,
        capacity: u32,
        steps: u32,
        orientations: u32,
        base: &Atlas,
    ) -> Result<Arena, String> {
        let width = base.width();
        let height = base.height();

        if width < COARSE || height < COARSE {
            return Err(format!(
                "a pack grid of {width} × {height} is smaller than one coarse cell"
            ));
        }

        let coarse = base.coarsened(COARSE);
        let (coarse_width, coarse_height) = (coarse.width(), coarse.height());
        let count = u64::from(capacity);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let mut map = column_map(base);
        map.extend_from_slice(base.free_runs());
        map.extend_from_slice(&base.to_words());

        let base_offset = map.len() as u32;

        map.extend(column_map(&coarse));
        map.extend_from_slice(coarse.free_runs());
        map.extend_from_slice(&coarse.to_words());

        let base_buffer = device.upload("pack-base", bytemuck::cast_slice(&map), usage)?;

        let levels = [(width, height), (coarse_width, coarse_height)];
        let sum =
            |size: &dyn Fn(u32, u32) -> u64| -> u64 { levels.iter().map(|&(width, height)| size(width, height)).sum() };
        let made = device.storage(&[
            (
                "pack-cells",
                count * sum(&|width, height| u64::from(width) * u64::from(column_cells(height))),
            ),
            (
                "pack-results",
                count * u64::from(orientations) * sum(&|width, _| u64::from(width) + search_chunks(width)) * WORD_BYTES,
            ),
            (
                "pack-row-free",
                count * sum(&|_, height| u64::from(height)) * WORD_BYTES,
            ),
            (
                "pack-lows",
                count * u64::from(orientations) * sum(&|_, height| low_slots(height)) * WORD_BYTES,
            ),
            (
                "pack-row-bits",
                count * sum(&|width, height| u64::from(width.div_ceil(u32::BITS)) * u64::from(height)) * WORD_BYTES,
            ),
            ("pack-states", count * size_of::<CandidateState>() as u64),
            (
                "pack-placements",
                count * u64::from(steps.max(1)) * size_of::<Step>() as u64,
            ),
        ]);
        let mut made = match made {
            Ok(made) => made,
            Err(error) => {
                device.free(base_buffer);

                return Err(error);
            }
        };

        let placements = made.pop().expect("seven buffers were asked for");
        let states = made.pop().expect("seven buffers were asked for");
        let row_bits = made.pop().expect("seven buffers were asked for");
        let lows = made.pop().expect("seven buffers were asked for");
        let row_free = made.pop().expect("seven buffers were asked for");
        let results = made.pop().expect("seven buffers were asked for");
        let cells = made.pop().expect("seven buffers were asked for");
        let release = |device: &mut Device, buffers: [Buffer; 8]| {
            for buffer in buffers {
                device.free(buffer);
            }
        };

        let orders = match device.buffer(
            "pack-orders",
            count * u64::from(steps.max(1)) * WORD_BYTES,
            usage,
            MemoryLocation::CpuToGpu,
        ) {
            Ok(orders) => orders,
            Err(error) => {
                release(
                    device,
                    [
                        placements,
                        states,
                        row_bits,
                        lows,
                        row_free,
                        results,
                        cells,
                        base_buffer,
                    ],
                );

                return Err(error);
            }
        };

        let plans = match device.buffer(
            "pack-plans",
            count * size_of::<CandidatePlan>() as u64,
            usage,
            MemoryLocation::CpuToGpu,
        ) {
            Ok(plans) => plans,
            Err(error) => {
                release(
                    device,
                    [
                        placements,
                        states,
                        row_bits,
                        lows,
                        row_free,
                        results,
                        cells,
                        base_buffer,
                    ],
                );
                device.free(orders);

                return Err(error);
            }
        };

        Ok(Arena {
            cells,
            results,
            row_free,
            lows,
            row_bits,
            states,
            placements,
            orders,
            plans,
            base: base_buffer,
            capacity,
            steps,
            orientations,
            width,
            height,
            coarse_width,
            coarse_height,
            base_offset,
        })
    }

    // The two maps' settings: where each starts in every buffer and how big it is.
    fn level(&self, orientations: u32, coarse: bool) -> ScanSettings {
        let capacity = self.capacity;
        let fine = ScanSettings {
            width: self.width,
            height: self.height,
            column_cells: column_cells(self.height),
            words_per_row: self.width.div_ceil(u32::BITS),
            capacity,
            route: ROUTE_ANY,
            ..ScanSettings::default()
        };

        if !coarse {
            return fine;
        }

        ScanSettings {
            width: self.coarse_width,
            height: self.coarse_height,
            column_cells: column_cells(self.coarse_height),
            words_per_row: self.coarse_width.div_ceil(u32::BITS),
            capacity,
            route: NONE,
            cells_offset: capacity * self.width * column_cells(self.height),
            rows_offset: capacity * self.height,
            bits_offset: capacity * self.width.div_ceil(u32::BITS) * self.height,
            lows_offset: capacity * orientations * low_slots(self.height) as u32,
            results_offset: capacity * orientations * (self.width + search_chunks(self.width) as u32),
            base_offset: self.base_offset,
            ..ScanSettings::default()
        }
    }

    pub fn free(self, device: &mut Device) {
        for buffer in [
            self.plans,
            self.orders,
            self.placements,
            self.states,
            self.row_bits,
            self.lows,
            self.row_free,
            self.results,
            self.cells,
            self.base,
        ] {
            device.free(buffer);
        }
    }

    // The fine map's row bits, which the shelves carry on from (`shelf.rs`).
    pub(super) fn row_bits(&self) -> &Buffer {
        &self.row_bits
    }

    pub fn read_steps(&self, device: &mut Device, candidate: u32) -> Result<Vec<Step>, String> {
        let stride = u64::from(self.steps) * size_of::<Step>() as u64;

        read_back(
            device,
            &self.placements,
            u64::from(candidate) * stride,
            self.steps as usize,
        )
    }

    // One candidate's map in the shader's own bytes, for tests.
    pub fn read_cells(&self, device: &mut Device, candidate: u32) -> Result<Vec<u32>, String> {
        let words = u64::from(self.width) * u64::from(column_cells(self.height)) / u64::from(CELLS_PER_WORD);

        read_back(
            device,
            &self.cells,
            u64::from(candidate) * words * WORD_BYTES,
            words as usize,
        )
    }

    pub fn read_coarse_cells(&self, device: &mut Device, candidate: u32) -> Result<Vec<u32>, String> {
        let fine = u64::from(self.capacity) * u64::from(self.width) * u64::from(column_cells(self.height));
        let words =
            u64::from(self.coarse_width) * u64::from(column_cells(self.coarse_height)) / u64::from(CELLS_PER_WORD);

        read_back(
            device,
            &self.cells,
            fine + u64::from(candidate) * words * WORD_BYTES,
            words as usize,
        )
    }
}

// The submit budget. Work is priced in column runs, since a candidate's step costs about as much as the runs of the
// island it places, over every orientation. The price of a run is measured again after every submit. A submit may also
// do at most twice the work of the one before it, so a wrong price shows on a small submit and not on a large one.
pub struct Budget {
    pub target: Duration,
    // A submit longer than this is an error. For tests and the bench, which stop instead of holding the card.
    pub limit: Option<Duration>,
    // The wall time limit for the whole batch, checked between submits.
    pub deadline: Option<Instant>,
    nanos_per_unit: f64,
    calibrated: bool,
    last_units: f64,
    pub longest: Duration,
    pub submits: u64,
}

impl Budget {
    pub fn new(target: Duration) -> Budget {
        Budget {
            target,
            limit: None,
            deadline: None,
            nanos_per_unit: 0.0,
            calibrated: false,
            last_units: 0.0,
            longest: Duration::ZERO,
            submits: 0,
        }
    }

    // What a submit, and half of it for one dispatch, may hold.
    pub(super) fn allowance(&self, share: f64) -> f64 {
        if !self.calibrated {
            return 0.0;
        }

        let priced = self.target.as_nanos() as f64 * share / self.nanos_per_unit.max(MINIMUM_PRICE);

        priced.min(self.last_units * GROWTH_LIMIT).max(1.0)
    }

    // A batch's first steps place its largest islands, which cost more per unit than the previous batch's last
    // steps, which set the current price. So a new batch starts small again, and does not use that price at once.
    pub(super) fn restart(&mut self) {
        self.last_units *= RESTART_SHARE;
    }

    pub(super) fn learn(&mut self, units: f64, elapsed: Duration) -> Result<(), String> {
        let measured = elapsed.as_nanos() as f64 / units.max(1.0);

        // The price rises at once and falls gradually, because an underestimate
        // gives a long submit, and an overestimate only a short one.
        self.nanos_per_unit = if !self.calibrated || measured > self.nanos_per_unit {
            measured
        } else {
            self.nanos_per_unit * (1.0 - PRICE_LEARNING) + measured * PRICE_LEARNING
        };
        self.calibrated = true;
        self.last_units = units;
        self.longest = self.longest.max(elapsed);
        self.submits += 1;

        if let Some(limit) = self.limit
            && elapsed > limit
        {
            return Err(format!("a pack submit took {:.1} ms", timing::milliseconds(elapsed)));
        }

        if let Some(deadline) = self.deadline
            && Instant::now() > deadline
        {
            return Err("the pack batch ran past its deadline".to_string());
        }

        Ok(())
    }
}

struct Pending {
    items: Vec<(ScanSettings, u32)>,
    units: f64,
}

fn submit(device: &mut Device, pipeline: &Compute, pending: &mut Pending, budget: &mut Budget) -> Result<(), String> {
    if pending.items.is_empty() {
        return Ok(());
    }

    let started = Instant::now();

    device.submit(|inner, command| {
        for (settings, groups) in &pending.items {
            pipeline.dispatch(device, command, bytemuck::bytes_of(settings), *groups);
            barrier(inner, command);
        }
    })?;

    let units = pending.units;

    pending.items.clear();
    pending.units = 0.0;

    budget.learn(units, started.elapsed())
}

// A level's sizes and offsets with the batch's shared fields.
fn merge(shared: ScanSettings, level: ScanSettings) -> ScanSettings {
    ScanSettings {
        mode: shared.mode,
        candidate_first: shared.candidate_first,
        candidate_end: shared.candidate_end,
        orientations: shared.orientations,
        step: shared.step,
        step_count: shared.step_count,
        ..level
    }
}

fn groups(invocations: u64) -> u32 {
    invocations.div_ceil(u64::from(WORKGROUP)).max(1) as u32
}

// One batch: every candidate places every step. `orders` holds `plans.len() × arena.steps`
// island slots. The states come back; steps are read per candidate afterwards.
pub fn run(
    device: &mut Device,
    pipeline: &Compute,
    shapes: &Shapes,
    arena: &mut Arena,
    orders: &[u32],
    plans: &[CandidatePlan],
    budget: &mut Budget,
) -> Result<Vec<CandidateState>, String> {
    let candidates = plans.len() as u32;

    if candidates == 0 || candidates > arena.capacity {
        return Err("a batch asked for more candidates than the arena holds".to_string());
    }

    if orders.len() != candidates as usize * arena.steps as usize || shapes.orientations != arena.orientations {
        return Err("a batch does not match its arena".to_string());
    }

    {
        let mapped = arena
            .orders
            .mapped_mut()
            .ok_or("the pack order buffer is not host visible")?;
        let bytes = bytemuck::cast_slice(orders);

        mapped[..bytes.len()].copy_from_slice(bytes);
    }

    {
        let mapped = arena
            .plans
            .mapped_mut()
            .ok_or("the pack plan buffer is not host visible")?;
        let bytes = bytemuck::cast_slice(plans);

        mapped[..bytes.len()].copy_from_slice(bytes);
    }

    let buffers = [
        &shapes.entries,
        &shapes.words,
        &arena.orders,
        &arena.plans,
        &arena.cells,
        &arena.results,
        &arena.states,
        &arena.placements,
        &arena.base,
        &arena.row_free,
        &arena.lows,
        &arena.row_bits,
    ];

    for (binding, buffer) in buffers.into_iter().enumerate() {
        pipeline.bind_storage(device, binding as u32, buffer);
    }

    let shared = ScanSettings {
        mode: MODE_INIT,
        candidate_first: 0,
        candidate_end: candidates,
        orientations: shapes.orientations,
        step: 0,
        step_count: arena.steps,
        ..ScanSettings::default()
    };
    let fine = ScanSettings {
        dilated_width: shapes.dilated_width,
        dilated_height: shapes.dilated_height,
        ..merge(shared, arena.level(shapes.orientations, false))
    };
    let coarse = ScanSettings {
        dilated_width: shapes.dilated_width / COARSE + 2,
        dilated_height: shapes.dilated_height / COARSE + 2,
        entry_offset: shapes.coarse_offset,
        ..merge(shared, arena.level(shapes.orientations, true))
    };
    let orientations = u64::from(shapes.orientations);
    let mut pending = Pending {
        items: Vec::new(),
        units: 0.0,
    };
    let windows = |first: u32, height: u32| -> Vec<(u32, u32)> {
        let mut windows = vec![(first, 0)];

        while windows.last().expect("one window").0 < height {
            let (window, _) = *windows.last().expect("one window");

            windows.push((window * 2, window));
        }

        windows
    };
    let fine_windows = windows(FIRST_WINDOW, arena.height);
    let coarse_windows = windows(COARSE_FIRST_WINDOW, arena.coarse_height);

    // A candidate's price at a step: its coarse island's runs over every orientation, its fine island's
    // runs in one, and the prunes, the pick and the commits, which cost a few rows of the map each.
    let price = |candidate: u32, step: u32| -> f64 {
        let plan = &plans[candidate as usize];
        let slot = orders[(candidate * arena.steps + step) as usize];
        let base = (plan.entry_base + slot * shapes.orientations) as usize;
        let span = shapes.orientations as usize;
        let coarse_base = base + shapes.coarse_offset as usize;
        let coarse_runs: u32 = shapes.table[coarse_base..coarse_base + span]
            .iter()
            .map(|entry| entry.run_count)
            .sum();
        let fine_runs = shapes.table[base..base + span]
            .iter()
            .map(|entry| entry.run_count)
            .max()
            .unwrap_or(0);

        f64::from(coarse_runs + fine_runs) + f64::from(shapes.dilated_height + shapes.dilated_width) * OVERHEAD_ROWS
    };

    // Initialisation copies whole maps and costs nothing like a step,
    // so it is its own submit, and its time does not update the price.
    let started = Instant::now();

    budget.restart();

    device.submit(|inner, command| {
        for (level, width) in [(fine, arena.width), (coarse, arena.coarse_width)] {
            pipeline.dispatch(
                device,
                command,
                bytemuck::bytes_of(&level),
                groups(u64::from(candidates) * u64::from(width)),
            );
            barrier(inner, command);
        }
    })?;

    budget.longest = budget.longest.max(started.elapsed());

    // One level's search: the row prune, the floor, and the windows, each searched, reduced and checked.
    let search = |items: &mut Vec<(ScanSettings, u32)>, level: ScanSettings, windows: &[(u32, u32)], count: u64| {
        let columns = u64::from(if level.span == 0 {
            level.width
        } else {
            level.span.min(level.width)
        });
        let chunks = columns.div_ceil(u64::from(SEARCH_CHUNK));
        // A local search reads only the orientation the coarse search found.
        let orientations = if level.route == ROUTE_LOCAL { 1 } else { orientations };

        for &(window, window_previous) in windows {
            let windowed = ScanSettings {
                window,
                window_previous,
                ..level
            };

            if level.route == ROUTE_FALLBACK {
                items.push((
                    ScanSettings {
                        mode: MODE_SEARCH,
                        ..windowed
                    },
                    groups(count * orientations * chunks),
                ));
            } else {
                items.push((
                    ScanSettings {
                        mode: MODE_SEARCH,
                        ..windowed
                    },
                    groups(count * orientations * columns),
                ));
                items.push((
                    ScanSettings {
                        mode: MODE_REDUCE,
                        ..windowed
                    },
                    groups(count * orientations * chunks),
                ));
            }
            items.push((
                ScanSettings {
                    mode: MODE_CHECK,
                    ..windowed
                },
                groups(count),
            ));
        }
    };
    let prune = |items: &mut Vec<(ScanSettings, u32)>, level: ScanSettings, count: u64| {
        let blocks = low_slots(level.height) - 1;

        items.push((
            ScanSettings {
                mode: MODE_PRUNE,
                ..level
            },
            groups(count * orientations * blocks),
        ));
        items.push((
            ScanSettings {
                mode: MODE_FLOOR,
                ..level
            },
            groups(count),
        ));
    };

    for step in 0..arena.steps {
        let mut first = 0;

        while first < candidates {
            // A range is priced candidate by candidate up to half a submit. Before the budget is
            // calibrated, a range is one candidate, so the first measurement comes from a short submit.
            let dispatch = budget.allowance(0.5);
            let mut end = first;
            let mut units = 0.0;

            loop {
                let next = price(end, step);

                if end > first && units + next > dispatch {
                    break;
                }

                units += next;
                end += 1;

                if end == candidates {
                    break;
                }
            }

            if !pending.items.is_empty() && pending.units + units > budget.allowance(1.0) {
                submit(device, pipeline, &mut pending, budget)?;
            }

            let count = u64::from(end - first);
            let range = |level: ScanSettings| ScanSettings {
                step,
                candidate_first: first,
                candidate_end: end,
                ..level
            };
            let (fine, coarse) = (range(fine), range(coarse));
            let local = ScanSettings {
                route: ROUTE_LOCAL,
                span: LOCAL_SPAN,
                ..fine
            };
            let fallback = ScanSettings {
                route: ROUTE_FALLBACK,
                ..fine
            };
            let items = &mut pending.items;

            prune(items, coarse, count);
            search(items, coarse, &coarse_windows, count);
            items.push((
                ScanSettings {
                    mode: MODE_HANDOFF,
                    ..fine
                },
                groups(count),
            ));
            prune(items, fine, count);
            search(items, local, &fine_windows, count);
            search(items, fallback, &[(arena.height, 0)], count);
            items.push((
                ScanSettings {
                    mode: MODE_PICK,
                    ..fine
                },
                groups(count),
            ));
            items.push((
                ScanSettings {
                    mode: MODE_COMMIT,
                    ..fine
                },
                groups(count * u64::from(fine.dilated_width)),
            ));
            items.push((
                ScanSettings {
                    mode: MODE_ROWS,
                    ..fine
                },
                groups(count * u64::from(fine.dilated_height)),
            ));
            // The coarse commits read the fine island's dilated mask.
            let coarse_commit = ScanSettings {
                entry_offset: 0,
                ..coarse
            };

            items.push((
                ScanSettings {
                    mode: MODE_COARSE_COMMIT,
                    ..coarse_commit
                },
                groups(count * u64::from(coarse.dilated_width)),
            ));
            items.push((
                ScanSettings {
                    mode: MODE_COARSE_ROWS,
                    ..coarse_commit
                },
                groups(count * u64::from(coarse.dilated_height)),
            ));
            pending.units += units;
            first = end;

            if !budget.calibrated {
                submit(device, pipeline, &mut pending, budget)?;
            }
        }
    }

    submit(device, pipeline, &mut pending, budget)?;

    read_back(device, &arena.states, 0, candidates as usize)
}

// A pipeline's first dispatch can include the driver's own compilation, so its time measures nothing.
pub fn warm_up(device: &mut Device, pipeline: &Compute, shapes: &Shapes, arena: &Arena) -> Result<(), String> {
    let buffers = [
        &shapes.entries,
        &shapes.words,
        &arena.orders,
        &arena.plans,
        &arena.cells,
        &arena.results,
        &arena.states,
        &arena.placements,
        &arena.base,
        &arena.row_free,
        &arena.lows,
        &arena.row_bits,
    ];

    for (binding, buffer) in buffers.into_iter().enumerate() {
        pipeline.bind_storage(device, binding as u32, buffer);
    }

    let idle = ScanSettings {
        mode: MODE_PICK,
        width: 1,
        height: 1,
        column_cells: column_cells(1),
        ..ScanSettings::default()
    };

    device.submit(|_, command| pipeline.dispatch(device, command, bytemuck::bytes_of(&idle), 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::reflect::{self, Reflection};

    #[test]
    fn the_scan_shader_agrees_with_its_pipeline() {
        let shader = Reflection::of(shaders::PACK_SCAN);

        assert_eq!(shader.push_constant_bytes, size_of::<ScanSettings>());
        assert_eq!(shader.bindings, SCAN_BINDINGS);
        assert_eq!(reflect::constant("shared/pack.slang", "NONE"), f64::from(NONE));
        assert_eq!(
            reflect::constant("shared/pack.slang", "WORD_BITS"),
            f64::from(u32::BITS)
        );

        for (name, value) in [
            ("MODE_INIT", MODE_INIT),
            ("MODE_PRUNE", MODE_PRUNE),
            ("MODE_FLOOR", MODE_FLOOR),
            ("MODE_SEARCH", MODE_SEARCH),
            ("MODE_CHECK", MODE_CHECK),
            ("MODE_PICK", MODE_PICK),
            ("MODE_COMMIT", MODE_COMMIT),
            ("MODE_ROWS", MODE_ROWS),
            ("MODE_REDUCE", MODE_REDUCE),
            ("MODE_HANDOFF", MODE_HANDOFF),
            ("MODE_COARSE_COMMIT", MODE_COARSE_COMMIT),
            ("MODE_COARSE_ROWS", MODE_COARSE_ROWS),
            ("COARSE", COARSE),
            ("ROUTE_LOCAL", ROUTE_LOCAL),
            ("ROUTE_FALLBACK", ROUTE_FALLBACK),
            ("ROUTE_ANY", ROUTE_ANY),
            ("STATUS_RUNNING", STATUS_RUNNING),
            ("STATUS_FAILED", STATUS_FAILED),
            ("SEARCH_CHUNK", SEARCH_CHUNK),
            ("PRUNE_BLOCK", PRUNE_BLOCK),
            ("BLOCKED", u32::from(BLOCKED)),
            ("CAPPED", CAPPED),
            ("CELLS_PER_WORD", CELLS_PER_WORD),
            ("CELL_BITS", u8::BITS),
            ("CELL_MASK", u32::from(u8::MAX)),
            ("DILATED_RUN_WORDS", DILATED_RUN_WORDS),
            ("STEP_WORDS", (size_of::<Step>() / size_of::<u32>()) as u32),
        ] {
            assert_eq!(reflect::constant("pack_scan.slang", name), f64::from(value), "{name}");
        }
    }

    // The layout, checked against `spirv-dis src/shaders/pack_scan.spv`.
    #[test]
    fn the_blocks_are_what_the_shader_declares() {
        assert_eq!(size_of::<ShapeEntry>(), 64);
        assert_eq!(size_of::<CandidatePlan>(), 32);
        assert_eq!(size_of::<CandidateState>(), 64);
        assert_eq!(size_of::<ScanSettings>(), 96);
        assert_eq!(size_of::<Step>(), 12);
    }

    #[test]
    fn the_column_map_counts_runs_upward_and_caps_them() {
        let mut atlas = Atlas::sized(3, 300);
        let wall = Shape::rectangle(1, 3, 0, 0, 0);

        atlas.commit(&wall, 1, 5);

        let bytes: Vec<u8> = column_map(&atlas).iter().flat_map(|word| word.to_le_bytes()).collect();
        let stride = column_cells(300) as usize;
        let column = &bytes[stride..stride + 300];

        assert_eq!(column[0], 5);
        assert_eq!(column[4], 1);
        assert_eq!(column[5], BLOCKED | 3);
        assert_eq!(column[7], BLOCKED | 1);
        assert_eq!(column[8], 127);
        assert_eq!(column[299], 1);
        assert_eq!(bytes[0], 127);
    }
}
