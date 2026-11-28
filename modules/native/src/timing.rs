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

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

// Where a bake's time goes. Every phase records into one process-wide
// set of atomics, which is safe because only one bake runs at a time.
//
// Phases neither overlap nor nest: each one wraps a span that no other phase is inside,
// so the values add up, and whatever is left over is bookkeeping and not double counting.
//
// They do not separate GPU work from the wait for it. Submitting creates a fence
// and waits, so a pass's value is its dispatch plus its share of the pipeline
// drain. Separating those would need timestamp queries and not a clock on the host.
#[derive(Clone, Copy, PartialEq)]
pub enum Phase {
    BlasBuild,
    TlasBuild,
    Upload,
    Raster,
    Project,
    Occlude,
    Resolve,
    Place,
    Curvature,
    DilateSeams,
    DilateNearest,
    DilateSmooth,
    Encode,
}

impl Phase {
    pub const COUNT: usize = 13;

    // Pipeline order, so a report reads from top to bottom in the order the bake ran.
    pub const ALL: [Phase; Self::COUNT] = [
        Phase::BlasBuild,
        Phase::TlasBuild,
        Phase::Upload,
        Phase::Raster,
        Phase::Project,
        Phase::Occlude,
        Phase::Resolve,
        Phase::Place,
        Phase::Curvature,
        Phase::DilateSeams,
        Phase::DilateNearest,
        Phase::DilateSmooth,
        Phase::Encode,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Phase::BlasBuild => "blas.build",
            Phase::TlasBuild => "tlas.build",
            Phase::Upload => "gpu.upload",
            Phase::Raster => "gpu.raster",
            Phase::Project => "gpu.project",
            Phase::Occlude => "gpu.occlude",
            Phase::Resolve => "gpu.resolve",
            Phase::Place => "tile.place",
            Phase::Curvature => "sheet.curvature",
            Phase::DilateSeams => "dilate.seams",
            Phase::DilateNearest => "dilate.nearest",
            Phase::DilateSmooth => "dilate.smooth",
            Phase::Encode => "encode.png",
        }
    }
}

// The sizes a duration cannot express. VRAM is the main limit on a bake, and these
// are its two parts: every acceleration structure left resident, and the per-tile
// buffers, which grow with ssaa² and exceed the structures at the higher settings.
#[derive(Clone, Copy, PartialEq)]
pub enum Counter {
    DilateBytes,
    StructureBytes,
    TileBytes,
}

impl Counter {
    pub const COUNT: usize = 3;

    pub const ALL: [Counter; Self::COUNT] = [Counter::DilateBytes, Counter::StructureBytes, Counter::TileBytes];

    pub fn label(self) -> &'static str {
        match self {
            Counter::DilateBytes => "bytes.dilate",
            Counter::StructureBytes => "bytes.structures",
            Counter::TileBytes => "bytes.tiles",
        }
    }
}

struct Timings {
    nanoseconds: [AtomicU64; Phase::COUNT],
    calls: [AtomicU64; Phase::COUNT],
    counters: [AtomicU64; Counter::COUNT],
}

fn timings() -> &'static Timings {
    static TIMINGS: OnceLock<Timings> = OnceLock::new();

    TIMINGS.get_or_init(|| Timings {
        nanoseconds: [const { AtomicU64::new(0) }; Phase::COUNT],
        calls: [const { AtomicU64::new(0) }; Phase::COUNT],
        counters: [const { AtomicU64::new(0) }; Counter::COUNT],
    })
}

// The time is recorded on drop and not at an explicit stop, so a
// phase can wrap an expression that returns early or with `?`.
pub struct Scope {
    phase: Phase,
    started_at: Instant,
}

impl Drop for Scope {
    fn drop(&mut self) {
        let held = timings();
        let index = self.phase as usize;

        held.nanoseconds[index].fetch_add(self.started_at.elapsed().as_nanos() as u64, Ordering::Relaxed);
        held.calls[index].fetch_add(1, Ordering::Relaxed);
    }
}

pub fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

pub fn scope(phase: Phase) -> Scope {
    Scope {
        phase,
        started_at: Instant::now(),
    }
}

// For a buffer allocated and dropped once per scene or per map. Summing those would report a
// total that was never allocated at one time, which is not what a memory value is read for.
pub fn count_peak(counter: Counter, value: u64) {
    timings().counters[counter as usize].fetch_max(value, Ordering::Relaxed);
}

// Called at the start of a bake and not at the end, so a cancelled
// bake leaves nothing behind to be read as the next bake's.
pub fn reset() {
    let held = timings();

    for index in 0..Phase::COUNT {
        held.nanoseconds[index].store(0, Ordering::Relaxed);
        held.calls[index].store(0, Ordering::Relaxed);
    }

    for index in 0..Counter::COUNT {
        held.counters[index].store(0, Ordering::Relaxed);
    }
}

// Label, milliseconds and call count. Phases that nothing reached are
// left out, so a bake with no curvature map reports no curvature line.
pub fn phases() -> Vec<(String, f64, u64)> {
    let held = timings();

    Phase::ALL
        .iter()
        .filter_map(|phase| {
            let index = *phase as usize;
            let calls = held.calls[index].load(Ordering::Relaxed);

            if calls == 0 {
                return None;
            }

            let milliseconds = held.nanoseconds[index].load(Ordering::Relaxed) as f64 / 1.0e6;

            Some((phase.label().to_string(), milliseconds, calls))
        })
        .collect()
}

pub fn counters() -> Vec<(String, u64)> {
    let held = timings();

    Counter::ALL
        .iter()
        .map(|counter| {
            (
                counter.label().to_string(),
                held.counters[*counter as usize].load(Ordering::Relaxed),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // The tables are indexed by the enums cast to `usize`, so a variant added
    // without extending `ALL` would report the wrong label against the wrong number.
    #[test]
    fn every_phase_and_counter_indexes_its_own_slot() {
        for (index, phase) in Phase::ALL.iter().enumerate() {
            assert_eq!(index, *phase as usize, "{} is out of order", phase.label());
        }

        for (index, counter) in Counter::ALL.iter().enumerate() {
            assert_eq!(index, *counter as usize, "{} is out of order", counter.label());
        }
    }
}
