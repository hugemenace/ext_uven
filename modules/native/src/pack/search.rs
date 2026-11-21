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

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::gpu::device::{self, Device};
use crate::math::vec2::Vec2;
use crate::pack::density::{self, DensityReport};
use crate::pack::fill::Placed;
use crate::pack::grid::PackGrid;
use crate::pack::input::{PackSettings, SCALE_TO_FIT};
use crate::pack::island::IslandSet;
use crate::pack::plan::{self, PackPlan, Placement, SORT_ORDERS};
use crate::pack::population::{self, Batch, Clock, Pipelines, Population, Prepared};
use crate::pack::settle;
use crate::pack::tier::{self, Footprint};
use crate::timing;

// How long a round should take, in milliseconds. Short enough that a three-second stall time is
// a dozen rounds and not three, and long enough that a batch's own setup is small in comparison.
const ROUND_TARGET: f64 = 250.0;

// One candidate is only a few hundred GPU threads, so a round below the minimum leaves the card idle,
// whatever it costs. Without the minimum, the adaptation would make itself worse: a slow round
// shrinks the count, a smaller count leaves more of the card idle, and the round does not get faster.
const CANDIDATE_MINIMUM: u32 = 8;
const CANDIDATE_MAXIMUM: u32 = 1024;

// A round limit means a caller wants a reproducible search, and a count that adapts
// to the time taken is not reproducible, so those rounds use a fixed width instead.
const CANDIDATE_FIXED: u32 = 32;

// How much of the card the population may use. Blender shares the card, and a
// batch's maps are the whole working set, so there is no reason to compete for more.
const MEMORY_TARGET: u64 = 512 << 20;

// A round takes at most one part in this many of the card's free memory.
const FREE_MEMORY_PARTS: u64 = 4;

// How far an island may move from its sorted position. The search spans the whole range,
// because the window that suits a set of equal squares does not suit a set of mixed shapes.
const PERTURB_MAXIMUM: usize = 8;

// The first second of a search improves on nearly every round, and rewriting the
// mesh for each of those would spend the time on publishing and not on searching.
const PUBLISH_INTERVAL: Duration = Duration::from_millis(100);

// Two candidates a ULP apart must tie, so the best layout does not keep changing and resetting the stall time forever.
const MARGIN: f32 = 1e-4;

// Where a Scale to Fit search starts, as a fraction of the analytic maximum, and what
// a scale is reduced by once that many opening rounds have found nothing. A single
// empty batch is not a proof, so the scale gets a few rounds before it is reduced.
const SCALE_OPENING: f32 = 0.8;
const SCALE_RETREAT: f32 = 0.9;
const PROBE_ATTEMPTS: u32 = 3;

// How much a proven scale must exceed the current one to be worth rebuilding the shapes at,
// and how many times that is worth doing in one search. Each move is to a scale the last
// round proved, so this converges and does not oscillate, and the limit is only a safeguard.
const SCALE_RECENTRE: f32 = 0.002;
const SCALE_RESCALES: u32 = 24;

// How many of a round's candidates are replayed on the host before the round is given up as having found nothing.
// A correct card's best candidate always replays, so this only bounds the cost on a card that gets layouts wrong.
const VERIFIED_CANDIDATES: usize = 4;

// A trial's candidate count. A wider trial gains very little: a size that fits is nearly always
// found in the first few orders, and a size that does not fit is being proved and not searched.
const CANDIDATE_TRIAL: u32 = 64;

#[derive(Debug)]
pub enum PackError {
    // Something was too large for the image at every orientation, so no amount of
    // searching helps. It is separate from `DoesNotFit` because only that error is
    // about resolution and padding, and the two need different messages for the user.
    TooLarge(Option<usize>),
    // The padded islands need more area than the image has, which can be proved directly. The search itself
    // proves nothing, because it can stop at any time, so a round that placed nothing is `OutOfTime`.
    DoesNotFit(Option<usize>),
    OutOfTime(Option<usize>),
    NoIslands,
    NoTarget,
    Device(String),
}

impl PackError {
    pub fn code(&self) -> &'static str {
        match self {
            PackError::TooLarge(_) => "too_large",
            PackError::DoesNotFit(_) => "does_not_fit",
            PackError::OutOfTime(_) => "out_of_time",
            PackError::NoIslands => "no_islands",
            PackError::NoTarget => "no_target",
            PackError::Device(_) => "device",
        }
    }

    // The island that nothing could find room for, as an index into the extracted set.
    pub fn island(&self) -> Option<usize> {
        match self {
            PackError::TooLarge(island) | PackError::DoesNotFit(island) | PackError::OutOfTime(island) => *island,
            _ => None,
        }
    }

    pub fn detail(&self) -> Option<&str> {
        match self {
            PackError::Device(reason) => Some(reason),
            _ => None,
        }
    }
}

// One published layout, with the UVs already flattened per mesh,
// so the operator's timer event only needs a `foreach_set`.
pub struct Improvement {
    pub uvs: Vec<Vec<f32>>,
    pub fill: f32,
    pub scale: f32,
    pub density: DensityReport,
    pub island_count: usize,
    pub stacked_count: usize,
    pub locked_count: usize,
    pub settle_failure: Option<String>,
}

// What the operator reads, and how a stop reaches the worker thread. Everything but the improvement is an atomic,
// because the status line reads it on every timer event, and a lock at redraw rate for a counter is unnecessary.
#[derive(Default)]
pub struct SearchState {
    // How many times a stop was asked for. The first one ends the search. The settle runs after the search, so it
    // only gives up if another stop arrives while it runs, which lets a second Esc skip a settle that takes too long.
    stops: AtomicU32,
    pub packs: AtomicUsize,
    pub improvements: AtomicUsize,
    pub elapsed_ms: AtomicU64,
    pub time_to_best_ms: AtomicU64,
    // Layouts from the card that broke the host's map and were not used.
    pub rejected: AtomicUsize,
    // The best layout's values, stored as bits, so the status line can
    // show them without taking the lock that holds the improvement.
    pub best_fill: AtomicU64,
    pub best_scale: AtomicU64,
    pub improvement: Mutex<Option<Improvement>>,
}

impl SearchState {
    pub fn publish(&self, improvement: Improvement) {
        self.best_fill
            .store(u64::from(improvement.fill.to_bits()), Ordering::Relaxed);
        self.best_scale
            .store(u64::from(improvement.scale.to_bits()), Ordering::Relaxed);

        if let Ok(mut slot) = self.improvement.lock() {
            *slot = Some(improvement);
        }

        self.improvements.fetch_add(1, Ordering::Relaxed);
    }

    pub fn take(&self) -> Option<Improvement> {
        self.improvement.lock().ok().and_then(|mut slot| slot.take())
    }

    pub fn stop(&self) {
        self.stops.fetch_add(1, Ordering::Relaxed);
    }

    pub fn stopped(&self) -> bool {
        self.stop_count() > 0
    }

    pub fn stop_count(&self) -> u32 {
        self.stops.load(Ordering::Relaxed)
    }
}

pub struct Outcome {
    pub island_count: usize,
    pub stacked_count: usize,
    pub locked_count: usize,
    pub packs_tried: usize,
    pub time_to_best_ms: f64,
    pub rejected_layouts: usize,
}

// SplitMix64. A few lines are better than a dependency for something only used
// to jitter an order, and the point of a seed is that it reproduces exactly.
struct Random(u64);

impl Random {
    fn step(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);

        value ^ (value >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }

        (self.step() % bound as u64) as usize
    }
}

// Each island is moved a few places, and the order is not shuffled completely. Descending by the sort metric is
// what makes the greedy packing work at all, so the search explores near that order instead of discarding it.
fn perturb(order: &[u32], random: &mut Random, window: usize) -> Vec<u32> {
    let mut order = order.to_vec();

    if window <= 1 || order.len() < 2 {
        return order;
    }

    for index in 0..order.len() {
        let span = (order.len() - index).min(window);
        let target = index + random.below(span);

        order.swap(index, target);
    }

    order
}

fn tightness(prepared: &Prepared, outcome: &population::Outcome) -> f32 {
    prepared.grid.tightness(outcome.extent_x, outcome.extent_y)
}

// What the islands cover of the usable image. It is derived and not counted: rotation and
// translation keep the UV area, so only the scale each island was placed at changed it.
fn fill(context: &Context<'_>, scale: f32) -> f32 {
    let settings = context.settings;
    let texels = settings.resolution_x as f64 * settings.resolution_y as f64;
    let border = settings.border_texels as f64 * 2.0;
    let usable = (settings.resolution_x as f64 - border).max(0.0) * (settings.resolution_y as f64 - border).max(0.0);
    let placed: f64 = context
        .blueprint
        .order()
        .iter()
        .map(|&island| {
            let factor = (context.island_scales[island] * scale) as f64;

            context.set.islands[island].uv_area as f64 * factor * factor
        })
        .sum();
    // Clipped and not summed, because a locked island is wherever
    // the user pinned it, which may be outside the usable rectangle.
    let low = Vec2::new(
        settings.border_texels as f32 / settings.resolution_x as f32,
        settings.border_texels as f32 / settings.resolution_y as f32,
    );
    let high = Vec2::new(1.0 - low.x, 1.0 - low.y);
    let locked: f64 = context
        .blueprint
        .locked
        .iter()
        .enumerate()
        .filter(|&(_, &is_locked)| is_locked)
        .map(|(island, _)| context.set.clipped_uv_area(&context.set.islands[island], low, high))
        .sum();

    if usable <= 0.0 {
        return 0.0;
    }

    ((placed + locked) * texels / usable) as f32
}

// What the search narrows. Both modes narrow the region the layout must fit in,
// because a bottom-left pack uses any room it is not denied, and asking for less is
// the only way to make it tighter. Preserve reports that region and stops there.
//
// Scale to Fit turns the region into a scale instead of bisecting for one. A layout that fits a region at some
// scale can be grown around the border corner by the reciprocal of that region: every distance in it grows, so
// the padding still holds, and the resulting scale is proved to fit. So the scale rises from below and never has
// to be reduced, where bisecting would try a new scale every round and rasterise every island again for each one.
struct Bracket {
    fitting: bool,
    // The region bracket at the current scale: the floor that nothing fits below, the
    // tightest region a round has reached, and the tightest region a round found nothing in.
    bound: f32,
    reached: f32,
    refused: f32,
    // The smallest step worth taking: one grid cell, as a fraction of the region.
    step: f32,
    // Scale to Fit only: the scale the shapes are built at, the largest
    // scale proved to fit, and the maximum that nothing can exceed.
    scale: f32,
    proven: f32,
    ceiling: f32,
    // Whether this scale still needs its opening round on the whole image, how many
    // of those rounds found nothing, and how many times the shapes have been rebuilt.
    probe: bool,
    misses: u32,
    rescales: u32,
}

impl Bracket {
    fn new(footprints: &[Footprint], settings: &PackSettings, grid: &PackGrid, fitting: bool) -> Bracket {
        let (usable_width, usable_height) = grid.usable_texels();
        let cell = grid.cell_texels();
        let ceiling = if fitting {
            tier::scale_bound(footprints, settings) as f32
        } else {
            1.0
        };
        // Below the maximum and not at it, because rising from a scale that fits
        // takes one round, and coming down from one that does not fit takes several.
        let scale = if fitting { ceiling * SCALE_OPENING } else { 1.0 };
        let bound = (tier::region_bound(footprints, settings, f64::from(scale)) as f32).min(1.0);

        Bracket {
            fitting,
            bound,
            reached: 1.0,
            refused: bound,
            step: (cell / usable_width.min(usable_height).max(1.0)).max(1e-4),
            scale,
            proven: 0.0,
            ceiling,
            probe: fitting,
            misses: 0,
            rescales: 0,
        }
    }

    // The region the next round asks for.
    fn target(&self) -> f32 {
        // A scale that nothing has packed at yet starts on the whole image: that round shows
        // whether the scale fits at all, and its layout becomes the best one if it does.
        if self.probe {
            return 1.0;
        }

        ((self.reached + self.refused) * 0.5)
            .min(self.reached - self.step)
            .max(self.bound)
    }

    fn achieved(&mut self, measured: f32) {
        self.probe = false;
        self.misses = 0;
        self.reached = self.reached.min(measured.max(self.bound));

        if self.refused >= self.reached {
            self.refused = self.bound;
        }

        if self.fitting && self.reached > 0.0 {
            self.proven = self.proven.max((self.scale / self.reached).min(self.ceiling));
        }
    }

    // A failure is one batch of orders finding nothing, and not a proof, so it only
    // moves the soft end of the bracket, which a later round that passes it restores.
    fn refused(&mut self, target: f32) {
        if target > self.refused && target < self.reached {
            self.refused = target;
        }
    }

    // Growing a layout grows its padding with it, so shapes built far below the result waste image area
    // on extra padding. Against that, each move rasterises every island again at every orientation, and
    // after the first few moves, the padding is already within a rounding of the target.
    fn worth_rescaling(&self) -> bool {
        self.rescales < SCALE_RESCALES && self.proven > self.scale * (1.0 + SCALE_RECENTRE)
    }

    // Rebuilds the shapes at a new scale and starts a new region bracket for it.
    fn rescale(&mut self, to: f32, footprints: &[Footprint], settings: &PackSettings) {
        self.scale = to;
        self.bound = (tier::region_bound(footprints, settings, f64::from(to)) as f32).min(1.0);
        self.reached = 1.0;
        self.refused = self.bound;
        self.probe = true;
        self.misses = 0;
        self.rescales += 1;
    }
}

pub fn run(set: &IslandSet, settings: &PackSettings, state: &SearchState) -> Result<Outcome, PackError> {
    if set.islands.is_empty() {
        return Err(PackError::NoIslands);
    }

    let blueprint = plan::plan(set, settings);

    if blueprint.order().is_empty() {
        return Err(PackError::NoIslands);
    }

    let (island_scales, density_target) = density::island_scales(set, settings, &blueprint.excluded);
    let context = Context {
        set,
        settings,
        state,
        blueprint: &blueprint,
        island_scales: &island_scales,
        density_target,
    };

    match device::with_device(|device| Ok(drive(device, &context))) {
        Ok(outcome) => outcome,
        Err(problem) => Err(PackError::Device(problem)),
    }
}

// Everything the round loop reads and never changes.
struct Context<'a> {
    set: &'a IslandSet,
    settings: &'a PackSettings,
    state: &'a SearchState,
    blueprint: &'a PackPlan,
    island_scales: &'a [f32],
    density_target: f32,
}

// The best layout so far. The placements are read back at once, because the next round
// overwrites the maps they came from, and only turning them into UVs is deferred.
struct Incumbent {
    placed: Vec<Placed>,
    order: Vec<u32>,
    offsets: Vec<u32>,
    scale: f32,
    tightness: f32,
    // What the layout is grown by on its way to the mesh, and the scale that results.
    boost: f32,
    published: bool,
}

impl Incumbent {
    fn delivered(&self) -> f32 {
        self.scale * self.boost
    }
}

fn drive(device: &mut Device, context: &Context<'_>) -> Result<Outcome, PackError> {
    let pipelines = Pipelines::open(device).map_err(PackError::Device)?;
    let outcome = search(device, &pipelines, context);

    pipelines.close(device);

    outcome
}

// The sort orders as the slots a candidate's order is made of, for the islands that this scale's
// scan places. They are derived once per prepared scale, because mapping an island index back to
// its slot inside the candidate loop would be a linear search per island, per candidate, per round.
fn slot_orders(blueprint: &PackPlan, prepared: &Prepared) -> [Vec<u32>; SORT_ORDERS] {
    let mut slot_of: Vec<Option<u32>> = vec![None; blueprint.excluded.len()];

    for (slot, choice) in prepared.scanned.iter().enumerate() {
        slot_of[choice.island] = Some(slot as u32);
    }

    std::array::from_fn(|metric| {
        blueprint.orders[metric]
            .iter()
            .filter_map(|&island| slot_of[island])
            .collect()
    })
}

// The candidate count a round can afford, from what one candidate costs and what the card has free.
fn affordable(device: &Device, prepared: &Prepared) -> u32 {
    let each = prepared.bytes_per_candidate().max(1);
    let budget = device
        .available_bytes()
        .map_or(MEMORY_TARGET, |free| MEMORY_TARGET.min(free / FREE_MEMORY_PARTS));

    ((budget / each) as u32).clamp(1, CANDIDATE_MAXIMUM)
}

// Candidate zero runs the best layout again, and the others are split between variations
// of it and restarts from one of the sort orders. A candidate's shelves differ in where
// each box height's bands start, which is the one dimension the boxes are searched over.
fn propose(
    settings: &PackSettings,
    sorted: &[Vec<u32>; SORT_ORDERS],
    incumbent: Option<&Incumbent>,
    slots: usize,
    region: f32,
    round: u32,
    count: u32,
) -> Batch {
    let mut orders: Vec<u32> = Vec::with_capacity(count as usize * slots);
    let mut offsets: Vec<u32> = Vec::with_capacity(count as usize * population::BANDS);
    let neighbours = count / 2;

    for candidate in 0..count {
        let mut random = Random(
            settings
                .seed
                .wrapping_add(u64::from(round).wrapping_mul(0x9e3779b97f4a7c15))
                .wrapping_add(u64::from(candidate).wrapping_mul(0xbf58476d1ce4e5b9)),
        );

        let held = incumbent.filter(|held| held.order.len() == slots);
        let (order, phases) = match held {
            Some(held) if candidate == 0 => (held.order.clone(), held.offsets.clone()),
            Some(held) if candidate <= neighbours => {
                let window = 2 + random.below(PERTURB_MAXIMUM - 1);
                let mut phases = held.offsets.clone();

                // Only one band is moved and not all of them. The best layout's shelves are
                // most of why it is the best, and changing every phase would be a restart.
                phases[random.below(population::BANDS)] = random.step() as u32;

                (perturb(&held.order, &mut random, window), phases)
            }
            _ => {
                let metric = random.below(SORT_ORDERS);
                let window = 1 + random.below(PERTURB_MAXIMUM);
                let phases = (0..population::BANDS).map(|_| random.step() as u32).collect();

                (perturb(&sorted[metric], &mut random, window), phases)
            }
        };

        orders.extend_from_slice(&order);
        offsets.extend_from_slice(&phases);
    }

    Batch {
        region,
        orders,
        offsets,
    }
}

fn search(device: &mut Device, pipelines: &Pipelines, context: &Context<'_>) -> Result<Outcome, PackError> {
    let settings = context.settings;
    let fitting = settings.scale_mode == SCALE_TO_FIT;
    let grid = PackGrid::choose(settings);
    let footprints = tier::footprints(context.set, settings, context.island_scales, context.blueprint.order());

    // The padded islands do not overlap, so a demand larger than the whole image
    // is a proof and not a guess. Every other empty result only means the search
    // has not found a layout yet, so this is the only way to reach `DoesNotFit`.
    let impossible = !fitting && tier::region_bound(&footprints, settings, 1.0) > 1.0;
    let started = Instant::now();

    let mut bracket = Bracket::new(&footprints, settings, &grid, fitting);
    let mut incumbent: Option<Incumbent> = None;
    let mut failure: Option<PackError> = None;
    let mut prepared: Option<Prepared> = None;
    let mut population: Option<Population> = None;
    let mut sorted: [Vec<u32>; SORT_ORDERS] = std::array::from_fn(|_| Vec::new());
    let mut clock = Clock::new();
    let mut round = 0u32;
    let mut packs = 0usize;
    let mut wanted = CANDIDATE_MINIMUM;
    let mut last_improvement = started;
    let mut last_publish = started.checked_sub(PUBLISH_INTERVAL).unwrap_or(started);
    let mut time_to_best = 0.0f64;

    let result = loop {
        if context.state.stopped() || over_budget(settings, started, last_improvement, round) {
            break Ok(());
        }

        let region = bracket.target();
        let scale = bracket.scale;

        // Under Preserve the shapes never change, so in the common case
        // they are built once, and every round after that only searches.
        if prepared.as_ref().is_none_or(|held| held.scale != scale) {
            let built = Prepared::new(
                context.set,
                settings,
                context.blueprint,
                &footprints,
                context.island_scales,
                scale,
                grid,
            );

            match built {
                Ok(built) => {
                    // The population holds this scale's shapes, so a new scale needs a new population.
                    if let Some(held) = population.take() {
                        held.free(device);
                    }

                    sorted = slot_orders(context.blueprint, &built);
                    prepared = Some(built);
                }
                Err(island) => {
                    // An island too large for the image ends a Preserve pack,
                    // and only reduces the global scale under Scale to Fit.
                    if !fitting {
                        break Err(PackError::TooLarge(Some(island)));
                    }

                    // Not recorded as the failure. Under Scale to Fit, this means one trial scale was too
                    // large, and reporting it would tell the user to turn on a mode that is already on.
                    bracket.rescale(scale * SCALE_RETREAT, &footprints, settings);
                    round += 1;

                    continue;
                }
            }

            // Checked here and not before the first round, because an island larger than the image is the more specific
            // error, and building the shapes is what finds it. Nothing has been sent to the card yet either way.
            if impossible {
                break Err(PackError::DoesNotFit(None));
            }
        }

        let held = prepared.as_ref().expect("the shapes were prepared above");

        if population.is_none() {
            match Population::open(device, pipelines, held, affordable(device, held)) {
                Ok(opened) => population = Some(opened),
                Err(problem) => break Err(PackError::Device(problem)),
            }
        }

        let capacity = population.as_ref().expect("the population was opened above").capacity;
        let count = if settings.round_limit > 0 {
            CANDIDATE_FIXED.min(capacity)
        } else {
            wanted.clamp(CANDIDATE_MINIMUM.min(capacity), capacity)
        };
        let batch = propose(
            settings,
            &sorted,
            incumbent.as_ref(),
            held.slots() as usize,
            region,
            round,
            count,
        );

        let dispatched = Instant::now();
        let answers = population::run(
            device,
            pipelines,
            held,
            population.as_mut().expect("the population was opened above"),
            &batch,
            &mut clock,
        );
        let answers = match answers {
            Ok(answers) => answers,
            Err(problem) => break Err(PackError::Device(problem)),
        };

        packs += count as usize;
        round += 1;
        context.state.packs.store(packs, Ordering::Relaxed);
        context
            .state
            .elapsed_ms
            .store(started.elapsed().as_millis() as u64, Ordering::Relaxed);

        // A round should take about the target time, so the next
        // round asks for the count that would have taken that long.
        let spent = timing::milliseconds(dispatched.elapsed());

        if spent > 1.0 {
            wanted = ((count as f64 * ROUND_TARGET / spent) as u32).clamp(CANDIDATE_MINIMUM, CANDIDATE_MAXIMUM);
        }

        let mut ranked: Vec<(usize, f32)> = Vec::new();

        for (candidate, outcome) in answers.outcomes.iter().enumerate() {
            let Some(island) = outcome.failed else {
                ranked.push((candidate, tightness(held, outcome)));

                continue;
            };

            failure.get_or_insert(PackError::OutOfTime(Some(island)));
        }

        ranked.sort_by(|first, second| first.1.total_cmp(&second.1));

        let chosen = legal(
            device,
            held,
            population.as_ref().expect("the population was opened above"),
            &batch,
            &answers,
            &ranked,
            context.state,
        );
        let chosen = match chosen {
            Ok(chosen) => chosen,
            Err(problem) => break Err(PackError::Device(problem)),
        };

        let Some((candidate, measured, placed)) = chosen else {
            // If the whole image keeps finding nothing, the scale itself does not fit. Anything tighter
            // is one batch of orders finding nothing, which only moves the soft end of the bracket.
            if fitting && bracket.probe {
                bracket.misses += 1;

                if bracket.misses >= PROBE_ATTEMPTS {
                    bracket.rescale(scale * SCALE_RETREAT, &footprints, settings);
                }
            } else {
                bracket.refused(region);
            }

            continue;
        };

        bracket.achieved(measured);

        // Scale to Fit grows the layout to fill the image, so a tighter pack at
        // the same scale gives a larger result. Preserve returns what it packed.
        let boost = if fitting && context.blueprint.locked_count == 0 {
            1.0 / measured.max(MARGIN)
        } else {
            1.0
        };

        if better(incumbent.as_ref(), fitting, scale * boost, measured) {
            let slots = held.slots() as usize;

            incumbent = Some(Incumbent {
                placed,
                order: batch.orders[candidate * slots..(candidate + 1) * slots].to_vec(),
                offsets: batch.offsets[candidate * population::BANDS..(candidate + 1) * population::BANDS].to_vec(),
                scale,
                tightness: measured,
                boost,
                published: false,
            });
            last_improvement = Instant::now();
            time_to_best = timing::milliseconds(started.elapsed());
            context
                .state
                .time_to_best_ms
                .store(time_to_best as u64, Ordering::Relaxed);
        }

        if let Some(held) = incumbent.as_mut()
            && !held.published
            && last_publish.elapsed() >= PUBLISH_INTERVAL
        {
            publish(
                context,
                prepared.as_ref().expect("the shapes were prepared above"),
                held,
                false,
            );
            held.published = true;
            last_publish = Instant::now();
        }

        if fitting && bracket.worth_rescaling() {
            bracket.rescale(bracket.proven, &footprints, settings);
        }
    };

    // The only place the settle runs, never inside the loop. The layout is published
    // even if this best layout was already published during the loop, because what
    // was published then was the grid layout, and this is the settled one.
    if let (Ok(()), Some(held)) = (&result, incumbent.as_mut()) {
        publish(
            context,
            prepared.as_ref().expect("an incumbent came from a prepared scale"),
            held,
            true,
        );
    }

    if let Some(held) = population.take() {
        held.free(device);
    }

    context
        .state
        .elapsed_ms
        .store(started.elapsed().as_millis() as u64, Ordering::Relaxed);

    result?;

    if incumbent.is_none() {
        return Err(failure.unwrap_or(PackError::OutOfTime(None)));
    }

    Ok(Outcome {
        island_count: context.set.islands.len(),
        stacked_count: context.blueprint.stacked_count,
        locked_count: context.blueprint.locked_count,
        packs_tried: packs,
        time_to_best_ms: time_to_best,
        rejected_layouts: context.state.rejected.load(Ordering::Relaxed),
    })
}

// The tightest of the round's candidates whose layout replays legally on the host's map, trying at most
// `VERIFIED_CANDIDATES` of them, which `ranked` holds tightest first. Each refusal is counted, because a
// card that runs the shaders correctly never has one, so the count is the only sign that a card does not.
fn legal(
    device: &mut Device,
    prepared: &Prepared,
    population: &Population,
    batch: &Batch,
    answers: &population::Answers,
    ranked: &[(usize, f32)],
    state: &SearchState,
) -> Result<Option<(usize, f32, Vec<Placed>)>, String> {
    for &(candidate, measured) in ranked.iter().take(VERIFIED_CANDIDATES) {
        match population::placements(device, prepared, population, batch, answers, candidate)? {
            Some(placed) => return Ok(Some((candidate, measured, placed))),
            None => {
                state.rejected.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    Ok(None)
}

fn over_budget(settings: &PackSettings, started: Instant, last_improvement: Instant, round: u32) -> bool {
    if settings.round_limit > 0 {
        return round >= settings.round_limit;
    }

    // At least one round must run, or a time limit of zero would return nothing, and not the one pack it had time for.
    if round == 0 {
        return false;
    }

    if settings.search_seconds > 0.0 && started.elapsed().as_secs_f32() >= settings.search_seconds {
        return true;
    }

    settings.stall_seconds > 0.0 && last_improvement.elapsed().as_secs_f32() >= settings.stall_seconds
}

fn better(incumbent: Option<&Incumbent>, fitting: bool, delivered: f32, measured: f32) -> bool {
    let Some(held) = incumbent else {
        return true;
    };

    if fitting {
        if delivered > held.delivered() * (1.0 + MARGIN) {
            return true;
        }

        if delivered < held.delivered() * (1.0 - MARGIN) {
            return false;
        }
    }

    measured < held.tightness - MARGIN
}

// Turns the best layout into UVs and passes it to the operator. Everything
// before this point is in grid cells, and everything after it is in UV space.
fn publish(context: &Context<'_>, prepared: &Prepared, incumbent: &Incumbent, settle: bool) {
    let settings = context.settings;
    // A settle that packed tighter gets a larger boost than the grid
    // layout did, which is where most of the settle's value shows.
    let grow = settings.scale_mode == SCALE_TO_FIT && context.blueprint.locked_count == 0;
    let settled = settle.then(|| {
        let stops = context.state.stop_count();

        settle::settle(
            context.set,
            settings,
            context.blueprint,
            &incumbent.placed,
            &prepared.grid,
            grow,
            incumbent.tightness,
            &|| context.state.stop_count() > stops,
        )
    });

    // A publish during the search is the grid layout and has no failure, because
    // the settle has not run yet, and a warning before it ran would be meaningless.
    let (uvs, delivered, settle_failure) = match settled {
        Some(Ok(settled)) => (settled.uvs, incumbent.scale * settled.boost, None),
        other => {
            let placements: Vec<Placement> = incumbent
                .placed
                .iter()
                .map(|placed| placed.placement(context.set, &prepared.grid, incumbent.boost))
                .collect();

            (
                plan::apply(context.set, &placements, &context.blueprint.stacks, settings),
                incumbent.delivered(),
                other.and_then(Result::err),
            )
        }
    };

    context.state.publish(Improvement {
        uvs: plan::per_mesh(context.set, &uvs),
        fill: fill(context, delivered),
        scale: delivered,
        density: density::report(
            context.set,
            settings,
            context.island_scales,
            delivered,
            context.density_target,
            &context.blueprint.excluded,
        ),
        island_count: context.set.islands.len(),
        stacked_count: context.blueprint.stacked_count,
        locked_count: context.blueprint.locked_count,
        settle_failure,
    });
}

// What the size solver asks: at this image size and this density, does anything fit?
//
// The round loop without the best layout, the narrowing and the publishing, because a trial only
// needs one bit back, and a size that fits nearly always fits in the first round. It keeps the
// pipelines, which do not depend on the resolution and would otherwise be rebuilt for every size.
pub struct Trial<'a> {
    device: &'a mut Device,
    pipelines: Pipelines,
    set: &'a IslandSet,
    blueprint: &'a PackPlan,
}

impl Trial<'_> {
    pub fn fits(&mut self, settings: &PackSettings) -> Result<bool, PackError> {
        let (island_scales, _) = density::island_scales(self.set, settings, &self.blueprint.excluded);
        let footprints = tier::footprints(self.set, settings, &island_scales, self.blueprint.order());
        let grid = PackGrid::choose(settings);
        let prepared = Prepared::new(
            self.set,
            settings,
            self.blueprint,
            &footprints,
            &island_scales,
            1.0,
            grid,
        );

        // An island too large for this image is a result for this image on its own.
        let Ok(prepared) = prepared else {
            return Ok(false);
        };

        let capacity = affordable(self.device, &prepared).min(CANDIDATE_TRIAL);
        let mut population =
            Population::open(self.device, &self.pipelines, &prepared, capacity).map_err(PackError::Device)?;
        let sorted = slot_orders(self.blueprint, &prepared);
        let mut clock = Clock::new();
        let mut fits = Ok(false);

        for round in 0..settings.round_limit.max(1) {
            let batch = propose(settings, &sorted, None, prepared.slots() as usize, 1.0, round, capacity);
            let answers = population::run(
                self.device,
                &self.pipelines,
                &prepared,
                &mut population,
                &batch,
                &mut clock,
            );

            match answers {
                Ok(answers) => {
                    if answers.outcomes.iter().any(population::Outcome::feasible) {
                        fits = Ok(true);

                        break;
                    }
                }
                Err(problem) => {
                    fits = Err(PackError::Device(problem));

                    break;
                }
            }
        }

        population.free(self.device);

        fits
    }
}

pub fn with_trial<T>(
    set: &IslandSet,
    blueprint: &PackPlan,
    work: impl FnOnce(&mut Trial<'_>) -> Result<T, PackError>,
) -> Result<T, PackError> {
    let outcome = device::with_device(|device| {
        let pipelines = Pipelines::open(device)?;
        let mut trial = Trial {
            device,
            pipelines,
            set,
            blueprint,
        };
        let outcome = work(&mut trial);
        let Trial { pipelines, device, .. } = trial;

        pipelines.close(device);

        Ok(outcome)
    });

    match outcome {
        Ok(outcome) => outcome,
        Err(problem) => Err(PackError::Device(problem)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::island::extract;
    use crate::pack::test_support::{grid_of_quads, settings};

    // A window of one must leave the order unchanged, because that
    // makes candidate zero an exact repeat of the best layout.
    #[test]
    fn a_perturbation_window_of_one_leaves_the_order_alone() {
        let order: Vec<u32> = (0..12).collect();
        let mut random = Random(7);

        assert_eq!(perturb(&order, &mut random, 1), order);
        assert_ne!(perturb(&order, &mut random, 8), order);
    }

    #[test]
    fn a_perturbed_order_is_still_a_permutation() {
        let order: Vec<u32> = (0..32).collect();

        for window in 2..=PERTURB_MAXIMUM {
            let mut random = Random(window as u64);
            let mut shuffled = perturb(&order, &mut random, window);
            shuffled.sort_unstable();

            assert_eq!(shuffled, order);
        }
    }

    fn bracket_of(fitting: bool) -> (Bracket, Vec<Footprint>, PackSettings) {
        let set = extract(&[grid_of_quads(4, 4, 0.1)], false);
        let options = settings(1024, 1024, 4);
        let grid = PackGrid::choose(&options);
        let order: Vec<usize> = (0..set.islands.len()).collect();
        let footprints = tier::footprints(&set, &options, &vec![1.0; set.islands.len()], &order);
        let bracket = Bracket::new(&footprints, &options, &grid, fitting);

        (bracket, footprints, options)
    }

    fn bracket(fitting: bool) -> Bracket {
        bracket_of(fitting).0
    }

    #[test]
    fn the_region_narrows_onto_what_a_round_reached_and_stops_at_the_bound() {
        let mut bracket = bracket(false);
        let first = bracket.target();

        assert!(first > bracket.bound && first < 1.0, "{first}");

        // A round that reaches less than it asked for narrows onto what it reached, not what it asked for.
        let reached = first * 0.9;

        bracket.achieved(reached);

        let next = bracket.target();

        assert!(next < reached && next > bracket.bound, "{next}");

        // A region that nothing came back from is a soft end, so the next target is between it and the best.
        bracket.refused(next);

        let after = bracket.target();

        assert!(after > next && after < reached, "{after}");

        bracket.reached = bracket.bound;
        bracket.refused = bracket.bound;

        assert_eq!(bracket.target(), bracket.bound);
    }

    #[test]
    fn a_region_a_round_reached_proves_a_larger_scale() {
        let (mut bracket, _, _) = bracket_of(true);

        assert_eq!(bracket.target(), 1.0);
        assert!(
            bracket.scale < bracket.ceiling,
            "the opening scale leaves room to climb"
        );

        let opening = bracket.scale;

        // Well above the floor, so the round is narrowing and not at the floor.
        let reached = 0.9;

        bracket.achieved(reached);

        assert!(
            bracket.bound < reached,
            "the fixture leaves the round somewhere to narrow to"
        );
        assert!(
            (bracket.proven - (opening / reached).min(bracket.ceiling)).abs() < 1e-6,
            "{}",
            bracket.proven
        );
        assert!(bracket.worth_rescaling(), "a scale a tenth larger is worth the rebuild");

        assert!(bracket.target() < reached, "{}", bracket.target());
    }

    #[test]
    fn a_rescale_climbs_and_reopens_the_region() {
        let (mut bracket, footprints, options) = bracket_of(true);
        let opening = bracket.scale;

        bracket.achieved(0.9);
        bracket.rescale(bracket.proven, &footprints, &options);

        assert!(bracket.scale > opening, "{} is no climb from {opening}", bracket.scale);
        assert_eq!(bracket.reached, 1.0);
        assert!(bracket.probe, "a fresh scale owes a round on the whole sheet");
        assert_eq!(bracket.target(), 1.0);

        // The proved scale is now the scale the shapes moved to, so nothing more is needed until a round exceeds it.
        assert!(!bracket.worth_rescaling());
    }
}
