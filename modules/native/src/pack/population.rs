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

use std::cmp::Reverse;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::gpu::device::Device;
use crate::gpu::vulkan::pack::NONE;
use crate::gpu::vulkan::pack::scan::{self, Arena, Budget, CandidatePlan, Shapes};
use crate::gpu::vulkan::pack::shelf::{self, Clocks, MAX_HEIGHTS, ShelfBatch, ShelfClass};
use crate::gpu::vulkan::pipelines::Compute;
use crate::pack::atlas::Atlas;
use crate::pack::fill::{self, Choice, Placed};
use crate::pack::grid::{Limits, PackGrid};
use crate::pack::input::PackSettings;
use crate::pack::island::IslandSet;
use crate::pack::plan::PackPlan;
use crate::pack::tier::{self, Footprint};

// A candidate has one band phase per box height, which is the one dimension the shelves search over.
pub const BANDS: usize = MAX_HEIGHTS;

pub struct Pipelines {
    scan: Compute,
    shelf: Compute,
}

impl Pipelines {
    pub fn open(device: &mut Device) -> Result<Pipelines, String> {
        let scan = scan::pipeline(device)?;

        match shelf::pipeline(device) {
            Ok(shelf) => Ok(Pipelines { scan, shelf }),
            Err(error) => {
                scan.destroy(device);

                Err(error)
            }
        }
    }

    pub fn close(self, device: &mut Device) {
        self.shelf.destroy(device);
        self.scan.destroy(device);
    }
}

// Everything one global scale needs on the host: the islands the scan places,
// in slot order, and the boxes the shelves place, grouped into classes.
pub struct Prepared {
    pub scale: f32,
    pub grid: PackGrid,
    pub scanned: Vec<Choice>,
    pub boxed: Vec<Choice>,
    // Per boxed choice, the orientation it lies flat in.
    flat: Vec<usize>,
    // Per shelf item, the boxed choice it is.
    items: Vec<usize>,
    classes: Vec<ShelfClass>,
    pub orientations: u32,
    base: Atlas,
    kernel: Vec<u32>,
}

// Box heights, tallest first, merged into at most `MAX_HEIGHTS` groups. A merge raises
// the shorter group's boxes to the taller height, which only ever reserves more room
// than they need, and the pair merged each time is the pair that wastes the least.
fn bucket_heights(boxes: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut groups: Vec<(u32, u32, u64)> = Vec::new();

    for &(width, height) in boxes {
        match groups.last_mut() {
            Some(group) if group.1 == height => group.2 += u64::from(width),
            _ => groups.push((height, height, u64::from(width))),
        }
    }

    while groups.len() > MAX_HEIGHTS {
        let (index, _) = groups
            .windows(2)
            .enumerate()
            .map(|(index, pair)| (index, u64::from(pair[0].0 - pair[1].0) * pair[1].2))
            .min_by_key(|&(_, waste)| waste)
            .expect("more than one group");
        let shorter = groups.remove(index + 1);

        groups[index].1 = shorter.1;
        groups[index].2 += shorter.2;
    }

    // Each group as its height and the shortest height it covers.
    groups.into_iter().map(|(height, lowest, _)| (height, lowest)).collect()
}

impl Prepared {
    // `Err` names an island with no orientation that fits the image at all.
    pub fn new(
        set: &IslandSet,
        settings: &PackSettings,
        blueprint: &PackPlan,
        footprints: &[Footprint],
        island_scales: &[f32],
        scale: f32,
        grid: PackGrid,
    ) -> Result<Prepared, usize> {
        let scales: Vec<f32> = island_scales.iter().map(|&value| value * scale).collect();
        let tiers = tier::assign(footprints, settings, f64::from(scale), set.islands.len());
        let mut scanned = fill::choices(set, settings, &grid, &tiers.searched, &scales, &tiers.shaped, true);
        let filled = fill::choices(set, settings, &grid, &tiers.filled, &scales, &tiers.shaped, false);
        let (boxed, shaped): (Vec<Choice>, Vec<Choice>) = filled.into_iter().partition(|choice| choice.boxed);
        let limits = grid.limits(1.0);

        scanned.extend(shaped);

        for choice in scanned.iter().chain(&boxed) {
            let fits = choice
                .shapes
                .iter()
                .any(|shape| limits.last(shape.core_width, shape.core_height).is_some());

            if !fits {
                return Err(choice.island);
            }
        }

        let flat: Vec<usize> = boxed
            .iter()
            .map(|choice| {
                (0..choice.shapes.len())
                    .filter(|&index| {
                        limits
                            .last(choice.shapes[index].core_width, choice.shapes[index].core_height)
                            .is_some()
                    })
                    .min_by_key(|&index| {
                        (
                            choice.shapes[index].core_height,
                            Reverse(choice.shapes[index].core_width),
                        )
                    })
                    .expect("a box that fits")
            })
            .collect();
        let size = |item: usize| {
            let shape = &boxed[item].shapes[flat[item]];

            (shape.core_width, shape.core_height)
        };
        let mut items: Vec<usize> = (0..boxed.len()).collect();
        items.sort_by_key(|&item| (Reverse(size(item).1), Reverse(size(item).0)));

        let sizes: Vec<(u32, u32)> = items.iter().map(|&item| size(item)).collect();
        let buckets = bucket_heights(&sizes);
        let mut bucket = 0;
        let mut sized: Vec<(usize, u32, usize)> = Vec::with_capacity(items.len());

        for (&item, &(width, height)) in items.iter().zip(&sizes) {
            while height < buckets[bucket].1 {
                bucket += 1;
            }

            sized.push((bucket, width, item));
        }

        // Merging leaves the widths out of order inside a bucket,
        // and the shelves need each height's classes widest first.
        sized.sort_by_key(|&(bucket, width, item)| (bucket, Reverse(width), item));

        let mut classes: Vec<ShelfClass> = Vec::new();

        for (position, &(bucket, width, _)) in sized.iter().enumerate() {
            let height = buckets[bucket].0;

            match classes.last_mut() {
                Some(class) if class.width == width && class.height == height => class.count += 1,
                _ => classes.push(ShelfClass {
                    width,
                    height,
                    count: 1,
                    item_base: position as u32,
                    bucket: bucket as u32,
                }),
            }
        }

        let ordered: Vec<usize> = sized.iter().map(|&(_, _, item)| item).collect();

        let orientations = scanned
            .iter()
            .map(|choice| choice.shapes.len())
            .max()
            .unwrap_or(1)
            .max(1) as u32;
        let mut base = Atlas::new(&grid);

        fill::stamp_locked(&mut base, set, &grid, &blueprint.locked);

        Ok(Prepared {
            scale,
            grid,
            scanned,
            boxed,
            flat,
            items: ordered,
            classes,
            orientations,
            base,
            kernel: grid.kernel(),
        })
    }

    pub fn slots(&self) -> u32 {
        self.scanned.len() as u32
    }

    pub fn bytes_per_candidate(&self) -> u64 {
        let shelves = shelf::bytes_per_candidate(self.grid.height, self.items.len());

        Arena::bytes_per_candidate(self.grid.width, self.grid.height, self.orientations, self.slots()) + shelves
    }

    fn scan_shapes(&self) -> Vec<Option<&crate::pack::shape::Shape>> {
        let orientations = self.orientations as usize;
        let mut shapes = Vec::with_capacity(self.scanned.len() * orientations);

        for choice in &self.scanned {
            for index in 0..orientations {
                shapes.push(choice.shapes.get(index));
            }
        }

        shapes
    }
}

// The GPU side of one prepared scale: the shapes and the maps, reused in every round.
pub struct Population {
    shapes: Shapes,
    arena: Arena,
    pub capacity: u32,
}

impl Population {
    pub fn open(
        device: &mut Device,
        pipelines: &Pipelines,
        prepared: &Prepared,
        capacity: u32,
    ) -> Result<Population, String> {
        let shapes = Shapes::upload(device, &prepared.scan_shapes(), prepared.orientations)?;
        let arena = match Arena::open(
            device,
            capacity,
            prepared.slots(),
            prepared.orientations,
            &prepared.base,
        ) {
            Ok(arena) => arena,
            Err(error) => {
                shapes.free(device);

                return Err(error);
            }
        };
        let population = Population {
            shapes,
            arena,
            capacity,
        };

        if let Err(error) = scan::warm_up(device, &pipelines.scan, &population.shapes, &population.arena) {
            population.free(device);

            return Err(error);
        }

        Ok(population)
    }

    pub fn free(self, device: &mut Device) {
        self.arena.free(device);
        self.shapes.free(device);
    }
}

pub struct Clock {
    scan: Budget,
    shelves: Clocks,
}

impl Clock {
    pub fn new() -> Clock {
        Clock {
            scan: Budget::new(scan::SUBMIT_TARGET),
            shelves: Clocks::new(scan::SUBMIT_TARGET, None, None),
        }
    }
}

impl Default for Clock {
    fn default() -> Clock {
        Clock::new()
    }
}

// One candidate: its scan order as slots, and a band phase per box height.
pub struct Batch {
    pub region: f32,
    pub orders: Vec<u32>,
    pub offsets: Vec<u32>,
}

// What a candidate came to. `extent` is the far corner of everything it placed, in cells.
#[derive(Clone, Copy, Debug)]
pub struct Outcome {
    pub failed: Option<usize>,
    pub extent_x: u32,
    pub extent_y: u32,
}

impl Outcome {
    pub fn feasible(&self) -> bool {
        self.failed.is_none()
    }
}

// A batch's results, and the shelf placements the best candidate is read from.
pub struct Answers {
    pub outcomes: Vec<Outcome>,
    shelved: Vec<u32>,
}

pub fn run(
    device: &mut Device,
    pipelines: &Pipelines,
    prepared: &Prepared,
    population: &mut Population,
    batch: &Batch,
    clock: &mut Clock,
) -> Result<Answers, String> {
    let slots = prepared.slots() as usize;
    let candidates = batch.orders.len() / slots.max(1);
    let limits: Limits = prepared.grid.limits(batch.region);
    let plans: Vec<CandidatePlan> = (0..candidates as u32)
        .map(|candidate| CandidatePlan {
            order_offset: candidate * slots as u32,
            entry_base: 0,
            low_x: limits.low_x,
            low_y: limits.low_y,
            high_x: limits.high_x,
            high_y: limits.high_y,
            ..CandidatePlan::default()
        })
        .collect();

    let states = scan::run(
        device,
        &pipelines.scan,
        &population.shapes,
        &mut population.arena,
        &batch.orders,
        &plans,
        &mut clock.scan,
    )?;
    let items = prepared.items.len();
    let shelved = if prepared.classes.is_empty() {
        Vec::new()
    } else {
        let shelf_batch = ShelfBatch {
            classes: &prepared.classes,
            items: items as u32,
            offsets: &batch.offsets,
            kernel: &prepared.kernel,
            limits,
        };

        shelf::run(
            device,
            &pipelines.shelf,
            &population.arena,
            candidates as u32,
            &shelf_batch,
            &mut clock.shelves,
        )?
    };

    let outcomes = states
        .iter()
        .enumerate()
        .map(|(candidate, state)| {
            let mut outcome = Outcome {
                failed: None,
                extent_x: 0,
                extent_y: 0,
            };

            if state.status != scan::STATUS_RUNNING {
                let slot = batch.orders[candidate * slots + state.failed_step as usize] as usize;

                outcome.failed = Some(prepared.scanned[slot].island);

                return outcome;
            }

            if slots > 0 {
                outcome.extent_x = state.box_max_x;
                outcome.extent_y = state.box_max_y;
            }

            for class in &prepared.classes {
                for position in class.item_base as usize..(class.item_base + class.count) as usize {
                    let at = (candidate * items + position) * 2;
                    let (x, y) = (shelved[at], shelved[at + 1]);

                    if x == NONE {
                        outcome.failed = Some(prepared.boxed[prepared.items[position]].island);

                        return outcome;
                    }

                    outcome.extent_x = outcome.extent_x.max(x + class.width);
                    outcome.extent_y = outcome.extent_y.max(y + class.height);
                }
            }

            outcome
        })
        .collect();

    Ok(Answers { outcomes, shelved })
}

static REFUSAL_REPORTED: AtomicBool = AtomicBool::new(false);

// A candidate's layout, read back while the maps still hold it, or `None` if the layout breaks the map.
//
// The layout is replayed on the host's own map before it is used: every island's core must be on cells that the locked
// islands and the islands placed before it left free. The GPU's maps are built to give the same answer, so this never
// refuses a layout from a card that runs the shaders correctly. A layout it refuses would overlap, and below the texel
// grid nothing else would catch it, because only a settled layout is measured before it is used. Each island blocks
// its core grown by a symmetric disc, so a pair collides in either order, and the order of the replay does not matter.
pub fn placements(
    device: &mut Device,
    prepared: &Prepared,
    population: &Population,
    batch: &Batch,
    answers: &Answers,
    candidate: usize,
) -> Result<Option<Vec<Placed>>, String> {
    let slots = prepared.slots() as usize;
    let steps = population.arena.read_steps(device, candidate as u32)?;
    let order = &batch.orders[candidate * slots..(candidate + 1) * slots];
    let items = prepared.items.len();
    let mut placed = Vec::with_capacity(slots + items);
    let mut atlas = prepared.base.clone();
    let scanned = steps.iter().enumerate().map(|(step, found)| {
        (
            "scan",
            &prepared.scanned[order[step] as usize],
            found.orientation as usize,
            found.x,
            found.y,
        )
    });
    let shelved = prepared.items.iter().enumerate().map(|(position, &item)| {
        let at = (candidate * items + position) * 2;

        (
            "shelf",
            &prepared.boxed[item],
            prepared.flat[item],
            answers.shelved[at],
            answers.shelved[at + 1],
        )
    });

    for (pass, choice, index, x, y) in scanned.chain(shelved) {
        let shape = &choice.shapes[index];

        if !atlas.fits(shape, x, y) {
            // The first refusal only, which is enough for a report to say which pass placed the island
            // wrongly, and a search that refuses every round would otherwise print a line each time.
            if !REFUSAL_REPORTED.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "uven: the {pass} pass placed island {} at ({x}, {y}) in orientation {index} on blocked cells \
                     of a {} × {} grid",
                    choice.island, prepared.grid.width, prepared.grid.height
                );
            }

            return Ok(None);
        }

        atlas.commit(shape, x, y);
        placed.push(Placed {
            island: choice.island,
            orientation: choice.orientations[index],
            scale: choice.scale,
            origin_x: shape.origin_x,
            origin_y: shape.origin_y,
            x,
            y,
        });
    }

    Ok(Some(placed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heights_merge_into_the_shader_limit_and_only_ever_rise() {
        let boxes: Vec<(u32, u32)> = (0..80u32).rev().map(|height| (4 + height % 3, height + 1)).collect();
        let buckets = bucket_heights(&boxes);

        assert_eq!(buckets.len(), MAX_HEIGHTS);

        for &(_, height) in &boxes {
            let (bucket, _) = buckets.iter().find(|&&(_, lowest)| lowest <= height).expect("a bucket");

            assert!(*bucket >= height, "a box of {height} was put in a bucket of {bucket}");
        }
    }

    #[test]
    fn few_heights_keep_their_own_buckets() {
        let buckets = bucket_heights(&[(3, 9), (2, 9), (5, 4), (1, 1)]);

        assert_eq!(buckets, vec![(9, 9), (4, 4), (1, 1)]);
    }
}
