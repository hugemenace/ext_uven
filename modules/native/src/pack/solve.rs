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

use std::f64::consts::PI;
use std::time::Instant;

use crate::math::vec2::Vec2;
use crate::pack::input::{DENSITY_TARGET, PADDING_AUTOMATIC, PackSettings, SCALE_PRESERVE, SolveSettings};
use crate::pack::island::{Island, IslandSet};
use crate::pack::mask;
use crate::pack::plan;
use crate::pack::search::{self, PackError};
use crate::progress::Progress;

// How many rounds a tier gets to find a fit before it counts as a miss. A size that fits nearly always
// fits in the first round, and the extra rounds are the cost of being sure that a size does not fit.
const TRIAL_ROUNDS: u32 = 6;

// Square, 2:1, 4:1 and their transposes.
const RATIOS: [(u32, u32); 5] = [(1, 1), (2, 1), (1, 2), (4, 1), (1, 4)];

// Two candidates that differ trivially can be a ULP apart, so one must be clearly better before
// it is preferred. Near-equal candidates then tie, and the tie goes to the smaller image.
const FILL_MARGIN: f32 = 1e-4;

// The density is stored in px/m and shown in px/cm, which is the unit the panel uses.
const PX_PER_CM_PER_PX_PER_M: f32 = 0.01;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Status {
    Untested,
    TooSmall,
    DoesNotFit,
    Fits,
    WithinTolerance,
}

impl Status {
    pub fn code(self) -> &'static str {
        match self {
            Status::Untested => "untested",
            Status::TooSmall => "too_small",
            Status::DoesNotFit => "does_not_fit",
            Status::Fits => "fits",
            Status::WithinTolerance => "within_tolerance",
        }
    }
}

// `required` is the hard lower bound as a fraction of the usable area,
// so a row can say it needs 118% of the image without running a pack.
//
// `fill` is derived and not measured. At a fixed target density, an island's texel area does not depend
// on the resolution, so the set's total area is the same on any image, and the fill is that total
// divided by the image's usable area. It is exact, costs nothing, and is the value the row reports.
//
// `density` is the density a trial pack proved the image at: the target, or, for a size that only fits
// within the tolerance, the lower density it was tried at, which `fill` is then measured against too.
#[derive(Clone)]
pub struct Candidate {
    pub width: u32,
    pub height: u32,
    pub padding: u32,
    pub border: u32,
    pub required: f64,
    pub fill: f32,
    pub density: f32,
    pub status: Status,
    // A size that misses at the target density stays `Untested` until it is tried
    // within the tolerance, so this keeps the exact trial from running twice.
    pub exact_tried: bool,
}

// `candidates` is every size considered, whatever happened to it. `rows` is the
// report: the sizes that work, in candidate order. `winner` indexes `candidates`.
pub struct Solution {
    pub candidates: Vec<Candidate>,
    pub rows: Vec<usize>,
    pub winner: Option<usize>,
    pub message: Option<String>,
    pub packs_run: usize,
}

// The part of the bound that does not depend on which image size is chosen. At a fixed target density, neither an
// island's texel area nor its texel perimeter depends on the resolution, which is what makes the search well-defined.
struct Demand {
    islands: usize,
    texel_area: f64,
    perimeter: f64,
    // Islands whose UV area is fixed and not their texel area: the locked islands, which
    // cannot be rescaled, and any island with no measurable density to normalise. Their
    // texel footprint grows with the image, so they enter the bound as a fraction of it.
    fixed_fraction: f64,
}

fn intersection(from: Vec2, to: Vec2, axis: usize, bound: f32) -> Vec2 {
    let (start, end) = if axis == 0 { (from.x, to.x) } else { (from.y, to.y) };
    let span = end - start;
    let along = if span.abs() < 1e-12 {
        0.0
    } else {
        (bound - start) / span
    };

    from + (to - from) * along.clamp(0.0, 1.0)
}

// Sutherland–Hodgman against the four edges of the unit square.
fn clip_to_tile(points: &[Vec2]) -> Vec<Vec2> {
    let mut polygon = points.to_vec();

    for &(axis, bound, keep_greater) in &[(0usize, 0.0f32, true), (0, 1.0, false), (1, 0.0, true), (1, 1.0, false)] {
        if polygon.is_empty() {
            break;
        }

        let inside = |point: Vec2| {
            let value = if axis == 0 { point.x } else { point.y };

            if keep_greater { value >= bound } else { value <= bound }
        };

        let mut clipped: Vec<Vec2> = Vec::with_capacity(polygon.len() + 1);
        let mut previous = *polygon.last().expect("a non-empty polygon");

        for &current in &polygon {
            if inside(current) {
                if !inside(previous) {
                    clipped.push(intersection(previous, current, axis, bound));
                }

                clipped.push(current);
            } else if inside(previous) {
                clipped.push(intersection(previous, current, axis, bound));
            }

            previous = current;
        }

        polygon = clipped;
    }

    polygon
}

fn polygon_area(points: &[Vec2]) -> f64 {
    if points.len() < 3 {
        return 0.0;
    }

    let mut total = 0.0f64;
    let mut previous = points[points.len() - 1];

    for &current in points {
        total += previous.cross(current) as f64;
        previous = current;
    }

    (total * 0.5).abs()
}

// A locked island placed outside the tile is clipped away and not rasterised, so counting its whole UV
// area against the image would overstate what it takes, and an overstatement rejects a size that would
// have fit. Clipping is exact, and unlike a rasterised count, it does not depend on the resolution.
fn tile_area(set: &IslandSet, island: &Island) -> f64 {
    island
        .triangles
        .iter()
        .map(|&index| {
            let triangle = set.triangles[index as usize];
            let points = [
                set.uvs[triangle[0] as usize],
                set.uvs[triangle[1] as usize],
                set.uvs[triangle[2] as usize],
            ];

            polygon_area(&clip_to_tile(&points))
        })
        .sum()
}

fn demand(set: &IslandSet, settings: &PackSettings, blueprint: &plan::PackPlan) -> Demand {
    let density = settings.density_target as f64;
    let mut demand = Demand {
        islands: 0,
        texel_area: 0.0,
        perimeter: 0.0,
        fixed_fraction: 0.0,
    };

    for &index in blueprint.order() {
        let island = &set.islands[index];
        demand.islands += 1;

        // An island with no 3D area cannot be normalised and keeps the scale it arrived
        // with, so its UV area is the fixed quantity, exactly as for a locked island.
        if island.uv_area > 0.0 && island.area_3d > 0.0 {
            let ratio = island.area_3d as f64 / island.uv_area as f64;
            demand.texel_area += density * density * island.area_3d as f64;
            demand.perimeter += island.hull_perimeter as f64 * density * ratio.sqrt();
        } else {
            demand.fixed_fraction += island.uv_area.max(0.0) as f64;
        }
    }

    // Stacked members stack onto a representative and take no area of their own, so the
    // plan's order is exactly the set to sum over. Testing where an island is would not
    // work: a member with no tile offset is on top of its representative inside the tile.
    for (index, &locked) in blueprint.locked.iter().enumerate() {
        if locked {
            demand.fixed_fraction += tile_area(set, &set.islands[index]);
        }
    }

    demand
}

// A hard lower bound: the Minkowski sum of each island with a disc of radius `padding`, against the usable area.
// Every term is an underestimate on purpose, because an overestimating bound rejects a size that would have fit,
// and returns a larger texture than needed without saying so, which is the failure this feature exists to prevent.
fn required(demand: &Demand, width: u32, height: u32, padding: u32, border: u32) -> (f64, f64) {
    let sheet = width as f64 * height as f64;
    let usable = (width.saturating_sub(border * 2) as f64) * (height.saturating_sub(border * 2) as f64);
    // Corners are counted at what the digital disc sets, and not at the area of a round disc. The digital
    // disc is inside the round one, so the round value would count cells that no pack will ever use.
    let corners = mask::disc_corner_cells(padding) as f64;
    let padding = padding as f64;

    // A perimeter in texels is only the same in every direction on a square image. On a
    // 4:1 image, it depends on which way the island lies. Counting it along the shorter
    // axis gives the smallest value it could be, which keeps this term an underestimate.
    let axis = width.min(height) as f64 / sheet.sqrt();

    let need = demand.texel_area
        + demand.perimeter * padding * axis
        + demand.islands as f64 * corners
        + demand.fixed_fraction * sheet;

    (need, usable)
}

// Why no texture size can work, if that is the case. Under automatic padding, the gutter doubles with every mip
// level, so the padding grows with the image, and a large enough island count makes every size fail. Locked
// islands do the same, taking a constant fraction of any image size. Past the point where the two together need
// more than the image, naming the cause makes the result understandable and gives the user something to change.
//
// This uses the round disc where `required` uses the digital one, because the
// difference between them is a shrinking share of a growing image. That makes it a
// limit and not a test of any one size, so the caller checks the sizes on offer first.
//
// The border is not counted, since leaving out something that only takes area
// away keeps this on the side of accepting a size and not rejecting one.
fn impossible(demand: &Demand, settings: &SolveSettings) -> Option<String> {
    // A mip step is only taken while the next level's longest axis is still at least the smallest
    // useful size, which limits the padding from below. The longest axis is never shorter than
    // the geometric mean of the two axes, so the coefficient holds on any image shape.
    let padding_coefficient = if settings.padding_mode == PADDING_AUTOMATIC {
        let gutter = settings.safety_gutter as f64;
        let useful = settings.smallest_useful_size as f64 * settings.smallest_useful_size as f64;

        demand.islands as f64 * PI * gutter * gutter / (4.0 * useful)
    } else {
        0.0
    };

    if 1.0 - padding_coefficient - demand.fixed_fraction > 0.0 {
        return None;
    }

    if demand.fixed_fraction >= padding_coefficient {
        return Some(format!(
            "Locked UV islands cover {:.0}% of the tile, leaving no room for the rest",
            demand.fixed_fraction * 100.0
        ));
    }

    Some(format!(
        "The Safety Gutter is too large for {} UV islands at any texture size",
        demand.islands
    ))
}

fn candidate_sizes(settings: &SolveSettings) -> Vec<(u32, u32)> {
    let mut bases: Vec<u32> = Vec::new();
    let mut base = 1u32;

    while base <= settings.maximum_size {
        bases.push(base);

        // Sizes that are not powers of two are only offered as the half step between two
        // powers of two, since most engines still want powers of two for mipmapping.
        if settings.allow_non_pot {
            bases.push(base + base / 2);
        }

        base *= 2;
    }

    let mut pairs: Vec<(u32, u32)> = Vec::new();

    for base in bases {
        for (wide, tall) in RATIOS {
            let width = base.saturating_mul(wide);
            let height = base.saturating_mul(tall);
            let within = |value: u32| value >= settings.minimum_size && value <= settings.maximum_size;

            if within(width) && within(height) {
                pairs.push((width, height));
            }
        }
    }

    // Wide before tall at one texel count, so an aspect ratio tie goes to the wide image.
    pairs.sort_unstable_by_key(|&(width, height)| (width as u64 * height as u64, height, width));
    pairs.dedup();

    pairs
}

fn candidate_settings(settings: &PackSettings, candidate: &Candidate, rounds: u32) -> PackSettings {
    let mut trial = settings.clone();
    trial.resolution_x = candidate.width;
    trial.resolution_y = candidate.height;
    trial.padding_texels = candidate.padding;
    trial.border_texels = candidate.border;
    trial.round_limit = rounds;
    trial.search_seconds = 0.0;
    trial.stall_seconds = 0.0;

    trial
}

// The tolerance is an area, the same unit as `required`, and texel area changes with the square of the density.
fn relaxed_settings(settings: &PackSettings, tolerance: f32) -> PackSettings {
    let mut relaxed = settings.clone();
    relaxed.density_target = settings.density_target / (1.0 + tolerance).sqrt();

    relaxed
}

fn run(
    trial: &mut search::Trial<'_>,
    settings: &PackSettings,
    candidate: &Candidate,
    progress: &Progress,
    packs: &mut usize,
) -> Result<bool, PackError> {
    *packs += 1;

    // Counted where the trial ends and not where it starts, so the bar shows the trials that
    // are done. Otherwise a solve with one candidate would show 100% for its whole run.
    let fits = trial.fits(&candidate_settings(settings, candidate, TRIAL_ROUNDS))?;

    progress.set_done(*packs);

    Ok(fits)
}

// `exact_only` asks whether the size fits at the target density and
// leaves the tolerance untried, so a later pass can still try it.
fn evaluate(
    trial: &mut search::Trial<'_>,
    settings: &PackSettings,
    solve_settings: &SolveSettings,
    candidate: &mut Candidate,
    exact_only: bool,
    progress: &Progress,
    packs: &mut usize,
) -> Result<bool, PackError> {
    match candidate.status {
        Status::Fits => return Ok(true),
        Status::WithinTolerance => return Ok(!exact_only),
        Status::TooSmall | Status::DoesNotFit => return Ok(false),
        Status::Untested => {}
    }

    if !candidate.exact_tried && candidate.required <= 1.0 {
        candidate.exact_tried = true;

        if run(trial, settings, candidate, progress, packs)? {
            candidate.status = Status::Fits;

            return Ok(true);
        }
    }

    let tolerance = solve_settings.tolerance;

    if exact_only && tolerance > 0.0 {
        return Ok(false);
    }

    let relaxed = relaxed_settings(settings, tolerance);
    let fits = tolerance > 0.0 && run(trial, &relaxed, candidate, progress, packs)?;

    if fits {
        candidate.status = Status::WithinTolerance;
        candidate.density = relaxed.density_target;
        candidate.fill /= 1.0 + tolerance;
    } else {
        candidate.status = Status::DoesNotFit;
    }

    Ok(fits)
}

// If the time runs out during the search, the tiers that were tested stay on the report and
// nothing is said about the others, so no size is reported as the winner without a trial.
fn expired(settings: &SolveSettings, started: Instant, progress: &Progress) -> bool {
    if progress.is_cancelled() {
        return true;
    }

    if settings.search_seconds <= 0.0 {
        return false;
    }

    started.elapsed().as_secs_f32() >= settings.search_seconds
}

// A tier is every candidate with the same texel count, which is the choice of aspect ratio at one image size.
// Fitting is monotonic in the texel count but not across aspect ratios at one count, so a tier fits if any of its
// candidates does, and each one must be tried, without assuming that the square one gives the result for the rest.
fn tiers_of(candidates: &[Candidate]) -> Vec<Vec<usize>> {
    let mut tiers: Vec<Vec<usize>> = Vec::new();
    let mut previous = 0u64;

    for (index, candidate) in candidates.iter().enumerate() {
        let texels = candidate.width as u64 * candidate.height as u64;

        if tiers.is_empty() || texels != previous {
            tiers.push(Vec::new());
            previous = texels;
        }

        tiers.last_mut().expect("a tier").push(index);
    }

    tiers
}

#[allow(clippy::too_many_arguments)]
fn tier_fits(
    trial: &mut search::Trial<'_>,
    settings: &PackSettings,
    solve_settings: &SolveSettings,
    candidates: &mut [Candidate],
    tier: &[usize],
    exact_only: bool,
    progress: &Progress,
    packs: &mut usize,
) -> Result<bool, PackError> {
    for &index in tier {
        if evaluate(
            trial,
            settings,
            solve_settings,
            &mut candidates[index],
            exact_only,
            progress,
            packs,
        )? {
            return Ok(true);
        }
    }

    Ok(false)
}

// Binary search for the smallest tier from `from` onward that fits. Results are cached on the candidates, so testing
// a tier again costs nothing. Every candidate in the tier it finds is then tried, since the report lists them all.
#[allow(clippy::too_many_arguments)]
fn smallest_tier(
    trial: &mut search::Trial<'_>,
    settings: &PackSettings,
    solve_settings: &SolveSettings,
    candidates: &mut [Candidate],
    tiers: &[Vec<usize>],
    from: usize,
    exact_only: bool,
    started: Instant,
    progress: &Progress,
    packs: &mut usize,
) -> Result<usize, PackError> {
    let mut low = from;
    let mut high = tiers.len();

    while low < high && !expired(solve_settings, started, progress) {
        let middle = (low + high) / 2;

        if tier_fits(
            trial,
            settings,
            solve_settings,
            candidates,
            &tiers[middle],
            exact_only,
            progress,
            packs,
        )? {
            high = middle;
        } else {
            low = middle + 1;
        }
    }

    if low < tiers.len() {
        for &index in &tiers[low] {
            if expired(solve_settings, started, progress) {
                break;
            }

            evaluate(
                trial,
                settings,
                solve_settings,
                &mut candidates[index],
                exact_only,
                progress,
                packs,
            )?;
        }
    }

    Ok(low)
}

pub fn solve(
    set: &IslandSet,
    settings: &PackSettings,
    solve_settings: &SolveSettings,
    progress: &Progress,
) -> Result<Solution, PackError> {
    if set.islands.is_empty() {
        return Err(PackError::NoIslands);
    }

    // Only normalisation to an absolute target under Preserve gives a well-defined
    // problem. In every other combination, an island's texel area grows with the image,
    // so the fill is the same for every candidate, and there is no winner to find.
    if !settings.normalize_density
        || settings.scale_mode != SCALE_PRESERVE
        || settings.density_mode != DENSITY_TARGET
        || !settings.density_target.is_finite()
        || settings.density_target <= 0.0
    {
        return Err(PackError::NoTarget);
    }

    let blueprint = plan::plan(set, settings);

    if blueprint.order().is_empty() {
        return Err(PackError::NoIslands);
    }

    let demand = demand(set, settings, &blueprint);

    let mut candidates: Vec<Candidate> = candidate_sizes(solve_settings)
        .into_iter()
        .map(|(width, height)| {
            let padding = solve_settings.padding_texels(settings, width, height);
            let border = solve_settings.border_texels(settings, width, height);
            let (need, usable) = required(&demand, width, height, padding, border);

            Candidate {
                width,
                height,
                padding,
                border,
                required: if usable > 0.0 { need / usable } else { f64::INFINITY },
                fill: if usable > 0.0 {
                    (demand.texel_area / usable) as f32
                } else {
                    0.0
                },
                density: settings.density_target,
                status: if usable > 0.0 && need <= usable * (1.0 + solve_settings.tolerance as f64) {
                    Status::Untested
                } else {
                    Status::TooSmall
                },
                exact_tried: false,
            }
        })
        .collect();

    // Checked before any trial pack, because if no size can work, packing the whole list only
    // wastes the user's time before a failure that names no cause. `required` is still checked
    // first: it measures the padding at the size in question, where `impossible` only knows
    // what an infinitely large image would lose, and near the boundary the two disagree.
    let admitted = candidates.iter().any(|candidate| candidate.status != Status::TooSmall);

    if !admitted && let Some(message) = impossible(&demand, solve_settings) {
        return Ok(Solution {
            candidates: Vec::new(),
            rows: Vec::new(),
            winner: None,
            message: Some(message),
            packs_run: 0,
        });
    }

    let tiers = tiers_of(&candidates);
    let mut packs = 0usize;

    // An upper limit on the trial packs, and the binary search will not need them all. A size
    // inside the bound can take two trials: one at the target density and one within the tolerance.
    let tolerant = solve_settings.tolerance > 0.0;

    progress.set_total(
        candidates
            .iter()
            .filter(|candidate| candidate.status == Status::Untested)
            .map(|candidate| 1 + usize::from(tolerant && candidate.required <= 1.0))
            .sum(),
    );

    let started = Instant::now();
    let (low, exact) = search::with_trial(set, &blueprint, |trial| {
        let low = smallest_tier(
            trial,
            settings,
            solve_settings,
            &mut candidates,
            &tiers,
            0,
            false,
            started,
            progress,
            &mut packs,
        )?;

        // A size that only fits within the tolerance is a compromise, so the smallest
        // size that needs no tolerance is looked for above it and offered too.
        let fits_as_is = |candidates: &[Candidate], tier: usize| {
            tiers[tier]
                .iter()
                .any(|&index| candidates[index].status == Status::Fits)
        };

        let exact = if low < tiers.len() && !fits_as_is(&candidates, low) {
            smallest_tier(
                trial,
                settings,
                solve_settings,
                &mut candidates,
                &tiers,
                low + 1,
                true,
                started,
                progress,
                &mut packs,
            )?
        } else {
            low
        };

        Ok((low, exact))
    })?;

    let works = |candidate: &Candidate| matches!(candidate.status, Status::Fits | Status::WithinTolerance);
    let mut rows: Vec<usize> = Vec::new();

    if low < tiers.len() {
        rows.extend(tiers[low].iter().copied().filter(|&index| works(&candidates[index])));
    }

    if exact != low && exact < tiers.len() {
        rows.extend(
            tiers[exact]
                .iter()
                .copied()
                .filter(|&index| candidates[index].status == Status::Fits),
        );
    }

    // A tall image is only offered if the matching wide image does not work.
    let wide_works = |candidate: &Candidate| {
        rows.iter()
            .any(|&index| candidates[index].width == candidate.height && candidates[index].height == candidate.width)
    };

    let rows: Vec<usize> = rows
        .iter()
        .copied()
        .filter(|&index| candidates[index].height <= candidates[index].width || !wide_works(&candidates[index]))
        .collect();

    // The winner is the smallest size that works, and the aspect ratio is chosen by headroom: the
    // candidate that fits with the most usable area left over, preferring one that needs no tolerance.
    //
    // That means the lowest fill, not the highest. At a fixed density, the island area is a
    // constant, so the fill is that constant divided by the usable area, and at a fixed texel
    // count the usable area is largest on the squarest image. Preferring the highest fill would
    // return the most extreme aspect ratio every time, only because its border takes more of it.
    let mut winner: Option<usize> = None;

    for &index in &rows {
        if low >= tiers.len() || !tiers[low].contains(&index) {
            continue;
        }

        let better = winner.is_none_or(|current| {
            let candidate = &candidates[index];
            let incumbent = &candidates[current];
            let as_is = |candidate: &Candidate| candidate.status == Status::Fits;

            (as_is(candidate) && !as_is(incumbent))
                || (as_is(candidate) == as_is(incumbent) && candidate.fill < incumbent.fill - FILL_MARGIN)
        });

        if better {
            winner = Some(index);
        }
    }

    let message = match winner {
        Some(_) => None,
        // The density is stored in px/m and shown in px/cm, which is the unit the panel uses.
        None => Some(match candidates.last() {
            Some(largest) => format!(
                "No texture size up to {} × {} fits {} UV islands at {:.2} px/cm",
                largest.width,
                largest.height,
                demand.islands,
                settings.density_target * PX_PER_CM_PER_PX_PER_M
            ),
            None => "No texture sizes to try between Minimum Size and Maximum Size".to_string(),
        }),
    };

    Ok(Solution {
        candidates,
        rows,
        winner,
        message,
        packs_run: packs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::input::{LOCK_PINNED, PADDING_MANUAL};
    use crate::pack::island::extract;
    use crate::pack::test_support::{grid_of_quads, pin_quads, settings};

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
        options.normalize_density = true;
        options.density_mode = DENSITY_TARGET;
        options.density_target = target;

        options
    }

    #[test]
    fn the_candidate_list_is_ascending_and_carries_both_orientations() {
        let sizes = candidate_sizes(&solve_settings());

        assert!(sizes.contains(&(1024, 256)) && sizes.contains(&(256, 1024)));
        assert!(sizes.contains(&(512, 512)));

        let wide = sizes.iter().position(|&size| size == (1024, 256));
        let tall = sizes.iter().position(|&size| size == (256, 1024));

        assert!(wide < tall, "a wide sheet must come before its tall twin");

        for pair in sizes.windows(2) {
            let left = pair[0].0 as u64 * pair[0].1 as u64;
            let right = pair[1].0 as u64 * pair[1].1 as u64;

            assert!(left <= right, "{pair:?} is out of order");
        }
    }

    #[test]
    fn automatic_padding_doubles_per_protected_mip_level() {
        let options = settings(1024, 1024, 0);
        let mut solve_options = solve_settings();
        solve_options.padding_mode = PADDING_AUTOMATIC;

        for (width, height, padding, border) in [
            (2048, 2048, 32, 16),
            (1024, 1024, 16, 8),
            (128, 128, 2, 1),
            (64, 64, 2, 1),
            (2048, 256, 32, 16),
            (256, 2048, 32, 16),
        ] {
            assert_eq!(
                solve_options.padding_texels(&options, width, height),
                padding,
                "{width} × {height}"
            );
            assert_eq!(
                solve_options.border_texels(&options, width, height),
                border,
                "{width} × {height}"
            );
        }

        solve_options.safety_gutter = 3;

        assert_eq!(solve_options.padding_texels(&options, 512, 512), 12);
        assert_eq!(solve_options.border_texels(&options, 128, 128), 2);
    }

    #[test]
    fn manual_padding_is_taken_as_given() {
        let mut options = settings(1024, 1024, 7);
        options.border_texels = 3;

        assert_eq!(solve_settings().padding_texels(&options, 2048, 2048), 7);
        assert_eq!(solve_settings().border_texels(&options, 2048, 2048), 3);
    }

    // Near the boundary, the limit and the per-size bound disagree, and a size
    // that the bound accepts must be packed, and not declared impossible.
    #[test]
    fn a_size_the_bound_admits_outranks_the_impossibility_check() {
        let options = settings(1024, 1024, 0);
        let mut solve_options = solve_settings();
        solve_options.padding_mode = PADDING_AUTOMATIC;
        // 1024 is just under two useful sizes, so it takes no mip step, and
        // the gutter is as small a share of the image as the limit assumes.
        solve_options.smallest_useful_size = 513;
        solve_options.safety_gutter = 16;

        // An island count that puts the limit slightly over the whole image.
        let demand = Demand {
            islands: 1310,
            texel_area: 0.0,
            perimeter: 0.0,
            fixed_fraction: 0.0,
        };

        let padding = solve_options.padding_texels(&options, 1024, 1024);
        let border = solve_options.border_texels(&options, 1024, 1024);
        let (need, usable) = required(&demand, 1024, 1024, padding, border);

        assert!(impossible(&demand, &solve_options).is_some());
        assert!(need <= usable, "{need} against {usable}");
    }

    #[test]
    fn a_safety_gutter_that_can_never_fit_is_named_without_packing() {
        let set = extract(&[grid_of_quads(4, 4, 0.05)], false);
        let options = density_settings(48.0);
        let mut solve_options = solve_settings();
        solve_options.padding_mode = PADDING_AUTOMATIC;
        solve_options.smallest_useful_size = 16;
        solve_options.safety_gutter = 16;

        let solution = solve(&set, &options, &solve_options, &Progress::default()).expect("solve");

        assert!(solution.winner.is_none());
        assert_eq!(solution.packs_run, 0);
        assert!(solution.message.expect("a reason").contains("Safety Gutter"));
    }

    #[test]
    fn locked_islands_that_fill_the_tile_are_named_rather_than_walked() {
        // A small free island as well, so there is still something to
        // place. A pack with nothing to place is a different failure.
        let mut covered = grid_of_quads(1, 1, 1.0);
        pin_quads(&mut covered, &[0]);

        let set = extract(&[covered, grid_of_quads(1, 1, 0.1)], false);
        let mut options = density_settings(48.0);
        options.lock_mode = LOCK_PINNED;

        let solution = solve(&set, &options, &solve_settings(), &Progress::default()).expect("solve");

        assert!(solution.winner.is_none());
        assert!(solution.message.expect("a reason").contains("Locked UV islands"));
    }

    #[test]
    fn a_locked_island_outside_the_tile_costs_the_sheet_nothing() {
        let mut mesh = grid_of_quads(2, 2, 0.2);

        for corner in 0..4 {
            mesh.corner_uvs[corner].x += 3.0;
        }

        pin_quads(&mut mesh, &[0]);

        let set = extract(&[mesh], false);
        let mut options = density_settings(48.0);
        options.lock_mode = LOCK_PINNED;

        let plan = plan::plan(&set, &options);

        assert_eq!(plan.locked_count, 1);
        assert!(demand(&set, &options, &plan).fixed_fraction < 1e-6);
    }

    #[test]
    fn a_pack_that_is_not_at_a_fixed_target_density_has_no_answer_to_give() {
        let set = extract(&[grid_of_quads(2, 2, 0.05)], false);
        let mut options = density_settings(48.0);
        options.normalize_density = false;

        assert!(matches!(
            solve(&set, &options, &solve_settings(), &Progress::default()),
            Err(PackError::NoTarget)
        ));
    }
}

// Over random island sets, both testing the same failure: a result that works but is larger than
// it needed to be, which no smoke test catches, because the texture it returns packs correctly.
#[cfg(test)]
mod properties {
    use super::*;
    use crate::gpu::device;
    use crate::math::aabb::Aabb2;
    use crate::pack::density;
    use crate::pack::input::{Grid, PADDING_MANUAL};
    use crate::pack::island::extract;
    use crate::pack::mask::{dilate_disc, rasterize};
    use crate::pack::test_support::{settings, varied_quads};
    use proptest::prelude::*;

    #[derive(Clone, Debug)]
    struct Case {
        sizes: Vec<(f32, f32)>,
        density: f32,
        minimum_size: u32,
        maximum_size: u32,
    }

    prop_compose! {
        // No pinned quads, and every island has real area on both sides, so
        // `fixed_fraction` is zero and the bound reduces to the island terms alone.
        fn a_case()(
            sizes in prop::collection::vec((0.02f32..0.12, 0.02f32..0.12), 1..8),
            density in 16.0f32..96.0,
            maximum_size in prop::sample::select(vec![512u32, 1024]),
        ) -> Case {
            Case { sizes, density, minimum_size: 64, maximum_size }
        }
    }

    fn inputs(case: &Case) -> (IslandSet, PackSettings, SolveSettings) {
        let set = extract(&[varied_quads(&case.sizes)], false);
        let mut options = settings(1024, 1024, 4);
        options.normalize_density = true;
        options.density_mode = DENSITY_TARGET;
        options.density_target = case.density;

        let solve_options = SolveSettings {
            padding_mode: PADDING_MANUAL,
            smallest_useful_size: 128,
            safety_gutter: 2,
            allow_non_pot: false,
            minimum_size: case.minimum_size,
            maximum_size: case.maximum_size,
            search_seconds: 0.0,
            tolerance: 0.0,
        };

        (set, options, solve_options)
    }

    // One island's exact footprint on a candidate image: rasterised at the scale
    // density normalisation gave it, then dilated by the padding. This is the quantity
    // `required` approximates, computed in the one way that is not an approximation.
    fn dilated_cells(set: &IslandSet, island: &Island, scale: f32, cells: Grid) -> u64 {
        let grid = Vec2::new(cells.width as f32, cells.height as f32);
        let center = island.bounds.center();
        let mut placed = Aabb2::empty();
        let mut triangles = Vec::with_capacity(island.triangles.len());

        for &index in &island.triangles {
            let triangle = set.triangles[index as usize];
            let mut points = [Vec2::ZERO; 3];

            for corner in 0..3 {
                let uv = (set.uvs[triangle[corner] as usize] - center) * scale;
                points[corner] = Vec2::new(uv.x * grid.x, uv.y * grid.y);
                placed.expand(points[corner]);
            }

            triangles.push(points);
        }

        // Where the island is does not change how many cells it covers, so it goes into a mask of its
        // own and not onto the image, which would clip anything whose scaled footprint extends past
        // the tile. The origin includes the padding too, so the dilated ring has room on every side.
        let padding = cells.padding;
        let margin = padding as i32 + 1;
        let origin = (
            placed.minimum.x.floor() as i32 - margin,
            placed.minimum.y.floor() as i32 - margin,
        );
        let size = placed.size();
        let width = size.x.ceil() as u32 + padding * 2 + 4;
        let height = size.y.ceil() as u32 + padding * 2 + 4;

        dilate_disc(&rasterize(&triangles, origin, width, height), padding).count()
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]

        // Every term in `required` is meant to underestimate, so the bound must never exceed what the islands cover.
        #[test]
        fn the_bound_never_exceeds_the_footprint_the_islands_actually_cover(case in a_case()) {
            let (set, options, solve_options) = inputs(&case);
            let plan = plan::plan(&set, &options);
            let demand = demand(&set, &options, &plan);

            prop_assert!(demand.fixed_fraction < 1e-9, "the comparison assumes nothing is locked");

            for (width, height) in candidate_sizes(&solve_options) {
                let padding = solve_options.padding_texels(&options, width, height);
                let border = solve_options.border_texels(&options, width, height);
                let (need, _) = required(&demand, width, height, padding, border);

                let mut trial = options.clone();
                trial.resolution_x = width;
                trial.resolution_y = height;
                trial.padding_texels = padding;
                trial.border_texels = border;

                let cells = trial.texel_grid();
                let (scales, _) = density::island_scales(&set, &trial, &plan.excluded);
                let exact: u64 = plan
                    .order()
                    .iter()
                    .map(|&index| dilated_cells(&set, &set.islands[index], scales[index], cells))
                    .sum();

                prop_assert!(
                    need <= exact as f64,
                    "{width} × {height}: the bound asks for {need} cells but the islands cover {exact}"
                );
            }
        }

        // The second half is the important one: a solver that always overestimates passes
        // every check that the winner fits, while returning textures that are too large.
        #[test]
        fn the_winner_fits_and_nothing_smaller_does(case in a_case()) {
            if let Some(problem) = device::compute_problem() {
                println!("skipped — {problem}");

                return Ok(());
            }

            let (set, options, solve_options) = inputs(&case);
            let solution = solve(&set, &options, &solve_options, &Progress::default()).expect("a fixed target density");

            let Some(winner) = solution.winner else {
                // A valid result for a dense enough set, and then there is no smaller size to rule out either.
                return Ok(());
            };

            let winning = solution.candidates[winner].width as u64 * solution.candidates[winner].height as u64;

            prop_assert_eq!(solution.candidates[winner].status, Status::Fits);

            for candidate in &solution.candidates {
                let texels = candidate.width as u64 * candidate.height as u64;

                prop_assert!(
                    texels >= winning || candidate.status != Status::Fits,
                    "{} × {} also fits and is smaller than the winner",
                    candidate.width,
                    candidate.height
                );
            }
        }
    }
}
