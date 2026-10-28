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

use crate::math::vec2::Vec2;
use crate::pack::atlas::Atlas;
use crate::pack::fill::{self, Choice, Placed};
use crate::pack::gap;
use crate::pack::grid::{Limits, PackGrid};
use crate::pack::input::PackSettings;
use crate::pack::island::IslandSet;
use crate::pack::plan::{self, PackPlan, Placement};
use crate::pack::shape::Shape;

// A tightness this close to the grid layout's is not worth replacing the layout for.
const GAIN: f32 = 1e-3;

// Bisections of the region after the first slide. Each one is another pass over every
// island, so this trades the settle's cost against how fine a result it reaches.
const ATTEMPTS: u32 = 3;

// How far below its position an island searches for a place, in texels. A settle only closes the slack that the
// search grid left at contacts, a texel or two each. Searching from the floor instead would let an island fall
// into a hole on the far side of the image, which is a different pack and not this one settled. The window also
// limits the cost of a pass, since an island high up the image would otherwise scan every row below it.
const WINDOW: u32 = 512;

// How far past the padding the verification looks for a neighbour. This is enough to see every
// gap that could break the padding and no further, since this runs on every improvement.
const REACH: f64 = 1.0;

const EPSILON: f64 = 1e-3;

pub struct Settled {
    pub uvs: Vec<Vec2>,
    pub boost: f32,
}

// Replays the best layout on the texel grid. The search runs on a coarse grid and rounds
// each island's raster outward to whole cells, so its layout has unwanted gaps at every
// contact. Placing the same islands at the same scales and orientations, in the same order
// and by the same bottom-left rule, removes that slack and keeps the search's structure.
//
// The result is only taken if it is tighter and still verifies, so a settle can never make a
// pack worse. Otherwise it returns an error that says why, and the caller keeps the grid layout.
//
// `grow` is Scale to Fit, taking the layout at 1/tightness. Preserve returns what it packed.
pub fn settle(
    set: &IslandSet,
    settings: &PackSettings,
    blueprint: &PackPlan,
    placed: &[Placed],
    search_grid: &PackGrid,
    grow: bool,
    grid_tightness: f32,
) -> Result<Settled, String> {
    let grid = PackGrid::new(settings, settings.resolution_x.max(settings.resolution_y));

    if search_grid.scale >= grid.scale {
        return Err("the search already ran at texel resolution".into());
    }

    let mut choices = Vec::with_capacity(placed.len());

    for item in placed {
        let shape = Shape::island(set, item.island, item.orientation, item.scale, &grid)
            .ok_or_else(|| format!("island {} has no shape at texel resolution", item.island))?;

        choices.push(Choice {
            island: item.island,
            scale: item.scale,
            orientations: vec![item.orientation],
            shapes: vec![shape],
            boxed: false,
        });
    }

    let mut base = Atlas::new(&grid);
    fill::stamp_locked(&mut base, set, &grid, &blueprint.locked);

    let ratio = grid.scale / search_grid.scale;
    let pass = |region: f32| slide(&base, &grid, &choices, placed, ratio, region);

    // The best layout's own region first. Every island can only move down and left, so this cannot fail, but it
    // cannot score better either: bottom-left fills the full width of whatever region it is given, so the score
    // stays at that width however much slack is removed. What this pass does is turn the slack into spare height.
    let Some(mut best) = pass(grid_tightness.min(1.0)) else {
        return Err("the layout would not slide into the region it was packed in".into());
    };

    // So the spare height is used by narrowing the region until the slide no longer fits,
    // which is the only way a square measure can gain from slack removed from the width.
    // The first guess is the square with the same area as the first pass's result, which is
    // as small as this layout could possibly go, and the bisection works back from there.
    let mut low = grid_tightness * (best.extent_y as f32 / best.extent_x as f32).sqrt();
    let mut high = grid_tightness;

    for _ in 0..ATTEMPTS {
        let middle = (low + high) * 0.5;

        match pass(middle) {
            Some(attempt) if attempt.tightness < best.tightness => {
                high = middle;
                best = attempt;
            }
            _ => low = middle,
        }
    }

    let Layout { settled, tightness, .. } = best;

    if tightness > grid_tightness - GAIN {
        return Err(format!(
            "the texel grid packed no tighter than the search grid ({tightness:.4})"
        ));
    }

    let boost = if grow { 1.0 / tightness.max(GAIN) } else { 1.0 };
    let placements: Vec<Placement> = settled.iter().map(|item| item.placement(set, &grid, boost)).collect();
    let uvs = plan::apply(set, &placements, &blueprint.stacks, settings);

    verify(set, settings, blueprint, &uvs)?;

    Ok(Settled { uvs, boost })
}

struct Layout {
    settled: Vec<Placed>,
    tightness: f32,
    extent_x: u32,
    extent_y: u32,
}

// One slide of the whole layout into `region`. Each island takes the bottom-left position with
// the limits capped at where it already is, so it can only reach positions down and to the
// left of that: this settles the best layout and does not repack the same islands. They move
// in placement order, so an island slides into room the islands below it have already left.
fn slide(
    base: &Atlas,
    grid: &PackGrid,
    choices: &[Choice],
    placed: &[Placed],
    ratio: f32,
    region: f32,
) -> Option<Layout> {
    let limits = grid.limits(region.min(1.0));
    let mut atlas = base.clone();
    let mut settled = Vec::with_capacity(choices.len());
    let mut extent_x = 0;
    let mut extent_y = 0;

    for (item, choice) in placed.iter().zip(choices) {
        let shape = &choice.shapes[0];
        let (start_x, start_y) = texel_start(item, shape, ratio, &limits);
        let capped = Limits {
            low_x: limits.low_x,
            low_y: limits.low_y,
            high_x: (start_x + shape.core_width).min(limits.high_x),
            high_y: (start_y + shape.core_height).min(limits.high_y),
        };
        let (x, y) = atlas
            .bottom_left(shape, &capped, (start_y.saturating_sub(WINDOW), 0))
            // An island below took the room this island was holding, or the region narrowed under it.
            // The layout stays valid as long as the island is placed anywhere legal inside the region.
            .or_else(|| atlas.bottom_left(shape, &limits, (0, 0)))?;

        atlas.commit(shape, x, y);
        extent_x = extent_x.max(x + shape.core_width);
        extent_y = extent_y.max(y + shape.core_height);
        settled.push(Placed {
            island: item.island,
            orientation: item.orientation,
            scale: item.scale,
            origin_x: shape.origin_x,
            origin_y: shape.origin_y,
            x,
            y,
        });
    }

    Some(Layout {
        settled,
        tightness: grid.tightness(extent_x, extent_y),
        extent_x,
        extent_y,
    })
}

// Where an island placed on the search grid is on the texel grid. A position is read as the
// number of cells between the shape's origin and the position, so that difference is what
// scales between the two grids. The origins belong to their own grid and do not scale.
fn texel_start(item: &Placed, shape: &Shape, ratio: f32, region: &Limits) -> (u32, u32) {
    let moved_x = (item.x as i64 - item.origin_x as i64) as f32 * ratio;
    let moved_y = (item.y as i64 - item.origin_y as i64) as f32 * ratio;
    let start_x = (shape.origin_x as f32 + moved_x).round().max(0.0) as u32;
    let start_y = (shape.origin_y as f32 + moved_y).round().max(0.0) as u32;
    let last_x = region.high_x.saturating_sub(shape.core_width);
    let last_y = region.high_y.saturating_sub(shape.core_height);

    (
        start_x.clamp(region.low_x, last_x.max(region.low_x)),
        start_y.clamp(region.low_y, last_y.max(region.low_y)),
    )
}

// A grid layout keeps its padding by construction, but a settled layout is no
// longer on that grid, so it is measured on its polygons before it is used.
fn verify(set: &IslandSet, settings: &PackSettings, blueprint: &PackPlan, uvs: &[Vec2]) -> Result<(), String> {
    let include: Vec<bool> = (0..set.islands.len())
        .map(|index| blueprint.stacks[index].is_none())
        .collect();
    let padding = settings.padding_texels as f64;
    let border = settings.border_texels as f64;
    let gaps = gap::measure(
        set,
        uvs,
        &include,
        settings.resolution_x,
        settings.resolution_y,
        padding + REACH,
    );

    if !gaps.overlapping.is_empty() {
        return Err(format!("{} island pairs overlapped", gaps.overlapping.len()));
    }

    if gaps.minimum < padding - EPSILON {
        return Err(format!("the padding fell to {:.2} of {padding} texels", gaps.minimum));
    }

    if gaps.border < border - EPSILON {
        return Err(format!("the border fell to {:.2} of {border} texels", gaps.border));
    }

    Ok(())
}
