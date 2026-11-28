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

use std::collections::HashMap;
use std::f32::consts::FRAC_PI_2;

use rayon::prelude::*;

use crate::math::vec2::Vec2;
use crate::pack::atlas::Atlas;
use crate::pack::grid::{Limits, PackGrid};
use crate::pack::input::{PackSettings, ROTATION_NONE};
use crate::pack::island::IslandSet;
use crate::pack::orient::{IslandTransform, Orientation, aspect, candidates};
use crate::pack::plan::Placement;
use crate::pack::shape::{Shape, placed_bounds};

// The shapes one island may be placed as, one per orientation it is allowed.
pub struct Choice {
    pub island: usize,
    pub scale: f32,
    pub orientations: Vec<Orientation>,
    pub shapes: Vec<Shape>,
    // A box replaces the island's outline, so equal boxes share a scan cursor.
    pub boxed: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Placed {
    pub island: usize,
    pub orientation: Orientation,
    pub scale: f32,
    pub origin_x: i32,
    pub origin_y: i32,
    pub x: u32,
    pub y: u32,
}

impl Placed {
    // `boost` grows the whole layout around the corner where the usable area starts, so a layout that
    // fits a region is grown by the reciprocal of that region's size and fills the image. Growing
    // around that corner multiplies every distance inside the layout, so the padding and the border are
    // kept, which lets Scale to Fit take its result from a Preserve pack instead of searching for it.
    pub fn placement(&self, set: &IslandSet, grid: &PackGrid, boost: f32) -> Placement {
        let center = set.islands[self.island].bounds.center();
        let scale = self.scale * boost;
        let sheet = aspect(grid.resolution_x, grid.resolution_y);
        let transform = IslandTransform::new(center, self.orientation, scale, sheet);
        let moved = Vec2::new(
            (self.x as i64 - self.origin_x as i64) as f32,
            (self.y as i64 - self.origin_y as i64) as f32,
        );
        let corner = grid.border_uv();

        Placement {
            island: self.island,
            transform,
            offset: corner + (center - corner) * boost - center + grid.to_uv(moved) * boost,
        }
    }
}

// The tightest allowed orientation, plus its quarter turn if the settings allow turning at all. Trying
// every candidate would cost a small island several scans for a footprint that is mostly padding.
fn filled_orientations(
    set: &IslandSet,
    settings: &PackSettings,
    island: usize,
    scale: f32,
    grid: &PackGrid,
) -> Vec<Orientation> {
    let allowed = candidates(settings, &set.islands[island]);
    let area = |orientation: Orientation| {
        placed_bounds(set, island, orientation, scale, grid).map_or(f32::INFINITY, |(_, bounds)| {
            let size = bounds.size();

            size.x * size.y
        })
    };

    let Some(best) = allowed
        .iter()
        .copied()
        .min_by(|left, right| area(*left).total_cmp(&area(*right)))
    else {
        return Vec::new();
    };

    if settings.rotation_mode == ROTATION_NONE {
        return vec![best];
    }

    vec![
        best,
        Orientation {
            angle: best.angle + FRAC_PI_2,
            mirrored: best.mirrored,
        },
    ]
}

pub fn choice(
    set: &IslandSet,
    settings: &PackSettings,
    grid: &PackGrid,
    island: usize,
    scale: f32,
    shaped: bool,
    searched: bool,
) -> Choice {
    let orientations = if searched {
        candidates(settings, &set.islands[island])
    } else {
        filled_orientations(set, settings, island, scale, grid)
    };

    let mut kept = Vec::with_capacity(orientations.len());
    let mut shapes = Vec::with_capacity(orientations.len());

    for orientation in orientations {
        let shape = if shaped {
            Shape::island(set, island, orientation, scale, grid)
        } else {
            Shape::boxed(set, island, orientation, scale, grid)
        };

        if let Some(shape) = shape {
            kept.push(orientation);
            shapes.push(shape);
        }
    }

    Choice {
        island,
        scale,
        orientations: kept,
        shapes,
        boxed: !shaped,
    }
}

// `scales` is the full multiplier per island, including the global scale.
// Searched islands try every allowed orientation, and the others try two.
pub fn choices(
    set: &IslandSet,
    settings: &PackSettings,
    grid: &PackGrid,
    islands: &[usize],
    scales: &[f32],
    shaped: &[bool],
    searched: bool,
) -> Vec<Choice> {
    islands
        .par_iter()
        .map(|&island| choice(set, settings, grid, island, scales[island], shaped[island], searched))
        .collect()
}

// Places every choice in order, each at its best orientation. `Err` names the first island
// with nowhere to go. What was placed before it stays in the atlas and in `placed`.
pub fn place(atlas: &mut Atlas, limits: &Limits, choices: &[Choice], placed: &mut Vec<Placed>) -> Result<(), usize> {
    let mut cursors: HashMap<(u32, u32), (u32, u32)> = HashMap::new();

    for choice in choices {
        let mut best: Option<(u32, u32, usize)> = None;

        for (index, shape) in choice.shapes.iter().enumerate() {
            let key = (shape.core_width, shape.core_height);
            let cursor = if choice.boxed {
                cursors.get(&key).copied().unwrap_or((0, 0))
            } else {
                (0, 0)
            };
            let found = atlas.bottom_left(shape, limits, cursor);

            if choice.boxed {
                // If nothing fits anywhere, that is recorded too, so the next box of the same size skips the scan.
                cursors.insert(key, found.map_or((u32::MAX, 0), |(x, y)| (y, x)));
            }

            if let Some((x, y)) = found
                && best.is_none_or(|(best_x, best_y, _)| (y, x) < (best_y, best_x))
            {
                best = Some((x, y, index));
            }
        }

        let Some((x, y, index)) = best else {
            return Err(choice.island);
        };

        let shape = &choice.shapes[index];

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

    Ok(())
}

// Writes the locked islands into an occupancy where they are.
pub fn stamp_locked(atlas: &mut Atlas, set: &IslandSet, grid: &PackGrid, locked: &[bool]) {
    let upright = Orientation {
        angle: 0.0,
        mirrored: false,
    };

    for (island, &is_locked) in locked.iter().enumerate() {
        if !is_locked {
            continue;
        }

        if let Some(shape) = Shape::island(set, island, upright, 1.0, grid) {
            atlas.block(&shape, shape.origin_x as i64, shape.origin_y as i64);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::gap;
    use crate::pack::island::extract;
    use crate::pack::plan;
    use crate::pack::test_support::{grid_of_quads, pin_quads, settings, varied_quads};

    fn pack(set: &IslandSet, options: &PackSettings, locked: &[bool]) -> (Vec<Placed>, PackGrid) {
        let grid = PackGrid::new(options, 1024);
        let mut atlas = Atlas::new(&grid);
        let islands: Vec<usize> = (0..set.islands.len()).filter(|&island| !locked[island]).collect();
        let scales = vec![1.0; set.islands.len()];
        let shaped = vec![true; set.islands.len()];
        let made = choices(set, options, &grid, &islands, &scales, &shaped, true);
        let mut placed = Vec::new();

        stamp_locked(&mut atlas, set, &grid, locked);
        place(&mut atlas, &grid.limits(1.0), &made, &mut placed).expect("everything fits");

        (placed, grid)
    }

    fn uvs_of(set: &IslandSet, options: &PackSettings, placed: &[Placed], grid: &PackGrid) -> Vec<Vec2> {
        let placements: Vec<Placement> = placed.iter().map(|item| item.placement(set, grid, 1.0)).collect();
        let stacks: Vec<_> = set.islands.iter().map(|_| None).collect();

        plan::apply(set, &placements, &stacks, options)
    }

    #[test]
    fn a_packed_set_keeps_the_padding_and_the_border_on_its_polygons() {
        let sizes: Vec<(f32, f32)> = (0..30)
            .map(|index| (0.02 + (index % 5) as f32 * 0.03, 0.03 + (index % 3) as f32 * 0.04))
            .collect();
        let set = extract(&[varied_quads(&sizes)], false);

        for (width, height, padding) in [(512, 512, 4), (1024, 512, 6), (1024, 256, 3), (2048, 2048, 16)] {
            let mut options = settings(width, height, padding);
            options.border_texels = padding / 2;

            let (placed, grid) = pack(&set, &options, &vec![false; set.islands.len()]);
            let uvs = uvs_of(&set, &options, &placed, &grid);
            let include = vec![true; set.islands.len()];
            let gaps = gap::measure(&set, &uvs, &include, width, height, padding as f64 * 8.0);

            assert!(gaps.overlapping.is_empty(), "{width} × {height}");
            assert!(
                gaps.minimum >= padding as f64 - 1e-2,
                "{width} × {height}: gap {}",
                gaps.minimum
            );
            assert!(
                gaps.border >= (padding / 2) as f64 - 1e-2,
                "{width} × {height}: border {}",
                gaps.border
            );
        }
    }

    // A pack may only move, turn, mirror and uniformly scale an
    // island, so a triangle's shape in texels must not change.
    fn texel_shape(set: &IslandSet, uvs: &[Vec2], island: usize, options: &PackSettings) -> (f32, f32) {
        let triangle = set.triangles[set.islands[island].triangles[0] as usize];
        let texels = |corner: u32| {
            let uv = uvs[corner as usize];

            Vec2::new(uv.x * options.resolution_x as f32, uv.y * options.resolution_y as f32)
        };
        let first = texels(triangle[1]) - texels(triangle[0]);
        let second = texels(triangle[2]) - texels(triangle[0]);

        (
            second.length() / first.length(),
            first.dot(second) / (first.length() * second.length()),
        )
    }

    #[test]
    fn a_rotated_pack_keeps_the_islands_shape_on_a_non_square_sheet() {
        let sizes: Vec<(f32, f32)> = (0..12)
            .map(|index| (0.04 + (index % 4) as f32 * 0.02, 0.03 + (index % 3) as f32 * 0.03))
            .collect();
        let set = extract(&[varied_quads(&sizes)], false);

        for (width, height) in [(1024, 256), (256, 1024), (2048, 512)] {
            let mut options = settings(width, height, 4);
            options.rotation_mode = crate::pack::input::ROTATION_STEPS;
            options.rotation_steps = 8;

            let locked = vec![false; set.islands.len()];
            let (placed, grid) = pack(&set, &options, &locked);
            let uvs = uvs_of(&set, &options, &placed, &grid);

            for island in 0..set.islands.len() {
                let (ratio, cosine) = texel_shape(&set, &set.uvs, island, &options);
                let (packed_ratio, packed_cosine) = texel_shape(&set, &uvs, island, &options);

                assert!(
                    (packed_ratio - ratio).abs() < 1e-3,
                    "{width} × {height}: {ratio} became {packed_ratio}"
                );
                assert!(
                    (packed_cosine - cosine).abs() < 1e-3,
                    "{width} × {height}: {cosine} became {packed_cosine}"
                );
            }
        }
    }

    #[test]
    fn a_pinned_island_is_kept_clear_of() {
        let mut mesh = grid_of_quads(4, 4, 0.1);
        pin_quads(&mut mesh, &[5]);

        let set = extract(&[mesh], false);
        let mut options = settings(512, 512, 8);
        options.lock_mode = crate::pack::input::LOCK_PINNED;

        let locked = plan::lock_flags(&set, &options);

        assert_eq!(locked.iter().filter(|&&is| is).count(), 1);

        let (placed, grid) = pack(&set, &options, &locked);
        let uvs = uvs_of(&set, &options, &placed, &grid);
        let include = vec![true; set.islands.len()];
        let gaps = gap::measure(&set, &uvs, &include, 512, 512, 64.0);

        assert!(gaps.minimum >= 8.0 - 1e-2, "{}", gaps.minimum);
    }

    #[test]
    fn a_box_is_its_tightest_orientation_and_its_quarter_turn() {
        let set = extract(&[varied_quads(&[(0.2, 0.05)])], false);
        let mut options = settings(512, 512, 4);
        options.rotation_mode = crate::pack::input::ROTATION_STEPS;
        options.rotation_steps = 8;

        let grid = PackGrid::new(&options, 512);
        let made = choice(&set, &options, &grid, 0, 1.0, false, false);

        assert_eq!(made.shapes.len(), 2);
        assert!(made.boxed);

        let (first, second) = (&made.shapes[0], &made.shapes[1]);

        assert_eq!(
            (first.core_width, first.core_height),
            (second.core_height, second.core_width)
        );
        assert!(first.cells <= 103 * 26, "an upright box, not a diagonal one");
    }
}
