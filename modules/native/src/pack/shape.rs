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

use crate::math::aabb::Aabb2;
use crate::math::vec2::Vec2;
use crate::pack::grid::PackGrid;
use crate::pack::island::IslandSet;
use crate::pack::mask::{BitMask, WORD_BITS, dilate, disc_half_widths, rasterize};
use crate::pack::orient::{IslandTransform, Orientation, aspect};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct Run {
    pub start: u32,
    pub length: u32,
}

// An island at one orientation and one scale, stored as row runs and not as bits: a run is tested
// with one lookup of the occupancy, however long it is, and a hit tells the scan how far to skip.
#[derive(Clone, Debug)]
pub struct Shape {
    pub core_width: u32,
    pub core_height: u32,
    // The grid cell that the core's first cell is on before the island is moved, so a
    // placement at `(x, y)` is a translation of `(x − origin_x, y − origin_y)` cells.
    pub origin_x: i32,
    pub origin_y: i32,
    pub cells: u64,
    pub radius: u32,
    // `core_rows[j]..core_rows[j + 1]` are row `j`'s runs.
    pub core_rows: Vec<u32>,
    pub core_runs: Vec<Run>,
    pub longest: Vec<u32>,
    // The core rows that are not empty, longest run first, so a
    // crowded row usually rejects a position on the first lookup.
    pub order: Vec<u32>,
    // The core grown by the padding kernel, which is what a commit blocks.
    pub dilated_rows: Vec<u32>,
    pub dilated_runs: Vec<Run>,
}

fn runs_of(row: &[u64], width: u32, runs: &mut Vec<Run>) -> u32 {
    let mut longest = 0;
    let mut x = 0u32;

    while x < width {
        let word = row[(x / WORD_BITS) as usize] >> (x % WORD_BITS);

        if word == 0 {
            x = (x / WORD_BITS + 1) * WORD_BITS;
            continue;
        }

        let start = x + word.trailing_zeros();

        if start >= width {
            break;
        }

        let mut end = start;

        loop {
            let rest = !row[(end / WORD_BITS) as usize] >> (end % WORD_BITS);

            if rest == 0 {
                end = (end / WORD_BITS + 1) * WORD_BITS;

                if end >= width {
                    end = width;
                    break;
                }

                continue;
            }

            end = (end + rest.trailing_zeros()).min(width);
            break;
        }

        runs.push(Run {
            start,
            length: end - start,
        });
        longest = longest.max(end - start);
        x = end;
    }

    longest
}

impl Shape {
    pub fn dilated_width(&self) -> u32 {
        self.core_width + self.radius * 2
    }

    pub fn dilated_height(&self) -> u32 {
        self.core_height + self.radius * 2
    }

    pub fn dilated_row(&self, row: u32) -> &[Run] {
        &self.dilated_runs[self.dilated_rows[row as usize] as usize..self.dilated_rows[row as usize + 1] as usize]
    }

    pub fn core_row(&self, row: u32) -> &[Run] {
        &self.core_runs[self.core_rows[row as usize] as usize..self.core_rows[row as usize + 1] as usize]
    }

    // `core` must already be offset by `radius` inside a mask of the dilated size, so that growing it does not clip it.
    pub fn from_mask(core: &BitMask, radius: u32, origin_x: i32, origin_y: i32) -> Shape {
        Shape::from_kernel(core, &disc_half_widths(radius), origin_x, origin_y)
    }

    pub fn from_kernel(core: &BitMask, kernel: &[u32], origin_x: i32, origin_y: i32) -> Shape {
        let radius = kernel.len() as u32 - 1;
        let core_width = core.width() - radius * 2;
        let core_height = core.height() - radius * 2;
        let dilated = dilate(core, kernel);

        let mut dilated_rows = Vec::with_capacity(dilated.height() as usize + 1);
        let mut dilated_runs = Vec::new();

        for y in 0..dilated.height() {
            dilated_rows.push(dilated_runs.len() as u32);
            runs_of(dilated.row(y), dilated.width(), &mut dilated_runs);
        }

        dilated_rows.push(dilated_runs.len() as u32);

        let mut core_rows = Vec::with_capacity(core_height as usize + 1);
        let mut core_runs = Vec::new();
        let mut longest = Vec::with_capacity(core_height as usize);
        let mut scratch = Vec::new();

        for y in 0..core_height {
            core_rows.push(core_runs.len() as u32);
            scratch.clear();
            longest.push(runs_of(core.row(y + radius), core.width(), &mut scratch));

            core_runs.extend(scratch.iter().map(|run| Run {
                start: run.start - radius,
                length: run.length,
            }));
        }

        core_rows.push(core_runs.len() as u32);

        let mut order: Vec<u32> = (0..core_height).filter(|&row| longest[row as usize] > 0).collect();
        order.sort_by(|&left, &right| {
            longest[right as usize]
                .cmp(&longest[left as usize])
                .then(left.cmp(&right))
        });

        Shape {
            core_width,
            core_height,
            origin_x,
            origin_y,
            cells: core.count(),
            radius,
            dilated_rows,
            dilated_runs,
            longest,
            order,
            core_rows,
            core_runs,
        }
    }

    // `None` means an orientation that can never be placed on this grid:
    // wider or taller than the image, or with no finite corner at all.
    pub fn island(
        set: &IslandSet,
        island: usize,
        orientation: Orientation,
        scale: f32,
        grid: &PackGrid,
    ) -> Option<Shape> {
        let (transform, bounds) = placed_bounds(set, island, orientation, scale, grid)?;
        let (origin_x, origin_y, core_width, core_height) = core_box(bounds, grid)?;
        let radius = grid.radius;

        let triangles: Vec<[Vec2; 3]> = set.islands[island]
            .triangles
            .iter()
            .map(|&triangle| {
                set.triangles[triangle as usize].map(|corner| grid.to_cells(transform.apply(set.uvs[corner as usize])))
            })
            .collect();

        let core = rasterize(
            &triangles,
            (origin_x - radius as i32, origin_y - radius as i32),
            core_width + radius * 2,
            core_height + radius * 2,
        );

        Some(Shape::from_kernel(&core, &grid.kernel(), origin_x, origin_y))
    }

    // An island's padded box and not its outline, for islands whose shape is mostly padding anyway.
    pub fn boxed(
        set: &IslandSet,
        island: usize,
        orientation: Orientation,
        scale: f32,
        grid: &PackGrid,
    ) -> Option<Shape> {
        let (_, bounds) = placed_bounds(set, island, orientation, scale, grid)?;
        let (origin_x, origin_y, core_width, core_height) = core_box(bounds, grid)?;

        Some(Shape::padded_rectangle(
            core_width,
            core_height,
            &grid.kernel(),
            origin_x,
            origin_y,
        ))
    }

    pub fn rectangle(core_width: u32, core_height: u32, radius: u32, origin_x: i32, origin_y: i32) -> Shape {
        Shape::padded_rectangle(core_width, core_height, &disc_half_widths(radius), origin_x, origin_y)
    }

    pub fn padded_rectangle(core_width: u32, core_height: u32, kernel: &[u32], origin_x: i32, origin_y: i32) -> Shape {
        let radius = kernel.len() as u32 - 1;
        let mut core = BitMask::new(core_width + radius * 2, core_height + radius * 2);

        for y in 0..core_height {
            for x in 0..core_width {
                core.set(x + radius, y + radius);
            }
        }

        Shape::from_kernel(&core, kernel, origin_x, origin_y)
    }

    // The core on a map `factor` times coarser, with a coarse cell set if any of its fine cells is. The coarse
    // occupancy blocks by the same rule, so a coarse fit at `(x, y)` is also a fine fit at `(x · factor, y · factor)`.
    // It is built from an occupancy that is already dilated, so the coarse shape needs no kernel of its own.
    pub fn coarsened(&self, factor: u32) -> Shape {
        let mut core = BitMask::new(self.core_width.div_ceil(factor), self.core_height.div_ceil(factor));

        for y in 0..self.core_height {
            for run in self.core_row(y) {
                for x in run.start / factor..=(run.start + run.length - 1) / factor {
                    core.set(x, y / factor);
                }
            }
        }

        Shape::from_kernel(&core, &[0], 0, 0)
    }

    pub fn core_mask(&self) -> BitMask {
        let mut mask = BitMask::new(self.core_width, self.core_height);

        for y in 0..self.core_height {
            for run in self.core_row(y) {
                for x in run.start..run.start + run.length {
                    mask.set(x, y);
                }
            }
        }

        mask
    }
}

pub fn placed_bounds(
    set: &IslandSet,
    island: usize,
    orientation: Orientation,
    scale: f32,
    grid: &PackGrid,
) -> Option<(IslandTransform, Aabb2)> {
    let transform = IslandTransform::new(
        set.islands[island].bounds.center(),
        orientation,
        scale,
        aspect(grid.resolution_x, grid.resolution_y),
    );
    let mut bounds = Aabb2::empty();

    for &loop_index in &set.islands[island].loops {
        bounds.expand(grid.to_cells(transform.apply(set.uvs[loop_index as usize])));
    }

    bounds.is_valid().then_some((transform, bounds))
}

fn core_box(bounds: Aabb2, grid: &PackGrid) -> Option<(i32, i32, u32, u32)> {
    let minimum_x = bounds.minimum.x.floor() as i64;
    let minimum_y = bounds.minimum.y.floor() as i64;
    let core_width = (bounds.maximum.x.ceil() as i64 - minimum_x).max(1);
    let core_height = (bounds.maximum.y.ceil() as i64 - minimum_y).max(1);
    let range = i32::MIN as i64..=i32::MAX as i64;

    if core_width > grid.width as i64 || core_height > grid.height as i64 {
        return None;
    }

    if !range.contains(&minimum_x) || !range.contains(&minimum_y) {
        return None;
    }

    Some((
        minimum_x as i32,
        minimum_y as i32,
        core_width as u32,
        core_height as u32,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::island::extract;
    use crate::pack::mask::dilate_disc;
    use crate::pack::test_support::{grid_of_quads, settings};

    fn bits_of(runs: &[Run], width: u32) -> Vec<bool> {
        let mut bits = vec![false; width as usize];

        for run in runs {
            for x in run.start..run.start + run.length {
                bits[x as usize] = true;
            }
        }

        bits
    }

    #[test]
    fn runs_cover_exactly_the_set_bits_across_word_boundaries() {
        let width = 200;
        let mut mask = BitMask::new(width, 1);
        let set: Vec<u32> = (0..width)
            .filter(|x| (x / 7) % 3 != 1 || (60..70).contains(x))
            .collect();

        for &x in &set {
            mask.set(x, 0);
        }

        let mut runs = Vec::new();
        let longest = runs_of(mask.row(0), width, &mut runs);
        let bits = bits_of(&runs, width);

        for x in 0..width {
            assert_eq!(bits[x as usize], set.contains(&x), "column {x}");
        }

        assert!(
            runs.windows(2)
                .all(|pair| pair[0].start + pair[0].length < pair[1].start),
            "runs are maximal"
        );
        assert_eq!(longest, runs.iter().map(|run| run.length).max().unwrap());
    }

    #[test]
    fn a_full_row_is_one_run() {
        let mut mask = BitMask::new(128, 1);

        for x in 0..128 {
            mask.set(x, 0);
        }

        let mut runs = Vec::new();
        runs_of(mask.row(0), 128, &mut runs);

        assert_eq!(runs, vec![Run { start: 0, length: 128 }]);
    }

    #[test]
    fn a_shape_holds_the_same_cells_as_the_masks_it_came_from() {
        let radius = 3;
        let mut core = BitMask::new(20 + radius * 2, 12 + radius * 2);

        for y in 0..12 {
            for x in 0..20 {
                if x < 4 || y < 3 || (x + y) % 5 == 0 {
                    core.set(x + radius, y + radius);
                }
            }
        }

        let shape = Shape::from_mask(&core, radius, 0, 0);
        let dilated = dilate_disc(&core, radius);

        for y in 0..shape.dilated_height() {
            let bits = bits_of(shape.dilated_row(y), shape.dilated_width());

            for x in 0..shape.dilated_width() {
                assert_eq!(bits[x as usize], dilated.get(x, y), "dilated ({x}, {y})");
            }
        }

        let rebuilt = shape.core_mask();

        for y in 0..12 {
            for x in 0..20 {
                assert_eq!(rebuilt.get(x, y), core.get(x + radius, y + radius), "core ({x}, {y})");
            }
        }

        assert_eq!(shape.cells, core.count());
        assert!(
            shape
                .order
                .windows(2)
                .all(|pair| shape.longest[pair[0] as usize] >= shape.longest[pair[1] as usize])
        );
    }

    #[test]
    fn a_quad_island_becomes_a_box_of_its_own_size() {
        let set = extract(&[grid_of_quads(1, 1, 0.1)], false);
        let grid = PackGrid::new(&settings(256, 256, 4), 256);
        let upright = Orientation {
            angle: 0.0,
            mirrored: false,
        };
        let shape = Shape::island(&set, 0, upright, 1.0, &grid).unwrap();

        // 0.1 of 256 is 25.6 cells, rounded outward to 26.
        assert_eq!((shape.core_width, shape.core_height), (26, 26));
        assert_eq!(shape.cells, 26 * 26);
        assert_eq!(shape.radius, grid.radius);

        let boxed = Shape::boxed(&set, 0, upright, 1.0, &grid).unwrap();

        assert_eq!(boxed.core_runs, shape.core_runs);
    }

    #[test]
    fn an_island_larger_than_the_sheet_has_no_shape() {
        let set = extract(&[grid_of_quads(1, 1, 0.5)], false);
        let grid = PackGrid::new(&settings(256, 256, 4), 256);
        let upright = Orientation {
            angle: 0.0,
            mirrored: false,
        };

        assert!(Shape::island(&set, 0, upright, 2.5, &grid).is_none());
    }
}
