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

use crate::math::vec2::Vec2;
use crate::pack::input::PackSettings;

pub const STARTING_LONG_AXIS: u32 = 1024;

// A cell is the finest step a placement can resolve, and an island's raster is rounded outward to whole
// cells, so the grid affects pack quality more than any other setting. It is also the most expensive,
// since halving the cell size quadruples the map. Below this size, a finer grid gains little. Above it,
// rotated islands start to take up the staircase their edges make. The minimum keeps a small image's grid
// worth searching, and the maximums keep a large image from needing more map than the card can hold.
pub const AUTOMATIC_CELL_TEXELS: f32 = 4.0;
pub const LONG_AXIS_MINIMUM: u32 = 512;
pub const LONG_AXIS_AUTOMATIC: u32 = 2048;
pub const LONG_AXIS_MAXIMUM: u32 = 8192;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PackGrid {
    // Cells per texel, the same on both axes, so a cell stays square in texels on any image.
    pub scale: f32,
    pub resolution_x: u32,
    pub resolution_y: u32,
    // The image in cells.
    pub width: u32,
    pub height: u32,
    // How far the kernel that dilates a moving core reaches, which is also the margin the occupancy has on every side.
    pub radius: u32,
    pub padding_cells: f32,
    pub border_texels: u32,
}

// The offsets at which two cores' cells may not be, as half widths per row: those where
// a point in one cell can come closer than `padding` cells to a point in the other.
pub fn kernel_for(padding: f32) -> Vec<u32> {
    if padding <= 0.0 {
        return vec![0];
    }

    let reach = padding.ceil() as u32;

    (0..=reach)
        .map(|dy| {
            let gap_y = dy.saturating_sub(1) as f32;
            let remaining = padding * padding - gap_y * gap_y;

            remaining.sqrt().ceil() as u32
        })
        .collect()
}

impl PackGrid {
    // `grid_factor` is cells per texel, so at one, the grid is the texture itself. Zero lets this function choose.
    pub fn choose(settings: &PackSettings) -> PackGrid {
        let long_axis = settings.resolution_x.max(settings.resolution_y) as f32;
        let cells = if settings.grid_factor > 0.0 {
            ((long_axis * settings.grid_factor).round() as u32).clamp(1, LONG_AXIS_MAXIMUM)
        } else {
            ((long_axis / AUTOMATIC_CELL_TEXELS).round() as u32).clamp(LONG_AXIS_MINIMUM, LONG_AXIS_AUTOMATIC)
        };

        PackGrid::new(settings, cells)
    }

    // `long_axis_cells` is a request, and the grid is never finer than one cell per texel.
    pub fn new(settings: &PackSettings, long_axis_cells: u32) -> PackGrid {
        let long_axis = settings.resolution_x.max(settings.resolution_y);
        let scale = (long_axis_cells as f32 / long_axis as f32).min(1.0);

        PackGrid {
            scale,
            resolution_x: settings.resolution_x,
            resolution_y: settings.resolution_y,
            width: (settings.resolution_x as f32 * scale).ceil() as u32,
            height: (settings.resolution_y as f32 * scale).ceil() as u32,
            radius: kernel_for(settings.padding_texels as f32 * scale).len() as u32 - 1,
            padding_cells: settings.padding_texels as f32 * scale,
            border_texels: settings.border_texels,
        }
    }

    pub fn kernel(&self) -> Vec<u32> {
        kernel_for(self.padding_cells)
    }

    pub fn cell_texels(&self) -> f32 {
        1.0 / self.scale
    }

    // UV to grid cells. Rotation and scale are applied to the UVs before this and
    // never after, because this mapping is not uniform on a non-square image.
    pub fn to_cells(&self, uv: Vec2) -> Vec2 {
        Vec2::new(
            uv.x * self.resolution_x as f32 * self.scale,
            uv.y * self.resolution_y as f32 * self.scale,
        )
    }

    pub fn to_uv(&self, cells: Vec2) -> Vec2 {
        Vec2::new(
            cells.x / (self.resolution_x as f32 * self.scale),
            cells.y / (self.resolution_y as f32 * self.scale),
        )
    }

    // The corner where the usable area starts, in UV. A layout is grown around this point and not
    // the image's own corner, or the border would grow with it and push the layout off the image.
    pub fn border_uv(&self) -> Vec2 {
        Vec2::new(
            self.border_texels as f32 / self.resolution_x as f32,
            self.border_texels as f32 / self.resolution_y as f32,
        )
    }

    // The image minus the border, in texels.
    pub fn usable_texels(&self) -> (f32, f32) {
        let border = self.border_texels as f32 * 2.0;

        (
            (self.resolution_x as f32 - border).max(0.0),
            (self.resolution_y as f32 - border).max(0.0),
        )
    }

    // The score a layout is judged by: the smallest region with the image's aspect
    // ratio that it fits in, as a fraction of the usable image. Lower is better.
    pub fn tightness(&self, extent_x: u32, extent_y: u32) -> f32 {
        let border = self.border_texels as f32;
        let (usable_width, usable_height) = self.usable_texels();
        let reach = |extent: u32, usable: f32| {
            if usable <= 0.0 {
                return f32::INFINITY;
            }

            ((extent as f32 / self.scale - border) / usable).max(0.0)
        };

        reach(extent_x, usable_width).max(reach(extent_y, usable_height))
    }

    // Where a core may start and end, in cells, for a region of the given size. The start rounds
    // up and the end rounds down, so a core inside the limits is an island inside the region.
    pub fn limits(&self, region: f32) -> Limits {
        let border = self.border_texels as f32;
        let (usable_width, usable_height) = self.usable_texels();
        let low = (border * self.scale).ceil() as u32;

        Limits {
            low_x: low,
            low_y: low,
            high_x: (((border + usable_width * region) * self.scale).floor() as u32).min(self.width),
            high_y: (((border + usable_height * region) * self.scale).floor() as u32).min(self.height),
        }
    }
}

// A core's position range on one grid. `high` excludes the core: a
// core `w` cells wide may start anywhere in `[low_x, high_x − w]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub low_x: u32,
    pub low_y: u32,
    pub high_x: u32,
    pub high_y: u32,
}

impl Limits {
    // The last start column and row for a core of the given size, or `None` if it does not fit.
    pub fn last(&self, core_width: u32, core_height: u32) -> Option<(u32, u32)> {
        let last_x = self.high_x.checked_sub(core_width)?;
        let last_y = self.high_y.checked_sub(core_height)?;

        (last_x >= self.low_x && last_y >= self.low_y).then_some((last_x, last_y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::test_support::settings;

    #[test]
    fn the_kernel_holds_exactly_the_offsets_that_could_break_the_padding() {
        for padding in [0.25f32, 1.0, 2.0, 2.5, 3.2, 4.0, 7.9, 16.0] {
            let kernel = kernel_for(padding);
            let reach = kernel.len() as i32 - 1;

            for dy in 0..=reach + 2 {
                for dx in 0..=reach + 2 {
                    let blocked = dy <= reach && dx <= kernel[dy as usize] as i32;
                    let gap_x = (dx - 1).max(0);
                    let gap_y = (dy - 1).max(0);
                    let closest = ((gap_x * gap_x + gap_y * gap_y) as f32).sqrt();

                    assert_eq!(blocked, closest < padding, "padding {padding}, offset ({dx}, {dy})");
                }
            }
        }

        assert_eq!(kernel_for(0.0), vec![0]);
    }

    #[test]
    fn a_grid_never_gets_finer_than_a_texel() {
        let grid = PackGrid::new(&settings(512, 256, 4), 1024);

        assert_eq!(grid.scale, 1.0);
        assert_eq!((grid.width, grid.height), (512, 256));
    }

    #[test]
    fn the_automatic_grid_is_four_texels_a_cell_between_its_bounds() {
        let grid = PackGrid::choose(&settings(4096, 4096, 32));

        assert_eq!((grid.width, grid.height), (1024, 1024));
        assert_eq!(grid.cell_texels(), 4.0);

        // Past the maximum, the cells only get coarser, and never more numerous.
        let large = PackGrid::choose(&settings(16384, 16384, 32));

        assert_eq!(large.width, LONG_AXIS_AUTOMATIC);
        assert_eq!(large.cell_texels(), 8.0);

        // A small image takes the minimum instead, limited to one cell per texel.
        let small = PackGrid::choose(&settings(512, 512, 8));

        assert_eq!(small.cell_texels(), 1.0);
        assert_eq!((small.width, small.height), (512, 512));
    }

    #[test]
    fn a_manual_grid_is_cells_per_texel_and_is_capped() {
        let mut options = settings(8192, 8192, 32);
        options.grid_factor = 0.5;

        assert_eq!(PackGrid::choose(&options).width, 4096);

        options.grid_factor = 0.125;

        assert_eq!(PackGrid::choose(&options).width, 1024);

        options.resolution_x = 16384;
        options.resolution_y = 16384;
        options.grid_factor = 1.0;

        assert_eq!(PackGrid::choose(&options).width, LONG_AXIS_MAXIMUM);
    }

    #[test]
    fn a_non_square_sheet_keeps_square_cells() {
        let grid = PackGrid::new(&settings(4096, 1024, 16), 1024);

        assert_eq!(grid.cell_texels(), 4.0);
        assert_eq!((grid.width, grid.height), (1024, 256));
    }

    #[test]
    fn the_limits_keep_a_core_inside_the_border_and_the_region() {
        let mut options = settings(1000, 1000, 16);
        options.border_texels = 10;

        let grid = PackGrid::new(&options, 250);
        let full = grid.limits(1.0);

        // At four texels per cell, the border rounds up to three, and the far edge down to 247.
        assert_eq!(
            full,
            Limits {
                low_x: 3,
                low_y: 3,
                high_x: 247,
                high_y: 247
            }
        );

        let half = grid.limits(0.5);

        assert_eq!(half.high_x, ((10.0 + 980.0 * 0.5) / 4.0) as u32);
        assert_eq!(full.last(244, 10), Some((3, 237)));
        assert_eq!(full.last(245, 10), None);
    }
}
