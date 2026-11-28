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

// One sample of the low-poly surface. `bary` is (u, v), weighting the corners (1 - u - v,
// u, v), as everywhere else, so a rasterised sample and a ray hit interpolate identically.
//
// A border subtexel has the barycentric of the nearest point on the triangle, and not the extrapolated
// one under its centre, which keeps the position and the normal continuous across an edge.
#[derive(Clone, Copy, Debug)]
pub struct Subtexel {
    pub triangle: u32,
    pub bary: [f32; 2],
    pub coverage: f32,
}

impl Subtexel {
    pub const EMPTY: Subtexel = Subtexel {
        triangle: u32::MAX,
        bary: [0.0, 0.0],
        coverage: 0.0,
    };

    pub fn is_covered(&self) -> bool {
        self.triangle != u32::MAX
    }
}

impl Default for Subtexel {
    fn default() -> Self {
        Subtexel::EMPTY
    }
}

// A rectangle of output texels, in texel coordinates. The tiles at the right and
// bottom edges are partial if the resolution is not a multiple of the tile size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tile {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Tile {
    pub fn full(width: u32, height: u32) -> Self {
        Tile {
            x: 0,
            y: 0,
            width,
            height,
        }
    }
}

// `udim_origin` is the UV corner of the tile being baked, which is always (0, 0) while only
// single-tile bakes are supported. It stays a parameter, so adding UDIM only needs a change of format.
#[derive(Clone, Copy, Debug)]
pub struct RasterSettings {
    pub width: u32,
    pub height: u32,
    pub ssaa: u32,
    pub udim_origin: [f32; 2],
}

impl RasterSettings {
    pub fn new(width: u32, height: u32, ssaa: u32) -> Self {
        RasterSettings {
            width,
            height,
            ssaa,
            udim_origin: [0.0, 0.0],
        }
    }

    // The centre of one subtexel in UV, from subtexel coordinates relative to the image corner.
    // Only the tile loop has this coordinate: after it, a sample is a triangle and a barycentric.
    pub fn subtexel_uv(&self, x: u32, y: u32) -> Vec2 {
        Vec2::new(
            self.udim_origin[0] + (x as f32 + 0.5) / (self.width * self.ssaa) as f32,
            self.udim_origin[1] + (y as f32 + 0.5) / (self.height * self.ssaa) as f32,
        )
    }
}

// Sized `tile × ssaa²` and never the whole image, because at 4K and 4× SSAA the full subtexel array would take 4.3 GB.
pub struct TileRaster {
    pub tile: Tile,
    pub ssaa: u32,
    pub subtexels: Vec<Subtexel>,
    // Texels that more than one triangle covers, from mirrored or overlapping
    // UVs. The greater coverage is kept, and the UI warns based on this count.
    pub overlaps: u32,
}

impl TileRaster {
    pub fn new(tile: Tile, ssaa: u32) -> Self {
        let subtexels = vec![Subtexel::EMPTY; (tile.width * ssaa * tile.height * ssaa) as usize];

        TileRaster {
            tile,
            ssaa,
            subtexels,
            overlaps: 0,
        }
    }

    pub fn width(&self) -> u32 {
        self.tile.width * self.ssaa
    }

    pub fn height(&self) -> u32 {
        self.tile.height * self.ssaa
    }

    // Local subtexel coordinates, with (0, 0) at the tile's own corner.
    pub fn get(&self, x: u32, y: u32) -> &Subtexel {
        &self.subtexels[(y * self.width() + x) as usize]
    }

    #[cfg(test)]
    pub fn total_coverage(&self) -> f64 {
        self.subtexels.iter().map(|subtexel| subtexel.coverage as f64).sum()
    }
}

pub fn tiles(width: u32, height: u32, tile_size: u32) -> Vec<Tile> {
    let mut tiles = Vec::new();

    for y in (0..height).step_by(tile_size as usize) {
        for x in (0..width).step_by(tile_size as usize) {
            tiles.push(Tile {
                x,
                y,
                width: tile_size.min(width - x),
                height: tile_size.min(height - y),
            });
        }
    }

    tiles
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_the_image_exactly_once() {
        let tiles = tiles(300, 130, 128);
        let mut covered = vec![0u32; 300 * 130];

        for tile in &tiles {
            for y in tile.y..tile.y + tile.height {
                for x in tile.x..tile.x + tile.width {
                    covered[(y * 300 + x) as usize] += 1;
                }
            }
        }

        assert_eq!(tiles.len(), 6);
        assert!(covered.iter().all(|&count| count == 1));
    }

    #[test]
    fn a_subtexel_uv_is_the_centre_of_its_own_square() {
        let settings = RasterSettings::new(4, 2, 2);

        assert_eq!(settings.subtexel_uv(0, 0), Vec2::new(0.0625, 0.125));
        assert_eq!(settings.subtexel_uv(7, 3), Vec2::new(0.9375, 0.875));
    }

    #[test]
    fn a_raster_is_sized_in_subtexels() {
        let raster = TileRaster::new(Tile::full(16, 8), 4);

        assert_eq!(raster.width(), 64);
        assert_eq!(raster.height(), 32);
        assert_eq!(raster.subtexels.len(), 64 * 32);
        assert!(!raster.get(0, 0).is_covered());
    }
}
