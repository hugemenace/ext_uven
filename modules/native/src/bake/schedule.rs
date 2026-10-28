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

use crate::raster::texel::Tile;

// Output texels per tile side, which the GPU accumulation budget is based on. This is not
// `shade::TILE_SIZE`, which is the shader bake's sweep over the low-poly, a different unit of work.
pub const TILE_SIZE: u32 = 512;

// A Hilbert order, so two tiles traced one after the other are neighbours in UV space, and so neighbours in the
// structure the rays traverse. A scanline order crosses the whole image at the end of every row, which starts each
// row with a cold traversal, and it fills the partial image from the top down, where this order fills it evenly.
pub fn tiles(width: u32, height: u32) -> Vec<Tile> {
    tiles_of(width, height, TILE_SIZE)
}

// This is separate so that a test can use a tile count small enough to check by hand.
pub fn tiles_of(width: u32, height: u32, tile_size: u32) -> Vec<Tile> {
    let tile_size = tile_size.max(1);

    if width == 0 || height == 0 {
        return Vec::new();
    }

    let columns = width.div_ceil(tile_size);
    let rows = height.div_ceil(tile_size);
    // The curve is defined on a square whose side is a power of two. A grid of another size is walked
    // over the smallest such square that contains it, and the cells outside the grid are skipped.
    let side = columns.max(rows).next_power_of_two();
    let mut tiles = Vec::with_capacity((columns * rows) as usize);

    for distance in 0..side * side {
        let (column, row) = curve_point(side, distance);

        if column >= columns || row >= rows {
            continue;
        }

        let x = column * tile_size;
        let y = row * tile_size;

        tiles.push(Tile {
            x,
            y,
            width: tile_size.min(width - x),
            height: tile_size.min(height - y),
        });
    }

    tiles
}

// The Hilbert curve's mapping from distance to point, two bits at a time,
// rotating the quadrant already placed before the next one is added.
fn curve_point(side: u32, distance: u32) -> (u32, u32) {
    let (mut x, mut y) = (0, 0);
    let mut remaining = distance;
    let mut span = 1;

    while span < side {
        let right = 1 & (remaining / 2);
        let up = 1 & (remaining ^ right);

        orient(span, &mut x, &mut y, right, up);

        x += span * right;
        y += span * up;
        remaining /= 4;
        span *= 2;
    }

    (x, y)
}

fn orient(span: u32, x: &mut u32, y: &mut u32, right: u32, up: u32) {
    if up != 0 {
        return;
    }

    if right == 1 {
        *x = span - 1 - *x;
        *y = span - 1 - *y;
    }

    std::mem::swap(x, y);
}

#[cfg(test)]
mod tests {
    use super::*;

    // An order that covers a texel twice bakes it twice, and one that misses a texel leaves a hole with no warning.
    #[test]
    fn tiles_cover_the_image_exactly_once() {
        let tiles = tiles_of(300, 130, 128);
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

    // This is what the order is for: the next tile's rays traverse a structure
    // that the last tile's rays have already brought into the cache.
    #[test]
    fn every_step_of_a_full_grid_moves_to_a_neighbour() {
        let tiles = tiles_of(2048, 2048, 512);

        assert_eq!(tiles.len(), 16);

        for pair in tiles.windows(2) {
            let step = pair[0].x.abs_diff(pair[1].x) + pair[0].y.abs_diff(pair[1].y);

            assert_eq!(
                step, 512,
                "({}, {}) to ({}, {})",
                pair[0].x, pair[0].y, pair[1].x, pair[1].y
            );
        }
    }

    // Skipping the cells outside the square must never drop or repeat a real tile.
    #[test]
    fn a_ragged_grid_visits_every_tile_once() {
        let tiles = tiles_of(1600, 700, 512);
        let mut seen: Vec<(u32, u32)> = tiles.iter().map(|tile| (tile.x, tile.y)).collect();

        seen.sort_unstable();
        seen.dedup();

        assert_eq!(tiles.len(), 8);
        assert_eq!(seen.len(), 8);
        assert!(tiles.iter().any(|tile| tile.width == 64 && tile.height == 188));
    }

    // The tile must be the image's own size and not a full tile
    // past the edge, because every pass sizes its buffers from it.
    #[test]
    fn an_image_smaller_than_a_tile_is_one_tile_of_its_own_size() {
        assert_eq!(tiles(16, 16), vec![Tile::full(16, 16)]);
    }

    #[test]
    fn an_empty_image_has_no_tiles() {
        assert!(tiles(0, 512).is_empty());
        assert!(tiles(512, 0).is_empty());
    }
}
