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
use crate::raster::texel::{RasterSettings, Tile};

// Output texels per tile side, which the GPU accumulation budget is based on. This is not
// `shade::TILE_SIZE`, which is the shader bake's sweep over the low-poly, a different unit of work.
pub const TILE_SIZE: u32 = 512;

// A texel past a triangle's bounds on every side, so a texel that conservative
// coverage reaches across a tile's edge is never in a tile that is left out.
const REACH_MARGIN: f32 = 1.0;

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

// The tiles that at least one of a low-poly's triangles reaches, in the order of `tiles`, which come from `tiles`.
// A group whose islands fill part of the image has nothing to trace in the rest, and each of those tiles would
// still cost a raster, a projection, every resolve and a readback. On a set of many groups, that is most of a bake.
pub fn reached(tiles: &[Tile], uvs: &[Vec2], triangle_loops: &[[u32; 3]], grid: &RasterSettings) -> Vec<Tile> {
    let columns = grid.width.div_ceil(TILE_SIZE);
    let rows = grid.height.div_ceil(TILE_SIZE);

    if columns == 0 || rows == 0 {
        return Vec::new();
    }

    let mut marked = vec![false; (columns * rows) as usize];
    let (width, height) = (grid.width as f32, grid.height as f32);

    for loops in triangle_loops {
        // In texels, as the rasteriser places them: the UDIM tile's origin at texel zero, and no flip.
        let corners = loops.map(|corner| {
            let uv = uvs[corner as usize];

            Vec2::new(
                (uv.x - grid.udim_origin[0]) * width,
                (uv.y - grid.udim_origin[1]) * height,
            )
        });
        let low = corners[0].minimum(corners[1]).minimum(corners[2]);
        let high = corners[0].maximum(corners[1]).maximum(corners[2]);
        let outside = high.x < -REACH_MARGIN
            || high.y < -REACH_MARGIN
            || low.x > width + REACH_MARGIN
            || low.y > height + REACH_MARGIN;

        // A triangle with a NaN corner covers nothing, and so reaches no tile.
        if !corners.iter().all(|corner| corner.is_finite()) || outside {
            continue;
        }

        for row in tile_index(low.y - REACH_MARGIN, rows)..=tile_index(high.y + REACH_MARGIN, rows) {
            for column in tile_index(low.x - REACH_MARGIN, columns)..=tile_index(high.x + REACH_MARGIN, columns) {
                marked[(row * columns + column) as usize] = true;
            }
        }
    }

    tiles
        .iter()
        .filter(|tile| marked[((tile.y / TILE_SIZE) * columns + tile.x / TILE_SIZE) as usize])
        .copied()
        .collect()
}

fn tile_index(texel: f32, count: u32) -> u32 {
    ((texel / TILE_SIZE as f32).floor().max(0.0) as u32).min(count - 1)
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

    // A triangle in UV space, as `reached` reads one: three corners and the corners' indices.
    fn reach(corners: [[f32; 2]; 3], width: u32, height: u32) -> Vec<(u32, u32)> {
        let uvs: Vec<Vec2> = corners.iter().map(|[u, v]| Vec2::new(*u, *v)).collect();
        let grid = RasterSettings::new(width, height, 1);

        reached(&tiles(width, height), &uvs, &[[0, 1, 2]], &grid)
            .iter()
            .map(|tile| (tile.x, tile.y))
            .collect()
    }

    // The point of the function: a group in one corner of the image traces one tile of sixteen.
    #[test]
    fn a_triangle_inside_one_tile_reaches_only_that_tile() {
        let reached = reach([[0.30, 0.30], [0.45, 0.30], [0.30, 0.45]], 2048, 2048);

        assert_eq!(reached, vec![(512, 512)]);
    }

    // A texel on a tile's edge can be covered from the tile beside it, so the tile beside
    // it must be traced too, or that texel would be left out of the bake with no warning.
    #[test]
    fn a_triangle_within_a_texel_of_a_tile_edge_reaches_the_tile_beside_it() {
        let edge = 512.0 / 2048.0;
        let near = (512.0 - 0.5) / 2048.0;
        let reached = reach([[0.1, 0.1], [near, 0.1], [0.1, 0.2]], 2048, 2048);

        assert!(reached.contains(&(0, 0)));
        assert!(
            reached.contains(&(512, 0)),
            "{reached:?} leaves out the tile past {edge}"
        );
    }

    #[test]
    fn a_triangle_across_the_image_reaches_every_tile_in_the_order_of_the_curve() {
        let reached = reach([[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]], 2048, 2048);
        let all: Vec<(u32, u32)> = tiles(2048, 2048).iter().map(|tile| (tile.x, tile.y)).collect();

        assert_eq!(reached, all);
    }

    #[test]
    fn a_triangle_outside_the_image_or_with_no_size_reaches_nothing() {
        assert!(reach([[1.5, 1.5], [1.7, 1.5], [1.5, 1.7]], 2048, 2048).is_empty());
        assert!(reach([[f32::NAN, 0.1], [0.2, 0.1], [0.1, 0.2]], 2048, 2048).is_empty());
    }

    // The UDIM tile's own origin is texel zero, as it is for the rasteriser.
    #[test]
    fn a_triangle_in_a_udim_tile_reaches_from_that_tile_s_origin() {
        let uvs = [Vec2::new(1.30, 0.30), Vec2::new(1.45, 0.30), Vec2::new(1.30, 0.45)];
        let mut grid = RasterSettings::new(2048, 2048, 1);

        grid.udim_origin = [1.0, 0.0];

        let reached = reached(&tiles(2048, 2048), &uvs, &[[0, 1, 2]], &grid);

        assert_eq!(
            reached,
            vec![Tile {
                x: 512,
                y: 512,
                width: 512,
                height: 512
            }]
        );
    }

    #[test]
    fn an_empty_image_has_no_tiles() {
        assert!(tiles(0, 512).is_empty());
        assert!(tiles(512, 0).is_empty());
    }
}
