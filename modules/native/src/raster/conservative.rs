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
use crate::raster::coverage;
use crate::raster::texel::{RasterSettings, Subtexel, Tile, TileRaster};

// A UV triangle thinner than this in subtexel units has no usable
// barycentric, so it is dropped, to avoid dividing by its area.
const DEGENERATE_AREA: f32 = 1e-9;

// Coverage above this is more surface than a subtexel can hold, so two
// islands are on the same texels. Clipping error alone stays far below it.
const OVERLAP_THRESHOLD: f32 = 1.001;

// Coverage accumulates across triangles, while the barycentric belongs to the single
// triangle that covers the most, so the sweep keeps both values side by side.
#[derive(Clone, Copy, Default)]
struct Claim {
    accumulated: f32,
    best: f32,
}

// Where the mesh's UV triangles are relative to the tile being baked, so a badly
// packed island can be reported and is not left out of the output without a warning.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RasterSurvey {
    pub inside: u32,
    pub straddling: u32,
    pub outside: u32,
    pub degenerate: u32,
}

impl RasterSurvey {
    // One bake set is one texture set, so every group's low-poly adds to the same survey.
    pub fn merge(&mut self, other: &RasterSurvey) {
        self.inside += other.inside;
        self.straddling += other.straddling;
        self.outside += other.outside;
        self.degenerate += other.degenerate;
    }
}

// Rasterizes every UV triangle that touches `tile`. Subtexel coordinates run from
// the image corner, and the returned raster is indexed from the tile's own corner.
//
// Islands outside the tile are skipped and never wrapped: wrapping would put a stacked duplicate offset
// by a UDIM tile on its representative's texels, and which of the two was kept would be arbitrary.
pub fn rasterize(uvs: &[Vec2], triangle_loops: &[[u32; 3]], settings: &RasterSettings, tile: Tile) -> TileRaster {
    let mut raster = TileRaster::new(tile, settings.ssaa);
    let mut claims = vec![Claim::default(); raster.subtexels.len()];
    let scale = Vec2::new(
        (settings.width * settings.ssaa) as f32,
        (settings.height * settings.ssaa) as f32,
    );

    let first_x = tile.x * settings.ssaa;
    let first_y = tile.y * settings.ssaa;
    let last_x = first_x + raster.width();
    let last_y = first_y + raster.height();

    for (index, loops) in triangle_loops.iter().enumerate() {
        let triangle = [
            to_subtexels(uvs[loops[0] as usize], settings, scale),
            to_subtexels(uvs[loops[1] as usize], settings, scale),
            to_subtexels(uvs[loops[2] as usize], settings, scale),
        ];

        if coverage::signed_area(&triangle).abs() < DEGENERATE_AREA {
            continue;
        }

        let low = triangle[0].minimum(triangle[1]).minimum(triangle[2]);
        let high = triangle[0].maximum(triangle[1]).maximum(triangle[2]);

        // Grown by one subtexel on each side, because a square whose
        // center is outside the triangle can still overlap it.
        let start_x = clamp_to_range(low.x.floor() - 1.0, first_x, last_x);
        let start_y = clamp_to_range(low.y.floor() - 1.0, first_y, last_y);
        let end_x = clamp_to_range(high.x.ceil() + 1.0, first_x, last_x);
        let end_y = clamp_to_range(high.y.ceil() + 1.0, first_y, last_y);

        for y in start_y..end_y {
            for x in start_x..end_x {
                let minimum = Vec2::new(x as f32, y as f32);
                let covered = coverage::unit_square_overlap(&triangle, minimum);

                if covered <= 0.0 {
                    continue;
                }

                let center = minimum + Vec2::new(0.5, 0.5);
                let bary = coverage::barycentric(&triangle, center);
                let bary = if coverage::is_inside(bary) {
                    bary
                } else {
                    coverage::closest_point_barycentric(&triangle, center)
                };

                let slot = ((y - first_y) * raster.width() + (x - first_x)) as usize;
                let claim = &mut claims[slot];
                claim.accumulated += covered;

                // On a tie, the triangle already there is kept, so the result
                // does not depend on the order the triangles were visited in.
                if covered <= claim.best {
                    continue;
                }

                claim.best = covered;
                raster.subtexels[slot] = Subtexel {
                    triangle: index as u32,
                    bary,
                    coverage: 0.0,
                };
            }
        }
    }

    // Coverage is the total of every triangle's coverage, and not the largest one's
    // share: two triangles of one island split a subtexel between them, and taking
    // only the largest would resolve every internal edge as a half-weighted line.
    //
    // Overlaps are counted per texel, which is the unit the warning uses.
    let ssaa = settings.ssaa;
    let subtexel_width = raster.width();
    let mut overlapping = vec![false; (tile.width * tile.height) as usize];

    for (index, (subtexel, claim)) in raster.subtexels.iter_mut().zip(claims.iter()).enumerate() {
        if claim.accumulated > OVERLAP_THRESHOLD {
            let texel_x = index as u32 % subtexel_width / ssaa;
            let texel_y = index as u32 / subtexel_width / ssaa;

            overlapping[(texel_y * tile.width + texel_x) as usize] = true;
        }

        subtexel.coverage = claim.accumulated.min(1.0);
    }

    raster.overlaps = overlapping.iter().filter(|texel| **texel).count() as u32;

    raster
}

// Counted over the whole mesh and not per tile, so a triangle outside
// the image is reported once, and not once for each tile it is not in.
pub fn survey(uvs: &[Vec2], triangle_loops: &[[u32; 3]], settings: &RasterSettings) -> RasterSurvey {
    let mut survey = RasterSurvey::default();
    let origin = Vec2::new(settings.udim_origin[0], settings.udim_origin[1]);

    for loops in triangle_loops {
        let triangle = [
            uvs[loops[0] as usize] - origin,
            uvs[loops[1] as usize] - origin,
            uvs[loops[2] as usize] - origin,
        ];

        if coverage::signed_area(&triangle).abs() < f32::EPSILON {
            survey.degenerate += 1;
            continue;
        }

        let low = triangle[0].minimum(triangle[1]).minimum(triangle[2]);
        let high = triangle[0].maximum(triangle[1]).maximum(triangle[2]);

        if high.x <= 0.0 || high.y <= 0.0 || low.x >= 1.0 || low.y >= 1.0 {
            survey.outside += 1;
        } else if low.x < 0.0 || low.y < 0.0 || high.x > 1.0 || high.y > 1.0 {
            survey.straddling += 1;
        } else {
            survey.inside += 1;
        }
    }

    survey
}

fn to_subtexels(uv: Vec2, settings: &RasterSettings, scale: Vec2) -> Vec2 {
    Vec2::new(
        (uv.x - settings.udim_origin[0]) * scale.x,
        (uv.y - settings.udim_origin[1]) * scale.y,
    )
}

fn clamp_to_range(value: f32, low: u32, high: u32) -> u32 {
    value.clamp(low as f32, high as f32) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::reflect;
    use crate::raster::texel::tiles;

    #[test]
    fn the_shaders_raster_constants_are_these() {
        assert_eq!(
            reflect::constant("shared/raster.slang", "DEGENERATE_AREA"),
            f64::from(DEGENERATE_AREA)
        );
        assert_eq!(
            reflect::constant("raster_resolve.slang", "OVERLAP_THRESHOLD"),
            f64::from(OVERLAP_THRESHOLD)
        );
    }

    fn quad(low: Vec2, high: Vec2) -> (Vec<Vec2>, Vec<[u32; 3]>) {
        let uvs = vec![low, Vec2::new(high.x, low.y), high, Vec2::new(low.x, high.y)];

        (uvs, vec![[0, 1, 2], [0, 2, 3]])
    }

    // A full-tile quad with a small quad over its middle. On a 20 × 20 image, the small quad is
    // on texel boundaries, so exactly 4 × 4 texels have doubled coverage at any supersampling.
    fn stacked_quads() -> (Vec<Vec2>, Vec<[u32; 3]>) {
        let (mut uvs, mut triangle_loops) = quad(Vec2::ZERO, Vec2::new(1.0, 1.0));

        let base = uvs.len() as u32;
        let (small, _) = quad(Vec2::new(0.4, 0.4), Vec2::new(0.6, 0.6));

        uvs.extend_from_slice(&small);
        triangle_loops.extend_from_slice(&[[base, base + 1, base + 2], [base, base + 2, base + 3]]);

        (uvs, triangle_loops)
    }

    #[test]
    fn a_quad_over_the_whole_tile_covers_every_subtexel() {
        let (uvs, triangle_loops) = quad(Vec2::ZERO, Vec2::new(1.0, 1.0));
        let settings = RasterSettings::new(16, 16, 1);
        let raster = rasterize(&uvs, &triangle_loops, &settings, Tile::full(16, 16));

        assert!(raster.subtexels.iter().all(|subtexel| subtexel.is_covered()));
        assert!(
            raster
                .subtexels
                .iter()
                .all(|subtexel| (subtexel.coverage - 1.0).abs() < 1e-6)
        );
    }

    #[test]
    fn total_coverage_matches_the_uv_area() {
        let (uvs, triangle_loops) = quad(Vec2::new(0.213, 0.117), Vec2::new(0.781, 0.669));
        let settings = RasterSettings::new(64, 64, 1);
        let raster = rasterize(&uvs, &triangle_loops, &settings, Tile::full(64, 64));

        let expected = (0.781 - 0.213) * (0.669 - 0.117) * 64.0 * 64.0;

        assert!((raster.total_coverage() - expected).abs() < 1e-2);
    }

    #[test]
    fn a_non_square_image_keeps_coverage_in_subtexel_units() {
        let (uvs, triangle_loops) = quad(Vec2::new(0.1, 0.2), Vec2::new(0.6, 0.9));
        let settings = RasterSettings::new(128, 64, 1);
        let raster = rasterize(&uvs, &triangle_loops, &settings, Tile::full(128, 64));

        let expected = 0.5 * 128.0 * 0.7 * 64.0;

        assert!((raster.total_coverage() - expected).abs() < 1e-2);
    }

    #[test]
    fn supersampling_multiplies_the_subtexels_not_the_area() {
        let (uvs, triangle_loops) = quad(Vec2::new(0.25, 0.25), Vec2::new(0.75, 0.75));
        let single = rasterize(
            &uvs,
            &triangle_loops,
            &RasterSettings::new(32, 32, 1),
            Tile::full(32, 32),
        );
        let supersampled = rasterize(
            &uvs,
            &triangle_loops,
            &RasterSettings::new(32, 32, 4),
            Tile::full(32, 32),
        );

        assert_eq!(supersampled.subtexels.len(), single.subtexels.len() * 16);
        assert!((supersampled.total_coverage() - single.total_coverage() * 16.0).abs() < 1e-2);
    }

    #[test]
    fn border_subtexels_are_partially_covered_and_clamped_onto_the_triangle() {
        // 0.2 and 0.8 are at 3.2 and 12.8 subtexels, so the island's edges
        // cut through a row of squares, and are not on their boundaries.
        let (uvs, triangle_loops) = quad(Vec2::new(0.2, 0.2), Vec2::new(0.8, 0.8));
        let settings = RasterSettings::new(16, 16, 1);
        let raster = rasterize(&uvs, &triangle_loops, &settings, Tile::full(16, 16));

        let partial = raster
            .subtexels
            .iter()
            .filter(|subtexel| subtexel.is_covered() && subtexel.coverage < 1.0)
            .count();

        assert!(partial > 0);

        for subtexel in &raster.subtexels {
            if subtexel.is_covered() {
                assert!(coverage::is_inside(subtexel.bary), "{:?}", subtexel.bary);
            }
        }
    }

    #[test]
    fn a_texel_whose_center_misses_the_island_is_still_claimed() {
        // A sliver along one texel row, too thin for any texel center to be inside it.
        let uvs = vec![
            Vec2::new(0.0, 0.24),
            Vec2::new(1.0, 0.24),
            Vec2::new(1.0, 0.245),
            Vec2::new(0.0, 0.245),
        ];
        let triangle_loops = vec![[0, 1, 2], [0, 2, 3]];
        let settings = RasterSettings::new(8, 8, 1);
        let raster = rasterize(&uvs, &triangle_loops, &settings, Tile::full(8, 8));

        let covered = raster.subtexels.iter().filter(|subtexel| subtexel.is_covered()).count();

        assert_eq!(covered, 8);
        assert!(raster.subtexels.iter().all(|subtexel| subtexel.coverage < 1.0));
    }

    #[test]
    fn tiling_gives_the_same_result_as_one_pass() {
        let (uvs, triangle_loops) = quad(Vec2::new(0.13, 0.07), Vec2::new(0.91, 0.83));
        let settings = RasterSettings::new(48, 48, 2);
        let whole = rasterize(&uvs, &triangle_loops, &settings, Tile::full(48, 48));

        for tile in tiles(48, 48, 16) {
            let part = rasterize(&uvs, &triangle_loops, &settings, tile);

            for y in 0..part.height() {
                for x in 0..part.width() {
                    let expected = whole.get(tile.x * settings.ssaa + x, tile.y * settings.ssaa + y);
                    let actual = part.get(x, y);

                    assert_eq!(actual.triangle, expected.triangle);
                    assert_eq!(actual.coverage, expected.coverage);
                    assert_eq!(actual.bary, expected.bary);
                }
            }
        }
    }

    #[test]
    fn overlapping_triangles_keep_the_greater_coverage() {
        // The small quad also covers whole subtexels, so the tie rule
        // keeps the first quad, but the overlap is still counted.
        let (uvs, triangle_loops) = stacked_quads();
        let settings = RasterSettings::new(20, 20, 1);
        let raster = rasterize(&uvs, &triangle_loops, &settings, Tile::full(20, 20));

        assert!(raster.overlaps > 0);
        assert!(raster.subtexels.iter().all(|subtexel| subtexel.triangle < 2));
    }

    #[test]
    fn an_overlap_is_counted_in_texels_not_subtexels() {
        let (uvs, triangle_loops) = stacked_quads();

        for ssaa in [1, 2, 4] {
            let settings = RasterSettings::new(20, 20, ssaa);
            let raster = rasterize(&uvs, &triangle_loops, &settings, Tile::full(20, 20));

            assert_eq!(raster.overlaps, 16, "at {ssaa}× SSAA");
        }
    }

    #[test]
    fn a_tiled_overlap_totals_the_same_as_one_pass() {
        let (uvs, triangle_loops) = stacked_quads();
        let settings = RasterSettings::new(20, 20, 2);
        let whole = rasterize(&uvs, &triangle_loops, &settings, Tile::full(20, 20));
        let parts: u32 = tiles(20, 20, 8)
            .iter()
            .map(|tile| rasterize(&uvs, &triangle_loops, &settings, *tile).overlaps)
            .sum();

        assert_eq!(parts, whole.overlaps);
    }

    #[test]
    fn islands_outside_the_tile_are_skipped_and_reported() {
        let (mut uvs, mut triangle_loops) = quad(Vec2::new(0.25, 0.25), Vec2::new(0.75, 0.75));

        let base = uvs.len() as u32;
        uvs.extend_from_slice(&[
            Vec2::new(1.25, 0.25),
            Vec2::new(1.75, 0.25),
            Vec2::new(1.75, 0.75),
            Vec2::new(1.25, 0.75),
        ]);
        triangle_loops.extend_from_slice(&[[base, base + 1, base + 2], [base, base + 2, base + 3]]);

        let settings = RasterSettings::new(32, 32, 1);
        let raster = rasterize(&uvs, &triangle_loops, &settings, Tile::full(32, 32));
        let survey = survey(&uvs, &triangle_loops, &settings);

        assert!(
            raster
                .subtexels
                .iter()
                .all(|subtexel| !subtexel.is_covered() || subtexel.triangle < 2)
        );
        assert_eq!(survey.inside, 2);
        assert_eq!(survey.outside, 2);
        assert_eq!(survey.straddling, 0);
    }

    #[test]
    fn a_straddling_island_contributes_only_its_in_tile_part() {
        let (uvs, triangle_loops) = quad(Vec2::new(0.5, 0.5), Vec2::new(1.5, 1.5));
        let settings = RasterSettings::new(32, 32, 1);
        let raster = rasterize(&uvs, &triangle_loops, &settings, Tile::full(32, 32));
        let survey = survey(&uvs, &triangle_loops, &settings);

        // A quarter of the quad is inside the tile.
        assert!((raster.total_coverage() - 256.0).abs() < 1e-2);
        assert_eq!(survey.straddling, 2);
    }

    #[test]
    fn degenerate_triangles_are_dropped() {
        let uvs = vec![Vec2::new(0.2, 0.2), Vec2::new(0.8, 0.8), Vec2::new(0.5, 0.5)];
        let triangle_loops = vec![[0, 1, 2]];
        let settings = RasterSettings::new(16, 16, 1);
        let raster = rasterize(&uvs, &triangle_loops, &settings, Tile::full(16, 16));

        assert!(raster.subtexels.iter().all(|subtexel| !subtexel.is_covered()));
        assert_eq!(survey(&uvs, &triangle_loops, &settings).degenerate, 1);
    }
}
