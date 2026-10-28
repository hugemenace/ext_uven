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

// The visibility pass, checked against the behaviour of `raster/conservative.rs`.
//
// The CPU rasteriser is the reference, and not a recorded file. It still ships, it is still
// tested against its own analytic areas, and it runs here on the same fixtures, so a disagreement
// names which subtexel and by how much, and does not need a file to be generated again.
//
// Coverage is compared with a tolerance and the triangle index without one: the coverage is
// passed as fixed point and summed in a different order, so it differs in the seventh decimal
// place, where the winner comes from a fixed rule that is either reproduced exactly or not.
//
// A machine with no capable card skips with a printed reason, as in `gpu_device.rs`.

use _native::gpu::device::{self, Device};
use _native::gpu::vulkan::raster::{self, RasterSample};
use _native::math::vec2::Vec2;
use _native::raster::conservative;
use _native::raster::texel::{RasterSettings, Tile, tiles};

// Fixed point at 2^20 against a float sum in triangle order: the two agree to about a millionth.
const COVERAGE_TOLERANCE: f32 = 1e-5;

// The barycentric is the same arithmetic on both sides, but
// `slangc -O3` may fuse a multiply and an add, where rustc does not.
const BARY_TOLERANCE: f32 = 1e-5;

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

fn rasterise(
    uvs: &[Vec2],
    triangle_loops: &[[u32; 3]],
    settings: &RasterSettings,
    tile: Tile,
) -> Option<(Vec<RasterSample>, u32)> {
    let Ok(_) = device::survey() else {
        println!("skipped — {}", device::problem().unwrap_or("no capable device"));

        return None;
    };

    let mut device = Device::open().expect("the survey said this card is capable");
    let uv = raster::upload(&mut device, uvs, triangle_loops, settings).expect("the UV triangles");
    let visibility = raster::rasterise(&mut device, &uv, tile).expect("the visibility buffer");
    let samples = raster::read_back(&mut device, &visibility).expect("the readback");
    let overlaps = visibility.overlaps;

    visibility.free(&mut device);
    uv.free(&mut device);

    Some((samples, overlaps))
}

fn agrees_with_the_cpu(uvs: &[Vec2], triangle_loops: &[[u32; 3]], settings: &RasterSettings, tile: Tile) {
    let Some((samples, overlaps)) = rasterise(uvs, triangle_loops, settings, tile) else {
        return;
    };

    let expected = conservative::rasterise(uvs, triangle_loops, settings, tile);

    assert_eq!(samples.len(), expected.subtexels.len());
    assert_eq!(overlaps, expected.overlaps, "overlapping texels");

    for (index, (sample, subtexel)) in samples.iter().zip(&expected.subtexels).enumerate() {
        let where_ = format!("subtexel {index} of {}", samples.len());

        assert_eq!(
            sample.is_covered(),
            subtexel.is_covered(),
            "{where_} coverage disagrees"
        );

        if !subtexel.is_covered() {
            continue;
        }

        // No tolerance on the winner: the greatest coverage, with ties going to the
        // lower index, is a fixed rule, and a rule is either reproduced exactly or not.
        assert_eq!(
            sample.triangle, subtexel.triangle,
            "{where_} claimed by a different triangle"
        );

        assert!(
            (sample.coverage - subtexel.coverage).abs() < COVERAGE_TOLERANCE,
            "{where_}: {} against {}",
            sample.coverage,
            subtexel.coverage
        );
        assert!(
            (sample.bary[0] - subtexel.bary[0]).abs() < BARY_TOLERANCE
                && (sample.bary[1] - subtexel.bary[1]).abs() < BARY_TOLERANCE,
            "{where_}: {:?} against {:?}",
            sample.bary,
            subtexel.bary
        );
    }
}

#[test]
fn an_island_rasterises_the_way_the_cpu_rasteriser_does() {
    // Edges at 0.213 and 0.781 of a 64² image cut through subtexels and are not on their boundaries, so most
    // of the island's border is partly covered, and the two rasterisers have something to disagree about.
    let (uvs, triangle_loops) = quad(Vec2::new(0.213, 0.117), Vec2::new(0.781, 0.669));

    agrees_with_the_cpu(
        &uvs,
        &triangle_loops,
        &RasterSettings::new(64, 64, 1),
        Tile::full(64, 64),
    );
}

#[test]
fn supersampling_agrees_subtexel_for_subtexel() {
    let (uvs, triangle_loops) = quad(Vec2::new(0.213, 0.117), Vec2::new(0.781, 0.669));

    agrees_with_the_cpu(
        &uvs,
        &triangle_loops,
        &RasterSettings::new(32, 32, 4),
        Tile::full(32, 32),
    );
}

#[test]
fn a_non_square_image_agrees_too() {
    let (uvs, triangle_loops) = quad(Vec2::new(0.1, 0.2), Vec2::new(0.6, 0.9));

    agrees_with_the_cpu(
        &uvs,
        &triangle_loops,
        &RasterSettings::new(128, 64, 2),
        Tile::full(128, 64),
    );
}

#[test]
fn stacked_islands_pick_the_same_winner_the_cpu_does() {
    let (uvs, triangle_loops) = stacked_quads();

    agrees_with_the_cpu(
        &uvs,
        &triangle_loops,
        &RasterSettings::new(20, 20, 2),
        Tile::full(20, 20),
    );
}

// This is why the pass is conservative at all. A sliver thinner than a subtexel passes through no sample centre, so a
// rasteriser that tested centres would drop the whole row, and the island would lose its outermost texels to dilation.
#[test]
fn a_texel_whose_centre_misses_the_island_is_still_claimed() {
    let uvs = vec![
        Vec2::new(0.0, 0.24),
        Vec2::new(1.0, 0.24),
        Vec2::new(1.0, 0.245),
        Vec2::new(0.0, 0.245),
    ];
    let triangle_loops = vec![[0, 1, 2], [0, 2, 3]];
    let settings = RasterSettings::new(8, 8, 1);

    let Some((samples, _)) = rasterise(&uvs, &triangle_loops, &settings, Tile::full(8, 8)) else {
        return;
    };

    let covered = samples.iter().filter(|sample| sample.is_covered()).count();

    assert_eq!(
        covered, 8,
        "one row of the image, and no centre of it is inside the sliver"
    );
    assert!(samples.iter().all(|sample| sample.coverage < 1.0));

    agrees_with_the_cpu(&uvs, &triangle_loops, &settings, Tile::full(8, 8));
}

// A border subtexel's barycentric must be a point on the triangle, and not the extrapolated point under its centre.
// Otherwise the position it interpolates is off the surface, and the projection ray starts where the low-poly is not.
#[test]
fn border_subtexels_are_partially_covered_and_clamped_onto_the_triangle() {
    // 0.2 and 0.8 are at 3.2 and 12.8 subtexels, so the island's edges
    // cut through a row of squares, and are not on their boundaries.
    let (uvs, triangle_loops) = quad(Vec2::new(0.2, 0.2), Vec2::new(0.8, 0.8));
    let settings = RasterSettings::new(16, 16, 1);

    let Some((samples, _)) = rasterise(&uvs, &triangle_loops, &settings, Tile::full(16, 16)) else {
        return;
    };

    let partial = samples
        .iter()
        .filter(|sample| sample.is_covered() && sample.coverage < 1.0)
        .count();

    assert!(partial > 0, "the island's edge cuts through subtexels");

    for sample in &samples {
        if sample.is_covered() {
            let [u, v] = sample.bary;

            assert!(
                u >= -1e-6 && v >= -1e-6 && u + v <= 1.0 + 1e-6,
                "a barycentric off the triangle: {:?}",
                sample.bary
            );
        }
    }
}

// Conservation: the coverage sums to the triangles' area in subtexel units, which shows that partial
// coverage is a real area and not an approximation. A count of covered sample points is not an area.
#[test]
fn total_coverage_matches_the_uv_area() {
    let (uvs, triangle_loops) = quad(Vec2::new(0.213, 0.117), Vec2::new(0.781, 0.669));
    let settings = RasterSettings::new(64, 64, 1);

    let Some((samples, _)) = rasterise(&uvs, &triangle_loops, &settings, Tile::full(64, 64)) else {
        return;
    };

    let total: f64 = samples.iter().map(|sample| sample.coverage as f64).sum();
    let expected = (0.781 - 0.213) * (0.669 - 0.117) * 64.0 * 64.0;

    assert!((total - expected).abs() < 1e-2, "{total} against {expected}");
}

#[test]
fn tiling_gives_the_same_result_as_one_pass() {
    let (uvs, triangle_loops) = quad(Vec2::new(0.13, 0.07), Vec2::new(0.91, 0.83));
    let settings = RasterSettings::new(48, 48, 2);

    let Some((whole, _)) = rasterise(&uvs, &triangle_loops, &settings, Tile::full(48, 48)) else {
        return;
    };

    for tile in tiles(48, 48, 16) {
        let (part, _) = rasterise(&uvs, &triangle_loops, &settings, tile).expect("the card is capable");

        for y in 0..tile.height * settings.ssaa {
            for x in 0..tile.width * settings.ssaa {
                let expected =
                    whole[((tile.y * settings.ssaa + y) * 48 * settings.ssaa + tile.x * settings.ssaa + x) as usize];
                let actual = part[(y * tile.width * settings.ssaa + x) as usize];

                assert_eq!(actual, expected, "tile {tile:?} at ({x}, {y})");
            }
        }
    }
}

// Islands outside the tile are skipped and never wrapped: wrapping would put a stacked duplicate offset by
// a UDIM tile on its representative's texels, and which of the two was written last would be arbitrary.
#[test]
fn islands_outside_the_tile_are_skipped() {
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

    let Some((samples, _)) = rasterise(&uvs, &triangle_loops, &settings, Tile::full(32, 32)) else {
        return;
    };

    assert!(samples.iter().all(|sample| !sample.is_covered() || sample.triangle < 2));

    agrees_with_the_cpu(&uvs, &triangle_loops, &settings, Tile::full(32, 32));
}

// A degenerate UV triangle has no usable barycentric, so it is dropped, to avoid dividing
// by its area. It is dropped in the shader, because the sample's triangle index indexes
// the mesh's own list, and a buffer with gaps would renumber everything after it.
#[test]
fn a_degenerate_triangle_is_dropped_without_renumbering_the_others() {
    // Triangle 0 is three collinear points, and triangle 1 is a real quarter of the image.
    let uvs = vec![
        Vec2::new(0.2, 0.2),
        Vec2::new(0.8, 0.8),
        Vec2::new(0.5, 0.5),
        Vec2::new(0.0, 0.0),
        Vec2::new(0.5, 0.0),
        Vec2::new(0.5, 0.5),
    ];
    let triangle_loops = vec![[0, 1, 2], [3, 4, 5]];
    let settings = RasterSettings::new(16, 16, 1);

    let Some((samples, _)) = rasterise(&uvs, &triangle_loops, &settings, Tile::full(16, 16)) else {
        return;
    };

    let covered: Vec<&RasterSample> = samples.iter().filter(|sample| sample.is_covered()).collect();

    assert!(!covered.is_empty(), "the second triangle is not degenerate");
    assert!(
        covered.iter().all(|sample| sample.triangle == 1),
        "the degenerate triangle claimed nothing, and the real one kept index 1"
    );
}
