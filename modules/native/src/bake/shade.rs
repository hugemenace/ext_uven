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

use rayon::prelude::*;

use crate::bake::target::{BakeError, BakeImage, BakeStats, CHANNELS};
use crate::geom::mesh::BakeMesh;
use crate::raster::conservative;
use crate::raster::texel::{RasterSettings, Tile, TileRaster, tiles};

// Output texels per tile side. This is not the map bake's `schedule::TILE_SIZE`.
// Small enough that a 1K bake still has work for every core, and large enough that
// the rasteriser's sweep over the mesh for each tile is not most of the cost.
pub const TILE_SIZE: u32 = 64;

// Rust cannot evaluate Blender's shader graph, so Cycles shades each PBR channel,
// and the result joins this chain afterwards. From there it takes the same path
// as a raytraced map, with the shaded subtexel buffer in place of the trace.
pub struct ShadeSettings {
    pub raster: RasterSettings,
    pub tile_size: u32,
}

impl ShadeSettings {
    pub fn new(raster: RasterSettings) -> Self {
        ShadeSettings {
            raster,
            tile_size: TILE_SIZE,
        }
    }

    // Cycles renders supersampled and the result is resolved
    // down, so this is the subtexel grid and not the output grid.
    pub fn buffer_length(&self) -> usize {
        (self.raster.width * self.raster.ssaa) as usize * (self.raster.height * self.raster.ssaa) as usize * CHANNELS
    }
}

struct TileOutput {
    tile: Tile,
    pixels: Vec<f32>,
    valid: Vec<bool>,
    shaded: usize,
    unshaded: usize,
    overlaps: u32,
}

// Resolves a subtexel buffer shaded by Cycles onto the low-poly's UV layout. `shaded` is RGBA f32,
// row-major from the image corner, which is Blender's own pixel order, so nothing is flipped here.
pub fn resolve(low: &BakeMesh, shaded: &[f32], settings: &ShadeSettings) -> Result<BakeImage, BakeError> {
    if low.triangle_count() == 0 {
        return Err(BakeError::NoTriangles);
    }

    if low.corner_uvs.is_empty() {
        return Err(BakeError::NoUvs);
    }

    let width = settings.raster.width;
    let height = settings.raster.height;
    let tiles = tiles(width, height, settings.tile_size.max(1));

    let outputs: Vec<TileOutput> = tiles
        .par_iter()
        .map(|tile| resolve_tile(low, shaded, settings, *tile))
        .collect();

    let texels = (width * height) as usize;
    let mut image = BakeImage {
        width,
        height,
        pixels: vec![0.0; texels * CHANNELS],
        valid: vec![false; texels],
        stats: BakeStats {
            survey: conservative::survey(&low.corner_uvs, &low.triangle_loops, &settings.raster),
            ..Default::default()
        },
    };

    for output in &outputs {
        merge(&mut image, output);
    }

    Ok(image)
}

fn resolve_tile(low: &BakeMesh, shaded: &[f32], settings: &ShadeSettings, tile: Tile) -> TileOutput {
    let raster = conservative::rasterise(&low.corner_uvs, &low.triangle_loops, &settings.raster, tile);
    let count = (tile.width * tile.height) as usize;

    let mut output = TileOutput {
        tile,
        pixels: vec![0.0; count * CHANNELS],
        valid: vec![false; count],
        shaded: 0,
        unshaded: 0,
        overlaps: raster.overlaps,
    };

    for y in 0..tile.height {
        for x in 0..tile.width {
            let (colour, shaded_count, unshaded_count) = resolve_texel(shaded, settings, &raster, x, y);
            let slot = (y * tile.width + x) as usize;

            output.shaded += shaded_count;
            output.unshaded += unshaded_count;
            output.valid[slot] = colour[3] > 0.0;
            output.pixels[slot * CHANNELS..slot * CHANNELS + CHANNELS].copy_from_slice(&colour);
        }
    }

    output
}

// A coverage-weighted average of the subtexels, in which a subtexel that contributes nothing
// is left out, and not counted as black. This keeps a dark fringe off every island border.
//
// A subtexel only counts if two things are true. The conservative raster says the surface is under it,
// including at partial coverage. Cycles says it shaded there, which it only does if the subtexel's
// centre is inside a triangle. The difference between the two is border data that cannot be recovered,
// and `unshaded` counts it. Supersampling makes it smaller, and dilation fills what is left.
fn resolve_texel(
    shaded: &[f32],
    settings: &ShadeSettings,
    raster: &TileRaster,
    x: u32,
    y: u32,
) -> ([f32; CHANNELS], usize, usize) {
    let ssaa = raster.ssaa;
    let stride = (settings.raster.width * ssaa) as usize;

    let mut colour = [0.0f32; 3];
    let mut total = 0.0;
    let mut shaded_count = 0;
    let mut unshaded_count = 0;

    for sub_y in 0..ssaa {
        for sub_x in 0..ssaa {
            let subtexel = raster.get(x * ssaa + sub_x, y * ssaa + sub_y);

            if !subtexel.is_covered() {
                continue;
            }

            let read_x = (raster.tile.x + x) * ssaa + sub_x;
            let read_y = (raster.tile.y + y) * ssaa + sub_y;
            let read = (read_y as usize * stride + read_x as usize) * CHANNELS;

            // Cycles leaves everything it did not shade at the cleared alpha, so alpha
            // says whether there is a value here at all, and not how opaque it is.
            if shaded[read + 3] <= 0.0 {
                unshaded_count += 1;
                continue;
            }

            for channel in 0..3 {
                colour[channel] += shaded[read + channel] * subtexel.coverage;
            }

            total += subtexel.coverage;
            shaded_count += 1;
        }
    }

    if total <= 0.0 {
        return ([0.0, 0.0, 0.0, 0.0], shaded_count, unshaded_count);
    }

    let scale = 1.0 / total;

    (
        [colour[0] * scale, colour[1] * scale, colour[2] * scale, 1.0],
        shaded_count,
        unshaded_count,
    )
}

// `hits` counts the subtexels Cycles shaded, and `misses` the ones inside the raster's coverage
// that it did not, so a shader bake reports through the same structure as a raytraced bake. Nothing
// is ever recovered here, because there is no fallback for a subtexel that Cycles did not shade.
fn merge(image: &mut BakeImage, output: &TileOutput) {
    for y in 0..output.tile.height {
        let row = ((output.tile.y + y) * image.width + output.tile.x) as usize;
        let source = (y * output.tile.width) as usize;
        let width = output.tile.width as usize;

        image.pixels[row * CHANNELS..(row + width) * CHANNELS]
            .copy_from_slice(&output.pixels[source * CHANNELS..(source + width) * CHANNELS]);
        image.valid[row..row + width].copy_from_slice(&output.valid[source..source + width]);
    }

    image.stats.hits += output.shaded;
    image.stats.misses += output.unshaded;
    image.stats.overlaps += output.overlaps;
    image.stats.valid_texels += output.valid.iter().filter(|valid| **valid).count();
}

// A socket with nothing plugged into it is a constant. It is written at full resolution
// and not as a single texel, because channel packing needs matching sizes, and a texture
// set shares one size. Every texel is valid, so there is nothing for dilation to do.
pub fn constant(width: u32, height: u32, value: [f32; 3]) -> BakeImage {
    let texels = (width * height) as usize;
    let mut pixels = Vec::with_capacity(texels * CHANNELS);

    for _ in 0..texels {
        pixels.extend_from_slice(&[value[0], value[1], value[2], 1.0]);
    }

    BakeImage {
        width,
        height,
        pixels,
        valid: vec![true; texels],
        stats: BakeStats {
            valid_texels: texels,
            ..Default::default()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::vec2::Vec2;
    use crate::math::vec3::Vec3;

    // Only the UVs matter here: nothing is traced, so no high-poly and no tangents are involved.
    fn plate(uv_low: Vec2, uv_high: Vec2) -> BakeMesh {
        BakeMesh {
            vertex_positions: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            triangle_vertices: vec![[0, 1, 2], [0, 2, 3]],
            triangle_loops: vec![[0, 1, 2], [0, 2, 3]],
            triangle_polygons: vec![0, 0],
            corner_uvs: vec![
                uv_low,
                Vec2::new(uv_high.x, uv_low.y),
                uv_high,
                Vec2::new(uv_low.x, uv_high.y),
            ],
            corner_normals: vec![Vec3::new(0.0, 0.0, 1.0); 4],
            ..Default::default()
        }
    }

    fn island() -> (Vec2, Vec2) {
        (Vec2::new(0.1, 0.1), Vec2::new(0.9, 0.9))
    }

    fn settings(resolution: u32, ssaa: u32) -> ShadeSettings {
        ShadeSettings::new(RasterSettings::new(resolution, resolution, ssaa))
    }

    // The buffer Cycles returns: one colour everywhere it shaded, and the cleared zero
    // everywhere it did not. `centres_only` follows its rule that a subtexel is shaded
    // if its centre is inside the island, which leaves the border partly covered.
    fn shaded(settings: &ShadeSettings, colour: [f32; 3], centres_only: bool) -> Vec<f32> {
        let width = settings.raster.width * settings.raster.ssaa;
        let height = settings.raster.height * settings.raster.ssaa;
        let (uv_low, uv_high) = island();

        let mut buffer = vec![0.0f32; settings.buffer_length()];

        for y in 0..height {
            for x in 0..width {
                let uv = settings.raster.subtexel_uv(x, y);
                let inside = uv.x >= uv_low.x && uv.x <= uv_high.x && uv.y >= uv_low.y && uv.y <= uv_high.y;

                if centres_only && !inside {
                    continue;
                }

                let slot = (y as usize * width as usize + x as usize) * CHANNELS;

                buffer[slot..slot + 3].copy_from_slice(&colour);
                buffer[slot + 3] = 1.0;
            }
        }

        buffer
    }

    // A border texel must resolve to the same colour as an interior texel. Averaging its
    // uncovered subtexels in as black puts a dark fringe around every island, and avoiding that
    // is the reason for resolving here instead of letting Cycles write the output directly.
    #[test]
    fn a_partly_covered_border_texel_resolves_undarkened() {
        let (uv_low, uv_high) = island();
        let options = settings(16, 4);
        let buffer = shaded(&options, [0.25, 0.5, 0.75], true);
        let image = resolve(&plate(uv_low, uv_high), &buffer, &options).expect("resolve");

        // Column 1 is partly covered and column 0 not at all, so column 1 is where a darkened border would show first.
        assert!(!image.is_valid(0, 8));
        assert!(image.is_valid(1, 8));

        for x in [1, 8] {
            let texel = image.texel(x, 8);

            assert!((texel[0] - 0.25).abs() < 1e-5, "({x}, 8) is {texel:?}");
            assert!((texel[1] - 0.5).abs() < 1e-5, "({x}, 8) is {texel:?}");
            assert!((texel[2] - 0.75).abs() < 1e-5, "({x}, 8) is {texel:?}");
            assert_eq!(texel[3], 1.0);
        }
    }

    // This is why supersampling matters more here than on the raytraced path. Without it, a
    // border texel's single subtexel has its centre outside the island, so Cycles shades no part
    // of it, and the texel comes back invalid. Supersampling gives that texel subtexels whose
    // centres are inside, so whole texels are recovered, and dilation fills whatever is left.
    #[test]
    fn supersampling_recovers_the_border_texels_cycles_cannot_shade() {
        let (uv_low, uv_high) = island();
        let low = plate(uv_low, uv_high);

        let single = settings(16, 1);
        let supersampled = settings(16, 4);

        let coarse = resolve(&low, &shaded(&single, [1.0, 1.0, 1.0], true), &single).expect("resolve");
        let fine = resolve(&low, &shaded(&supersampled, [1.0, 1.0, 1.0], true), &supersampled).expect("resolve");

        assert!(coarse.stats.misses > 0);
        assert_eq!(coarse.stats.valid_texels, 12 * 12);
        assert_eq!(fine.stats.valid_texels, 14 * 14);

        // The unshaded share also falls, and the raw count does not only grow with the number of subtexels.
        let fraction = |image: &BakeImage| image.stats.misses as f32 / (image.stats.misses + image.stats.hits) as f32;

        assert!(
            fraction(&fine) < fraction(&coarse),
            "{} vs {}",
            fraction(&fine),
            fraction(&coarse)
        );
    }

    // A texel whose subtexels Cycles all skipped is a hole for dilation to fill, not an opaque black texel.
    #[test]
    fn a_texel_cycles_never_shaded_is_invalid_rather_than_black() {
        let (uv_low, uv_high) = island();
        let options = settings(16, 1);
        let buffer = vec![0.0f32; options.buffer_length()];
        let image = resolve(&plate(uv_low, uv_high), &buffer, &options).expect("resolve");

        assert_eq!(image.stats.valid_texels, 0);
        assert_eq!(image.stats.hits, 0);
        assert!(image.stats.misses > 0);
        assert!(!image.is_valid(8, 8));
        assert_eq!(image.texel(8, 8)[3], 0.0);
    }

    #[test]
    fn tiling_gives_the_same_image_as_one_pass() {
        let (uv_low, uv_high) = island();
        let low = plate(uv_low, uv_high);

        let mut whole = settings(24, 2);
        whole.tile_size = 24;

        let mut split = settings(24, 2);
        split.tile_size = 5;

        // A buffer that varies across the image, so a tile in the wrong place cannot pass.
        let width = 24 * 2;
        let mut buffer = vec![0.0f32; whole.buffer_length()];

        for y in 0..width {
            for x in 0..width {
                let slot = (y * width + x) * CHANNELS;

                buffer[slot] = x as f32 / width as f32;
                buffer[slot + 1] = y as f32 / width as f32;
                buffer[slot + 3] = 1.0;
            }
        }

        let one_pass = resolve(&low, &buffer, &whole).expect("resolve");
        let tiled = resolve(&low, &buffer, &split).expect("resolve");

        assert_ne!(one_pass.texel(4, 4), one_pass.texel(19, 19));
        assert_eq!(one_pass.pixels, tiled.pixels);
        assert_eq!(one_pass.valid, tiled.valid);
        assert_eq!(one_pass.stats, tiled.stats);
    }

    #[test]
    fn a_low_poly_missing_its_bake_inputs_is_reported_rather_than_resolved() {
        let (uv_low, uv_high) = island();
        let options = settings(16, 1);
        let buffer = vec![0.0f32; options.buffer_length()];

        let mut unwrapped = plate(uv_low, uv_high);
        unwrapped.corner_uvs.clear();

        assert_eq!(
            resolve(&BakeMesh::default(), &buffer, &options).err(),
            Some(BakeError::NoTriangles)
        );
        assert_eq!(resolve(&unwrapped, &buffer, &options).err(), Some(BakeError::NoUvs));
    }

    // A constant socket is a flat image at full resolution, valid everywhere, with no hole for dilation to fill.
    #[test]
    fn a_constant_channel_is_a_full_resolution_image_that_needs_no_dilation() {
        let image = constant(8, 4, [0.2, 0.4, 0.6]);

        assert_eq!((image.width, image.height), (8, 4));
        assert_eq!(image.pixels.len(), 8 * 4 * CHANNELS);
        assert_eq!(image.stats.valid_texels, 32);
        assert!(image.valid.iter().all(|valid| *valid));
        assert_eq!(image.texel(7, 3), [0.2, 0.4, 0.6, 1.0]);
    }
}
