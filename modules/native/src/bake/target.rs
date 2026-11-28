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

use crate::raster::conservative::RasterSurvey;

pub const CHANNELS: usize = 4;

// `MissingSource` and `WriteFailed` belong to the job around the bake and not to the bake itself,
// since the image is written after the bake returns, but they use the same error path to Python.
//
// A bake can also fail with an error from the engine, which is
// a sentence and not a code, so the job's error is a `String`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BakeError {
    Cancelled,
    NoTriangles,
    NoUvs,
    NoTangents,
    NoMaps,
    MissingSource,
    WriteFailed,
    OutOfMemory,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BakeStats {
    pub survey: RasterSurvey,
    pub valid_texels: usize,
    pub hits: usize,
    pub recovered: usize,
    pub nearest: usize,
    pub misses: usize,
    pub overlaps: u32,
    // Texels that a later group found already taken by an earlier group. Stacked islands across two low-poly meshes
    // are deliberate, so this is a count to report and not a warning. The first group to reach a texel keeps it.
    pub shared_texels: usize,
    pub dilated_texels: usize,
    // The value an auto-fitted map was normalised to, so a later bake can use
    // the same value and match. Each one is `None` on every map but its own.
    pub height_extent: Option<f32>,
    pub curvature_scale: Option<f32>,
    pub position_scale: Option<f32>,
}

// RGBA, row-major from the image corner. `valid` is true wherever a subtexel resolved to a
// real surface sample, and dilation reads it. A texel whose rays all failed every fallback is
// not valid, so dilation fills it from a neighbour instead of spreading whatever it holds.
pub struct BakeImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<f32>,
    pub valid: Vec<bool>,
    pub stats: BakeStats,
}

#[cfg(test)]
impl BakeImage {
    pub fn texel(&self, x: u32, y: u32) -> &[f32] {
        let start = (y * self.width + x) as usize * CHANNELS;

        &self.pixels[start..start + CHANNELS]
    }

    pub fn is_valid(&self, x: u32, y: u32) -> bool {
        self.valid[(y * self.width + x) as usize]
    }
}
