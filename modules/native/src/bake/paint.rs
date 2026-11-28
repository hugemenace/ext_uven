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

// A painted map in UV space: the skew weight or the cage offset. It has one channel and
// its own resolution, because its values change slowly, and storing them at an 8K bake's
// resolution would cost a lot of memory for values that barely differ between neighbours.
//
// Row 0 is the bottom of the image, as in Blender and in the encoder's
// output, so a map painted over a bake lines up with it texel for texel.
pub struct PaintMap {
    pub width: u32,
    pub height: u32,
    pub values: Vec<f32>,
}

// The value of a map the bake does not have, which is white for both maps: the cage reads white as its
// maximum offset, and the skew reads white as no correction. So a bake with neither map bound traces exactly
// like one whose maps are white everywhere, which lets a single neutral texel replace an unbound descriptor.
//
// This is not the value a new map is filled with, which is mid-grey for the
// cage, so that both ends of the group's range can be reached by painting.
pub const NEUTRAL: f32 = 1.0;

impl PaintMap {
    // `None` means the buffer does not describe an image of the given size. The bake
    // indexes the map on the hot path, so the length is checked here and not in `sample`.
    pub fn new(width: u32, height: u32, values: Vec<f32>) -> Option<Self> {
        if width == 0 || height == 0 || values.len() != (width as usize) * (height as usize) {
            return None;
        }

        Some(PaintMap { width, height, values })
    }

    // Bilinear at the subtexel's own UV, clamped to the edge. The weights are taken before the indices are
    // clamped, so a UV in the outer half-texel reads the border value flat, without folding back inward.
    pub fn sample(&self, uv: Vec2) -> f32 {
        if !uv.is_finite() {
            return 0.0;
        }

        let x = uv.x * self.width as f32 - 0.5;
        let y = uv.y * self.height as f32 - 0.5;
        let left = x.floor();
        let bottom = y.floor();

        let x0 = clamp_index(left, self.width);
        let x1 = clamp_index(left + 1.0, self.width);
        let y0 = clamp_index(bottom, self.height);
        let y1 = clamp_index(bottom + 1.0, self.height);

        let fraction_x = (x - left).clamp(0.0, 1.0);
        let fraction_y = (y - bottom).clamp(0.0, 1.0);

        let lower = lerp(self.at(x0, y0), self.at(x1, y0), fraction_x);
        let upper = lerp(self.at(x0, y1), self.at(x1, y1), fraction_x);

        lerp(lower, upper, fraction_y).clamp(0.0, 1.0)
    }

    fn at(&self, x: u32, y: u32) -> f32 {
        self.values[(y * self.width + x) as usize]
    }
}

fn clamp_index(value: f32, size: u32) -> u32 {
    value.clamp(0.0, (size - 1) as f32) as u32
}

fn lerp(from: f32, to: f32, weight: f32) -> f32 {
    from + (to - from) * weight
}

#[cfg(test)]
mod tests {
    use super::*;

    // Four different texels, so a sample that transposes or flips the axes cannot give the right result by accident.
    fn corners() -> PaintMap {
        PaintMap::new(2, 2, vec![0.0, 0.25, 0.5, 1.0]).expect("map")
    }

    #[test]
    fn a_buffer_that_is_not_the_stated_size_is_rejected() {
        assert!(PaintMap::new(2, 2, vec![0.0; 3]).is_none());
        assert!(PaintMap::new(0, 4, Vec::new()).is_none());
    }

    // Row 0 is the bottom of the image, so the lower v reads the first row.
    #[test]
    fn a_texel_centre_samples_its_own_value() {
        let map = corners();

        assert!((map.sample(Vec2::new(0.25, 0.25)) - 0.0).abs() < 1e-6);
        assert!((map.sample(Vec2::new(0.75, 0.25)) - 0.25).abs() < 1e-6);
        assert!((map.sample(Vec2::new(0.25, 0.75)) - 0.5).abs() < 1e-6);
        assert!((map.sample(Vec2::new(0.75, 0.75)) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn between_two_texels_the_sample_is_their_blend() {
        let map = corners();

        assert!((map.sample(Vec2::new(0.5, 0.25)) - 0.125).abs() < 1e-6);
        assert!((map.sample(Vec2::new(0.25, 0.5)) - 0.25).abs() < 1e-6);
        assert!((map.sample(Vec2::new(0.5, 0.5)) - 0.4375).abs() < 1e-6);
    }

    #[test]
    fn the_outer_half_texel_holds_the_border_value() {
        let map = corners();

        assert!((map.sample(Vec2::new(0.0, 0.0)) - 0.0).abs() < 1e-6);
        assert!((map.sample(Vec2::new(1.0, 1.0)) - 1.0).abs() < 1e-6);
        assert!((map.sample(Vec2::new(-5.0, 0.25)) - 0.0).abs() < 1e-6);
        assert!((map.sample(Vec2::new(5.0, 0.75)) - 1.0).abs() < 1e-6);
    }

    // A resolution that is neither the bake's nor a multiple of
    // it, which a test map at the bake's size would never cover.
    #[test]
    fn a_map_of_an_unrelated_resolution_still_samples_its_own_gradient() {
        let width = 37u32;
        let values: Vec<f32> = (0..width * 5)
            .map(|index| (index % width) as f32 / (width - 1) as f32)
            .collect();
        let map = PaintMap::new(width, 5, values).expect("map");

        for step in 0..width {
            let uv = Vec2::new((step as f32 + 0.5) / width as f32, 0.5);
            let expected = step as f32 / (width - 1) as f32;

            assert!(
                (map.sample(uv) - expected).abs() < 1e-5,
                "at {step}: {}",
                map.sample(uv)
            );
        }
    }
}
