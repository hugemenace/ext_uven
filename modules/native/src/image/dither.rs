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

use crate::image::encode::CHANNELS;

// The mask `scripts/blue_noise.py` generates, repeated across the image. Tiling keeps its
// spectrum intact, because the void-and-cluster ran on a torus. Offsetting each tile by a hash
// would not, and would replace a periodic pattern with a discontinuity at every tile boundary.
pub const TILE: usize = 256;

// Typed as a fixed-size array, so a size mismatch is a compile error and not a misread mask.
static MASK: &[u8; TILE * TILE] = include_bytes!("blue_noise_256.bin");

// Where each channel reads the mask from. With one offset for all of RGB, the whole quantisation error
// would go into luminance, where the eye is most sensitive. Separate offsets move two thirds of it into
// chroma. The shifts share no factor with 256, so no two channels read a correlated neighbourhood.
const OFFSETS: [(usize, usize); CHANNELS] = [(0, 0), (97, 149), (191, 61), (0, 0)];

// The rounding offset a plain quantise uses, and the midpoint every dithered offset varies around.
const ROUND: f32 = 0.5;

// `lib/output_textures.py`'s `DITHER_VALUES` mirrors these.
pub const DITHER_OFF: u8 = 0;
pub const DITHER_STANDARD: u8 = 1;
pub const DITHER_NORMAL_MAP: u8 = 2;

// `NormalMap` exists because a normal is not a colour. Its blue channel is usually discarded
// and rebuilt from the other two, so dithering it adds error to data nothing reads, and its
// red and green feed a specular highlight that magnifies any noise they have.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dither {
    Off,
    Standard,
    NormalMap,
}

impl Dither {
    pub fn from_index(index: u8) -> Option<Self> {
        match index {
            DITHER_OFF => Some(Dither::Off),
            DITHER_STANDARD => Some(Dither::Standard),
            DITHER_NORMAL_MAP => Some(Dither::NormalMap),
            _ => None,
        }
    }

    // Dithering here is a rounding whose threshold moves per texel, so this replaces the constant
    // 0.5. `Standard` varies it over the whole interval, and `NormalMap` over the middle half.
    //
    // The halved amplitude gives quieter noise with a dead zone: an offset that spans only
    // the middle half cannot move a value to the next code from more than a quarter of a code
    // away, so the outer half of every interval quantises exactly as a plain rounding would.
    //
    // Alpha is never dithered in either mode. It holds the validity mask, where
    // noise shows as a speckled island border and not as a smoother gradient.
    pub fn threshold(self, x: usize, y: usize, channel: usize) -> f32 {
        let amplitude = match (self, channel) {
            (Dither::Standard, 0..=2) => 1.0,
            (Dither::NormalMap, 0 | 1) => 0.5,
            _ => return ROUND,
        };

        ROUND + (sample(x, y, channel) - ROUND) * amplitude
    }
}

// Uniform over the unit interval: the mask holds every byte value the same
// number of times, and the half-step centres each value in its own bin.
fn sample(x: usize, y: usize, channel: usize) -> f32 {
    let (offset_x, offset_y) = OFFSETS[channel];
    let value = MASK[((y + offset_y) % TILE) * TILE + (x + offset_x) % TILE];

    (value as f32 + 0.5) / 256.0
}

#[cfg(test)]
mod tests {
    use super::*;

    // Every threshold level of a void-and-cluster mask is blue noise, which
    // only holds if the ranking used every value the same number of times.
    #[test]
    fn the_mask_is_uniform_over_its_byte_range() {
        let mut counts = [0usize; 256];

        for &value in MASK.iter() {
            counts[value as usize] += 1;
        }

        assert!(counts.iter().all(|&count| count == TILE * TILE / 256));
    }

    #[test]
    fn an_undithered_channel_rounds_at_the_midpoint() {
        for channel in 0..CHANNELS {
            assert_eq!(Dither::Off.threshold(7, 11, channel), ROUND);
        }
    }

    #[test]
    fn the_offsets_stay_within_the_amplitude_each_mode_promises() {
        let mut standard = (1.0f32, 0.0f32);
        let mut normal = (1.0f32, 0.0f32);

        for y in 0..TILE {
            for x in 0..TILE {
                let one = Dither::Standard.threshold(x, y, 0);
                let two = Dither::NormalMap.threshold(x, y, 0);

                standard = (standard.0.min(one), standard.1.max(one));
                normal = (normal.0.min(two), normal.1.max(two));
            }
        }

        // ±0.5 and ±0.25 of a code, to within the half-step that centres a byte in its bin.
        assert!(standard.0 < 0.01 && standard.1 > 0.99);
        assert!(normal.0 > 0.24 && normal.0 < 0.26);
        assert!(normal.1 > 0.74 && normal.1 < 0.76);
    }

    #[test]
    fn a_normal_map_leaves_blue_and_alpha_alone() {
        for y in 0..TILE {
            for x in 0..TILE {
                assert_eq!(Dither::NormalMap.threshold(x, y, 2), ROUND);
                assert_eq!(Dither::NormalMap.threshold(x, y, 3), ROUND);
            }
        }
    }

    #[test]
    fn a_standard_dither_leaves_alpha_alone() {
        for y in 0..TILE {
            for x in 0..TILE {
                assert_eq!(Dither::Standard.threshold(x, y, 3), ROUND);
            }
        }
    }

    // This only checks that the three channels read different texels. Nothing here measures the spectrum.
    #[test]
    fn the_colour_channels_do_not_share_one_offset() {
        let mut differences = 0;

        for y in 0..TILE {
            for x in 0..TILE {
                let red = Dither::Standard.threshold(x, y, 0);
                let green = Dither::Standard.threshold(x, y, 1);
                let blue = Dither::Standard.threshold(x, y, 2);

                if red != green && green != blue && red != blue {
                    differences += 1;
                }
            }
        }

        assert!(differences > TILE * TILE * 9 / 10);
    }

    #[test]
    fn the_mask_wraps_at_the_tile_boundary() {
        assert_eq!(
            Dither::Standard.threshold(0, 0, 0),
            Dither::Standard.threshold(TILE, TILE, 0)
        );
        assert_eq!(
            Dither::Standard.threshold(5, 9, 1),
            Dither::Standard.threshold(TILE + 5, TILE + 9, 1)
        );
    }

    #[test]
    fn only_the_three_defined_modes_cross_the_boundary() {
        assert_eq!(Dither::from_index(0), Some(Dither::Off));
        assert_eq!(Dither::from_index(1), Some(Dither::Standard));
        assert_eq!(Dither::from_index(2), Some(Dither::NormalMap));
        assert_eq!(Dither::from_index(3), None);
    }
}
