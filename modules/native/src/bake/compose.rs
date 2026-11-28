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

use std::collections::HashMap;

use crate::bake::normal::NormalConvention;
use crate::bake::target::{BakeImage, BakeStats, CHANNELS};

// Which channel of a source a destination channel reads. `Luminance` lets a colour image drive a single-channel mask.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Swizzle {
    Red,
    Green,
    Blue,
    Alpha,
    Luminance,
}

// Rec. 709 luma, which matches the sRGB primaries. A mask image is already
// grey, so the weights only matter when a real colour is flattened.
const LUMINANCE: [f32; 3] = [0.2126, 0.7152, 0.0722];

// One channel of an output texture. `Unassigned` is zero in RGB.
// In alpha, it makes the file three channels instead of four.
#[derive(Clone, Debug, PartialEq)]
pub enum Channel {
    Unassigned,
    Constant(f32),
    Source {
        key: String,
        swizzle: Swizzle,
        invert: bool,
    },
}

// Where a channel's values come from. Only `Shaded` has a validity mask, because a sheet is a finished
// image that is already dilated, whether it came from an earlier bake or from a file the user chose.
pub enum Source {
    Shaded(BakeImage),
    Sheet { width: u32, height: u32, pixels: Vec<f32> },
}

impl Source {
    fn size(&self) -> (u32, u32) {
        match self {
            Source::Shaded(image) => (image.width, image.height),
            Source::Sheet { width, height, .. } => (*width, *height),
        }
    }

    fn pixels(&self) -> &[f32] {
        match self {
            Source::Shaded(image) => &image.pixels,
            Source::Sheet { pixels, .. } => pixels,
        }
    }

    fn valid(&self) -> Option<&[bool]> {
        match self {
            Source::Shaded(image) => Some(&image.valid),
            Source::Sheet { .. } => None,
        }
    }
}

// Builds one output texture from its four channels. `None` means a channel names a source that
// was never added, which is an incomplete request and not something a bake can recover from.
//
// Packing happens before dilation. Every source shares one validity mask, so the buffers from before
// dilation are composed and the result is dilated once. That is cheaper, and it is the only correct
// order if a channel is a constant, because a constant has no mask of its own to dilate from.
pub fn compose(
    sources: &HashMap<String, Source>,
    channels: &[Channel; CHANNELS],
    width: u32,
    height: u32,
) -> Option<BakeImage> {
    let texels = (width * height) as usize;
    let mut resolved = Vec::with_capacity(CHANNELS);

    for channel in channels {
        resolved.push(values(channel, sources, width, height)?);
    }

    let valid = mask(sources, channels, texels);
    let mut pixels = vec![0.0f32; texels * CHANNELS];

    for (channel, values) in resolved.iter().enumerate() {
        match values {
            Values::Flat(value) => {
                for texel in 0..texels {
                    pixels[texel * CHANNELS + channel] = *value;
                }
            }
            Values::Texels(buffer) => {
                for texel in 0..texels {
                    pixels[texel * CHANNELS + channel] = buffer[texel];
                }
            }
        }
    }

    // If alpha is unassigned, it holds the validity mask instead, so the dilation below reads
    // a buffer shaped like every other. The encoder drops it again for a three-channel output.
    if channels[3] == Channel::Unassigned {
        for texel in 0..texels {
            pixels[texel * CHANNELS + 3] = if valid[texel] { 1.0 } else { 0.0 };
        }
    }

    let valid_texels = valid.iter().filter(|entry| **entry).count();

    Some(BakeImage {
        width,
        height,
        pixels,
        valid,
        stats: BakeStats {
            valid_texels,
            ..Default::default()
        },
    })
}

// The engine's normal map handedness, applied last because it is a flip on the encoded result:
// everything before this works in one convention, and only here does an engine's convention differ.
//
// The flip is applied per channel and not across RGB, because an output is composed one channel at a
// time. It flips the normal's green wherever it was packed, and leaves a mask packed beside it unchanged.
pub fn flip(image: &mut BakeImage, channels: &[Channel; CHANNELS], key: &str, convention: NormalConvention) {
    let flips = [convention.flip_x, convention.flip_y, convention.flip_z];
    let flipped: [bool; CHANNELS] = std::array::from_fn(|index| match &channels[index] {
        Channel::Source {
            key: source, swizzle, ..
        } if source == key => match swizzle {
            Swizzle::Red => flips[0],
            Swizzle::Green => flips[1],
            Swizzle::Blue => flips[2],
            _ => false,
        },
        _ => false,
    });

    if !flipped.iter().any(|flip| *flip) {
        return;
    }

    for texel in image.pixels.as_chunks_mut::<CHANNELS>().0 {
        for (value, flip) in texel.iter_mut().zip(flipped) {
            if flip {
                *value = 1.0 - *value;
            }
        }
    }
}

enum Values {
    Flat(f32),
    Texels(Vec<f32>),
}

fn values(channel: &Channel, sources: &HashMap<String, Source>, width: u32, height: u32) -> Option<Values> {
    match channel {
        Channel::Unassigned => Some(Values::Flat(0.0)),
        Channel::Constant(value) => Some(Values::Flat(*value)),
        Channel::Source { key, swizzle, invert } => {
            let source = sources.get(key)?;
            let mut buffer = resample(source, *swizzle, width, height);

            if *invert {
                for value in &mut buffer {
                    *value = 1.0 - *value;
                }
            }

            Some(Values::Texels(buffer))
        }
    }
}

// The intersection of the shaded sources' masks, so a composed texel is valid only where every channel with
// a mask has data. For an output built only from sockets, this is the same as a union, because they all
// resolve against one raster. The difference is a constant channel: it is valid everywhere, so with a union
// it would make the whole image valid, and the socket beside it would not be dilated at its island borders.
//
// An output that reads no mask at all is valid everywhere, which the empty intersection already gives.
fn mask(sources: &HashMap<String, Source>, channels: &[Channel; CHANNELS], texels: usize) -> Vec<bool> {
    let masks = channels
        .iter()
        .filter_map(|channel| match channel {
            Channel::Source { key, .. } => sources.get(key),
            _ => None,
        })
        .filter_map(Source::valid)
        .filter(|valid| valid.len() == texels);

    let mut valid = vec![true; texels];

    for source in masks {
        for (entry, covered) in valid.iter_mut().zip(source) {
            *entry &= *covered;
        }
    }

    valid
}

// One channel of a source, at the output's resolution. A source that is already the right size is
// read directly, and any other source is sampled bilinearly. Packing needs matching sizes, and only
// the caller knows whether a different size was intended, so this resamples and the caller warns.
fn resample(source: &Source, swizzle: Swizzle, width: u32, height: u32) -> Vec<f32> {
    let (source_width, source_height) = source.size();
    let pixels = source.pixels();
    let texels = (width * height) as usize;

    if source_width == 0 || source_height == 0 || pixels.len() < (source_width * source_height) as usize * CHANNELS {
        return vec![0.0; texels];
    }

    if (source_width, source_height) == (width, height) {
        return (0..texels).map(|texel| read(pixels, texel, swizzle)).collect();
    }

    let scale_x = source_width as f32 / width as f32;
    let scale_y = source_height as f32 / height as f32;
    let mut buffer = Vec::with_capacity(texels);

    for y in 0..height {
        for x in 0..width {
            let sample_x = (x as f32 + 0.5) * scale_x - 0.5;
            let sample_y = (y as f32 + 0.5) * scale_y - 0.5;

            buffer.push(bilinear(
                pixels,
                source_width,
                source_height,
                sample_x,
                sample_y,
                swizzle,
            ));
        }
    }

    buffer
}

fn bilinear(pixels: &[f32], width: u32, height: u32, x: f32, y: f32, swizzle: Swizzle) -> f32 {
    let clamped_x = x.clamp(0.0, width as f32 - 1.0);
    let clamped_y = y.clamp(0.0, height as f32 - 1.0);

    let low_x = clamped_x.floor() as u32;
    let low_y = clamped_y.floor() as u32;
    let high_x = (low_x + 1).min(width - 1);
    let high_y = (low_y + 1).min(height - 1);

    let fraction_x = clamped_x - low_x as f32;
    let fraction_y = clamped_y - low_y as f32;

    let corner = |x: u32, y: u32| read(pixels, (y * width + x) as usize, swizzle);

    let bottom = corner(low_x, low_y) * (1.0 - fraction_x) + corner(high_x, low_y) * fraction_x;
    let top = corner(low_x, high_y) * (1.0 - fraction_x) + corner(high_x, high_y) * fraction_x;

    bottom * (1.0 - fraction_y) + top * fraction_y
}

fn read(pixels: &[f32], texel: usize, swizzle: Swizzle) -> f32 {
    let rgba = &pixels[texel * CHANNELS..texel * CHANNELS + CHANNELS];

    match swizzle {
        Swizzle::Red => rgba[0],
        Swizzle::Green => rgba[1],
        Swizzle::Blue => rgba[2],
        Swizzle::Alpha => rgba[3],
        Swizzle::Luminance => rgba[0] * LUMINANCE[0] + rgba[1] * LUMINANCE[1] + rgba[2] * LUMINANCE[2],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shaded(width: u32, height: u32, colour: [f32; 4], valid: bool) -> Source {
        let texels = (width * height) as usize;

        Source::Shaded(BakeImage {
            width,
            height,
            pixels: colour.repeat(texels),
            valid: vec![valid; texels],
            stats: BakeStats::default(),
        })
    }

    fn sheet(width: u32, height: u32, colour: [f32; 4]) -> Source {
        Source::Sheet {
            width,
            height,
            pixels: colour.repeat((width * height) as usize),
        }
    }

    fn source(key: &str, swizzle: Swizzle) -> Channel {
        Channel::Source {
            key: key.to_string(),
            swizzle,
            invert: false,
        }
    }

    // An ORM layout, which is why one source enum covers both kinds: red
    // comes from a raytraced map, and green and blue from shader sockets.
    #[test]
    fn a_mixmap_takes_each_channel_from_a_different_source() {
        let mut sources = HashMap::new();
        sources.insert("ao".to_string(), sheet(4, 4, [0.25, 0.25, 0.25, 1.0]));
        sources.insert("roughness".to_string(), shaded(4, 4, [0.5, 0.5, 0.5, 1.0], true));
        sources.insert("metallic".to_string(), shaded(4, 4, [0.75, 0.75, 0.75, 1.0], true));

        let image = compose(
            &sources,
            &[
                source("ao", Swizzle::Luminance),
                source("roughness", Swizzle::Luminance),
                source("metallic", Swizzle::Luminance),
                Channel::Unassigned,
            ],
            4,
            4,
        )
        .expect("compose");

        let texel = image.texel(2, 2);

        assert!((texel[0] - 0.25).abs() < 1e-5, "{texel:?}");
        assert!((texel[1] - 0.5).abs() < 1e-5, "{texel:?}");
        assert!((texel[2] - 0.75).abs() < 1e-5, "{texel:?}");

        assert_eq!(texel[3], 1.0);
    }

    #[test]
    fn a_channel_reads_the_swizzle_it_was_pointed_at_and_can_invert_it() {
        let mut sources = HashMap::new();
        sources.insert("colour".to_string(), sheet(2, 2, [0.1, 0.2, 0.3, 0.4]));

        let image = compose(
            &sources,
            &[
                source("colour", Swizzle::Blue),
                Channel::Source {
                    key: "colour".to_string(),
                    swizzle: Swizzle::Green,
                    invert: true,
                },
                source("colour", Swizzle::Alpha),
                Channel::Constant(0.5),
            ],
            2,
            2,
        )
        .expect("compose");

        let texel = image.texel(0, 0);

        assert!((texel[0] - 0.3).abs() < 1e-5, "{texel:?}");
        assert!((texel[1] - 0.8).abs() < 1e-5, "{texel:?}");
        assert!((texel[2] - 0.4).abs() < 1e-5, "{texel:?}");
        assert_eq!(texel[3], 0.5);
    }

    // A source at another size is resampled and not refused, and the caller warns.
    #[test]
    fn a_source_at_another_resolution_is_resampled_onto_the_output_grid() {
        let mut pixels = vec![0.0f32; 2 * 2 * CHANNELS];

        for (texel, value) in [0.0, 1.0, 0.0, 1.0].iter().enumerate() {
            pixels[texel * CHANNELS] = *value;
            pixels[texel * CHANNELS + 3] = 1.0;
        }

        let mut sources = HashMap::new();
        sources.insert(
            "ramp".to_string(),
            Source::Sheet {
                width: 2,
                height: 2,
                pixels,
            },
        );

        let image = compose(
            &sources,
            &[
                source("ramp", Swizzle::Red),
                Channel::Unassigned,
                Channel::Unassigned,
                Channel::Unassigned,
            ],
            4,
            4,
        )
        .expect("compose");

        assert_eq!((image.width, image.height), (4, 4));

        // The ends keep their values and the middle pair are between
        // them, which a nearest-neighbour read would not give.
        let row: Vec<f32> = (0..4).map(|x| image.texel(x, 0)[0]).collect();

        assert!(row[0] < row[1] && row[1] < row[2], "{row:?}");
        assert!((row[3] - 1.0).abs() < 1e-5, "{row:?}");
    }

    // An output built from finished sheets and constants is valid everywhere, so
    // dilation has nothing to do, and does not fill the whole image from one texel.
    #[test]
    fn an_output_with_no_shaded_source_is_valid_everywhere() {
        let mut sources = HashMap::new();
        sources.insert("ao".to_string(), sheet(4, 4, [0.5, 0.5, 0.5, 1.0]));

        let image = compose(
            &sources,
            &[
                source("ao", Swizzle::Red),
                Channel::Constant(1.0),
                Channel::Unassigned,
                Channel::Unassigned,
            ],
            4,
            4,
        )
        .expect("compose");

        assert_eq!(image.stats.valid_texels, 16);
        assert!(image.valid.iter().all(|valid| *valid));
    }

    #[test]
    fn an_output_takes_its_validity_from_the_sockets_it_composes() {
        let mut sources = HashMap::new();
        sources.insert("base".to_string(), shaded(4, 4, [1.0, 0.0, 0.0, 1.0], false));

        let image = compose(
            &sources,
            &[
                source("base", Swizzle::Red),
                Channel::Unassigned,
                Channel::Unassigned,
                Channel::Unassigned,
            ],
            4,
            4,
        )
        .expect("compose");

        assert_eq!(image.stats.valid_texels, 0);
        assert_eq!(image.texel(0, 0)[3], 0.0);
    }

    // This case separates an intersection from a union: a constant socket is valid everywhere, so a
    // union would make the whole image valid, and the shaded channel beside it would not be dilated.
    #[test]
    fn a_constant_beside_a_shaded_socket_does_not_claim_its_uncovered_texels() {
        let mut sources = HashMap::new();
        sources.insert("roughness".to_string(), shaded(4, 4, [0.5, 0.5, 0.5, 1.0], false));
        sources.insert("metallic".to_string(), shaded(4, 4, [1.0, 1.0, 1.0, 1.0], true));

        let image = compose(
            &sources,
            &[
                source("roughness", Swizzle::Red),
                source("metallic", Swizzle::Red),
                Channel::Unassigned,
                Channel::Unassigned,
            ],
            4,
            4,
        )
        .expect("compose");

        assert_eq!(image.stats.valid_texels, 0);
    }

    #[test]
    fn a_channel_naming_a_source_that_was_never_added_composes_nothing() {
        let sources = HashMap::new();

        assert!(
            compose(
                &sources,
                &[
                    source("missing", Swizzle::Red),
                    Channel::Unassigned,
                    Channel::Unassigned,
                    Channel::Unassigned,
                ],
                4,
                4,
            )
            .is_none()
        );
    }
}
