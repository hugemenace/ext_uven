// ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
// ██║   ██║██║   ██║██╔════╝████╗  ██║
// ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
// ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
// ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
//  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
// UVen: GPU UV packing and hardware ray-traced texture baking
// Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
// ~~~

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use png::EncodingError;

pub const CHANNELS: usize = 4;

// The two bit depths a map is written at.
pub const EIGHT_BIT: u8 = 8;
pub const SIXTEEN_BIT: u8 = 16;

// The colour space the file is written in. Only base colour is sRGB. Every other map is data and is written as it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColourSpace {
    Linear,
    Srgb,
}

// How many of the four channels are written to the file. A scalar channel such as roughness is
// one value copied to red, green and blue, so grey and alpha is the same image at half the size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layout {
    Rgba,
    GreyAlpha,
}

// The exact sRGB transfer function, not the 2.2 approximation. Every buffer
// is linear until here, so this is the only place the curve is applied.
fn srgb(value: f32) -> f32 {
    if value <= 0.0031308 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

// `pixels` is RGBA f32, row-major, and must hold `width × height × CHANNELS` values. Row 0 is the UV origin,
// which is the bottom of the texture, and PNG stores its top row first, so the rows are written in reverse order.
//
// Alpha holds the validity mask and never goes through the transfer function, because it is coverage and not colour.
pub fn write_png(
    path: &Path,
    width: u32,
    height: u32,
    pixels: &[f32],
    depth: u8,
    space: ColourSpace,
    layout: Layout,
) -> Result<(), EncodingError> {
    let sixteen_bit = depth >= SIXTEEN_BIT;
    let maximum = if sixteen_bit {
        f32::from(u16::MAX)
    } else {
        f32::from(u8::MAX)
    };
    let stride = width as usize * CHANNELS;

    let kept: &[usize] = match layout {
        Layout::Rgba => &[0, 1, 2, 3],
        Layout::GreyAlpha => &[0, 3],
    };

    let mut data = Vec::with_capacity(
        width as usize * height as usize * kept.len() * if sixteen_bit { size_of::<u16>() } else { size_of::<u8>() },
    );

    for row in (0..height as usize).rev() {
        let texels = pixels[row * stride..(row + 1) * stride].chunks_exact(CHANNELS);

        for texel in texels {
            for &channel in kept {
                let value = match (space, channel) {
                    (ColourSpace::Srgb, 0..=2) => srgb(texel[channel]),
                    _ => texel[channel],
                };

                let quantised = (value.clamp(0.0, 1.0) * maximum).round() as u32;

                if sixteen_bit {
                    data.extend_from_slice(&(quantised as u16).to_be_bytes());
                } else {
                    data.push(quantised as u8);
                }
            }
        }
    }

    let mut encoder = png::Encoder::new(BufWriter::new(File::create(path)?), width, height);
    encoder.set_color(match layout {
        Layout::Rgba => png::ColorType::Rgba,
        Layout::GreyAlpha => png::ColorType::GrayscaleAlpha,
    });
    encoder.set_depth(if sixteen_bit {
        png::BitDepth::Sixteen
    } else {
        png::BitDepth::Eight
    });

    encoder.write_header()?.write_image_data(&data)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Four texels, each a different colour, so a flipped or transposed write cannot pass.
    fn quad() -> Vec<f32> {
        vec![
            1.0, 0.0, 0.0, 1.0, // bottom left
            0.0, 1.0, 0.0, 1.0, // bottom right
            0.0, 0.0, 1.0, 1.0, // top left
            0.5, 0.5, 0.5, 0.0, // top right, invalid
        ]
    }

    fn write(name: &str, pixels: &[f32], depth: u8) -> (png::OutputInfo, Vec<u8>) {
        write_as(name, pixels, depth, ColourSpace::Linear, Layout::Rgba)
    }

    fn write_as(
        name: &str,
        pixels: &[f32],
        depth: u8,
        space: ColourSpace,
        layout: Layout,
    ) -> (png::OutputInfo, Vec<u8>) {
        write_sheet(name, 2, 2, pixels, depth, space, layout)
    }

    fn write_sheet(
        name: &str,
        width: u32,
        height: u32,
        pixels: &[f32],
        depth: u8,
        space: ColourSpace,
        layout: Layout,
    ) -> (png::OutputInfo, Vec<u8>) {
        let path = std::env::temp_dir().join(name);
        write_png(&path, width, height, pixels, depth, space, layout).expect("write");

        let decoder = png::Decoder::new(File::open(&path).expect("open"));
        let mut reader = decoder.read_info().expect("header");
        let mut data = vec![0; reader.output_buffer_size()];
        let info = reader.next_frame(&mut data).expect("frame");

        std::fs::remove_file(&path).ok();

        (info, data)
    }

    #[test]
    fn eight_bit_texels_round_trip_through_the_file() {
        let (info, data) = write("uven_encode_8.png", &quad(), 8);

        assert_eq!((info.width, info.height), (2, 2));
        assert_eq!(info.bit_depth, png::BitDepth::Eight);
        assert_eq!(info.color_type, png::ColorType::Rgba);

        // The PNG's first row is the image's last row, so the blue texel comes first.
        assert_eq!(&data[0..4], &[0, 0, 255, 255]);
        assert_eq!(&data[4..8], &[128, 128, 128, 0]);
        assert_eq!(&data[8..12], &[255, 0, 0, 255]);
        assert_eq!(&data[12..16], &[0, 255, 0, 255]);
    }

    #[test]
    fn sixteen_bit_texels_are_written_big_endian() {
        let (info, data) = write("uven_encode_16.png", &quad(), 16);

        assert_eq!(info.bit_depth, png::BitDepth::Sixteen);
        assert_eq!(&data[0..8], &[0, 0, 0, 0, 255, 255, 255, 255]);

        assert_eq!(&data[8..10], &[128, 0]);
    }

    #[test]
    fn values_outside_the_unit_range_are_clamped_rather_than_wrapped() {
        let pixels = vec![
            -1.0, 2.0, 0.0, 1.0, //
            0.0, 0.0, 0.0, 1.0, //
            0.0, 0.0, 0.0, 1.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        let (_, data) = write("uven_encode_clamp.png", &pixels, 8);

        assert_eq!(&data[8..12], &[0, 255, 0, 255]);
    }

    // Linear 0.5 is 188 through the sRGB transfer function, not 128.
    #[test]
    fn an_srgb_map_is_written_through_the_transfer_but_its_alpha_is_not() {
        let pixels = vec![
            0.5, 0.5, 0.5, 0.5, //
            0.0, 0.0, 0.0, 1.0, //
            1.0, 1.0, 1.0, 1.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        let (_, data) = write_as("uven_encode_srgb.png", &pixels, 8, ColourSpace::Srgb, Layout::Rgba);

        // The bottom-left texel is the file's third, because the rows are written in reverse order.
        assert_eq!(&data[8..12], &[188, 188, 188, 128]);

        assert_eq!(&data[0..4], &[255, 255, 255, 255]);
        assert_eq!(&data[4..8], &[0, 0, 0, 255]);
    }
}
