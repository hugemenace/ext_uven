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

use std::ffi::OsString;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use png::EncodingError;

use crate::image::dither::Dither;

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
//
// `Rgb` is an output texture with no channel assigned to alpha. An unneeded alpha
// channel would waste bytes, and would cause problems for anything that premultiplies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layout {
    Rgb,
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
    dither: Dither,
) -> Result<(), EncodingError> {
    let sixteen_bit = depth >= SIXTEEN_BIT;
    let maximum = if sixteen_bit {
        f32::from(u16::MAX)
    } else {
        f32::from(u8::MAX)
    };
    let stride = width as usize * CHANNELS;

    let kept: &[usize] = match layout {
        Layout::Rgb => &[0, 1, 2],
        Layout::Rgba => &[0, 1, 2, 3],
        Layout::GreyAlpha => &[0, 3],
    };

    let mut data = Vec::with_capacity(
        width as usize * height as usize * kept.len() * if sixteen_bit { size_of::<u16>() } else { size_of::<u8>() },
    );

    for row in (0..height as usize).rev() {
        let (texels, _) = pixels[row * stride..(row + 1) * stride].as_chunks::<CHANNELS>();

        for (column, texel) in texels.iter().enumerate() {
            for &channel in kept {
                let value = match (space, channel) {
                    (ColourSpace::Srgb, 0..=2) => srgb(texel[channel]),
                    _ => texel[channel],
                };

                // Sixteen bits do not band, so dithering there would only add noise. At eight bits, the
                // offset is applied after the transfer function, so that it is half a step of the code
                // the file stores. Offsetting the linear value would scale the offset by the curve's
                // slope, and put almost none of it in the shadows, which is where banding shows.
                let offset = if sixteen_bit {
                    0.5
                } else {
                    dither.threshold(column, row, channel)
                };
                let quantised = (value.clamp(0.0, 1.0) * maximum + offset) as u32;

                if sixteen_bit {
                    data.extend_from_slice(&(quantised as u16).to_be_bytes());
                } else {
                    data.push(quantised as u8);
                }
            }
        }
    }

    let color = match layout {
        Layout::Rgb => png::ColorType::Rgb,
        Layout::Rgba => png::ColorType::Rgba,
        Layout::GreyAlpha => png::ColorType::GrayscaleAlpha,
    };
    let bit_depth = if sixteen_bit {
        png::BitDepth::Sixteen
    } else {
        png::BitDepth::Eight
    };

    replace(path, |file| {
        let mut buffered = BufWriter::new(file);

        encode(&mut buffered, width, height, color, bit_depth, &data)?;

        buffered.into_inner().map_err(|error| error.into_error())?.sync_all()?;

        Ok(())
    })
}

// `finish` writes the last chunk and flushes, and returns any error from either. The writer's `Drop`
// would also write the last chunk, but it discards any error, so a full disk would go unseen.
fn encode<W: Write>(
    output: W,
    width: u32,
    height: u32,
    color: png::ColorType,
    bit_depth: png::BitDepth,
    data: &[u8],
) -> Result<(), EncodingError> {
    let mut encoder = png::Encoder::new(output, width, height);
    encoder.set_color(color);
    encoder.set_depth(bit_depth);

    let mut writer = encoder.write_header()?;
    writer.write_image_data(data)?;

    writer.finish()
}

// Writes a temporary file beside `path` and renames it into place only if `write`
// succeeds, so a write that fails part way leaves the previous bake's file as it was. The
// temporary file is in the same folder so that the rename does not cross file systems.
fn replace(path: &Path, write: impl FnOnce(&mut File) -> Result<(), EncodingError>) -> Result<(), EncodingError> {
    let temporary = temporary_path(path);
    let written = File::create(&temporary)
        .map_err(EncodingError::from)
        .and_then(|mut file| write(&mut file))
        .and_then(|()| std::fs::rename(&temporary, path).map_err(EncodingError::from));

    if written.is_err() {
        std::fs::remove_file(&temporary).ok();
    }

    written
}

fn temporary_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().map(OsString::from).unwrap_or_default();
    name.push(".partial");

    path.with_file_name(name)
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
        write_sheet(name, 2, 2, pixels, depth, space, layout, Dither::Off)
    }

    fn write_sheet(
        name: &str,
        width: u32,
        height: u32,
        pixels: &[f32],
        depth: u8,
        space: ColourSpace,
        layout: Layout,
        dither: Dither,
    ) -> (png::OutputInfo, Vec<u8>) {
        let path = std::env::temp_dir().join(name);
        write_png(&path, width, height, pixels, depth, space, layout, dither).expect("write");

        let decoder = png::Decoder::new(std::io::BufReader::new(File::open(&path).expect("open")));
        let mut reader = decoder.read_info().expect("header");
        let mut data = vec![0; reader.output_buffer_size().expect("the frame fits in memory")];
        let info = reader.next_frame(&mut data).expect("frame");

        std::fs::remove_file(&path).ok();

        (info, data)
    }

    // Accepts `limit` bytes, then fails every write and flush, as a disk that fills up would.
    struct FullDisk {
        written: Vec<u8>,
        limit: usize,
    }

    impl Write for FullDisk {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            let room = self.limit - self.written.len();

            if room == 0 {
                return Err(std::io::Error::from(std::io::ErrorKind::StorageFull));
            }

            let taken = bytes.len().min(room);
            self.written.extend_from_slice(&bytes[..taken]);

            Ok(taken)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            if self.written.len() == self.limit {
                Err(std::io::Error::from(std::io::ErrorKind::StorageFull))
            } else {
                Ok(())
            }
        }
    }

    fn encode_quad(output: impl Write) -> Result<(), EncodingError> {
        let data = [0u8; 16];

        encode(output, 2, 2, png::ColorType::Rgba, png::BitDepth::Eight, &data)
    }

    // The last chunk is the twelve bytes of `IEND`, which `finish` writes, so a limit
    // one byte short of the whole file makes the last write the one that fails.
    #[test]
    fn a_write_that_fails_on_the_last_chunk_is_an_error() {
        let mut whole = Vec::new();
        encode_quad(&mut whole).expect("encode");

        let mut disk = FullDisk {
            written: Vec::new(),
            limit: whole.len() - 1,
        };

        assert!(encode_quad(&mut disk).is_err());
        assert_eq!(disk.written, whole[..whole.len() - 1]);
    }

    #[test]
    fn a_failed_write_leaves_the_previous_file_as_it_was() {
        let path = std::env::temp_dir().join("uven_encode_replace.png");
        std::fs::write(&path, b"previous").expect("write");

        let result = replace(&path, |file| {
            file.write_all(b"partial")?;

            Err(std::io::Error::from(std::io::ErrorKind::StorageFull).into())
        });

        assert!(result.is_err());
        assert_eq!(std::fs::read(&path).expect("read"), b"previous");
        assert!(!temporary_path(&path).exists());

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_write_replaces_the_previous_file() {
        let path = std::env::temp_dir().join("uven_encode_overwrite.png");
        std::fs::write(&path, b"previous").expect("write");

        write_png(&path, 2, 2, &quad(), 8, ColourSpace::Linear, Layout::Rgba, Dither::Off).expect("write");

        assert_eq!(&std::fs::read(&path).expect("read")[..8], b"\x89PNG\r\n\x1a\n");
        assert!(!temporary_path(&path).exists());

        std::fs::remove_file(&path).ok();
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

    const SIDE: u32 = 64;

    // A flat field between two codes, which is the case dithering exists for.
    fn flat(red: f32, green: f32, blue: f32) -> Vec<f32> {
        [red, green, blue, 1.0].repeat((SIDE * SIDE) as usize)
    }

    fn share_of(data: &[u8], stride: usize, channel: usize, code: u8) -> f64 {
        let matched = data
            .iter()
            .skip(channel)
            .step_by(stride)
            .filter(|&&value| value == code)
            .count();

        matched as f64 / (SIDE * SIDE) as f64
    }

    #[test]
    fn a_dithered_flat_field_mixes_the_two_codes_it_sits_between() {
        let pixels = flat(100.25 / 255.0, 100.25 / 255.0, 100.25 / 255.0);

        let (_, rounded) = write_sheet(
            "uven_dither_off.png",
            SIDE,
            SIDE,
            &pixels,
            8,
            ColourSpace::Linear,
            Layout::Rgba,
            Dither::Off,
        );
        assert_eq!(share_of(&rounded, 4, 0, 100), 1.0);

        let (_, dithered) = write_sheet(
            "uven_dither_on.png",
            SIDE,
            SIDE,
            &pixels,
            8,
            ColourSpace::Linear,
            Layout::Rgba,
            Dither::Standard,
        );

        // The mask is uniform, so the share of texels at the upper code is the fraction
        // itself. The tolerance covers the tile being sampled over 64 texels and not all 256.
        let upper = share_of(&dithered, 4, 0, 101);

        assert!(
            (upper - 0.25).abs() < 0.05,
            "expected about a quarter at 101, got {upper}"
        );
        assert!((upper + share_of(&dithered, 4, 0, 100) - 1.0).abs() < 1e-9);
    }

    // Half a code is where a plain rounding is worst: the whole
    // field goes to the upper code, and the mean goes with it.
    #[test]
    fn dithering_holds_the_mean_a_round_pushes_off() {
        let pixels = flat(100.5 / 255.0, 100.5 / 255.0, 100.5 / 255.0);
        let (_, data) = write_sheet(
            "uven_dither_mean.png",
            SIDE,
            SIDE,
            &pixels,
            8,
            ColourSpace::Linear,
            Layout::Rgba,
            Dither::Standard,
        );

        let mean: f64 = data.iter().step_by(4).map(|&value| value as f64).sum::<f64>() / (SIDE * SIDE) as f64;

        assert!((mean - 100.5).abs() < 0.05, "expected a mean near 100.5, got {mean}");
    }

    // Half a code and not a quarter, because at half amplitude, a value a
    // quarter of a code above is always rounded plainly, however the mask falls.
    #[test]
    fn a_normal_map_dithers_x_and_y_at_half_amplitude_and_leaves_z_alone() {
        let pixels = flat(100.5 / 255.0, 100.5 / 255.0, 100.5 / 255.0);
        let (_, data) = write_sheet(
            "uven_dither_normal.png",
            SIDE,
            SIDE,
            &pixels,
            8,
            ColourSpace::Linear,
            Layout::Rgba,
            Dither::NormalMap,
        );

        assert_eq!(share_of(&data, 4, 2, 101), 1.0);

        let upper = share_of(&data, 4, 0, 101);

        assert!((upper - 0.5).abs() < 0.05, "expected about half at 101, got {upper}");
    }

    // The cost of the reduced amplitude: a value in the outer half of the
    // interval is never dithered, so it quantises exactly as a rounding would.
    #[test]
    fn a_half_amplitude_dither_leaves_the_outer_half_of_the_interval_rounded() {
        let pixels = flat(100.1 / 255.0, 100.1 / 255.0, 100.1 / 255.0);
        let (_, data) = write_sheet(
            "uven_dither_deadzone.png",
            SIDE,
            SIDE,
            &pixels,
            8,
            ColourSpace::Linear,
            Layout::Rgba,
            Dither::NormalMap,
        );

        assert_eq!(share_of(&data, 4, 0, 100), 1.0);
    }

    #[test]
    fn a_sixteen_bit_write_is_not_dithered() {
        let pixels = flat(0.25, 0.5, 0.75);
        let name = |dither| {
            if dither == Dither::Off {
                "uven_dither_16_off.png"
            } else {
                "uven_dither_16_on.png"
            }
        };

        let both: Vec<Vec<u8>> = [Dither::Off, Dither::Standard]
            .iter()
            .map(|&dither| {
                write_sheet(
                    name(dither),
                    SIDE,
                    SIDE,
                    &pixels,
                    16,
                    ColourSpace::Linear,
                    Layout::Rgba,
                    dither,
                )
                .1
            })
            .collect();

        assert_eq!(both[0], both[1]);
    }

    #[test]
    fn the_validity_mask_is_never_dithered() {
        let mut pixels = flat(0.5, 0.5, 0.5);

        for texel in pixels.as_chunks_mut::<CHANNELS>().0 {
            texel[3] = 100.5 / 255.0;
        }

        for dither in [Dither::Standard, Dither::NormalMap] {
            let (_, data) = write_sheet(
                "uven_dither_alpha.png",
                SIDE,
                SIDE,
                &pixels,
                8,
                ColourSpace::Linear,
                Layout::Rgba,
                dither,
            );

            assert_eq!(share_of(&data, 4, 3, 101), 1.0);
        }
    }

    #[test]
    fn an_srgb_target_is_dithered_in_the_space_it_is_written_in() {
        // A quarter of a code above code 20, which is a difference only visible in gamma space.
        let encoded: f32 = 20.25 / 255.0;
        let linear = ((encoded + 0.055) / 1.055).powf(2.4);

        let (_, data) = write_sheet(
            "uven_dither_srgb.png",
            SIDE,
            SIDE,
            &flat(linear, linear, linear),
            8,
            ColourSpace::Srgb,
            Layout::Rgba,
            Dither::Standard,
        );

        let upper = share_of(&data, 4, 0, 21);

        assert!(
            (upper - 0.25).abs() < 0.05,
            "expected about a quarter at 21, got {upper}"
        );
    }

    #[test]
    fn an_output_with_no_alpha_channel_is_written_as_three_channels() {
        let (info, data) = write_as("uven_encode_rgb.png", &quad(), 8, ColourSpace::Linear, Layout::Rgb);

        assert_eq!(info.color_type, png::ColorType::Rgb);
        assert_eq!(data.len(), 12);
        assert_eq!(&data[0..3], &[0, 0, 255]);
        assert_eq!(&data[3..6], &[128, 128, 128]);
    }

    #[test]
    fn a_scalar_map_is_written_as_grey_plus_its_validity() {
        let (info, data) = write_as(
            "uven_encode_grey.png",
            &quad(),
            8,
            ColourSpace::Linear,
            Layout::GreyAlpha,
        );

        assert_eq!(info.color_type, png::ColorType::GrayscaleAlpha);

        assert_eq!(data.len(), 8);
        assert_eq!(&data[0..2], &[0, 255]);
        assert_eq!(&data[2..4], &[128, 0]);
        assert_eq!(&data[4..6], &[255, 255]);
        assert_eq!(&data[6..8], &[0, 255]);
    }
}
