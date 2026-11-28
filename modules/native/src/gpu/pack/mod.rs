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

pub mod scan;
pub mod shelf;

use crate::gpu::{Buffer, Device, Usage};

// The maps' buffers hold `uint` words, in `pack_scan.slang` and `pack_shelf.slang` alike.
const WORD_BYTES: u64 = size_of::<u32>() as u64;

// No candidate, route, interval or placement, as `shared/pack.slang`'s `NONE` is.
pub const NONE: u32 = u32::MAX;

// A device-local buffer and the host-visible buffer a readback is copied into. Every readback
// in the packer is small, tens of bytes per candidate or island, so they share one path.
pub fn read_back<T: bytemuck::Pod>(
    device: &mut Device,
    source: &Buffer,
    offset: u64,
    count: usize,
) -> Result<Vec<T>, String> {
    let bytes = (count * size_of::<T>()) as u64;

    if bytes == 0 {
        return Ok(Vec::new());
    }

    let readback = device.buffer("pack-readback", bytes, Usage::Readback)?;
    let copied = device.submit(|commands| commands.copy(source, offset, &readback, 0, bytes));

    let read = copied.and_then(|()| {
        let mapped = readback
            .mapped()
            .ok_or("the pack readback buffer is not host visible")?;

        Ok(bytemuck::cast_slice::<u8, T>(&mapped[..bytes as usize]).to_vec())
    });

    device.free(readback);

    read
}
