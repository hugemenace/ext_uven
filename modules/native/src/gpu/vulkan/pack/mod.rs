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

pub mod scan;
pub mod shelf;

use ash::vk;
use gpu_allocator::MemoryLocation;

use crate::gpu::alloc::Buffer;
use crate::gpu::device::Device;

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

    let readback = device.buffer(
        "pack-readback",
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryLocation::GpuToCpu,
    )?;
    let region = vk::BufferCopy::default().src_offset(offset).size(bytes);
    let from = source.buffer;
    let to = readback.buffer;

    let copied = device.submit(|inner, command| {
        // SAFETY: the command buffer is recording and both buffers outlive the submit.
        unsafe { inner.cmd_copy_buffer(command, from, to, &[region]) };
    });

    let read = copied.and_then(|()| {
        let mapped = readback
            .mapped()
            .ok_or("the pack readback buffer is not host visible")?;

        Ok(bytemuck::cast_slice::<u8, T>(&mapped[..bytes as usize]).to_vec())
    });

    device.free(readback);

    read
}

// A barrier between two dispatches, where each reads what the one before wrote.
// Every pass in the packer is ordered after its neighbour this way, and nothing else
// is in flight to overlap with, so one barrier is all the synchronisation needed.
pub fn barrier(device: &ash::Device, command: vk::CommandBuffer) {
    let memory = vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
    let barriers = [memory];

    // SAFETY: the command buffer is recording.
    unsafe { device.cmd_pipeline_barrier2(command, &vk::DependencyInfo::default().memory_barriers(&barriers)) };
}
