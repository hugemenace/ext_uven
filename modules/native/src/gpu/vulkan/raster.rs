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

use ash::vk;
use gpu_allocator::MemoryLocation;

use crate::gpu::alloc::Buffer;
use crate::gpu::device::Device;
use crate::gpu::shaders;
use crate::gpu::vulkan::WORKGROUP;
use crate::gpu::vulkan::pipelines::{Binding, Compute, Graphics};
use crate::math::vec2::Vec2;
use crate::raster::texel::{RasterSettings, Tile};

// `RasterSample::triangle` where nothing took the subtexel. It is the
// same sentinel as `raster::texel::Subtexel` uses, so the two read alike.
pub const EMPTY: u32 = u32::MAX;

const RASTER_BINDINGS: [Binding; 3] = [Binding::Storage; 3];

const RESOLVE_BINDINGS: [Binding; 5] = [Binding::Storage; 5];

// The push constants of `raster_vertex.slang` and `raster_fragment.slang`, in subtexels.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct RasterTile {
    first_x: u32,
    first_y: u32,
    width: u32,
    height: u32,
}

// The push constants of `raster_resolve.slang`.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ResolveTile {
    first_x: u32,
    first_y: u32,
    width: u32,
    height: u32,
    ssaa: u32,
    texel_width: u32,
}

// One UV triangle in absolute subtexel coordinates, which is the space `conservative.rs` rasterises in.
//
// 24 bytes, with offsets 0, 8 and 16, as reported by `spirv-dis src/shaders/raster_resolve.spv | grep MemberDecorate`.
// It has three `float2` fields and not an array, because std430 gives an array of `float2` a stride of 8, and
// `repr(C)` only gives it 8 too because of this element's size.
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct RasterTriangle {
    pub a: Vec2,
    pub b: Vec2,
    pub c: Vec2,
}

// One sample of the low-poly surface, 16 bytes, and the device's copy of `raster::texel::Subtexel`:
// the same fields, the same meaning and the same (1 - u - v, u, v) barycentric convention.
//
// `bary` comes first because it is the widest member. std430 aligns a
// `float2` to 8, and putting it last would pad the struct around it.
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct RasterSample {
    pub bary: [f32; 2],
    pub coverage: f32,
    pub triangle: u32,
}

impl RasterSample {
    pub fn is_covered(&self) -> bool {
        self.triangle != EMPTY
    }
}

// The low-poly's UV triangles, on the card. They are uploaded once per bake and not once per tile: the
// coordinates are absolute from the image corner, so a tile only changes the push constant and the scissor.
pub struct UvTriangles {
    pub buffer: Buffer,
    pub count: u32,
    pub settings: RasterSettings,
}

impl UvTriangles {
    pub fn free(self, device: &mut Device) {
        device.free(self.buffer);
    }
}

// One tile's visibility buffer, still on the card, where the next pass reads it. This saves
// memory: a resolved target per map takes gigabytes, and a tile's samples take tens of megabytes.
pub struct Visibility {
    pub samples: Buffer,
    pub tile: Tile,
    pub ssaa: u32,
    // How many texels hold a subtexel that more than one triangle took, which means
    // mirrored or overlapping UVs. It is in texels because the UI warns in texels. Counting
    // subtexels would report the square of the supersampling times the real count.
    pub overlaps: u32,
}

impl Visibility {
    pub fn width(&self) -> u32 {
        self.tile.width * self.ssaa
    }

    pub fn height(&self) -> u32 {
        self.tile.height * self.ssaa
    }

    pub fn subtexels(&self) -> u32 {
        self.width() * self.height()
    }

    pub fn free(self, device: &mut Device) {
        device.free(self.samples);
    }
}

// The mesh's UV triangles in subtexel coordinates. Degenerate triangles are kept and not dropped:
// the sample's triangle index indexes the mesh's own triangle list, and a buffer with gaps would
// renumber every triangle after the first degenerate one. The fragment shader rejects them instead.
pub fn upload(
    device: &mut Device,
    uvs: &[Vec2],
    triangle_loops: &[[u32; 3]],
    settings: &RasterSettings,
) -> Result<UvTriangles, String> {
    let scale = Vec2::new(
        (settings.width * settings.ssaa) as f32,
        (settings.height * settings.ssaa) as f32,
    );
    let corner = |loop_index: u32| {
        let uv = uvs[loop_index as usize];

        Vec2::new(
            (uv.x - settings.udim_origin[0]) * scale.x,
            (uv.y - settings.udim_origin[1]) * scale.y,
        )
    };

    let triangles: Vec<RasterTriangle> = triangle_loops
        .iter()
        .map(|loops| RasterTriangle {
            a: corner(loops[0]),
            b: corner(loops[1]),
            c: corner(loops[2]),
        })
        .collect();

    let buffer = device.upload(
        "raster-triangles",
        bytemuck::cast_slice(&triangles),
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?;

    Ok(UvTriangles {
        buffer,
        count: triangles.len() as u32,
        settings: *settings,
    })
}

// Rasterises one tile, in three steps in one submit: clear, draw and resolve. The hardware
// rasteriser is used and not triangles binned into cells in compute, because finding which
// subtexels a triangle touches is what a rasteriser does. It does not give partial coverage,
// so the exact clipped area is still computed per fragment, which is the same work either way.
pub fn rasterise(device: &mut Device, uv: &UvTriangles, tile: Tile) -> Result<Visibility, String> {
    let ssaa = uv.settings.ssaa;
    let subtexels = u64::from(tile.width * ssaa * tile.height * ssaa);
    let texels = u64::from(tile.width * tile.height);

    let mut scratch = device.storage(&[
        ("raster-winners", subtexels * size_of::<u64>() as u64),
        ("raster-totals", subtexels * size_of::<u32>() as u64),
        ("raster-samples", subtexels * size_of::<RasterSample>() as u64),
        ("raster-overlaps", texels * size_of::<u32>() as u64),
    ])?;

    let readback = device.buffer(
        "raster-overlap-readback",
        texels * size_of::<u32>() as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryLocation::GpuToCpu,
    );
    let readback = match readback {
        Ok(readback) => readback,
        Err(error) => {
            for buffer in scratch {
                device.free(buffer);
            }

            return Err(error);
        }
    };

    let overlaps = scratch.pop().expect("four buffers were asked for");
    let samples = scratch.pop().expect("four buffers were asked for");
    let totals = scratch.pop().expect("four buffers were asked for");
    let winners = scratch.pop().expect("four buffers were asked for");

    let run = draw(device, uv, tile, &winners, &totals, &samples, &overlaps, &readback);
    let counted = run.and_then(|()| {
        let mapped = readback
            .mapped()
            .ok_or("the overlap readback buffer is not host visible")?;
        let claimed: &[u32] = bytemuck::cast_slice(&mapped[..texels as usize * size_of::<u32>()]);

        Ok(claimed.iter().filter(|texel| **texel != 0).count() as u32)
    });

    device.free(readback);
    device.free(overlaps);
    device.free(totals);
    device.free(winners);

    match counted {
        Ok(overlaps) => Ok(Visibility {
            samples,
            tile,
            ssaa,
            overlaps,
        }),
        Err(error) => {
            device.free(samples);

            Err(error)
        }
    }
}

// The visibility buffer as the host sees it. For tests only, because a pass
// reads the samples on the card, which is the reason they are kept there.
pub fn read_back(device: &mut Device, visibility: &Visibility) -> Result<Vec<RasterSample>, String> {
    let bytes = u64::from(visibility.subtexels()) * size_of::<RasterSample>() as u64;
    let readback = device.buffer(
        "raster-sample-readback",
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryLocation::GpuToCpu,
    )?;

    let source = visibility.samples.buffer;
    let target = readback.buffer;
    let region = vk::BufferCopy::default().size(bytes);

    let copied = device.submit(|inner, command| {
        // SAFETY: the command buffer is recording and both buffers outlive the submit.
        unsafe { inner.cmd_copy_buffer(command, source, target, &[region]) };
    });

    let read = copied.and_then(|()| {
        let mapped = readback
            .mapped()
            .ok_or("the sample readback buffer is not host visible")?;
        let samples: &[RasterSample] = bytemuck::cast_slice(&mapped[..bytes as usize]);

        Ok(samples.to_vec())
    });

    device.free(readback);

    read
}

#[allow(clippy::too_many_arguments)]
fn draw(
    device: &mut Device,
    uv: &UvTriangles,
    tile: Tile,
    winners: &Buffer,
    totals: &Buffer,
    samples: &Buffer,
    overlaps: &Buffer,
    readback: &Buffer,
) -> Result<(), String> {
    let ssaa = uv.settings.ssaa;
    let width = tile.width * ssaa;
    let height = tile.height * ssaa;
    let subtexels = width * height;

    let raster = Graphics::new(
        device,
        shaders::RASTER_VERTEX,
        shaders::RASTER_FRAGMENT,
        &RASTER_BINDINGS,
        size_of::<RasterTile>() as u32,
    )?;

    raster.bind_storage(device, 0, &uv.buffer);
    raster.bind_storage(device, 1, winners);
    raster.bind_storage(device, 2, totals);

    let resolve = Compute::new(
        device,
        shaders::RASTER_RESOLVE,
        &RESOLVE_BINDINGS,
        size_of::<ResolveTile>() as u32,
    );
    let resolve = match resolve {
        Ok(resolve) => resolve,
        Err(error) => {
            raster.destroy(device);

            return Err(error);
        }
    };

    resolve.bind_storage(device, 0, &uv.buffer);
    resolve.bind_storage(device, 1, winners);
    resolve.bind_storage(device, 2, totals);
    resolve.bind_storage(device, 3, samples);
    resolve.bind_storage(device, 4, overlaps);

    let first_x = tile.x * ssaa;
    let first_y = tile.y * ssaa;
    let area = vk::Extent2D::default().width(width).height(height);
    let push = RasterTile {
        first_x,
        first_y,
        width,
        height,
    };
    let resolve_push = ResolveTile {
        first_x,
        first_y,
        width,
        height,
        ssaa,
        texel_width: tile.width,
    };
    let overlap_bytes = u64::from(tile.width * tile.height) * size_of::<u32>() as u64;
    let region = vk::BufferCopy::default().size(overlap_bytes);
    let (source, target) = (overlaps.buffer, readback.buffer);
    let (winners, totals) = (winners.buffer, totals.buffer);

    let submitted = device.submit(|inner, command| {
        // SAFETY: the command buffer is recording, and every handle here outlives the submit.
        unsafe {
            // The atomics read and write the accumulators, so they start at zero.
            // Otherwise, the tile would start with whatever the allocator returned.
            inner.cmd_fill_buffer(command, winners, 0, vk::WHOLE_SIZE, 0);
            inner.cmd_fill_buffer(command, totals, 0, vk::WHOLE_SIZE, 0);
            inner.cmd_fill_buffer(command, source, 0, vk::WHOLE_SIZE, 0);

            barrier(
                inner,
                command,
                vk::PipelineStageFlags2::CLEAR,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            );
        }

        raster.draw(device, command, bytemuck::bytes_of(&push), area, uv.count * 3);

        // SAFETY: as above.
        unsafe {
            barrier(
                inner,
                command,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
            );
        }

        resolve.dispatch(
            device,
            command,
            bytemuck::bytes_of(&resolve_push),
            subtexels.div_ceil(WORKGROUP),
        );

        // SAFETY: as above.
        unsafe {
            barrier(
                inner,
                command,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ,
            );

            inner.cmd_copy_buffer(command, source, target, &[region]);
        }
    });

    resolve.destroy(device);
    raster.destroy(device);

    submitted
}

// SAFETY: the caller's command buffer is recording.
unsafe fn barrier(
    device: &ash::Device,
    command: vk::CommandBuffer,
    source_stage: vk::PipelineStageFlags2,
    source_access: vk::AccessFlags2,
    target_stage: vk::PipelineStageFlags2,
    target_access: vk::AccessFlags2,
) {
    let barriers = [vk::MemoryBarrier2::default()
        .src_stage_mask(source_stage)
        .src_access_mask(source_access)
        .dst_stage_mask(target_stage)
        .dst_access_mask(target_access)];

    unsafe { device.cmd_pipeline_barrier2(command, &vk::DependencyInfo::default().memory_barriers(&barriers)) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::reflect::{self, Reflection};

    // The two stages share one pipeline layout, and the vertex stage only reads the triangles.
    #[test]
    fn the_raster_shaders_agree_with_their_pipelines() {
        let vertex = Reflection::of(shaders::RASTER_VERTEX);
        let fragment = Reflection::of(shaders::RASTER_FRAGMENT);
        let resolve = Reflection::of(shaders::RASTER_RESOLVE);

        assert_eq!(vertex.push_constant_bytes, size_of::<RasterTile>());
        assert_eq!(vertex.bindings, RASTER_BINDINGS[..1]);
        assert_eq!(fragment.push_constant_bytes, size_of::<RasterTile>());
        assert_eq!(fragment.bindings, RASTER_BINDINGS);
        assert_eq!(resolve.push_constant_bytes, size_of::<ResolveTile>());
        assert_eq!(resolve.bindings, RESOLVE_BINDINGS);
        assert_eq!(reflect::constant("shared/gpu.slang", "EMPTY"), f64::from(EMPTY));
    }

    // The numbers come from the compiler: `spirv-dis src/shaders/raster_resolve.spv | grep MemberDecorate`.
    #[test]
    fn the_triangle_and_sample_layouts_are_what_the_shaders_declare() {
        assert_eq!(size_of::<RasterTriangle>(), 24);

        assert_eq!(std::mem::offset_of!(RasterTriangle, a), 0);
        assert_eq!(std::mem::offset_of!(RasterTriangle, b), 8);
        assert_eq!(std::mem::offset_of!(RasterTriangle, c), 16);

        assert_eq!(size_of::<RasterSample>(), 16);

        assert_eq!(std::mem::offset_of!(RasterSample, bary), 0);
        assert_eq!(std::mem::offset_of!(RasterSample, coverage), 8);
        assert_eq!(std::mem::offset_of!(RasterSample, triangle), 12);
    }
}
