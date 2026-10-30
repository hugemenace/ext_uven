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

use crate::gpu::device::Device;
use crate::gpu::shaders;
use crate::gpu::vulkan::accel::Structure;
use crate::gpu::vulkan::pipelines::{Binding, Compute};
use crate::gpu::vulkan::{MISS, WORKGROUP};
use crate::math::vec3::Vec3;

pub const ANY_HIT: u32 = 0;
pub const CLOSEST_HIT: u32 = 1;

const TRACE_BINDINGS: [Binding; 3] = [Binding::AccelerationStructure, Binding::Storage, Binding::Storage];

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Chunk {
    offset: u32,
    count: u32,
}

// A batch of rays from the host, traced against a structure. The projection and occlusion passes
// do not trace this way: they build rays from the visibility buffer and reduce the results on
// the device, so no ray buffer crosses the bus. This is what testing a structure needs.
//
// This struct and `TraceHit` follow std430's layout rules, not Rust's. Slang gives a `StructuredBuffer` the
// std430 layout: a `float` aligns to 4, a `float2` to 8, a `float3` or `float4` to 16, and the struct's size
// rounds up to its widest member's alignment. `repr(C)` only aligns each field to its own alignment, so the
// two agree only where the fields are ordered to make them agree, and the test at the bottom checks that.
//
// 32 bytes: `origin` at 0, `far` at 12, `direction` at 16 and `kind` at 28. The scalar
// after each vector makes the whole ray two aligned loads, with no scalar unpacking.
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct TraceRay {
    pub origin: Vec3,
    pub far: f32,
    pub direction: Vec3,
    pub kind: u32,
}

impl TraceRay {
    pub fn closest(origin: Vec3, direction: Vec3, far: f32) -> TraceRay {
        TraceRay {
            origin,
            far,
            direction,
            kind: CLOSEST_HIT,
        }
    }
}

// 24 bytes. `bary` comes first because std430 puts a `float2` at a multiple of 8, and
// every field after it is 4 bytes, so neither side pads. There is no position: reading
// one back from the structure needs `VK_KHR_ray_tracing_position_fetch`, which nothing
// shipped needs, and the caller has the corners the barycentrics weight.
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct TraceHit {
    pub bary: [f32; 2],
    pub distance: f32,
    // Within the instance's own structure, and so within the chunk on a mesh built in chunks.
    pub triangle: u32,
    // The instance's custom index, which every chunk of one object shares, and not its slot.
    pub instance: u32,
    pub front_facing: u32,
}

impl TraceHit {
    pub fn is_hit(&self) -> bool {
        self.distance < MISS
    }
}

// Traces every ray of the batch. There is one dispatch per run of `CHUNK` rays, so the ray
// count is not limited by `maxComputeWorkGroupCount`. The dispatches share one command buffer,
// because each run writes its own separate span of the results and reads none of another's.
pub fn trace(device: &mut Device, structure: &Structure, rays: &[TraceRay]) -> Result<Vec<TraceHit>, String> {
    if rays.is_empty() {
        return Ok(Vec::new());
    }

    let answer_bytes = (rays.len() * size_of::<TraceHit>()) as u64;
    let ray_buffer = device.upload(
        "trace-rays",
        bytemuck::cast_slice(rays),
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?;
    let answers = device.buffer(
        "trace-hits",
        answer_bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryLocation::GpuOnly,
    );
    let answers = match answers {
        Ok(answers) => answers,
        Err(error) => {
            device.free(ray_buffer);

            return Err(error);
        }
    };
    let readback = device.buffer(
        "trace-readback",
        answer_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryLocation::GpuToCpu,
    );
    let readback = match readback {
        Ok(readback) => readback,
        Err(error) => {
            device.free(answers);
            device.free(ray_buffer);

            return Err(error);
        }
    };

    let traced = run(device, structure, rays.len() as u32, &ray_buffer, &answers, &readback);

    device.free(readback);
    device.free(answers);
    device.free(ray_buffer);

    traced
}

fn run(
    device: &mut Device,
    structure: &Structure,
    count: u32,
    rays: &crate::gpu::alloc::Buffer,
    answers: &crate::gpu::alloc::Buffer,
    readback: &crate::gpu::alloc::Buffer,
) -> Result<Vec<TraceHit>, String> {
    let compute = Compute::new(device, shaders::TRACE, &TRACE_BINDINGS, size_of::<Chunk>() as u32)?;

    compute.bind_structure(device, 0, structure.handle);
    compute.bind_storage(device, 1, rays);
    compute.bind_storage(device, 2, answers);

    let source = answers.buffer;
    let target = readback.buffer;
    let region = vk::BufferCopy::default().size(u64::from(count) * size_of::<TraceHit>() as u64);

    let submitted = device.submit(|inner, command| {
        compute.dispatch(
            device,
            command,
            bytemuck::bytes_of(&Chunk { offset: 0, count }),
            count.div_ceil(WORKGROUP),
        );

        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ);
        let barriers = [barrier];
        let dependency = vk::DependencyInfo::default().memory_barriers(&barriers);

        // SAFETY: the command buffer is recording, and both buffers outlive the submit.
        unsafe {
            inner.cmd_pipeline_barrier2(command, &dependency);
            inner.cmd_copy_buffer(command, source, target, &[region]);
        }
    });

    compute.destroy(device);
    submitted?;

    let mapped = readback
        .mapped()
        .ok_or("the trace readback buffer is not host visible")?;
    let hits: &[TraceHit] = bytemuck::cast_slice(&mapped[..count as usize * size_of::<TraceHit>()]);

    Ok(hits.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::reflect::{self, Reflection};

    #[test]
    fn the_trace_shader_agrees_with_its_pipeline() {
        let shader = Reflection::of(shaders::TRACE);

        assert_eq!(shader.push_constant_bytes, size_of::<Chunk>());
        assert_eq!(shader.bindings, TRACE_BINDINGS);
        assert_eq!(reflect::constant("trace.slang", "ANY_HIT"), f64::from(ANY_HIT));
        assert_eq!(reflect::constant("trace.slang", "CLOSEST_HIT"), f64::from(CLOSEST_HIT));
    }

    // A host struct and its Slang declaration describe the same bytes in two files, and a mismatch causes no
    // error: a field added on one side shifts every field after it, and the bake reads plausible but wrong values.
    #[test]
    fn the_ray_and_hit_layouts_are_what_the_shader_declares() {
        // The numbers come from `spirv-dis src/shaders/trace.spv | grep MemberDecorate`,
        // which is the compiler's own layout and not a reading of the rules.
        assert_eq!(size_of::<TraceRay>(), 32);

        assert_eq!(std::mem::offset_of!(TraceRay, origin), 0);
        assert_eq!(std::mem::offset_of!(TraceRay, far), 12);
        assert_eq!(std::mem::offset_of!(TraceRay, direction), 16);
        assert_eq!(std::mem::offset_of!(TraceRay, kind), 28);

        assert_eq!(size_of::<TraceHit>(), 24);

        assert_eq!(std::mem::offset_of!(TraceHit, bary), 0);
        assert_eq!(std::mem::offset_of!(TraceHit, distance), 8);
        assert_eq!(std::mem::offset_of!(TraceHit, triangle), 12);
        assert_eq!(std::mem::offset_of!(TraceHit, instance), 16);
        assert_eq!(std::mem::offset_of!(TraceHit, front_facing), 20);
    }
}
