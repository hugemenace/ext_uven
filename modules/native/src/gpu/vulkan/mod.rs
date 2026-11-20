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

pub mod accel;
pub mod bevel;
pub mod occlude;
pub mod pack;
pub mod pipelines;
pub mod project;
pub mod raster;
pub mod resolve;
pub mod trace;

use ash::vk;
use gpu_allocator::MemoryLocation;

use crate::gpu::device::Device;
use crate::gpu::shaders;
use crate::gpu::vulkan::pipelines::{Binding, Compute};

// Every compute shader declares the same workgroup size, `WORKGROUP_SIZE` in `shared/gpu.slang`.
pub const WORKGROUP: u32 = 64;

// A ray's distance if nothing was hit. It is finite and not infinite, so a host reading it
// back never has to handle a NaN comparison, and it is large enough that no scene reaches it.
pub const MISS: f32 = 1e30;

const PROBE_INVOCATIONS: u32 = 4096;

// The probe writes `index * PROBE_MULTIPLIER + salt` at each index, as `probe.slang` does.
const PROBE_MULTIPLIER: u32 = 3;

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Probe {
    count: u32,
    salt: u32,
}

const PROBE_BINDINGS: [Binding; 1] = [Binding::Storage];

// Tests the device end to end with no geometry and no acceleration structure: a committed `.spv`, a compute
// pipeline, a descriptor, a push constant, a dispatch and a readback. The expected result is computed and not
// a constant, so a descriptor bound to the wrong slot or a dispatch of the wrong size gives a wrong number,
// and not the zeros that an unwritten buffer already holds. This tells a faulty card apart from a faulty bake.
pub fn probe(device: &mut Device, salt: u32) -> Result<(), String> {
    let bytes = u64::from(PROBE_INVOCATIONS) * size_of::<u32>() as u64;
    let answers = device.buffer(
        "probe-answers",
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryLocation::GpuOnly,
    )?;
    let readback = device.buffer(
        "probe-readback",
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryLocation::GpuToCpu,
    )?;

    let outcome = run_probe(device, salt, &answers, &readback);

    device.free(readback);
    device.free(answers);

    outcome
}

fn run_probe(
    device: &mut Device,
    salt: u32,
    answers: &crate::gpu::alloc::Buffer,
    readback: &crate::gpu::alloc::Buffer,
) -> Result<(), String> {
    let compute = Compute::new(device, shaders::PROBE, &PROBE_BINDINGS, size_of::<Probe>() as u32)?;

    compute.bind_storage(device, 0, answers);

    let push = Probe {
        count: PROBE_INVOCATIONS,
        salt,
    };
    let source = answers.buffer;
    let target = readback.buffer;
    let region = vk::BufferCopy::default().size(u64::from(PROBE_INVOCATIONS) * size_of::<u32>() as u64);

    let submitted = device.submit(|inner, command| {
        compute.dispatch(
            device,
            command,
            bytemuck::bytes_of(&push),
            PROBE_INVOCATIONS.div_ceil(WORKGROUP),
        );

        // The copy reads what the dispatch wrote, so it waits for it. This uses one barrier and not
        // a second submit, because a fence between two commands in the same queue is unnecessary.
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
        .ok_or("the probe's readback buffer is not host visible")?;
    let produced: &[u32] = bytemuck::cast_slice(&mapped[..PROBE_INVOCATIONS as usize * size_of::<u32>()]);

    for (index, value) in produced.iter().enumerate() {
        let expected = index as u32 * PROBE_MULTIPLIER + salt;

        if *value != expected {
            return Err(format!(
                "the device self-test wrote {value} at {index} where it should have written {expected}"
            ));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::reflect::{self, Reflection};

    const COMPUTE: [(&str, &[u8]); 21] = [
        ("probe", shaders::PROBE),
        ("trace", shaders::TRACE),
        ("pack_scan", shaders::PACK_SCAN),
        ("pack_shelf", shaders::PACK_SHELF),
        ("raster_resolve", shaders::RASTER_RESOLVE),
        ("project", shaders::PROJECT),
        ("occlude", shaders::OCCLUDE),
        ("bevel", shaders::BEVEL),
        ("thicken", shaders::THICKEN),
        ("resolve_normal", shaders::RESOLVE_NORMAL),
        ("resolve_occlusion", shaders::RESOLVE_OCCLUSION),
        ("resolve_normal_object", shaders::RESOLVE_NORMAL_OBJECT),
        ("resolve_height", shaders::RESOLVE_HEIGHT),
        ("resolve_position", shaders::RESOLVE_POSITION),
        ("resolve_guide", shaders::RESOLVE_GUIDE),
        ("resolve_bent", shaders::RESOLVE_BENT),
        ("resolve_thickness", shaders::RESOLVE_THICKNESS),
        ("resolve_material_id", shaders::RESOLVE_MATERIAL_ID),
        ("resolve_object_id", shaders::RESOLVE_OBJECT_ID),
        ("resolve_transfer", shaders::RESOLVE_TRANSFER),
        ("resolve_outcome", shaders::RESOLVE_OUTCOME),
    ];

    #[test]
    fn every_compute_shader_runs_the_workgroup_the_dispatches_divide_by() {
        assert_eq!(
            reflect::constant("shared/gpu.slang", "WORKGROUP_SIZE"),
            f64::from(WORKGROUP)
        );

        for (name, spirv) in COMPUTE {
            assert_eq!(Reflection::of(spirv).workgroup, Some([WORKGROUP, 1, 1]), "{name}");
        }
    }

    #[test]
    fn the_shaders_miss_is_the_hosts() {
        assert_eq!(reflect::constant("shared/gpu.slang", "MISS"), f64::from(MISS));
    }

    #[test]
    fn the_probe_shader_agrees_with_its_pipeline() {
        let shader = Reflection::of(shaders::PROBE);

        assert_eq!(shader.push_constant_bytes, size_of::<Probe>());
        assert_eq!(shader.bindings, PROBE_BINDINGS);
        assert_eq!(
            reflect::constant("probe.slang", "PROBE_MULTIPLIER"),
            f64::from(PROBE_MULTIPLIER)
        );
    }
}
