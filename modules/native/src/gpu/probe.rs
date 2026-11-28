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

use crate::gpu::shaders;
use crate::gpu::{Barrier, Binding, Buffer, Compute, Device, Usage, WORKGROUP};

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

// Tests the device end to end with no geometry and no acceleration structure: an embedded shader, a compute
// pipeline, a descriptor, a push constant, a dispatch and a readback. The expected result is computed and not
// a constant, so a descriptor bound to the wrong slot or a dispatch of the wrong size gives a wrong number,
// and not the zeros that an unwritten buffer already holds. This tells a faulty card apart from a faulty bake.
pub fn probe(device: &mut Device, salt: u32) -> Result<(), String> {
    let bytes = u64::from(PROBE_INVOCATIONS) * size_of::<u32>() as u64;
    let answers = device.buffer("probe-answers", bytes, Usage::Results)?;
    let readback = device.buffer("probe-readback", bytes, Usage::Readback)?;

    let outcome = run_probe(device, salt, &answers, &readback);

    device.free(readback);
    device.free(answers);

    outcome
}

fn run_probe(device: &mut Device, salt: u32, answers: &Buffer, readback: &Buffer) -> Result<(), String> {
    let compute = Compute::new(device, shaders::PROBE, &PROBE_BINDINGS, size_of::<Probe>() as u32)?;

    compute.bind_storage(device, 0, answers);

    let push = Probe {
        count: PROBE_INVOCATIONS,
        salt,
    };
    let bytes = u64::from(PROBE_INVOCATIONS) * size_of::<u32>() as u64;

    let submitted = device.submit(|commands| {
        commands.dispatch(
            &compute,
            bytemuck::bytes_of(&push),
            PROBE_INVOCATIONS.div_ceil(WORKGROUP),
        );

        // The copy reads what the dispatch wrote, so it waits for it. This uses one barrier and not
        // a second submit, because a fence between two commands in the same queue is unnecessary.
        commands.barrier(Barrier::ComputeToCopy);
        commands.copy(answers, 0, readback, 0, bytes);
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
    use crate::gpu::MISS;
    use crate::gpu::reflect::{self, Reflection};
    use crate::gpu::shaders::Shader;

    const COMPUTE: [(&str, Shader); 22] = [
        ("probe", shaders::PROBE),
        ("trace", shaders::TRACE),
        ("pack_scan", shaders::PACK_SCAN),
        ("pack_shelf", shaders::PACK_SHELF),
        ("raster_resolve", shaders::RASTER_RESOLVE),
        ("raster_bins", shaders::RASTER_BINS),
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

        for (name, shader) in COMPUTE {
            assert_eq!(Reflection::of(shader).workgroup, Some([WORKGROUP, 1, 1]), "{name}");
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
