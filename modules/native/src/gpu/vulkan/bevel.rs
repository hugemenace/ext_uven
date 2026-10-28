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

use crate::bake::bevel::Bevel;
use crate::gpu::device::Device;
use crate::gpu::shaders;
use crate::gpu::vulkan::WORKGROUP;
use crate::gpu::vulkan::accel::Structure;
use crate::gpu::vulkan::pipelines::{Binding, Compute};
use crate::gpu::vulkan::project::{HighAttributes, Projections};
use crate::gpu::vulkan::raster::Visibility;

const BEVEL_BINDINGS: [Binding; 4] = [
    Binding::AccelerationStructure,
    Binding::Storage,
    Binding::Storage,
    Binding::Storage,
];

// The push constant block. It has only scalars, so it is the same bytes under any block layout
// rule. The tile fields are read the same way as in `occlude.rs`: the sampler is seeded from
// the absolute texel, so a texel draws the same sequence whatever tile size it was in.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct BevelSettings {
    count: u32,
    tile_x: u32,
    tile_y: u32,
    // The tile, in output texels.
    width: u32,
    ssaa: u32,
    // The group's own radius, in scene units.
    radius: f32,
    samples: u32,
    convex: u32,
}

// Rounds one tile's normals in place, rewriting `Projection::normal` where it is, so the pass
// costs no memory and can run at any point in the chain. `job.rs` checks `Bevel::is_wanted`
// before calling, so a bake with no bevel submits no command buffer for one.
pub fn bevel(
    device: &mut Device,
    scene: &Structure,
    high: &HighAttributes,
    visibility: &Visibility,
    projections: &Projections,
    settings: &Bevel,
) -> Result<(), String> {
    let push = BevelSettings {
        count: projections.count,
        tile_x: visibility.tile.x,
        tile_y: visibility.tile.y,
        width: visibility.tile.width,
        ssaa: visibility.ssaa,
        radius: settings.radius,
        samples: settings.samples,
        convex: u32::from(settings.convex_only),
    };

    let compute = Compute::new(
        device,
        shaders::BEVEL,
        &BEVEL_BINDINGS,
        size_of::<BevelSettings>() as u32,
    )?;

    compute.bind_structure(device, 0, scene.handle);
    compute.bind_storage(device, 1, &projections.buffer);
    compute.bind_storage(device, 2, &high.normals);
    compute.bind_storage(device, 3, &high.bases);

    let submitted = device.submit(|_, command| {
        compute.dispatch(
            device,
            command,
            bytemuck::bytes_of(&push),
            push.count.div_ceil(WORKGROUP),
        );
    });

    compute.destroy(device);

    submitted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::reflect::Reflection;

    #[test]
    fn the_bevel_shader_agrees_with_its_pipeline() {
        let shader = Reflection::of(shaders::BEVEL);

        assert_eq!(shader.push_constant_bytes, size_of::<BevelSettings>());
        assert_eq!(shader.bindings, BEVEL_BINDINGS);
    }

    // The shader declares eight fields, and so does this struct, and that is what can
    // drift. The offsets come from `spirv-dis src/shaders/bevel.spv | grep MemberDecorate`.
    #[test]
    fn the_push_block_is_what_the_shader_declares() {
        assert_eq!(size_of::<BevelSettings>(), 32);

        assert_eq!(std::mem::offset_of!(BevelSettings, count), 0);
        assert_eq!(std::mem::offset_of!(BevelSettings, tile_x), 4);
        assert_eq!(std::mem::offset_of!(BevelSettings, tile_y), 8);
        assert_eq!(std::mem::offset_of!(BevelSettings, width), 12);
        assert_eq!(std::mem::offset_of!(BevelSettings, ssaa), 16);
        assert_eq!(std::mem::offset_of!(BevelSettings, radius), 20);
        assert_eq!(std::mem::offset_of!(BevelSettings, samples), 24);
        assert_eq!(std::mem::offset_of!(BevelSettings, convex), 28);
    }
}
