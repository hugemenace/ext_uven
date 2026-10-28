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

use crate::bake::occlusion::OcclusionSettings;
use crate::gpu::alloc::Buffer;
use crate::gpu::device::Device;
use crate::gpu::shaders;
use crate::gpu::vulkan::WORKGROUP;
use crate::gpu::vulkan::accel::Structure;
use crate::gpu::vulkan::pipelines::{Binding, Compute};
use crate::gpu::vulkan::project::Projections;
use crate::gpu::vulkan::raster::Visibility;

const THICKEN_BINDINGS: [Binding; 4] = [
    Binding::AccelerationStructure,
    Binding::Storage,
    Binding::Storage,
    Binding::Storage,
];

const OCCLUDE_BINDINGS: [Binding; 5] = [
    Binding::AccelerationStructure,
    Binding::Storage,
    Binding::Storage,
    Binding::Storage,
    Binding::Storage,
];

// What the pass writes for an AA sample with no surface to gather from, and what the resolve leaves
// out of its average. It is negative because a real result is a fraction of rays and cannot be.
pub const NO_SAMPLE: f32 = -1.0;

// The minimum share per sample, for when the supersampling would otherwise leave less than one ray.
const MINIMUM_SHARE: u32 = 1;

// The push constant block. It has only scalars, so it is the same bytes under any block layout rule.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct OccludeSettings {
    count: u32,
    tile_x: u32,
    tile_y: u32,
    width: u32,
    ssaa: u32,
    share: u32,
    distance: f32,
    bias: f32,
    cone_cosine: f32,
    cull_backfaces: u32,
    wants_bent: u32,
}

// `thicken.slang`'s block, which is the occlusion block without the two fields an
// inward closest-hit gather does not use: nothing is culled, because the far side of
// a solid is a backface from inside it, and there is no bent normal to accumulate.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ThickenSettings {
    count: u32,
    tile_x: u32,
    tile_y: u32,
    width: u32,
    ssaa: u32,
    share: u32,
    distance: f32,
    bias: f32,
    cone_cosine: f32,
}

// One tile's gather, still on the card, where the resolve reads it. One float per AA
// sample: 0 where nothing blocked the sky, 1 where everything did, and `NO_SAMPLE`
// where there was no surface. The resolve applies the map's own polarity.
pub struct Occlusions {
    pub buffer: Buffer,
    // Three floats per AA sample: the bent normal, which is the mean direction that was not blocked.
    // On a bake with no bent normal, it is one float wide and never written, because three floats per
    // AA sample are tens of megabytes on a large tile, and the descriptor must be bound either way.
    pub bent: Buffer,
    pub count: u32,
}

impl Occlusions {
    pub fn free(self, device: &mut Device) {
        device.free(self.bent);
        device.free(self.buffer);
    }
}

// One tile's inward gather, still on the card. One float per AA sample: the fraction of the distance
// a ray crosses before it finds the far side, so 0 is a thin shell and 1 is a solid deeper than the
// distance. `resolve_thickness.slang` applies the map's polarity, which is the other way round.
pub struct Thicknesses {
    pub buffer: Buffer,
}

impl Thicknesses {
    pub fn free(self, device: &mut Device) {
        device.free(self.buffer);
    }
}

// The ray budget is per texel and divided among its AA samples, so a setting of 512 rays at
// 16x AA is 32 rays per AA sample, not 512. Spending the full budget at each AA sample would
// be two orders of magnitude more rays, which is not feasible. The supersampling exists to
// antialias geometric edges in the projection maps, not to multiply the occlusion integral.
pub fn ray_share(rays: u32, ssaa: u32) -> u32 {
    (rays / (ssaa * ssaa).max(1)).max(MINIMUM_SHARE)
}

// One tile's hemisphere gather, built and traced on the card. The rays trace the global structure
// and not the group's, because a shadow that one part of an asset casts on another is real, and a
// multi-part asset that gathered against each part alone would bake no contact shadow where the
// parts meet. `wants_bent` decides whether the second output is a real buffer or a placeholder.
pub fn occlude(
    device: &mut Device,
    scene: &Structure,
    visibility: &Visibility,
    projections: &Projections,
    settings: &OcclusionSettings,
    wants_bent: bool,
) -> Result<Occlusions, String> {
    // Zero means the caller wants the distance derived from the high-poly's own size, which only the bake can
    // measure. An unresolved distance would give every ray a `tmax` of zero and an all-white image with no error.
    if !settings.distance.is_finite() || settings.distance <= 0.0 {
        return Err("the occlusion search distance was never resolved — it is still zero".into());
    }

    let count = visibility.subtexels();
    let mut scratch = device.storage(&[
        ("occlusions", u64::from(count) * size_of::<f32>() as u64),
        (
            "bent-normals",
            if wants_bent {
                u64::from(count) * size_of::<[f32; 3]>() as u64
            } else {
                size_of::<f32>() as u64
            },
        ),
    ])?;
    let bent = scratch.pop().expect("two buffers were asked for");
    let buffer = scratch.pop().expect("two buffers were asked for");

    let push = OccludeSettings {
        count,
        tile_x: visibility.tile.x,
        tile_y: visibility.tile.y,
        width: visibility.tile.width,
        ssaa: visibility.ssaa,
        share: ray_share(settings.rays, visibility.ssaa),
        distance: settings.distance,
        bias: settings.bias,
        cone_cosine: settings.cone_cosine,
        cull_backfaces: u32::from(settings.cull_backfaces),
        wants_bent: u32::from(wants_bent),
    };

    match dispatch(device, scene, visibility, projections, &buffer, &bent, push) {
        Ok(()) => Ok(Occlusions { buffer, bent, count }),
        Err(error) => {
            device.free(bent);
            device.free(buffer);

            Err(error)
        }
    }
}

// One tile's inward gather: the same hemisphere turned to face inward, with a closest
// hit and not an any hit. It is a separate dispatch and not a mode of the one above,
// because the two measure different things, and a bake that asks for both pays for both.
pub fn thicken(
    device: &mut Device,
    scene: &Structure,
    visibility: &Visibility,
    projections: &Projections,
    settings: &OcclusionSettings,
) -> Result<Thicknesses, String> {
    // The same check as in `occlude`, for the same reason: zero means the caller wants the
    // distance derived, and an unresolved distance gives an image of one colour with no error.
    if !settings.thickness_distance.is_finite() || settings.thickness_distance <= 0.0 {
        return Err("the thickness search distance was never resolved — it is still zero".into());
    }

    let count = visibility.subtexels();
    let buffer = device.buffer(
        "thicknesses",
        u64::from(count) * size_of::<f32>() as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        MemoryLocation::GpuOnly,
    )?;

    let push = ThickenSettings {
        count,
        tile_x: visibility.tile.x,
        tile_y: visibility.tile.y,
        width: visibility.tile.width,
        ssaa: visibility.ssaa,
        share: ray_share(settings.rays, visibility.ssaa),
        distance: settings.thickness_distance,
        bias: settings.bias,
        cone_cosine: settings.cone_cosine,
    };
    let compute = Compute::new(
        device,
        shaders::THICKEN,
        &THICKEN_BINDINGS,
        size_of::<ThickenSettings>() as u32,
    );
    let compute = match compute {
        Ok(compute) => compute,
        Err(error) => {
            device.free(buffer);

            return Err(error);
        }
    };

    compute.bind_structure(device, 0, scene.handle);
    compute.bind_storage(device, 1, &visibility.samples);
    compute.bind_storage(device, 2, &projections.buffer);
    compute.bind_storage(device, 3, &buffer);

    let submitted = device.submit(|_, command| {
        compute.dispatch(
            device,
            command,
            bytemuck::bytes_of(&push),
            push.count.div_ceil(WORKGROUP),
        );
    });

    compute.destroy(device);

    match submitted {
        Ok(()) => Ok(Thicknesses { buffer }),
        Err(error) => {
            device.free(buffer);

            Err(error)
        }
    }
}

// The results as the host sees them. For tests only, because the resolve reads them on the card.
pub fn read_back(device: &mut Device, occlusions: &Occlusions) -> Result<Vec<f32>, String> {
    let bytes = u64::from(occlusions.count) * size_of::<f32>() as u64;
    let readback = device.buffer(
        "occlusion-readback",
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryLocation::GpuToCpu,
    )?;

    let source = occlusions.buffer.buffer;
    let target = readback.buffer;
    let region = vk::BufferCopy::default().size(bytes);

    let copied = device.submit(|inner, command| {
        // SAFETY: the command buffer is recording and both buffers outlive the submit.
        unsafe { inner.cmd_copy_buffer(command, source, target, &[region]) };
    });

    let read = copied.and_then(|()| {
        let mapped = readback
            .mapped()
            .ok_or("the occlusion readback buffer is not host visible")?;
        let answers: &[f32] = bytemuck::cast_slice(&mapped[..bytes as usize]);

        Ok(answers.to_vec())
    });

    device.free(readback);

    read
}

#[allow(clippy::too_many_arguments)]
fn dispatch(
    device: &mut Device,
    scene: &Structure,
    visibility: &Visibility,
    projections: &Projections,
    occlusions: &Buffer,
    bent: &Buffer,
    settings: OccludeSettings,
) -> Result<(), String> {
    let compute = Compute::new(
        device,
        shaders::OCCLUDE,
        &OCCLUDE_BINDINGS,
        size_of::<OccludeSettings>() as u32,
    )?;

    compute.bind_structure(device, 0, scene.handle);
    compute.bind_storage(device, 1, &visibility.samples);
    compute.bind_storage(device, 2, &projections.buffer);
    compute.bind_storage(device, 3, occlusions);
    compute.bind_storage(device, 4, bent);

    let submitted = device.submit(|_, command| {
        compute.dispatch(
            device,
            command,
            bytemuck::bytes_of(&settings),
            settings.count.div_ceil(WORKGROUP),
        );
    });

    compute.destroy(device);

    submitted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::reflect::{self, Reflection};

    #[test]
    fn the_gather_shaders_agree_with_their_pipelines() {
        let occlude = Reflection::of(shaders::OCCLUDE);
        let thicken = Reflection::of(shaders::THICKEN);

        assert_eq!(occlude.push_constant_bytes, size_of::<OccludeSettings>());
        assert_eq!(occlude.bindings, OCCLUDE_BINDINGS);
        assert_eq!(thicken.push_constant_bytes, size_of::<ThickenSettings>());
        assert_eq!(thicken.bindings, THICKEN_BINDINGS);
        assert_eq!(reflect::constant("shared/gpu.slang", "NO_SAMPLE"), f64::from(NO_SAMPLE));
    }

    // The numbers come from the compiler: `spirv-dis src/shaders/occlude.spv | grep MemberDecorate`.
    #[test]
    fn the_settings_block_is_what_the_shader_declares() {
        assert_eq!(size_of::<OccludeSettings>(), 44);

        assert_eq!(std::mem::offset_of!(OccludeSettings, count), 0);
        assert_eq!(std::mem::offset_of!(OccludeSettings, tile_x), 4);
        assert_eq!(std::mem::offset_of!(OccludeSettings, tile_y), 8);
        assert_eq!(std::mem::offset_of!(OccludeSettings, width), 12);
        assert_eq!(std::mem::offset_of!(OccludeSettings, ssaa), 16);
        assert_eq!(std::mem::offset_of!(OccludeSettings, share), 20);
        assert_eq!(std::mem::offset_of!(OccludeSettings, distance), 24);
        assert_eq!(std::mem::offset_of!(OccludeSettings, bias), 28);
        assert_eq!(std::mem::offset_of!(OccludeSettings, cone_cosine), 32);
        assert_eq!(std::mem::offset_of!(OccludeSettings, cull_backfaces), 36);
        assert_eq!(std::mem::offset_of!(OccludeSettings, wants_bent), 40);

        // The inward gather's block is the same block without the two fields it does not
        // use, so its later offsets differ from the block above, and it is not only shorter.
        assert_eq!(size_of::<ThickenSettings>(), 36);

        assert_eq!(std::mem::offset_of!(ThickenSettings, distance), 24);
        assert_eq!(std::mem::offset_of!(ThickenSettings, bias), 28);
        assert_eq!(std::mem::offset_of!(ThickenSettings, cone_cosine), 32);
    }

    // A texel's budget is spread across its AA samples and not spent by each
    // one, and it never falls below one ray, however high the supersampling.
    #[test]
    fn the_ray_budget_is_per_texel_and_never_falls_below_one() {
        assert_eq!(ray_share(512, 4), 32);
        assert_eq!(ray_share(512, 1), 512);
        assert_eq!(ray_share(64, 8), 1);
        assert_eq!(ray_share(1, 8), 1);
    }
}
