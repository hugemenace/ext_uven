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

use crate::bake::curvature::Guide;
use crate::bake::exposure::{ExposureMode, Hull};
use crate::bake::input::{AXIS_Y_UP, AXIS_Z_UP, EXPOSURE_CONTACT, EXPOSURE_DISTANCE, SPACE_OBJECT, SPACE_WORLD};
use crate::bake::maps::{self, AxisConvention, MapKind, MapOptions, Space};
use crate::bake::normal;
use crate::bake::target::CHANNELS;
use crate::gpu::alloc::Buffer;
use crate::gpu::device::Device;
use crate::gpu::shaders;
use crate::gpu::vulkan::WORKGROUP;
use crate::gpu::vulkan::occlude::{Occlusions, Thicknesses};
use crate::gpu::vulkan::pipelines::{Binding, Compute};
use crate::gpu::vulkan::project::{HighAttributes, LowSurface, Projections};
use crate::gpu::vulkan::raster::Visibility;
use crate::math::affine::Affine;
use crate::math::vec3::Vec3;
use crate::raster::texel::Tile;

// Floats per texel in `resolve_guide.slang`'s output: a normal and a position, neither encoded.
const GUIDE_FLOATS: usize = 6;

// `resolve_guide.slang`'s `PARTIAL`: set in the validity slot above
// the chart ID where the island covers only part of the texel.
const GUIDE_PARTIAL: u32 = 0x8000_0000;

// Each resolve shader's push constant block, its `ResolveSettings`. The three with a 3x4 transform
// hold it as a flat array and not as rows, because Vulkan lays out a push constant block by std430's
// rules, and a float array's stride there is four bytes, which matches what the Slang side declares.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct TileSettings {
    width: u32,
    height: u32,
    ssaa: u32,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct NormalSettings {
    width: u32,
    height: u32,
    ssaa: u32,
    flip_x: u32,
    flip_y: u32,
    flip_z: u32,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct WireframeSettings {
    width: u32,
    height: u32,
    ssaa: u32,
    thickness: f32,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct IdSettings {
    width: u32,
    height: u32,
    ssaa: u32,
    palette: u32,
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct NormalObjectSettings {
    width: u32,
    height: u32,
    ssaa: u32,
    flip_x: u32,
    flip_y: u32,
    flip_z: u32,
    axis: u32,
    space: u32,
    transform: [f32; 12],
}

// The object-space block plus one flag that lets the bent normal be written in either basis. If
// the flag is on, the frame and the axis are ignored, and the encoding is the tangent normal's.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct BentSettings {
    width: u32,
    height: u32,
    ssaa: u32,
    flip_x: u32,
    flip_y: u32,
    flip_z: u32,
    axis: u32,
    space: u32,
    tangent: u32,
    transform: [f32; 12],
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct PositionSettings {
    width: u32,
    height: u32,
    ssaa: u32,
    axis: u32,
    space: u32,
    centre_x: f32,
    centre_y: f32,
    centre_z: f32,
    scale: f32,
    transform: [f32; 12],
}

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ExposureSettings {
    width: u32,
    height: u32,
    ssaa: u32,
    mode: u32,
    direction_count: u32,
    plane_count: u32,
    falloff: f32,
    spread: f32,
    corner: f32,
}

// The shaders' own numbering, which matches `AXIS_VALUES` and `SPACE_VALUES` in `lib/bake_maps.py`. It is written
// out and not cast, because the enum's declaration order is not a contract, and the numbering passed from Python is.
fn axis_index(axis: AxisConvention) -> u32 {
    match axis {
        AxisConvention::ZUp => u32::from(AXIS_Z_UP),
        AxisConvention::YUp => u32::from(AXIS_Y_UP),
    }
}

fn space_index(space: Space) -> u32 {
    match space {
        Space::World => u32::from(SPACE_WORLD),
        Space::Object => u32::from(SPACE_OBJECT),
    }
}

fn exposure_index(mode: ExposureMode) -> u32 {
    match mode {
        ExposureMode::Contact => u32::from(EXPOSURE_CONTACT),
        ExposureMode::Distance => u32::from(EXPOSURE_DISTANCE),
    }
}

fn flatten(transform: &Affine) -> [f32; 12] {
    let mut flat = [0.0; 12];

    for (row, values) in transform.rows.iter().enumerate() {
        flat[row * 4..row * 4 + 4].copy_from_slice(values);
    }

    flat
}

// The set's ID colours on the card: one RGB triple per material slot and one per source object,
// built by `maps::id_colour` and `maps::hue_colour` once per bake and not derived per texel.
//
// There are two palettes and not one, because they are indexed by different things, and only one of them has
// a source the user chooses: the viewport colour belongs to a material, and an object index must not read it.
pub struct Palettes {
    pub materials: Buffer,
    pub material_count: u32,
    pub objects: Buffer,
    pub object_count: u32,
}

impl Palettes {
    pub fn open(device: &mut Device, materials: &[[f32; 3]], objects: &[[f32; 3]]) -> Result<Palettes, String> {
        let material_count = materials.len() as u32;
        let object_count = objects.len() as u32;
        let flat: Vec<f32> = materials.iter().flatten().copied().collect();
        let materials = device.upload(
            "material-palette",
            bytemuck::cast_slice(&pad(flat)),
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        let flat: Vec<f32> = objects.iter().flatten().copied().collect();
        let objects = device.upload(
            "object-palette",
            bytemuck::cast_slice(&pad(flat)),
            vk::BufferUsageFlags::STORAGE_BUFFER,
        );

        match objects {
            Ok(objects) => Ok(Palettes {
                materials,
                material_count,
                objects,
                object_count,
            }),
            Err(error) => {
                device.free(materials);

                Err(error)
            }
        }
    }

    pub fn free(self, device: &mut Device) {
        device.free(self.objects);
        device.free(self.materials);
    }
}

// One group's hull on the card. A group that is not isolated uploads the set's hull, which is
// the same for every such group, but it is a few kilobytes, so it is not kept between groups.
pub struct HullBuffers {
    pub directions: Buffer,
    pub points: Buffer,
    pub planes: Buffer,
    pub direction_count: u32,
    pub plane_count: u32,
}

impl HullBuffers {
    pub fn open(device: &mut Device, hull: &Hull) -> Result<HullBuffers, String> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        // A flat hull has no planes, and still binds one plane, which the shader does not read.
        let planes = match hull.planes.is_empty() {
            true => vec![[0.0; 4]],
            false => hull.planes.clone(),
        };
        let directions = device.upload("exposure-directions", bytemuck::cast_slice(&hull.directions), usage)?;
        let points = match device.upload("exposure-points", bytemuck::cast_slice(&hull.points), usage) {
            Ok(points) => points,
            Err(error) => {
                device.free(directions);

                return Err(error);
            }
        };

        match device.upload("exposure-planes", bytemuck::cast_slice(&planes), usage) {
            Ok(planes) => Ok(HullBuffers {
                directions,
                points,
                planes,
                direction_count: hull.directions.len() as u32,
                plane_count: hull.planes.len() as u32,
            }),
            Err(error) => {
                device.free(points);
                device.free(directions);

                Err(error)
            }
        }
    }

    pub fn free(self, device: &mut Device) {
        device.free(self.planes);
        device.free(self.points);
        device.free(self.directions);
    }
}

// An empty palette is one black entry and not a zero-length buffer: a set with no materials
// still binds a descriptor, and the shader clamps an ID into the count it was given anyway.
fn pad(flat: Vec<f32>) -> Vec<f32> {
    match flat.is_empty() {
        true => vec![0.0, 0.0, 0.0],
        false => flat,
    }
}

// What the traced passes left on the card for a tile, as the buffers a map may be resolved from. `occlusions` is `None`
// on a bake whose map set asked for no gather, so the occlusion pass can be skipped, and not every bake pays for it.
pub struct Accumulators<'a> {
    pub projections: &'a Projections,
    // The high-poly attributes, which only the transfer map reads, and only
    // for the array beside the normals, not for the normals themselves.
    pub high: Option<&'a HighAttributes>,
    // The set's ID colours, built once per bake. They are not an accumulator like the rest, but
    // they are a buffer a map is resolved from, and this is where a resolve's inputs are named.
    pub palettes: Option<&'a Palettes>,
    pub occlusions: Option<&'a Occlusions>,
    // Where the bent normal reads its directions from. Usually the same gather that ambient
    // occlusion reads, and a second gather if the two cannot share one: a bent normal needs the
    // whole cosine hemisphere, whatever the occlusion Spread is set to (`bent_hemisphere`).
    pub bent: Option<&'a Occlusions>,
    pub thicknesses: Option<&'a Thicknesses>,
    // The hull this group's exposure is measured against. It is not an accumulator either, for the same
    // reason as `palettes`: it is built on the host, from the set or from the group if the group is isolated.
    pub hull: Option<&'a HullBuffers>,
}

// One tile of one map, resolved. One call resolves one map, and the caller loops over the map set.
// What the maps share is the coverage-weighted average over a texel's AA samples and the RGBA and
// validity tile that comes out. What they do not share is which accumulator they read, so each map
// has its own shader, and not one shader with a switch and bindings that half of it never reads.
// The scheduler places the tile into the bake's full-resolution buffer, not this function.
pub struct ResolvedTile {
    pub tile: Tile,
    // RGBA, row-major from the tile's corner. Alpha holds the validity mask, so an invalid
    // texel is transparent, and not a colour that dilation would have to recognise as wrong.
    pub pixels: Vec<f32>,
    pub valid: Vec<bool>,
}

// One tile of the curvature field's input: a normal and a position per texel, in world space and
// unencoded. The three curvature maps are one measurement over the assembled image of these.
//
// `whole` is the texels the island covers entirely, which are the texels sampled at their own centre. `valid`
// and `whole` differ: a border texel resolved to a surface and has a guide, but it is still not a lattice
// sample of the field. `bake/curvature.rs`'s `neighbour` decides how the measurement handles the difference.
pub struct GuideTile {
    pub tile: Tile,
    pub guides: Vec<Guide>,
    pub valid: Vec<bool>,
    pub whole: Vec<bool>,
}

impl ResolvedTile {
    pub fn texel(&self, x: u32, y: u32) -> &[f32] {
        let start = (y * self.tile.width + x) as usize * CHANNELS;

        &self.pixels[start..start + CHANNELS]
    }

    pub fn is_valid(&self, x: u32, y: u32) -> bool {
        self.valid[(y * self.tile.width + x) as usize]
    }
}

pub fn resolve(
    device: &mut Device,
    low: &LowSurface,
    visibility: &Visibility,
    accumulators: &Accumulators,
    kind: MapKind,
    options: &MapOptions,
) -> Result<ResolvedTile, String> {
    let tile = visibility.tile;
    let shape = TileSettings {
        width: tile.width,
        height: tile.height,
        ssaa: visibility.ssaa,
    };
    let convention = options.convention;

    // The map is matched before anything is allocated, so a map the engine cannot
    // resolve is reported as such, and not as a Vulkan error three calls deeper.
    let (spirv, sources, push): (&[u8], Vec<&Buffer>, Vec<u8>) = match kind {
        // The derivative shares this arm and has none of its own. It is the tangent normal read as a slope
        // through `normal::slope_from_normal`, which `dilate.rs` also decodes back through when a derivative
        // texel crosses a UV seam. Two implementations of that arithmetic could make a seam fill undo an encoding
        // it did not quite match, so there is one, on the host, and it runs over this resolve's texels below.
        MapKind::NormalTangent | MapKind::Derivative => (
            shaders::RESOLVE_NORMAL,
            vec![&visibility.samples, &low.buffer, &accumulators.projections.buffer],
            bytemuck::bytes_of(&NormalSettings {
                width: shape.width,
                height: shape.height,
                ssaa: shape.ssaa,
                flip_x: u32::from(convention.flip_x),
                flip_y: u32::from(convention.flip_y),
                flip_z: u32::from(convention.flip_z),
            })
            .to_vec(),
        ),
        MapKind::NormalObject => (
            shaders::RESOLVE_NORMAL_OBJECT,
            vec![&visibility.samples, &accumulators.projections.buffer],
            bytemuck::bytes_of(&NormalObjectSettings {
                width: shape.width,
                height: shape.height,
                ssaa: shape.ssaa,
                flip_x: u32::from(convention.flip_x),
                flip_y: u32::from(convention.flip_y),
                flip_z: u32::from(convention.flip_z),
                axis: axis_index(options.axis),
                space: space_index(options.normal_space),
                transform: flatten(&options.object_normals_from_world),
            })
            .to_vec(),
        ),
        MapKind::Wireframe => (
            shaders::RESOLVE_WIREFRAME,
            vec![&visibility.samples, &low.buffer],
            bytemuck::bytes_of(&WireframeSettings {
                width: shape.width,
                height: shape.height,
                ssaa: shape.ssaa,
                thickness: options.wireframe_thickness,
            })
            .to_vec(),
        ),
        MapKind::Height => (
            shaders::RESOLVE_HEIGHT,
            vec![&visibility.samples, &accumulators.projections.buffer],
            bytemuck::bytes_of(&shape).to_vec(),
        ),
        MapKind::Position => {
            // The centre goes through the axis convention and the scale does not: a swizzle that negates an
            // axis swaps that end of the box, and the largest of three sizes is the same number in any order.
            let minimum = options.axis.apply(options.position_bounds.minimum);
            let maximum = options.axis.apply(options.position_bounds.maximum);
            let centre = (minimum + maximum) * 0.5;

            (
                shaders::RESOLVE_POSITION,
                vec![&visibility.samples, &accumulators.projections.buffer],
                bytemuck::bytes_of(&PositionSettings {
                    width: shape.width,
                    height: shape.height,
                    ssaa: shape.ssaa,
                    axis: axis_index(options.axis),
                    space: space_index(options.position_space),
                    centre_x: centre.x,
                    centre_y: centre.y,
                    centre_z: centre.z,
                    scale: options
                        .position_scale
                        .unwrap_or_else(|| maps::position_scale(&options.position_bounds)),
                    transform: flatten(&options.object_from_world),
                })
                .to_vec(),
            )
        }
        MapKind::Exposure => {
            let hull = accumulators
                .hull
                .ok_or("an exposure map was asked for without the bake having built a hull")?;

            (
                shaders::RESOLVE_EXPOSURE,
                vec![
                    &visibility.samples,
                    &accumulators.projections.buffer,
                    &hull.directions,
                    &hull.points,
                    &hull.planes,
                ],
                bytemuck::bytes_of(&ExposureSettings {
                    width: shape.width,
                    height: shape.height,
                    ssaa: shape.ssaa,
                    mode: exposure_index(options.exposure_mode),
                    direction_count: hull.direction_count,
                    plane_count: hull.plane_count,
                    falloff: options.exposure_falloff,
                    spread: options.exposure_spread,
                    corner: options.exposure_corner,
                })
                .to_vec(),
            )
        }
        MapKind::AmbientOcclusion => {
            let occlusions = accumulators
                .occlusions
                .ok_or("an ambient occlusion map was asked for without the occlusion pass having run")?;

            (
                shaders::RESOLVE_OCCLUSION,
                vec![&visibility.samples, &occlusions.buffer],
                bytemuck::bytes_of(&shape).to_vec(),
            )
        }
        MapKind::BentNormal => {
            let gathered = accumulators
                .bent
                .ok_or("a bent normal map was asked for without the occlusion pass having run")?;

            (
                shaders::RESOLVE_BENT,
                vec![
                    &visibility.samples,
                    &low.buffer,
                    &accumulators.projections.buffer,
                    &gathered.bent,
                ],
                bytemuck::bytes_of(&BentSettings {
                    width: shape.width,
                    height: shape.height,
                    ssaa: shape.ssaa,
                    flip_x: u32::from(convention.flip_x),
                    flip_y: u32::from(convention.flip_y),
                    flip_z: u32::from(convention.flip_z),
                    axis: axis_index(options.axis),
                    space: space_index(options.normal_space),
                    tangent: u32::from(options.bent_tangent_space),
                    transform: flatten(&options.object_normals_from_world),
                })
                .to_vec(),
            )
        }
        MapKind::MaterialId | MapKind::ObjectId => {
            let palettes = accumulators
                .palettes
                .ok_or("an ID map was asked for without the bake having built a palette")?;
            let (spirv, palette, entries) = match kind {
                MapKind::MaterialId => (
                    shaders::RESOLVE_MATERIAL_ID,
                    &palettes.materials,
                    palettes.material_count,
                ),
                _ => (shaders::RESOLVE_OBJECT_ID, &palettes.objects, palettes.object_count),
            };

            (
                spirv,
                vec![
                    &visibility.samples,
                    &accumulators.projections.buffer,
                    &accumulators.projections.surfaces,
                    palette,
                ],
                bytemuck::bytes_of(&IdSettings {
                    width: shape.width,
                    height: shape.height,
                    ssaa: shape.ssaa,
                    palette: entries,
                })
                .to_vec(),
            )
        }
        MapKind::Transfer => {
            let high = accumulators
                .high
                .ok_or("a transfer map was asked for without the high poly's attributes being uploaded")?;

            (
                shaders::RESOLVE_TRANSFER,
                vec![
                    &visibility.samples,
                    &accumulators.projections.buffer,
                    &accumulators.projections.surfaces,
                    &high.transfer,
                ],
                bytemuck::bytes_of(&shape).to_vec(),
            )
        }
        MapKind::RayOutcome => (
            shaders::RESOLVE_OUTCOME,
            vec![&visibility.samples, &accumulators.projections.surfaces],
            bytemuck::bytes_of(&shape).to_vec(),
        ),
        MapKind::Thickness => {
            let thicknesses = accumulators
                .thicknesses
                .ok_or("a thickness map was asked for without the inward gather having run")?;

            (
                shaders::RESOLVE_THICKNESS,
                vec![&visibility.samples, &thicknesses.buffer],
                bytemuck::bytes_of(&shape).to_vec(),
            )
        }
        // The three curvature maps are not resolved per tile: they are one measurement over the assembled
        // image, and `job.rs` fills them from `guide` once every tile is done. There is no catch-all arm
        // after this one, so a new `MapKind` is a compile error and not a bake that fails on the card.
        MapKind::Curvature | MapKind::Convexity | MapKind::Concavity => {
            return Err(format!(
                "{kind:?} is measured over the whole sheet rather than resolved per tile"
            ));
        }
    };

    let (mut pixels, flags) = collect(device, spirv, &sources, &push, tile, CHANNELS)?;
    let valid = flags.iter().map(|flag| *flag != 0).collect();

    if kind == MapKind::Derivative {
        for texel in pixels.as_chunks_mut::<CHANNELS>().0 {
            let slope = normal::slope_from_normal([texel[0], texel[1], texel[2]], options.derivative_scale);

            texel[..3].copy_from_slice(&slope);
        }
    }

    Ok(ResolvedTile { tile, pixels, valid })
}

// The curvature field, which gives the neighbourhood that every resolve above is too local to have. Six
// floats per texel, the world-space normal and hit position, read back directly and not encoded, because
// `curvature::measure` reads them and not an image does. It runs beside the map set and not inside it:
// one guide per tile, whatever the curvature maps ask for, and none if no curvature map is in the set.
//
// `charts` is the target's UV chart per low-poly triangle, offset into the set's own numbering. Only this resolve uses
// it, so it is an argument, and not another `Accumulators` field that every other map would carry and never read.
pub fn guide(
    device: &mut Device,
    visibility: &Visibility,
    accumulators: &Accumulators,
    charts: &Buffer,
) -> Result<GuideTile, String> {
    let tile = visibility.tile;
    let shape = TileSettings {
        width: tile.width,
        height: tile.height,
        ssaa: visibility.ssaa,
    };
    let sources = vec![&visibility.samples, &accumulators.projections.buffer, charts];
    let push = bytemuck::bytes_of(&shape).to_vec();
    let (values, flags) = collect(device, shaders::RESOLVE_GUIDE, &sources, &push, tile, GUIDE_FLOATS)?;

    // The shader writes the chart plus one, so that zero can still mean nothing resolved here: a texel with no chart
    // and a texel with no hit are the same texel. It sets the top bit where the island covers only part of the texel.
    let guides = values
        .as_chunks::<GUIDE_FLOATS>()
        .0
        .iter()
        .zip(&flags)
        .map(|(texel, flag)| Guide {
            normal: Vec3::new(texel[0], texel[1], texel[2]),
            position: Vec3::new(texel[3], texel[4], texel[5]),
            chart: (flag & !GUIDE_PARTIAL).saturating_sub(1),
        })
        .collect();
    let valid = flags.iter().map(|flag| *flag != 0).collect();
    let whole = flags
        .iter()
        .map(|flag| *flag != 0 && flag & GUIDE_PARTIAL == 0)
        .collect();

    Ok(GuideTile {
        tile,
        guides,
        valid,
        whole,
    })
}

// The scratch buffers, the readback and the dispatch, which every resolve above does identically, and
// which only differ from the guide's in how wide a texel is. `channels` is floats per texel, not colours.
//
// The second buffer comes back as the shader wrote it, and not as a validity mask. Every map
// writes zero or one there and converts it to a `bool` above. The guide writes a chart ID,
// because a texel with no chart is exactly a texel with no surface, so one number gives both.
fn collect(
    device: &mut Device,
    spirv: &[u8],
    sources: &[&Buffer],
    push: &[u8],
    tile: Tile,
    channels: usize,
) -> Result<(Vec<f32>, Vec<u32>), String> {
    let texels = u64::from(tile.width * tile.height);
    let value_bytes = texels * channels as u64 * size_of::<f32>() as u64;
    let valid_bytes = texels * size_of::<u32>() as u64;
    let mut scratch = device.storage(&[("resolve-pixels", value_bytes), ("resolve-valid", valid_bytes)])?;

    let readbacks = readback_pair(device, value_bytes, valid_bytes);
    let readbacks = match readbacks {
        Ok(readbacks) => readbacks,
        Err(error) => {
            for buffer in scratch {
                device.free(buffer);
            }

            return Err(error);
        }
    };

    let valid = scratch.pop().expect("two buffers were asked for");
    let pixels = scratch.pop().expect("two buffers were asked for");
    let (pixel_readback, valid_readback) = readbacks;

    let run = dispatch(
        device,
        spirv,
        sources,
        &pixels,
        &valid,
        &pixel_readback,
        &valid_readback,
        push,
        tile.width * tile.height,
    );

    let read = run.and_then(|()| {
        let mapped = pixel_readback
            .mapped()
            .ok_or("the pixel readback buffer is not host visible")?;
        let values: Vec<f32> = bytemuck::cast_slice(&mapped[..value_bytes as usize]).to_vec();

        let mapped = valid_readback
            .mapped()
            .ok_or("the validity readback buffer is not host visible")?;
        let flags: Vec<u32> = bytemuck::cast_slice(&mapped[..valid_bytes as usize]).to_vec();

        Ok((values, flags))
    });

    device.free(valid_readback);
    device.free(pixel_readback);
    device.free(valid);
    device.free(pixels);

    read
}

fn readback_pair(device: &mut Device, pixel_bytes: u64, valid_bytes: u64) -> Result<(Buffer, Buffer), String> {
    let pixels = device.buffer(
        "resolve-pixel-readback",
        pixel_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryLocation::GpuToCpu,
    )?;
    let valid = device.buffer(
        "resolve-valid-readback",
        valid_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryLocation::GpuToCpu,
    );

    match valid {
        Ok(valid) => Ok((pixels, valid)),
        Err(error) => {
            device.free(pixels);

            Err(error)
        }
    }
}

// Every resolve shader binds its own accumulators first and the two outputs last, so one dispatcher
// serves all of them: `sources` is the map's own list, and the pixels and validity buffers follow it.
#[allow(clippy::too_many_arguments)]
fn dispatch(
    device: &mut Device,
    spirv: &[u8],
    sources: &[&Buffer],
    pixels: &Buffer,
    valid: &Buffer,
    pixel_readback: &Buffer,
    valid_readback: &Buffer,
    push: &[u8],
    texels: u32,
) -> Result<(), String> {
    let bindings = vec![Binding::Storage; sources.len() + 2];
    let compute = Compute::new(device, spirv, &bindings, push.len() as u32)?;

    for (binding, buffer) in sources.iter().enumerate() {
        compute.bind_storage(device, binding as u32, buffer);
    }

    compute.bind_storage(device, sources.len() as u32, pixels);
    compute.bind_storage(device, sources.len() as u32 + 1, valid);

    let pixel_region = vk::BufferCopy::default().size(pixels.size);
    let valid_region = vk::BufferCopy::default().size(valid.size);
    let (pixel_source, pixel_target) = (pixels.buffer, pixel_readback.buffer);
    let (valid_source, valid_target) = (valid.buffer, valid_readback.buffer);

    let submitted = device.submit(|inner, command| {
        compute.dispatch(device, command, push, texels.div_ceil(WORKGROUP));

        let barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];

        // SAFETY: the command buffer is recording, and every buffer here outlives the submit.
        unsafe {
            inner.cmd_pipeline_barrier2(command, &vk::DependencyInfo::default().memory_barriers(&barriers));
            inner.cmd_copy_buffer(command, pixel_source, pixel_target, &[pixel_region]);
            inner.cmd_copy_buffer(command, valid_source, valid_target, &[valid_region]);
        }
    });

    compute.destroy(device);

    submitted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bake::exposure;
    use crate::gpu::reflect::{self, Reflection};

    // Each resolve shader, its push constant block, and how many buffers it
    // reads before the two it writes, as `resolve` and `guide` bind them.
    const SHADERS: [(&str, &[u8], usize, usize); 14] = [
        (
            "resolve_normal",
            shaders::RESOLVE_NORMAL,
            size_of::<NormalSettings>(),
            3,
        ),
        (
            "resolve_normal_object",
            shaders::RESOLVE_NORMAL_OBJECT,
            size_of::<NormalObjectSettings>(),
            2,
        ),
        (
            "resolve_wireframe",
            shaders::RESOLVE_WIREFRAME,
            size_of::<WireframeSettings>(),
            2,
        ),
        ("resolve_height", shaders::RESOLVE_HEIGHT, size_of::<TileSettings>(), 2),
        (
            "resolve_position",
            shaders::RESOLVE_POSITION,
            size_of::<PositionSettings>(),
            2,
        ),
        (
            "resolve_occlusion",
            shaders::RESOLVE_OCCLUSION,
            size_of::<TileSettings>(),
            2,
        ),
        ("resolve_bent", shaders::RESOLVE_BENT, size_of::<BentSettings>(), 4),
        (
            "resolve_material_id",
            shaders::RESOLVE_MATERIAL_ID,
            size_of::<IdSettings>(),
            4,
        ),
        (
            "resolve_object_id",
            shaders::RESOLVE_OBJECT_ID,
            size_of::<IdSettings>(),
            4,
        ),
        (
            "resolve_transfer",
            shaders::RESOLVE_TRANSFER,
            size_of::<TileSettings>(),
            4,
        ),
        (
            "resolve_thickness",
            shaders::RESOLVE_THICKNESS,
            size_of::<TileSettings>(),
            2,
        ),
        (
            "resolve_outcome",
            shaders::RESOLVE_OUTCOME,
            size_of::<TileSettings>(),
            2,
        ),
        ("resolve_guide", shaders::RESOLVE_GUIDE, size_of::<TileSettings>(), 3),
        (
            "resolve_exposure",
            shaders::RESOLVE_EXPOSURE,
            size_of::<ExposureSettings>(),
            5,
        ),
    ];

    #[test]
    fn every_resolve_shader_agrees_with_its_dispatch() {
        for (name, spirv, push_constant_bytes, sources) in SHADERS {
            let shader = Reflection::of(spirv);

            assert_eq!(shader.push_constant_bytes, push_constant_bytes, "{name}");
            assert_eq!(shader.bindings, vec![Binding::Storage; sources + 2], "{name}");
        }
    }

    #[test]
    fn the_resolve_shaders_constants_are_the_hosts() {
        assert_eq!(reflect::constant("shared/bake.slang", "CHANNELS"), CHANNELS as f64);
        assert_eq!(
            reflect::constant("shared/bake.slang", "AXIS_Y_UP"),
            f64::from(axis_index(AxisConvention::YUp))
        );
        assert_eq!(
            reflect::constant("shared/bake.slang", "SPACE_OBJECT"),
            f64::from(space_index(Space::Object))
        );
        assert_eq!(
            reflect::constant("resolve_exposure.slang", "EXPOSURE_DISTANCE"),
            f64::from(exposure_index(ExposureMode::Distance))
        );
        assert_eq!(
            reflect::constant("resolve_exposure.slang", "MINIMUM_REACH"),
            f64::from(exposure::MINIMUM_REACH)
        );
        assert_eq!(
            reflect::constant("resolve_guide.slang", "GUIDE_FLOATS"),
            GUIDE_FLOATS as f64
        );
        assert_eq!(
            reflect::constant("resolve_guide.slang", "PARTIAL"),
            f64::from(GUIDE_PARTIAL)
        );
    }
}
