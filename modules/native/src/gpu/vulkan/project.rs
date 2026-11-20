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

use std::sync::Arc;

use ash::vk;
use gpu_allocator::MemoryLocation;

use crate::bake::cage::Cage;
use crate::bake::input::{HIT_BEST_ALIGNED, HIT_CLOSEST, HIT_FRONT_FACING, HIT_MATCH_ID};
use crate::bake::paint::{self, PaintMap};
use crate::bake::select::{HitPolicy, HitSelection};
use crate::geom::mesh::BakeMesh;
use crate::gpu::alloc::Buffer;
use crate::gpu::device::Device;
use crate::gpu::shaders;
use crate::gpu::vulkan::accel::Structure;
use crate::gpu::vulkan::pipelines::{Binding, Compute};
use crate::gpu::vulkan::raster::Visibility;
use crate::gpu::vulkan::{MISS, WORKGROUP};
use crate::math::vec2::Vec2;
use crate::math::vec3::Vec3;
use crate::raster::texel::RasterSettings;

const PROJECT_BINDINGS: [Binding; 11] = [
    Binding::AccelerationStructure,
    Binding::Storage,
    Binding::Storage,
    Binding::Storage,
    Binding::Storage,
    Binding::Storage,
    Binding::Storage,
    Binding::Storage,
    Binding::Storage,
    Binding::Storage,
    Binding::Storage,
];

// The material of a mesh marshalled without materials, which never matches anything: the
// match-by-ID policy compares two of these, so two unknowns must not count as a match.
const NO_MATERIAL: i32 = -1;

// One corner of one low-poly triangle, expanded from Blender's vertex and
// corner domains, so the shader only indexes `triangle * 3 + corner`. 80 bytes.
//
// std430 puts a `float3` at a multiple of 16, so each one is followed by a scalar, named or
// not. `bitangent_sign` and `material` are the two scalars that hold data and are not padding.
//
// `geometric` and `material` are per triangle, but stored per corner. Both are the same for all three corners,
// so this repeats them, instead of binding two more buffers that the shader would index another way. `material`
// costs nothing, because `geometric` creates a trailing pad slot that would otherwise be declared and unused.
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct LowCorner {
    pub position: Vec3,
    pub padding_position: f32,
    pub normal: Vec3,
    pub padding_normal: f32,
    pub tangent: Vec3,
    pub bitangent_sign: f32,
    pub cast: Vec3,
    pub padding_cast: f32,
    // The skew target: the flat face normal a fully corrected ray is cast along. The other two normals
    // here are the shading normal, which is the encoding basis, and `cast`, which is the cage direction.
    pub geometric: Vec3,
    // Blender's material slot, numbered against the same table as the high-poly's, for
    // the match-by-ID policy. `NO_MATERIAL` on a mesh that was marshalled without one.
    pub material: i32,
}

// What one AA sample's ray found. 32 bytes, and each `float3` is
// followed by the scalar std430 would have padded it with anyway.
//
// `position` is here because the occlusion rays leave from the hit and not from the low-poly. Otherwise
// the occlusion shader would rebuild the same ray and trace it to the same point, which duplicates the
// ray construction, and keeping two copies of it in step is worth a few bytes per subtexel to avoid.
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct Projection {
    pub position: Vec3,
    pub distance: f32,
    pub normal: Vec3,
    // The height map's own value: the signed distance from the low-poly surface to the hit, along
    // the direction the ray was cast. The pass writes it because the resolve has neither the cage
    // offset nor the fallback's direction to rebuild it from, and std430 would pad the slot anyway.
    pub height: f32,
}

impl Projection {
    pub fn is_hit(&self) -> bool {
        self.distance < MISS
    }
}

// What the transfer, material ID, object ID and ray outcome maps need from the hit that `Projection` has no
// room for: which triangle of which object was hit, where on it, its material slot, and how the ray found it.
//
// 24 bytes. The buffer is one element on a bake that asks for none of those maps, because
// hundreds of megabytes per tile is not worth paying on every bake for a field most bakes
// never read. The descriptor is bound either way, as the neutral paint maps are.
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct HitSurface {
    pub bary: Vec2,
    pub material: i32,
    // `instanceCustomIndex`, numbered across the whole set by `job.rs` and not within the group.
    pub object: u32,
    pub triangle: u32,
    // One of the `OUTCOME_*` slots, for the ray outcome map, or `OUTCOMES` where the raster covered nothing.
    pub outcome: u32,
}

// The push constant block. It has only scalars, so it is the same bytes under any block layout rule. The tile fields
// are the same as `occlude.rs`'s and are read the same way: both painted maps are sampled at the subtexel's own UV,
// and only the tile gives that coordinate. `sheet_width` and `sheet_height` are the whole image and not the tile,
// because a UV is a fraction of the image, and `RasterSettings::subtexel_uv` is the host's copy of the arithmetic.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ProjectSettings {
    count: u32,
    tile_x: u32,
    tile_y: u32,
    // The tile, in output texels.
    width: u32,
    ssaa: u32,
    // The whole image, in output texels.
    sheet_width: u32,
    sheet_height: u32,
    // The two ends of the cage map's range, and how far past the surface the ray continues.
    // Both belong to the group and not to the image, which has one range per group.
    cage_minimum: f32,
    cage_maximum: f32,
    cage_inward: f32,
    cage_width: u32,
    cage_height: u32,
    skew_width: u32,
    skew_height: u32,
    // A hard limit on the traced length, separate from the cage. Zero is no limit.
    max_ray_distance: f32,
    // Whether a map that reads `HitSurface` is in the set, and so whether `surfaces`
    // is a real buffer or a single placeholder element that nothing writes.
    wants_surface: u32,
    policy: u32,
    // The cosine of `HitSelection::max_angle`, so the shader compares a dot product and does
    // not take an arc cosine per candidate. −1 accepts every hit, which is the default.
    max_hit_cosine: f32,
    cull_backfaces: u32,
}

// The low-poly on the card, which both this pass and the resolve read.
pub struct LowSurface {
    pub buffer: Buffer,
}

impl LowSurface {
    pub fn free(self, device: &mut Device) {
        device.free(self.buffer);
    }
}

// The high-poly's shading attributes: its packed normals, where each
// instance's triangles start in them, and each triangle's material.
pub struct HighAttributes {
    pub normals: Buffer,
    pub bases: Buffer,
    pub materials: Buffer,
    // The transfer map's source, as nine flat floats per triangle, in the same order and with
    // the same stride issue as `normals`. It is three floats in total on a bake with no transfer
    // map, since only that map reads it, and with the map it is the size of the normals.
    pub transfer: Buffer,
}

impl HighAttributes {
    pub fn free(self, device: &mut Device) {
        device.free(self.transfer);
        device.free(self.materials);
        device.free(self.bases);
        device.free(self.normals);
    }
}

// One instance of a group's top-level structure: which of the group's high-polys it is, and which of that
// mesh's triangles its structure holds, in their primitive order. `None` is every triangle in the mesh's order.
pub struct Placement {
    pub mesh: usize,
    pub triangles: Option<Arc<[u32]>>,
}

// Both painted maps on the card, at their own resolutions. They belong to the set and not to a group, because one
// UV layout has one of each, so this is opened once per bake and every group's tiles read it. A missing map becomes
// a single neutral texel and not an unbound descriptor: white has no effect in either map, so a one-texel white map
// gives exactly what a bake with no maps needs, which is the cage's maximum everywhere and no skew correction.
pub struct PaintSurfaces {
    pub cage: Buffer,
    pub cage_size: (u32, u32),
    pub skew: Buffer,
    pub skew_size: (u32, u32),
}

impl PaintSurfaces {
    pub fn open(
        device: &mut Device,
        cage: Option<&PaintMap>,
        skew: Option<&PaintMap>,
    ) -> Result<PaintSurfaces, String> {
        let (cage_buffer, cage_size) = surface(device, "cage-map", cage)?;
        let opened = surface(device, "skew-map", skew);
        let (skew_buffer, skew_size) = match opened {
            Ok(opened) => opened,
            Err(error) => {
                device.free(cage_buffer);

                return Err(error);
            }
        };

        Ok(PaintSurfaces {
            cage: cage_buffer,
            cage_size,
            skew: skew_buffer,
            skew_size,
        })
    }

    pub fn free(self, device: &mut Device) {
        device.free(self.skew);
        device.free(self.cage);
    }
}

fn surface(device: &mut Device, name: &str, map: Option<&PaintMap>) -> Result<(Buffer, (u32, u32)), String> {
    static NEUTRAL_TEXEL: [f32; 1] = [paint::NEUTRAL];

    let (values, size) = match map {
        Some(map) => (map.values.as_slice(), (map.width, map.height)),
        None => (NEUTRAL_TEXEL.as_slice(), (1, 1)),
    };
    let buffer = device.upload(name, bytemuck::cast_slice(values), vk::BufferUsageFlags::STORAGE_BUFFER)?;

    Ok((buffer, size))
}

// One tile's results, still on the card, where the resolve reads them.
pub struct Projections {
    pub buffer: Buffer,
    // The `HitSurface` part of the hit: one per AA sample if the
    // map set asked for it, and one element in total if it did not.
    pub surfaces: Buffer,
    pub count: u32,
}

impl Projections {
    pub fn free(self, device: &mut Device) {
        device.free(self.surfaces);
        device.free(self.buffer);
    }
}

// The report's four separate counts after a bake: a ray that hit the high-poly where it was aimed, one that hit
// it through a later fallback, one that took the nearest surface the fan could reach, and one that hit nothing.
// The shader adds to this and `read` reads it back once, so it belongs to the group and not to the tile. A
// group is also the widest scope a `uint` can count: a large image at high supersampling brings one group close
// to the limit, and a whole set would overflow. The host adds the counts into `usize` between groups.
pub struct RayCounts {
    pub buffer: Buffer,
}

// Hits, recovered, nearest and misses: the order the shader's
// `counts` buffer is indexed in, and the order `read` returns them.
pub const OUTCOMES: usize = 4;

impl RayCounts {
    // Uploaded and not only allocated, because Vulkan makes no promise about the
    // contents of new device memory, and the shader only ever adds to this counter.
    pub fn open(device: &mut Device) -> Result<RayCounts, String> {
        let buffer = device.upload(
            "projection-counts",
            bytemuck::cast_slice(&[0u32; OUTCOMES]),
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        )?;

        Ok(RayCounts { buffer })
    }

    // Hits, recovered, nearest and misses. Sixteen bytes read back from the card, once per group.
    pub fn read(&self, device: &mut Device) -> Result<[u32; OUTCOMES], String> {
        let bytes = size_of::<[u32; OUTCOMES]>() as u64;
        let readback = device.buffer(
            "projection-count-readback",
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuToCpu,
        )?;

        let source = self.buffer.buffer;
        let target = readback.buffer;
        let region = vk::BufferCopy::default().size(bytes);

        let copied = device.submit(|inner, command| {
            // SAFETY: the command buffer is recording and both buffers outlive the submit.
            unsafe { inner.cmd_copy_buffer(command, source, target, &[region]) };
        });

        let read = copied.and_then(|()| {
            let mapped = readback
                .mapped()
                .ok_or("the ray count readback buffer is not host visible")?;
            let counts: &[u32] = bytemuck::cast_slice(&mapped[..bytes as usize]);

            Ok(std::array::from_fn(|outcome| counts[outcome]))
        });

        device.free(readback);

        read
    }

    pub fn free(self, device: &mut Device) {
        device.free(self.buffer);
    }
}

// The low-poly's corners, expanded. `cast` is the averaged normal, which is the direction the
// ray leaves along. It falls back to the corner's own shading normal in exactly the same case
// as `BakeMesh::averaged_normal`, because on a mesh with no split normals the two are the same.
//
// `geometric` and `material` belong to the triangle and are written into all three of its corners: the skew blend
// needs the face normal at the sample, the match-by-ID policy needs the slot, and neither varies across a face.
pub fn upload_low(device: &mut Device, mesh: &BakeMesh) -> Result<LowSurface, String> {
    if mesh.triangle_loops.is_empty() || mesh.corner_normals.is_empty() {
        return Err("the low poly was marshalled without corner normals, so nothing can be cast from it".into());
    }

    let averaged = !mesh.vertex_averaged_normals.is_empty();
    let tangents = !mesh.corner_tangents.is_empty();
    let mut corners = Vec::with_capacity(mesh.triangle_vertices.len() * 3);

    for (triangle, vertices) in mesh.triangle_vertices.iter().enumerate() {
        let loops = mesh.triangle_loops[triangle];
        let geometric = mesh.geometric_normal(triangle);
        let material = mesh.triangle_material(triangle).unwrap_or(NO_MATERIAL);

        for corner in 0..3 {
            let vertex = vertices[corner] as usize;
            let loop_index = loops[corner] as usize;
            let normal = mesh.corner_normals[loop_index];

            corners.push(LowCorner {
                position: mesh.vertex_positions[vertex],
                normal,
                tangent: if tangents {
                    mesh.corner_tangents[loop_index]
                } else {
                    Vec3::ZERO
                },
                bitangent_sign: if tangents {
                    mesh.bitangent_signs[loop_index]
                } else {
                    1.0
                },
                cast: if averaged {
                    mesh.vertex_averaged_normals[vertex]
                } else {
                    normal
                },
                geometric,
                material,
                ..Default::default()
            });
        }
    }

    let buffer = device.upload(
        "low-corners",
        bytemuck::cast_slice(&corners),
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?;

    Ok(LowSurface { buffer })
}

// The high-poly's shading normals, nine floats per triangle, in the order of `placements`, which is
// `Residency::placements` for the instances given to `Residency::top_level`: a hit's instance slot indexes
// `bases`, and `bases + primitiveIndex` is the triangle. Nine flat floats and not three `Vec3`, because
// std430 gives a `float3` a stride of 16, and the padding alone would cost gigabytes on a dense asset.
pub fn upload_high(
    device: &mut Device,
    meshes: &[&BakeMesh],
    placements: &[Placement],
    wants_transfer: bool,
) -> Result<HighAttributes, String> {
    let mut values = Vec::new();
    let mut materials = Vec::new();
    let mut attributes = Vec::new();
    let mut bases = Vec::with_capacity(placements.len());
    let mut triangles = 0u32;

    for placement in placements {
        let mesh = meshes[placement.mesh];

        if mesh.corner_normals.is_empty() || mesh.triangle_loops.is_empty() {
            return Err("a high poly was marshalled without corner normals, so it has no surface to read".into());
        }

        let count = placement
            .triangles
            .as_ref()
            .map_or(mesh.triangle_count(), |order| order.len());

        bases.push(triangles);

        for position in 0..count {
            let triangle = placement
                .triangles
                .as_ref()
                .map_or(position, |order| order[position] as usize);

            for corner in &mesh.triangle_loops[triangle] {
                let normal = mesh.corner_normals[*corner as usize];

                values.extend_from_slice(&[normal.x, normal.y, normal.z]);
            }

            // One integer per triangle and not per corner, because the match-by-ID
            // policy compares slots, and Blender's material is a per-polygon attribute.
            materials.push(mesh.triangle_material(triangle).unwrap_or(NO_MATERIAL));

            // Flattened to the triangle's three corners here, and not uploaded as the marshalled array and an
            // index buffer, so the transfer reads it exactly as `high_normals` is read: one lookup, one stride
            // and no second indexing rule to keep in step. Alpha is dropped because the map writes RGB.
            if wants_transfer {
                for corner in 0..3 {
                    let value = attribute_corner(mesh, triangle, corner);

                    attributes.extend_from_slice(&value);
                }
            }
        }

        triangles += count as u32;
    }

    if attributes.is_empty() {
        attributes.extend_from_slice(&[0.0, 0.0, 0.0]);
    }

    let normals = device.upload(
        "high-normals",
        bytemuck::cast_slice(&values),
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?;
    let bases = match device.upload(
        "high-bases",
        bytemuck::cast_slice(&bases),
        vk::BufferUsageFlags::STORAGE_BUFFER,
    ) {
        Ok(bases) => bases,
        Err(error) => {
            device.free(normals);

            return Err(error);
        }
    };
    let materials = device.upload(
        "high-materials",
        bytemuck::cast_slice(&materials),
        vk::BufferUsageFlags::STORAGE_BUFFER,
    );
    let materials = match materials {
        Ok(materials) => materials,
        Err(error) => {
            device.free(bases);
            device.free(normals);

            return Err(error);
        }
    };
    let transfer = device.upload(
        "high-transfer",
        bytemuck::cast_slice(&attributes),
        vk::BufferUsageFlags::STORAGE_BUFFER,
    );
    let transfer = match transfer {
        Ok(transfer) => transfer,
        Err(error) => {
            device.free(materials);
            device.free(bases);
            device.free(normals);

            return Err(error);
        }
    };

    Ok(HighAttributes {
        normals,
        bases,
        materials,
        transfer,
    })
}

// One corner's marshalled attribute, as the three channels the map writes. A mesh
// without the attribute reads black, so in a group where only some of the high-polys
// have the attribute, those still bake, and the whole group is not refused.
fn attribute_corner(mesh: &BakeMesh, triangle: usize, corner: usize) -> [f32; 3] {
    if mesh.attribute.is_empty() {
        return [0.0, 0.0, 0.0];
    }

    let indices = if mesh.attribute_corners {
        mesh.triangle_loops[triangle]
    } else {
        mesh.triangle_vertices[triangle]
    };
    let value = mesh.attribute[indices[corner] as usize];

    [value[0], value[1], value[2]]
}

// What ray construction and hit selection need besides the buffers: the image that the
// subtexel UVs are a fraction of, the group's cage range and the set's hit policy.
pub struct RaySettings<'a> {
    pub grid: &'a RasterSettings,
    pub cage: &'a Cage,
    pub selection: &'a HitSelection,
    // Whether a map that reads `HitSurface` is in the set, which decides
    // whether the second output is a real buffer or a placeholder.
    pub wants_surface: bool,
    // A hard limit on the traced length, separate from the cage. Zero is no limit.
    // It is for chainmail, where a large cage would let rays reach through a hole.
    pub max_ray_distance: f32,
}

// Builds and traces one tile's rays on the card. `counts` is the
// group's running count of the four outcomes, which this tile adds to.
#[allow(clippy::too_many_arguments)]
pub fn project(
    device: &mut Device,
    scene: &Structure,
    low: &LowSurface,
    high: &HighAttributes,
    painted: &PaintSurfaces,
    visibility: &Visibility,
    counts: &RayCounts,
    settings: &RaySettings,
) -> Result<Projections, String> {
    let count = visibility.subtexels();
    let surface_bytes = match settings.wants_surface {
        true => u64::from(count) * size_of::<HitSurface>() as u64,
        false => size_of::<HitSurface>() as u64,
    };
    let mut scratch = device.storage(&[
        ("projections", u64::from(count) * size_of::<Projection>() as u64),
        ("hit-surfaces", surface_bytes),
    ])?;
    let surfaces = scratch.pop().expect("two buffers were asked for");
    let buffer = scratch.pop().expect("two buffers were asked for");

    let (cage_minimum, cage_maximum) = settings.cage.range();
    let push = ProjectSettings {
        count,
        tile_x: visibility.tile.x,
        tile_y: visibility.tile.y,
        width: visibility.tile.width,
        ssaa: visibility.ssaa,
        sheet_width: settings.grid.width,
        sheet_height: settings.grid.height,
        cage_minimum,
        cage_maximum,
        cage_inward: settings.cage.inward,
        cage_width: painted.cage_size.0,
        cage_height: painted.cage_size.1,
        skew_width: painted.skew_size.0,
        skew_height: painted.skew_size.1,
        max_ray_distance: settings.max_ray_distance.max(0.0),
        wants_surface: u32::from(settings.wants_surface),
        policy: policy_index(settings.selection.policy),
        max_hit_cosine: settings.selection.max_angle.cos(),
        cull_backfaces: u32::from(settings.selection.cull_backfaces),
    };

    match dispatch(
        device, scene, low, high, painted, visibility, &buffer, &surfaces, counts, push,
    ) {
        Ok(()) => Ok(Projections {
            buffer,
            surfaces,
            count,
        }),
        Err(error) => {
            device.free(surfaces);
            device.free(buffer);

            Err(error)
        }
    }
}

// The shader's own numbering, which matches `input.rs`'s `HIT_*` constants and
// Blender's `HIT_POLICY_VALUES`. It is written out and not cast, because the enum's
// declaration order is not a contract, and the numbering passed from Python is.
fn policy_index(policy: HitPolicy) -> u32 {
    match policy {
        HitPolicy::Closest => u32::from(HIT_CLOSEST),
        HitPolicy::FrontFacing => u32::from(HIT_FRONT_FACING),
        HitPolicy::BestAligned => u32::from(HIT_BEST_ALIGNED),
        HitPolicy::MatchId => u32::from(HIT_MATCH_ID),
    }
}

// The results as the host sees them. For tests only, because the resolve reads them on the card.
pub fn read_back(device: &mut Device, projections: &Projections) -> Result<Vec<Projection>, String> {
    let bytes = u64::from(projections.count) * size_of::<Projection>() as u64;
    let readback = device.buffer(
        "projection-readback",
        bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        MemoryLocation::GpuToCpu,
    )?;

    let source = projections.buffer.buffer;
    let target = readback.buffer;
    let region = vk::BufferCopy::default().size(bytes);

    let copied = device.submit(|inner, command| {
        // SAFETY: the command buffer is recording and both buffers outlive the submit.
        unsafe { inner.cmd_copy_buffer(command, source, target, &[region]) };
    });

    let read = copied.and_then(|()| {
        let mapped = readback
            .mapped()
            .ok_or("the projection readback buffer is not host visible")?;
        let answers: &[Projection] = bytemuck::cast_slice(&mapped[..bytes as usize]);

        Ok(answers.to_vec())
    });

    device.free(readback);

    read
}

#[allow(clippy::too_many_arguments)]
fn dispatch(
    device: &mut Device,
    scene: &Structure,
    low: &LowSurface,
    high: &HighAttributes,
    painted: &PaintSurfaces,
    visibility: &Visibility,
    projections: &Buffer,
    surfaces: &Buffer,
    counts: &RayCounts,
    settings: ProjectSettings,
) -> Result<(), String> {
    let compute = Compute::new(
        device,
        shaders::PROJECT,
        &PROJECT_BINDINGS,
        size_of::<ProjectSettings>() as u32,
    )?;

    compute.bind_structure(device, 0, scene.handle);
    compute.bind_storage(device, 1, &visibility.samples);
    compute.bind_storage(device, 2, &low.buffer);
    compute.bind_storage(device, 3, &high.normals);
    compute.bind_storage(device, 4, &high.bases);
    compute.bind_storage(device, 5, projections);
    compute.bind_storage(device, 6, &counts.buffer);
    compute.bind_storage(device, 7, &painted.cage);
    compute.bind_storage(device, 8, &painted.skew);
    compute.bind_storage(device, 9, &high.materials);
    compute.bind_storage(device, 10, surfaces);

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
    fn the_projection_shader_agrees_with_its_pipeline() {
        let shader = Reflection::of(shaders::PROJECT);

        assert_eq!(shader.push_constant_bytes, size_of::<ProjectSettings>());
        assert_eq!(shader.bindings, PROJECT_BINDINGS);
        assert_eq!(reflect::constant("shared/bake.slang", "OUTCOMES"), OUTCOMES as f64);
        assert_eq!(
            reflect::constant("project.slang", "NO_MATERIAL"),
            f64::from(NO_MATERIAL)
        );

        for (name, policy) in [
            ("POLICY_CLOSEST", HitPolicy::Closest),
            ("POLICY_FRONT_FACING", HitPolicy::FrontFacing),
            ("POLICY_BEST_ALIGNED", HitPolicy::BestAligned),
            ("POLICY_MATCH_ID", HitPolicy::MatchId),
        ] {
            assert_eq!(
                reflect::constant("project.slang", name),
                f64::from(policy_index(policy)),
                "{name}"
            );
        }
    }

    // The numbers come from the compiler: `spirv-dis src/shaders/project.spv | grep MemberDecorate`. `Projection`
    // is declared once, in `shared/bake.slang`, and every shader that reads it imports that declaration.
    #[test]
    fn the_corner_and_projection_layouts_are_what_the_shaders_declare() {
        assert_eq!(size_of::<LowCorner>(), 80);

        assert_eq!(std::mem::offset_of!(LowCorner, position), 0);
        assert_eq!(std::mem::offset_of!(LowCorner, padding_position), 12);
        assert_eq!(std::mem::offset_of!(LowCorner, normal), 16);
        assert_eq!(std::mem::offset_of!(LowCorner, padding_normal), 28);
        assert_eq!(std::mem::offset_of!(LowCorner, tangent), 32);
        assert_eq!(std::mem::offset_of!(LowCorner, bitangent_sign), 44);
        assert_eq!(std::mem::offset_of!(LowCorner, cast), 48);
        assert_eq!(std::mem::offset_of!(LowCorner, padding_cast), 60);
        assert_eq!(std::mem::offset_of!(LowCorner, geometric), 64);
        assert_eq!(std::mem::offset_of!(LowCorner, material), 76);

        assert_eq!(size_of::<Projection>(), 32);

        assert_eq!(std::mem::offset_of!(Projection, position), 0);
        assert_eq!(std::mem::offset_of!(Projection, distance), 12);
        assert_eq!(std::mem::offset_of!(Projection, normal), 16);
        assert_eq!(std::mem::offset_of!(Projection, height), 28);

        assert_eq!(size_of::<HitSurface>(), 24);

        assert_eq!(std::mem::offset_of!(HitSurface, bary), 0);
        assert_eq!(std::mem::offset_of!(HitSurface, material), 8);
        assert_eq!(std::mem::offset_of!(HitSurface, object), 12);
        assert_eq!(std::mem::offset_of!(HitSurface, triangle), 16);
        assert_eq!(std::mem::offset_of!(HitSurface, outcome), 20);

        // It has only scalars, so it is the same under any block layout rule, but the shader
        // declares nineteen fields and so does this struct, and that is what can drift.
        assert_eq!(size_of::<ProjectSettings>(), 76);
    }

    // The shader switches on these, and `input.rs` converts Blender's integers into the enum they come
    // back out of. A change of numbering on either side would bake with another policy and no error.
    #[test]
    fn the_policy_numbering_is_the_boundarys() {
        assert_eq!(
            policy_index(HitPolicy::Closest),
            u32::from(crate::bake::input::HIT_CLOSEST)
        );
        assert_eq!(
            policy_index(HitPolicy::FrontFacing),
            u32::from(crate::bake::input::HIT_FRONT_FACING)
        );
        assert_eq!(
            policy_index(HitPolicy::BestAligned),
            u32::from(crate::bake::input::HIT_BEST_ALIGNED)
        );
        assert_eq!(
            policy_index(HitPolicy::MatchId),
            u32::from(crate::bake::input::HIT_MATCH_ID)
        );
    }
}
