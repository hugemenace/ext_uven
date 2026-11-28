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

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSArray;
use objc2_metal::{
    MTLAccelerationStructure, MTLAccelerationStructureCommandEncoder, MTLAccelerationStructureDescriptor,
    MTLAccelerationStructureGeometryDescriptor, MTLAccelerationStructureInstanceDescriptorType,
    MTLAccelerationStructureInstanceOptions, MTLAccelerationStructureTriangleGeometryDescriptor,
    MTLAccelerationStructureUserIDInstanceDescriptor, MTLAttributeFormat, MTLDevice, MTLIndexType,
    MTLInstanceAccelerationStructureDescriptor, MTLPackedFloat3, MTLPackedFloat4x3,
    MTLPrimitiveAccelerationStructureDescriptor,
};

use crate::gpu::metal::alloc::Buffer;
use crate::gpu::metal::device::Device;

// Each vertex is three `f32`s, matching `MTLAttributeFormat::Float3`.
const VERTEX_STRIDE: usize = size_of::<[f32; 3]>();

const TRIANGLE_STRIDE: usize = size_of::<[u32; 3]>();

pub(super) type Handle = Retained<ProtocolObject<dyn MTLAccelerationStructure>>;

// A bottom-level structure, which is how an instance refers to it. Metal takes the
// structures an instance structure is built over as an array, and not as addresses.
pub type Reference = Handle;

// A structure, and for a top-level one, the bottom-level structures its instances refer to. A dispatch that
// traces against a top-level structure must make each of those resident, so they are kept together. Metal frees
// each structure once nothing refers to it, so the bottom-level ones stay alive at least as long as this one.
pub struct Structure {
    pub(super) handle: Handle,
    pub(super) children: Vec<Handle>,
}

// SAFETY: a Metal object can be retained, released and used from any thread. `objc2-metal` does not mark
// `MTLAccelerationStructure` as `Send`, but the session cache that holds structures in a static is behind
// a mutex, and every use of a structure is a submit that waits for the GPU before the lock is released.
unsafe impl Send for Structure {}

impl Structure {
    pub fn reference(&self, _device: &Device) -> Reference {
        self.handle.clone()
    }

    pub fn bytes(&self) -> u64 {
        self.handle.size() as u64
    }

    pub fn destroy(self, _device: &mut Device) {
        drop(self);
    }
}

// One instance of one bottom-level structure. `custom_index` is the object index, which the
// shaders read as the user instance ID. `transform` is row-major 3×4, as in the Vulkan backend.
pub struct Instance {
    pub blas: Reference,
    pub custom_index: u32,
    pub transform: [f32; 12],
}

impl Instance {
    pub fn identity(blas: Reference, custom_index: u32) -> Instance {
        Instance {
            blas,
            custom_index,
            transform: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        }
    }
}

// One object's geometry, built and compacted. The geometry is released before the call returns, as
// in the Vulkan backend: objects are built one at a time so the peak is the largest single object.
pub fn build_blas(device: &mut Device, positions: &[u8], triangles: &[u8]) -> Result<Structure, String> {
    let vertex_count = positions.len() / VERTEX_STRIDE;
    let triangle_count = triangles.len() / TRIANGLE_STRIDE;

    if vertex_count == 0 || triangle_count == 0 {
        return Err("a bottom-level structure needs at least one triangle".to_string());
    }

    let vertices = device.upload("blas-positions", positions)?;
    let indices = device.upload("blas-indices", triangles)?;
    let descriptor = bottom_descriptor(Some(&vertices), Some(&indices), triangle_count);
    let built = build(device, "blas", &descriptor);

    drop(descriptor);
    device.free(indices);
    device.free(vertices);

    compact(device, built?)
}

// The most memory one `build_blas` holds at once, from Metal's own sizes, as in the Vulkan backend.
pub fn build_peak(device: &Device, vertex_count: usize, triangle_count: usize) -> u64 {
    if vertex_count == 0 || triangle_count == 0 {
        return 0;
    }

    // The buffers are not read by the size query, and only the triangle count decides the sizes.
    let descriptor = bottom_descriptor(None, None, triangle_count);
    let sizes = device.device.accelerationStructureSizesWithDescriptor(&descriptor);
    let geometry = (vertex_count * VERTEX_STRIDE + triangle_count * TRIANGLE_STRIDE) as u64;
    let structure = sizes.accelerationStructureSize as u64;
    let building = geometry + structure + sizes.buildScratchBufferSize as u64;

    building.max(2 * structure)
}

// All geometry is opaque, because no shader handles a candidate that the geometry did not declare non-opaque,
// as in the Vulkan backend. A shader can still treat a hit as non-opaque with `RAY_FLAG_FORCE_NON_OPAQUE`.
fn bottom_descriptor(
    vertices: Option<&Buffer>,
    indices: Option<&Buffer>,
    triangle_count: usize,
) -> Retained<MTLPrimitiveAccelerationStructureDescriptor> {
    let geometry = MTLAccelerationStructureTriangleGeometryDescriptor::descriptor();

    geometry.setVertexBuffer(vertices.map(|buffer| &*buffer.buffer));
    geometry.setVertexFormat(MTLAttributeFormat::Float3);
    geometry.setVertexStride(VERTEX_STRIDE);
    geometry.setIndexBuffer(indices.map(|buffer| &*buffer.buffer));
    geometry.setIndexType(MTLIndexType::UInt32);
    geometry.setTriangleCount(triangle_count);
    geometry.setOpaque(true);

    let descriptor = MTLPrimitiveAccelerationStructureDescriptor::descriptor();
    let geometries: Retained<NSArray<MTLAccelerationStructureGeometryDescriptor>> =
        NSArray::from_retained_slice(&[Retained::into_super(geometry)]);

    descriptor.setGeometryDescriptors(Some(&geometries));

    descriptor
}

// Builds the structure `descriptor` describes, with a scratch buffer that is freed before this returns.
fn build(device: &mut Device, name: &str, descriptor: &MTLAccelerationStructureDescriptor) -> Result<Handle, String> {
    let sizes = device.device.accelerationStructureSizesWithDescriptor(descriptor);
    let handle = structure(device, name, sizes.accelerationStructureSize)?;
    let scratch = device
        .storage(&[("scratch", sizes.buildScratchBufferSize as u64)])?
        .remove(0);

    let submitted = device.submit(|commands| {
        commands
            .structures()
            .buildAccelerationStructure_descriptor_scratchBuffer_scratchBufferOffset(
                &handle,
                descriptor,
                &scratch.buffer,
                0,
            );
    });

    device.free(scratch);
    submitted?;

    Ok(handle)
}

fn structure(device: &mut Device, name: &str, size: usize) -> Result<Handle, String> {
    device.device.newAccelerationStructureWithSize(size).ok_or_else(|| {
        device.note_out_of_memory();

        format!("{name} ({:.2} GB): out of memory", size as f64 / 1e9)
    })
}

// A built structure is sized for the worst case. Compacting copies it down to what it used, as in the Vulkan backend.
fn compact(device: &mut Device, built: Handle) -> Result<Structure, String> {
    let size = device.buffer(
        "compacted-size",
        size_of::<u32>() as u64,
        crate::gpu::metal::alloc::Usage::Readback,
    )?;

    device.submit(|commands| {
        commands
            .structures()
            .writeCompactedAccelerationStructureSize_toBuffer_offset(&built, &size.buffer, 0);
    })?;

    let bytes: u32 = bytemuck::pod_read_unaligned(&size.mapped().expect("a readback buffer is mapped")[..4]);

    device.free(size);

    let compacted = structure(device, "blas-compacted", bytes as usize)?;

    device.submit(|commands| {
        commands
            .structures()
            .copyAndCompactAccelerationStructure_toAccelerationStructure(&built, &compacted);
    })?;

    Ok(Structure {
        handle: compacted,
        children: Vec::new(),
    })
}

// Every instance refers to its bottom-level structure by its index in one array, so each structure appears in that
// array once, however many instances use it. The same function builds the global tier and each group's, as in Vulkan.
pub fn build_tlas(device: &mut Device, instances: &[Instance]) -> Result<Structure, String> {
    if instances.is_empty() {
        return Err("a top-level structure needs at least one instance".to_string());
    }

    let mut children: Vec<Handle> = Vec::new();
    let mut described = Vec::with_capacity(instances.len());

    for instance in instances {
        let index = match children
            .iter()
            .position(|held| Retained::as_ptr(held) == Retained::as_ptr(&instance.blas))
        {
            Some(index) => index,
            None => {
                children.push(instance.blas.clone());
                children.len() - 1
            }
        };

        described.push(MTLAccelerationStructureUserIDInstanceDescriptor {
            transformationMatrix: column_major(&instance.transform),
            options: MTLAccelerationStructureInstanceOptions::Opaque,
            mask: 0xff,
            intersectionFunctionTableOffset: 0,
            accelerationStructureIndex: index as u32,
            userID: instance.custom_index,
        });
    }

    // SAFETY: the descriptor is a `repr(C)` struct of floats and integers that
    // Metal reads as bytes, and the slice lives until the upload returns.
    let bytes = unsafe {
        std::slice::from_raw_parts(
            described.as_ptr().cast::<u8>(),
            std::mem::size_of_val(described.as_slice()),
        )
    };
    let uploaded = device.upload("tlas-instances", bytes)?;

    let descriptor = MTLInstanceAccelerationStructureDescriptor::descriptor();
    let structures = NSArray::from_retained_slice(&children);

    descriptor.setInstancedAccelerationStructures(Some(&structures));
    descriptor.setInstanceCount(instances.len());
    descriptor.setInstanceDescriptorBuffer(Some(&uploaded.buffer));
    descriptor.setInstanceDescriptorType(MTLAccelerationStructureInstanceDescriptorType::UserID);

    let built = build(device, "tlas", &descriptor);

    device.free(uploaded);

    Ok(Structure {
        handle: built?,
        children,
    })
}

// Metal's matrix is four columns of three, where the Vulkan instance takes three rows of four.
fn column_major(rows: &[f32; 12]) -> MTLPackedFloat4x3 {
    let column = |index: usize| MTLPackedFloat3 {
        x: rows[index],
        y: rows[4 + index],
        z: rows[8 + index],
    };

    MTLPackedFloat4x3 {
        columns: [column(0), column(1), column(2), column(3)],
    }
}
