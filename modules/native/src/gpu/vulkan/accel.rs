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

use ash::vk;
use gpu_allocator::MemoryLocation;

use crate::gpu::vulkan::alloc::Buffer;
use crate::gpu::vulkan::device::Device;

// Build input. The geometry a structure is built from is dropped
// afterwards, because traversal reads the structure and never the vertices.
const BUILD_INPUT: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
);

// Each vertex is three `f32`s, matching `R32G32B32_SFLOAT`.
const VERTEX_STRIDE: usize = size_of::<[f32; 3]>();

const TRIANGLE_STRIDE: usize = size_of::<[u32; 3]>();

// The structure is built once and traced billions of times, which is the case
// `PREFER_FAST_TRACE` is for. `ALLOW_COMPACTION` costs a fraction of the build and
// roughly halves the structure's size, which decides whether it fits on the card.
const BOTTOM_FLAGS: vk::BuildAccelerationStructureFlagsKHR = vk::BuildAccelerationStructureFlagsKHR::from_raw(
    vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE.as_raw()
        | vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION.as_raw(),
);

// A bottom-level structure's device address, which is how an instance refers to it.
pub type Reference = vk::DeviceAddress;

// A structure and the buffer it lives in. Compaction makes a second structure and gives
// the first back, so the two are kept together, and only `destroy` separates them.
pub struct Structure {
    pub handle: vk::AccelerationStructureKHR,
    pub buffer: Buffer,
}

impl Structure {
    fn create(
        device: &mut Device,
        name: &str,
        size: u64,
        kind: vk::AccelerationStructureTypeKHR,
    ) -> Result<Structure, String> {
        let buffer = device.buffer_with(
            name,
            size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            MemoryLocation::GpuOnly,
        )?;

        let info = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buffer.buffer)
            .size(size)
            .ty(kind);

        // SAFETY: the buffer outlives the structure, which is destroyed by `destroy` before it.
        let handle = unsafe { device.acceleration.create_acceleration_structure(&info, None) };

        match handle {
            Ok(handle) => Ok(Structure { handle, buffer }),
            Err(error) => {
                device.free(buffer);

                Err(format!("{name}: {}", device.noted(error)))
            }
        }
    }

    // What an `Instance` refers to the structure by.
    pub fn reference(&self, device: &Device) -> Reference {
        let info = vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(self.handle);

        // SAFETY: the structure is this device's own and outlives the call.
        unsafe { device.acceleration.get_acceleration_structure_device_address(&info) }
    }

    // The bytes the structure itself holds, which is not what the card reports: the driver keeps
    // a working set beside it, and on a dense asset the difference can be hundreds of megabytes.
    pub fn bytes(&self) -> u64 {
        self.buffer.size
    }

    pub fn destroy(self, device: &mut Device) {
        // SAFETY: the caller must make sure no work in flight still uses the structure.
        // Every call site waits for the submit that used it to complete first.
        unsafe { device.acceleration.destroy_acceleration_structure(self.handle, None) };
        device.free(self.buffer);
    }
}

// One object's geometry, built and compacted, with everything it was built from released before the call returns. That
// release is the purpose: objects are built one at a time and not in a batch, so the peak is the largest single object
// plus everything already compacted. Building them all in one command buffer would keep every object's geometry, built
// structure and compacted copy resident at once, which does not fit for a dense asset. Build speed is not the limit.
//
// `positions` and `triangles` are the marshalled mesh's own buffers, cast and not copied.
pub fn build_blas(device: &mut Device, positions: &[u8], triangles: &[u8]) -> Result<Structure, String> {
    let vertex_count = positions.len() / VERTEX_STRIDE;
    let triangle_count = triangles.len() / TRIANGLE_STRIDE;

    if vertex_count == 0 || triangle_count == 0 {
        return Err("a bottom-level structure needs at least one triangle".to_string());
    }

    let vertices = device.upload_with("blas-positions", positions, BUILD_INPUT)?;
    let indices = match device.upload_with("blas-indices", triangles, BUILD_INPUT) {
        Ok(indices) => indices,
        Err(error) => {
            device.free(vertices);

            return Err(error);
        }
    };

    let built = build_one(device, &vertices, &indices, vertex_count as u32, triangle_count as u32);

    // Freed before compaction and not after: the uncompacted structure and its copy are both resident during
    // the compacting submit, and the geometry does not need to be on the card as well while that happens.
    device.free(indices);
    device.free(vertices);

    compact(device, built?)
}

// The most memory one `build_blas` holds at once, from the driver's own sizes, which differ by vendor by more than an
// estimate could allow for. The build holds the geometry, the structure and its scratch together, and compaction then
// holds the structure and its copy, which is never the larger of the two, so twice the structure bounds that step.
pub fn build_peak(device: &Device, vertex_count: usize, triangle_count: usize) -> u64 {
    if vertex_count == 0 || triangle_count == 0 {
        return 0;
    }

    // The addresses are ignored by the size query, and only the counts and the flags decide the sizes.
    let geometries = [bottom_geometry(0, 0, vertex_count as u32)];
    let sizes = bottom_sizes(device, &geometries, triangle_count as u32);
    let geometry = (vertex_count * VERTEX_STRIDE + triangle_count * TRIANGLE_STRIDE) as u64;
    let building = geometry + sizes.acceleration_structure_size + sizes.build_scratch_size + device.scratch_alignment;

    building.max(2 * sizes.acceleration_structure_size)
}

fn bottom_geometry(
    vertices: vk::DeviceAddress,
    indices: vk::DeviceAddress,
    vertex_count: u32,
) -> vk::AccelerationStructureGeometryKHR<'static> {
    let data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vk::Format::R32G32B32_SFLOAT)
        .vertex_data(vk::DeviceOrHostAddressConstKHR {
            device_address: vertices,
        })
        .vertex_stride(VERTEX_STRIDE as u64)
        .max_vertex(vertex_count - 1)
        .index_type(vk::IndexType::UINT32)
        .index_data(vk::DeviceOrHostAddressConstKHR {
            device_address: indices,
        });

    vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: data })
        // Required, and not a hint: an any-hit invocation that the shader does not provide would
        // leave the traversal with nothing to commit, which gives a very fast and completely
        // wrong result. All geometry is opaque, and alpha-tested high-polys are not supported.
        .flags(vk::GeometryFlagsKHR::OPAQUE)
}

fn bottom_build<'a>(
    geometries: &'a [vk::AccelerationStructureGeometryKHR<'a>],
) -> vk::AccelerationStructureBuildGeometryInfoKHR<'a> {
    vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
        .flags(BOTTOM_FLAGS)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(geometries)
}

fn bottom_sizes(
    device: &Device,
    geometries: &[vk::AccelerationStructureGeometryKHR<'_>],
    triangle_count: u32,
) -> vk::AccelerationStructureBuildSizesInfoKHR<'static> {
    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();

    // SAFETY: the build info and its geometry outlive the call.
    unsafe {
        device.acceleration.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &bottom_build(geometries),
            &[triangle_count],
            &mut sizes,
        );
    }

    sizes
}

fn build_one(
    device: &mut Device,
    vertices: &Buffer,
    indices: &Buffer,
    vertex_count: u32,
    triangle_count: u32,
) -> Result<Structure, String> {
    let geometries = [bottom_geometry(vertices.address, indices.address, vertex_count)];
    let mut build = bottom_build(&geometries);
    let sizes = bottom_sizes(device, &geometries, triangle_count);

    let blas = Structure::create(
        device,
        "blas",
        sizes.acceleration_structure_size,
        vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
    )?;
    let (scratch_buffer, scratch_address) = match scratch(device, sizes.build_scratch_size) {
        Ok(scratch) => scratch,
        Err(error) => {
            blas.destroy(device);

            return Err(error);
        }
    };

    build = build
        .dst_acceleration_structure(blas.handle)
        .scratch_data(vk::DeviceOrHostAddressKHR {
            device_address: scratch_address,
        });

    let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(triangle_count)];
    let acceleration = device.acceleration.clone();
    let submitted = device.submit(|commands| {
        // SAFETY: the command buffer is recording, and every buffer referenced outlives the submit.
        unsafe { acceleration.cmd_build_acceleration_structures(commands.command, &[build], &[&range]) };
    });

    device.free(scratch_buffer);

    match submitted {
        Ok(()) => Ok(blas),
        Err(error) => {
            blas.destroy(device);

            Err(error)
        }
    }
}

// A built structure is sized for the worst case the builder might have needed. Compacting
// copies it down to what it used and gives the original back. This is required and not an
// optimisation, because uncompacted structures do not fit beside a Blender session.
fn compact(device: &mut Device, blas: Structure) -> Result<Structure, String> {
    let info = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR)
        .query_count(1);

    // SAFETY: the pool is created, read and destroyed inside this function.
    let pool = unsafe { device.device.create_query_pool(&info, None) };
    let pool = match pool {
        Ok(pool) => pool,
        Err(error) => {
            blas.destroy(device);

            return Err(format!("compacted-size query pool: {error}"));
        }
    };

    let acceleration = device.acceleration.clone();
    let handle = blas.handle;

    // The build was already submitted and waited on, so the size query needs no
    // barrier of its own: the structure is finished before this command buffer starts.
    let queried = device.submit(|commands| {
        // SAFETY: the command buffer is recording and the pool outlives the submit.
        unsafe {
            commands.device.cmd_reset_query_pool(commands.command, pool, 0, 1);
            acceleration.cmd_write_acceleration_structures_properties(
                commands.command,
                &[handle],
                vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                pool,
                0,
            );
        }
    });

    let mut sizes = [0u64];
    let read = queried.and_then(|()| {
        // SAFETY: the pool holds exactly the one result written above.
        unsafe {
            device
                .device
                .get_query_pool_results(
                    pool,
                    0,
                    &mut sizes,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
                .map_err(|error| format!("compacted size: {error}"))
        }
    });

    // SAFETY: the query results have been read and no work references the pool.
    unsafe { device.device.destroy_query_pool(pool, None) };

    if let Err(error) = read {
        blas.destroy(device);

        return Err(error);
    }

    let compacted = match Structure::create(
        device,
        "blas-compacted",
        sizes[0],
        vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL,
    ) {
        Ok(compacted) => compacted,
        Err(error) => {
            blas.destroy(device);

            return Err(error);
        }
    };

    let copy = vk::CopyAccelerationStructureInfoKHR::default()
        .src(blas.handle)
        .dst(compacted.handle)
        .mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
    let copied = device.submit(|commands| {
        // SAFETY: both structures outlive the submit, which is waited on until it completes.
        unsafe { acceleration.cmd_copy_acceleration_structure(commands.command, &copy) };
    });

    blas.destroy(device);

    match copied {
        Ok(()) => Ok(compacted),
        Err(error) => {
            compacted.destroy(device);

            Err(error)
        }
    }
}

// One instance of one bottom-level structure. `custom_index` is the object index, in 24 bits. The object
// and group ID maps read it, and it indexes the shading attribute buffer together with `primitiveIndex`.
pub struct Instance {
    pub blas: Reference,
    pub custom_index: u32,
    // Row-major 3×4, the layout Vulkan takes. The identity where the marshalled
    // mesh is already in the rays' space, which the bake's own transform makes it.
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

// The same function builds both kinds: one global structure over every occluder for the occlusion pass, and
// one for each group over its high-polys for projection and transfer. There is a structure per group and not
// an 8-bit `cullMask`, because cull masks allow at most eight groups, while instances are references to
// bottom-level structures that are already built, and a rebuild over a few hundred of them takes microseconds.
pub fn build_tlas(device: &mut Device, instances: &[Instance]) -> Result<Structure, String> {
    if instances.is_empty() {
        return Err("a top-level structure needs at least one instance".to_string());
    }

    let described: Vec<vk::AccelerationStructureInstanceKHR> = instances
        .iter()
        .map(|instance| vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR {
                matrix: instance.transform,
            },
            instance_custom_index_and_mask: vk::Packed24_8::new(instance.custom_index, 0xff),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, 0),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                device_handle: instance.blas,
            },
        })
        .collect();

    // SAFETY: `AccelerationStructureInstanceKHR` is a `repr(C)` POD that the
    // driver reads as bytes, and the slice lives until the upload returns.
    let bytes = unsafe {
        std::slice::from_raw_parts(
            described.as_ptr().cast::<u8>(),
            std::mem::size_of_val(described.as_slice()),
        )
    };

    let uploaded = device.upload_with("tlas-instances", bytes, BUILD_INPUT)?;
    let built = build_top(device, &uploaded, described.len() as u32);

    // The instance buffer is build input like any other, and traversal does not read it.
    device.free(uploaded);

    built
}

fn build_top(device: &mut Device, instances: &Buffer, count: u32) -> Result<Structure, String> {
    let data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
        .array_of_pointers(false)
        .data(vk::DeviceOrHostAddressConstKHR {
            device_address: instances.address,
        });

    let geometries = [vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { instances: data })
        .flags(vk::GeometryFlagsKHR::OPAQUE)];

    // No `ALLOW_COMPACTION`: a top-level structure over a few hundred instances is
    // a few kilobytes, and the compaction round trip would cost more than it saves.
    let mut build = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
        .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geometries);

    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();

    // SAFETY: the build info and its geometry outlive the call.
    unsafe {
        device.acceleration.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &build,
            &[count],
            &mut sizes,
        );
    }

    let tlas = Structure::create(
        device,
        "tlas",
        sizes.acceleration_structure_size,
        vk::AccelerationStructureTypeKHR::TOP_LEVEL,
    )?;
    let (scratch_buffer, scratch_address) = match scratch(device, sizes.build_scratch_size) {
        Ok(scratch) => scratch,
        Err(error) => {
            tlas.destroy(device);

            return Err(error);
        }
    };

    build = build
        .dst_acceleration_structure(tlas.handle)
        .scratch_data(vk::DeviceOrHostAddressKHR {
            device_address: scratch_address,
        });

    let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
    let acceleration = device.acceleration.clone();
    let submitted = device.submit(|commands| {
        // SAFETY: the command buffer is recording, and every buffer referenced outlives the submit.
        unsafe { acceleration.cmd_build_acceleration_structures(commands.command, &[build], &[&range]) };
    });

    device.free(scratch_buffer);

    match submitted {
        Ok(()) => Ok(tlas),
        Err(error) => {
            tlas.destroy(device);

            Err(error)
        }
    }
}

// The scratch address has its own alignment, which is not the alignment the allocator
// returns. Over-allocating by it and rounding up is what the specification's own sample does.
fn scratch(device: &mut Device, size: u64) -> Result<(Buffer, vk::DeviceAddress), String> {
    let alignment = device.scratch_alignment.max(1);
    let buffer = device.buffer_with(
        "scratch",
        size + alignment,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        MemoryLocation::GpuOnly,
    )?;
    let address = buffer.address.next_multiple_of(alignment);

    Ok((buffer, address))
}
