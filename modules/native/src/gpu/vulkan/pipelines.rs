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

use crate::gpu::shaders::Shader;
use crate::gpu::vulkan::accel::Structure;
use crate::gpu::vulkan::alloc::Buffer;
use crate::gpu::vulkan::device::Device;

// What a binding points at. Only the two kinds the engine uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    Storage,
    AccelerationStructure,
}

pub struct Compute {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub descriptors: vk::DescriptorSet,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
}

impl Compute {
    // `spirv` is a `.spv` embedded with `include_bytes!`, so the shipped module never runs a shader
    // compiler. The per-dispatch block is a push constant and not a uniform buffer, because it is a
    // few dozen bytes rewritten between dispatches, and that is one fewer binding to get wrong.
    pub fn new(
        device: &Device,
        shader: Shader,
        bindings: &[Binding],
        push_constant_bytes: u32,
    ) -> Result<Compute, String> {
        let plumbing = describe(device, bindings, push_constant_bytes, vk::ShaderStageFlags::COMPUTE)?;

        // SAFETY: every handle is stored in the returned `Compute`, which
        // destroys all of them, or destroyed before an error is returned.
        unsafe {
            let module = module(device, shader.spirv)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");

            let pipeline = device
                .device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(plumbing.layout)],
                    None,
                )
                .map_err(|(_, error)| format!("compute pipeline: {error}"))?[0];

            device.device.destroy_shader_module(module, None);

            Ok(Compute {
                pipeline,
                layout: plumbing.layout,
                descriptors: plumbing.descriptors,
                set_layout: plumbing.set_layout,
                pool: plumbing.pool,
            })
        }
    }

    pub fn bind_storage(&self, device: &Device, binding: u32, buffer: &Buffer) {
        write_storage(device, self.descriptors, binding, buffer);
    }

    pub fn bind_structure(&self, device: &Device, binding: u32, structure: &Structure) {
        let structures = [structure.handle];
        let mut extension =
            vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&structures);
        let mut write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptors)
            .dst_binding(binding)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .push_next(&mut extension);

        // `push_next` does not set `descriptor_count`, and a write of zero descriptors binds
        // nothing, which traverses nothing and returns a buffer of misses very quickly.
        write.descriptor_count = 1;

        // SAFETY: as above.
        unsafe { device.device.update_descriptor_sets(&[write], &[]) };
    }

    pub fn destroy(self, device: &Device) {
        // SAFETY: the caller must make sure no work in flight still uses the pipeline,
        // which every call site does by waiting for the device to be idle first.
        unsafe {
            device.device.destroy_pipeline(self.pipeline, None);
            device.device.destroy_pipeline_layout(self.layout, None);
            device.device.destroy_descriptor_pool(self.pool, None);
            device.device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

// The visibility pass, and the only graphics pipeline in the engine, because it needs the hardware rasteriser.
// It renders to no attachment at all, because a visibility sample is a triangle index, a barycentric and a
// coverage, and not a colour. So the fragment shader writes storage buffers directly, and the pipeline declares
// no colour attachments. `fragmentStoresAndAtomics` and dynamic rendering are enabled for this: with a render
// pass object, the framebuffer would need to name attachments that do not exist. The viewport and scissor are
// dynamic, so one pipeline serves every tile, including the partial ones at the right and bottom edges.
pub struct Graphics {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub descriptors: vk::DescriptorSet,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
}

impl Graphics {
    // Both stages use the same descriptor set and the same push constants. The vertex shader
    // reads its triangle from a storage buffer by `SV_VertexID` and not through vertex input,
    // so this runs with no vertex buffer, no index buffer and no attribute description.
    pub fn new(
        device: &Device,
        vertex: Shader,
        fragment: Shader,
        bindings: &[Binding],
        push_constant_bytes: u32,
    ) -> Result<Graphics, String> {
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let plumbing = describe(device, bindings, push_constant_bytes, stages)?;

        // SAFETY: every handle is stored in the returned `Graphics`, which destroys all of them.
        unsafe {
            let vertex_module = module(device, vertex.spirv)?;
            let fragment_module = module(device, fragment.spirv)?;

            let stage_infos = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vertex_module)
                    .name(c"main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(fragment_module)
                    .name(c"main"),
            ];

            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly =
                vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = vk::PipelineViewportStateCreateInfo::default()
                .viewport_count(1)
                .scissor_count(1);

            // `OVERESTIMATE` is the reason this is a graphics pipeline: it produces a fragment for every subtexel the
            // triangle touches, and not only those whose centre it covers, which reaches the border texels the raster
            // must cover. The extra overestimation stays at zero, because a driver may be more generous than requested,
            // which costs nothing here: a fragment whose exact clipped area is zero is discarded and not written.
            let mut conservative = vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
                .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE)
                .extra_primitive_overestimation_size(0.0);

            // No culling. A UV island can be mirrored, which makes a clockwise triangle
            // in UV space, and `coverage::unit_square_overlap` rewinds it and does not
            // reject it, so culling here would leave a hole the raster exists to fill.
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0)
                .push_next(&mut conservative);

            let multisample =
                vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let blend = vk::PipelineColorBlendStateCreateInfo::default();
            let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
            let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

            // No colour attachments, and no depth or stencil format. This must agree with the
            // `RenderingInfo` the draw begins with, and both say the same thing: nothing is attached.
            let mut rendering = vk::PipelineRenderingCreateInfo::default();

            let pipeline = device
                .device
                .create_graphics_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::GraphicsPipelineCreateInfo::default()
                        .stages(&stage_infos)
                        .vertex_input_state(&vertex_input)
                        .input_assembly_state(&assembly)
                        .viewport_state(&viewport)
                        .rasterization_state(&raster)
                        .multisample_state(&multisample)
                        .color_blend_state(&blend)
                        .dynamic_state(&dynamic)
                        .layout(plumbing.layout)
                        .push_next(&mut rendering)],
                    None,
                )
                .map_err(|(_, error)| format!("graphics pipeline: {error}"))?[0];

            device.device.destroy_shader_module(fragment_module, None);
            device.device.destroy_shader_module(vertex_module, None);

            Ok(Graphics {
                pipeline,
                layout: plumbing.layout,
                descriptors: plumbing.descriptors,
                set_layout: plumbing.set_layout,
                pool: plumbing.pool,
            })
        }
    }

    pub fn bind_storage(&self, device: &Device, binding: u32, buffer: &Buffer) {
        write_storage(device, self.descriptors, binding, buffer);
    }

    pub fn destroy(self, device: &Device) {
        // SAFETY: as in `Compute::destroy`. The caller waits for the device to be idle first.
        unsafe {
            device.device.destroy_pipeline(self.pipeline, None);
            device.device.destroy_pipeline_layout(self.layout, None);
            device.device.destroy_descriptor_pool(self.pool, None);
            device.device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

// What a barrier orders: the commands before it that write, and the commands after it that read what they wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Barrier {
    // A dispatch that reads or writes what the dispatch before it wrote.
    ComputeToCompute,
    // A copy that reads what a dispatch wrote.
    ComputeToCopy,
    // A draw whose fragments read or write buffers that a fill cleared.
    FillToFragment,
    // A dispatch that reads or writes what a draw's fragments wrote.
    FragmentToCompute,
}

impl Barrier {
    fn stages(
        self,
    ) -> (
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
    ) {
        let read_write = vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE;

        match self {
            Barrier::ComputeToCompute => (
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                read_write,
            ),
            Barrier::ComputeToCopy => (
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ,
            ),
            Barrier::FillToFragment => (
                vk::PipelineStageFlags2::CLEAR,
                vk::AccessFlags2::TRANSFER_WRITE,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                read_write,
            ),
            Barrier::FragmentToCompute => (
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_WRITE,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                read_write,
            ),
        }
    }
}

// One command buffer while `Device::submit` records it. The caller owns the barriers
// between the commands, and every buffer and pipeline recorded must outlive the submit.
pub struct Commands<'a> {
    pub(super) device: &'a ash::Device,
    pub(super) command: vk::CommandBuffer,
}

impl Commands<'_> {
    pub fn dispatch(&mut self, compute: &Compute, push: &[u8], groups: u32) {
        // SAFETY: the command buffer is recording, and every handle bound here outlives its submit.
        unsafe {
            self.device
                .cmd_bind_pipeline(self.command, vk::PipelineBindPoint::COMPUTE, compute.pipeline);
            self.device.cmd_bind_descriptor_sets(
                self.command,
                vk::PipelineBindPoint::COMPUTE,
                compute.layout,
                0,
                &[compute.descriptors],
                &[],
            );

            if !push.is_empty() {
                self.device
                    .cmd_push_constants(self.command, compute.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }

            self.device.cmd_dispatch(self.command, groups, 1, 1);
        }
    }

    // One render pass with no attachments over `width` by `height` subtexels,
    // drawing `vertices`: three per UV triangle, read by `SV_VertexID`.
    pub fn draw(&mut self, graphics: &Graphics, push: &[u8], width: u32, height: u32, vertices: u32) {
        let scissor = vk::Rect2D::default().extent(vk::Extent2D::default().width(width).height(height));
        let viewport = vk::Viewport::default()
            .width(width as f32)
            .height(height as f32)
            .max_depth(1.0);
        let rendering = vk::RenderingInfo::default().render_area(scissor).layer_count(1);

        // SAFETY: the command buffer is recording, and every handle bound here outlives its submit.
        unsafe {
            self.device.cmd_begin_rendering(self.command, &rendering);
            self.device
                .cmd_bind_pipeline(self.command, vk::PipelineBindPoint::GRAPHICS, graphics.pipeline);
            self.device.cmd_bind_descriptor_sets(
                self.command,
                vk::PipelineBindPoint::GRAPHICS,
                graphics.layout,
                0,
                &[graphics.descriptors],
                &[],
            );
            self.device.cmd_set_viewport(self.command, 0, &[viewport]);
            self.device.cmd_set_scissor(self.command, 0, &[scissor]);

            if !push.is_empty() {
                self.device.cmd_push_constants(
                    self.command,
                    graphics.layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    push,
                );
            }

            self.device.cmd_draw(self.command, vertices, 1, 0, 0);
            self.device.cmd_end_rendering(self.command);
        }
    }

    pub fn copy(&mut self, from: &Buffer, from_offset: u64, to: &Buffer, to_offset: u64, bytes: u64) {
        let region = vk::BufferCopy::default()
            .src_offset(from_offset)
            .dst_offset(to_offset)
            .size(bytes);

        // SAFETY: the command buffer is recording, and both buffers outlive the submit.
        unsafe {
            self.device
                .cmd_copy_buffer(self.command, from.buffer, to.buffer, &[region])
        };
    }

    // Sets every byte of `buffer` to zero.
    pub fn zero(&mut self, buffer: &Buffer) {
        // SAFETY: the command buffer is recording, and the buffer outlives the submit.
        unsafe {
            self.device
                .cmd_fill_buffer(self.command, buffer.buffer, 0, vk::WHOLE_SIZE, 0)
        };
    }

    pub fn barrier(&mut self, barrier: Barrier) {
        let (source_stage, source_access, target_stage, target_access) = barrier.stages();
        let barriers = [vk::MemoryBarrier2::default()
            .src_stage_mask(source_stage)
            .src_access_mask(source_access)
            .dst_stage_mask(target_stage)
            .dst_access_mask(target_access)];

        // SAFETY: the command buffer is recording.
        unsafe {
            self.device
                .cmd_pipeline_barrier2(self.command, &vk::DependencyInfo::default().memory_barriers(&barriers))
        };
    }
}

// The descriptor set, its pool and the pipeline layout, which are the same four
// handles for either kind of pipeline. Only the stages that use them differ.
struct Plumbing {
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    descriptors: vk::DescriptorSet,
    layout: vk::PipelineLayout,
}

fn describe(
    device: &Device,
    bindings: &[Binding],
    push_constant_bytes: u32,
    stages: vk::ShaderStageFlags,
) -> Result<Plumbing, String> {
    // SAFETY: every handle is returned to the caller, which stores all four in the pipeline that destroys them.
    unsafe {
        let layout_bindings: Vec<vk::DescriptorSetLayoutBinding> = bindings
            .iter()
            .enumerate()
            .map(|(index, binding)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(index as u32)
                    .descriptor_type(descriptor_type(*binding))
                    .descriptor_count(1)
                    .stage_flags(stages)
            })
            .collect();

        let set_layout = device
            .device
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings),
                None,
            )
            .map_err(|error| format!("descriptor set layout: {error}"))?;

        let storage = bindings.iter().filter(|binding| **binding == Binding::Storage).count() as u32;
        let structures = bindings.len() as u32 - storage;
        let mut sizes = Vec::new();

        if storage > 0 {
            sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(storage),
            );
        }

        if structures > 0 {
            sizes.push(
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(structures),
            );
        }

        let pool = device
            .device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().pool_sizes(&sizes).max_sets(1),
                None,
            )
            .map_err(|error| format!("descriptor pool: {error}"))?;

        let layouts = [set_layout];
        let descriptors = device
            .device
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )
            .map_err(|error| format!("descriptor set: {error}"))?[0];

        let ranges = [vk::PushConstantRange::default()
            .stage_flags(stages)
            .offset(0)
            .size(push_constant_bytes)];
        let mut layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts);

        if push_constant_bytes > 0 {
            layout_info = layout_info.push_constant_ranges(&ranges);
        }

        let layout = device
            .device
            .create_pipeline_layout(&layout_info, None)
            .map_err(|error| format!("pipeline layout: {error}"))?;

        Ok(Plumbing {
            set_layout,
            pool,
            descriptors,
            layout,
        })
    }
}

// SAFETY: the caller destroys the module once the pipeline holding it is built.
unsafe fn module(device: &Device, spirv: &[u8]) -> Result<vk::ShaderModule, String> {
    let words = ash::util::read_spv(&mut std::io::Cursor::new(spirv))
        .map_err(|error| format!("the embedded SPIR-V could not be read: {error}"))?;

    unsafe {
        device
            .device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .map_err(|error| format!("shader module: {error}"))
    }
}

fn write_storage(device: &Device, set: vk::DescriptorSet, binding: u32, buffer: &Buffer) {
    let info = [vk::DescriptorBufferInfo::default()
        .buffer(buffer.buffer)
        .range(vk::WHOLE_SIZE)];
    let writes = [vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(&info)];

    // SAFETY: the set and the buffer both outlive the call, and the
    // descriptors are written before the pass that reads them is recorded.
    unsafe { device.device.update_descriptor_sets(&writes, &[]) };
}

fn descriptor_type(binding: Binding) -> vk::DescriptorType {
    match binding {
        Binding::Storage => vk::DescriptorType::STORAGE_BUFFER,
        Binding::AccelerationStructure => vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
    }
}
