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

use crate::gpu::alloc::Buffer;
use crate::gpu::device::Device;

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
    // `spirv` is a committed `.spv`, embedded with `include_bytes!`, so the shipped module never runs a
    // shader compiler. The per-dispatch block is a push constant and not a uniform buffer, because it
    // is a few dozen bytes rewritten between dispatches, and that is one fewer binding to get wrong.
    pub fn new(
        device: &Device,
        spirv: &[u8],
        bindings: &[Binding],
        push_constant_bytes: u32,
    ) -> Result<Compute, String> {
        let plumbing = describe(device, bindings, push_constant_bytes, vk::ShaderStageFlags::COMPUTE)?;

        // SAFETY: every handle is stored in the returned `Compute`, which
        // destroys all of them, or destroyed before an error is returned.
        unsafe {
            let module = module(device, spirv)?;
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

    pub fn bind_structure(&self, device: &Device, binding: u32, structure: vk::AccelerationStructureKHR) {
        let structures = [structure];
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

    // Bind, push and dispatch. The caller owns the barriers between passes, and this is one pass.
    pub fn dispatch(&self, device: &Device, command: vk::CommandBuffer, push: &[u8], groups: u32) {
        // SAFETY: the command buffer is recording, and every handle bound here outlives its submit.
        unsafe {
            device
                .device
                .cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.descriptors],
                &[],
            );

            if !push.is_empty() {
                device
                    .device
                    .cmd_push_constants(command, self.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }

            device.device.cmd_dispatch(command, groups, 1, 1);
        }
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
        vertex: &[u8],
        fragment: &[u8],
        bindings: &[Binding],
        push_constant_bytes: u32,
    ) -> Result<Graphics, String> {
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let plumbing = describe(device, bindings, push_constant_bytes, stages)?;

        // SAFETY: every handle is stored in the returned `Graphics`, which destroys all of them.
        unsafe {
            let vertex_module = module(device, vertex)?;
            let fragment_module = module(device, fragment)?;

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

    // One render pass with no attachments over `area` subtexels, drawing `vertices`: three
    // per UV triangle, read by `SV_VertexID`. The caller owns the barriers around it.
    pub fn draw(&self, device: &Device, command: vk::CommandBuffer, push: &[u8], area: vk::Extent2D, vertices: u32) {
        let scissor = vk::Rect2D::default().extent(area);
        let viewport = vk::Viewport::default()
            .width(area.width as f32)
            .height(area.height as f32)
            .max_depth(1.0);
        let rendering = vk::RenderingInfo::default().render_area(scissor).layer_count(1);

        // SAFETY: the command buffer is recording, and every handle bound here outlives its submit.
        unsafe {
            device.device.cmd_begin_rendering(command, &rendering);
            device
                .device
                .cmd_bind_pipeline(command, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                &[self.descriptors],
                &[],
            );
            device.device.cmd_set_viewport(command, 0, &[viewport]);
            device.device.cmd_set_scissor(command, 0, &[scissor]);

            if !push.is_empty() {
                device.device.cmd_push_constants(
                    command,
                    self.layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    push,
                );
            }

            device.device.cmd_draw(command, vertices, 1, 0, 0);
            device.device.cmd_end_rendering(command);
        }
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
        .map_err(|error| format!("the committed SPIR-V could not be read: {error}"))?;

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
