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

use std::cell::RefCell;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::{
    MTLAccelerationStructureCommandEncoder, MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer,
    MTLCommandEncoder, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLibrary,
    MTLResourceUsage, MTLSize,
};

use crate::gpu::WORKGROUP;
use crate::gpu::metal::accel::{Handle, Structure};
use crate::gpu::metal::alloc::Buffer;
use crate::gpu::metal::device::Device;
use crate::gpu::shaders::Shader;

// Slang renames the entry point, because Metal reserves `main`.
const ENTRY: &str = "main_0";

// What a binding points at. Only the two kinds the engine uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    Storage,
    AccelerationStructure,
}

// A compute pipeline and the buffers bound to it. Metal binds per dispatch and not through a descriptor set,
// so the buffers are kept here and set on the encoder by `Commands::dispatch`. Slang numbers each binding's
// buffer index as Vulkan's binding number, and gives the push constant block the index after the last binding.
pub struct Compute {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    bound: RefCell<Vec<Option<Bound>>>,
}

enum Bound {
    Buffer(Retained<ProtocolObject<dyn MTLBuffer>>),
    // A top-level structure and the bottom-level structures its instances refer to.
    Structure(Handle, Vec<Handle>),
}

impl Compute {
    pub fn new(
        device: &Device,
        shader: Shader,
        bindings: &[Binding],
        _push_constant_bytes: u32,
    ) -> Result<Compute, String> {
        let pipeline = pipeline(device, shader)?;

        if (pipeline.maxTotalThreadsPerThreadgroup() as u32) < WORKGROUP {
            return Err(format!(
                "{}: the pipeline runs at most {} threads in a group",
                shader.name,
                pipeline.maxTotalThreadsPerThreadgroup()
            ));
        }

        Ok(Compute {
            pipeline,
            bound: RefCell::new(bindings.iter().map(|_| None).collect()),
        })
    }

    pub fn bind_storage(&self, _device: &Device, binding: u32, buffer: &Buffer) {
        self.bound.borrow_mut()[binding as usize] = Some(Bound::Buffer(buffer.buffer.clone()));
    }

    pub fn bind_structure(&self, _device: &Device, binding: u32, structure: &Structure) {
        self.bound.borrow_mut()[binding as usize] =
            Some(Bound::Structure(structure.handle.clone(), structure.children.clone()));
    }

    pub fn destroy(self, _device: &Device) {}
}

// The pipeline for `shader`, compiled from its MSL the first time and kept on the device after that.
//
// Fast math is off. Metal turns it on by default, and it lets the compiler reorder and
// contract float operations, which would give results that differ from the Vulkan backend's.
fn pipeline(device: &Device, shader: Shader) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
    if let Some(pipeline) = device.pipelines.borrow().get(shader.name) {
        return Ok(pipeline.clone());
    }

    let options = MTLCompileOptions::new();

    #[allow(deprecated)]
    options.setFastMathEnabled(false);

    let library = device
        .device
        .newLibraryWithSource_options_error(&NSString::from_str(shader.msl), Some(&options))
        .map_err(|error| format!("{}: {}", shader.name, error.localizedDescription()))?;
    let function = library
        .newFunctionWithName(&NSString::from_str(ENTRY))
        .ok_or_else(|| format!("{}: the shader has no `{ENTRY}`", shader.name))?;
    let pipeline = device
        .device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|error| format!("{}: {}", shader.name, error.localizedDescription()))?;

    device.pipelines.borrow_mut().insert(shader.name, pipeline.clone());

    Ok(pipeline)
}

// What a barrier orders, as in the Vulkan backend, without the two around a draw,
// because Metal does not draw. The buffers are tracked, so Metal orders commands in
// separate encoders by itself, and only dispatches in one encoder need a barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Barrier {
    ComputeToCompute,
    ComputeToCopy,
}

enum Encoder {
    None,
    Compute(Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>),
    Blit(Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>),
    Structures(Retained<ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>>),
}

// One command buffer while `Device::submit` records it. A dispatch needs a compute encoder and a copy
// needs a blit encoder, so the open encoder is ended whenever the next command needs the other kind.
pub struct Commands<'a> {
    buffer: &'a ProtocolObject<dyn MTLCommandBuffer>,
    encoder: Encoder,
}

impl<'a> Commands<'a> {
    pub(super) fn new(buffer: &'a ProtocolObject<dyn MTLCommandBuffer>) -> Commands<'a> {
        Commands {
            buffer,
            encoder: Encoder::None,
        }
    }

    pub(super) fn finish(&mut self) {
        match std::mem::replace(&mut self.encoder, Encoder::None) {
            Encoder::None => {}
            Encoder::Compute(encoder) => encoder.endEncoding(),
            Encoder::Blit(encoder) => encoder.endEncoding(),
            Encoder::Structures(encoder) => encoder.endEncoding(),
        }
    }

    // The encoder that builds, sizes and compacts acceleration structures, for `accel.rs`.
    pub(super) fn structures(&mut self) -> &ProtocolObject<dyn MTLAccelerationStructureCommandEncoder> {
        if !matches!(self.encoder, Encoder::Structures(_)) {
            self.finish();
            self.encoder = Encoder::Structures(
                self.buffer
                    .accelerationStructureCommandEncoder()
                    .expect("a command buffer that is recording makes an acceleration structure encoder"),
            );
        }

        match &self.encoder {
            Encoder::Structures(encoder) => encoder,
            _ => unreachable!("the acceleration structure encoder was opened above"),
        }
    }

    fn compute(&mut self) -> &ProtocolObject<dyn MTLComputeCommandEncoder> {
        if !matches!(self.encoder, Encoder::Compute(_)) {
            self.finish();
            self.encoder = Encoder::Compute(
                self.buffer
                    .computeCommandEncoder()
                    .expect("a command buffer that is recording makes a compute encoder"),
            );
        }

        match &self.encoder {
            Encoder::Compute(encoder) => encoder,
            _ => unreachable!("the compute encoder was opened above"),
        }
    }

    fn blit(&mut self) -> &ProtocolObject<dyn MTLBlitCommandEncoder> {
        if !matches!(self.encoder, Encoder::Blit(_)) {
            self.finish();
            self.encoder = Encoder::Blit(
                self.buffer
                    .blitCommandEncoder()
                    .expect("a command buffer that is recording makes a blit encoder"),
            );
        }

        match &self.encoder {
            Encoder::Blit(encoder) => encoder,
            _ => unreachable!("the blit encoder was opened above"),
        }
    }

    pub fn dispatch(&mut self, compute: &Compute, push: &[u8], groups: u32) {
        // Vulkan runs nothing for an empty dispatch, and Metal's validation refuses one.
        if groups == 0 {
            return;
        }

        let bound = compute.bound.borrow();
        let encoder = self.compute();

        encoder.setComputePipelineState(&compute.pipeline);

        for (index, bound) in bound.iter().enumerate() {
            match bound {
                // SAFETY: the buffer is retained by `compute`, which outlives the submit, and the offset is in range.
                Some(Bound::Buffer(buffer)) => unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index) },
                Some(Bound::Structure(structure, children)) => {
                    // SAFETY: the structure is retained by `compute`, which outlives the submit.
                    unsafe { encoder.setAccelerationStructure_atBufferIndex(Some(structure), index) };

                    // The top-level structure refers to these without binding them, so they are made resident here.
                    for child in children {
                        encoder.useResource_usage(ProtocolObject::from_ref(&**child), MTLResourceUsage::Read);
                    }
                }
                None => {}
            }
        }

        if let Some(bytes) = NonNull::new(push.as_ptr().cast_mut()) {
            // SAFETY: Metal copies the bytes while encoding, and `push` is valid for its length until then.
            unsafe { encoder.setBytes_length_atIndex(bytes.cast(), push.len(), bound.len()) };
        }

        let groups = MTLSize {
            width: groups as usize,
            height: 1,
            depth: 1,
        };
        let threads = MTLSize {
            width: WORKGROUP as usize,
            height: 1,
            depth: 1,
        };

        encoder.dispatchThreadgroups_threadsPerThreadgroup(groups, threads);
    }

    pub fn copy(&mut self, from: &Buffer, from_offset: u64, to: &Buffer, to_offset: u64, bytes: u64) {
        let encoder = self.blit();

        // SAFETY: both buffers outlive the submit, and every caller copies a range inside both.
        unsafe {
            encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &from.buffer,
                from_offset as usize,
                &to.buffer,
                to_offset as usize,
                bytes as usize,
            )
        };
    }

    // Sets every byte of `buffer` to zero.
    pub fn zero(&mut self, buffer: &Buffer) {
        let length = buffer.buffer.length();

        self.blit()
            .fillBuffer_range_value(&buffer.buffer, NSRange::new(0, length), 0);
    }

    pub fn barrier(&mut self, barrier: Barrier) {
        if barrier == Barrier::ComputeToCompute
            && let Encoder::Compute(encoder) = &self.encoder
        {
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
    }
}
