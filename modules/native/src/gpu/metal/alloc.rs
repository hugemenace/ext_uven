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
use objc2_foundation::NSString;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResource, MTLResourceOptions};

use crate::gpu::metal::device::Device;

// A buffer and its size as asked for, which can be smaller than the buffer Metal
// made: Metal does not make an empty buffer, so a zero-byte request gets one byte.
// Metal frees the buffer once nothing refers to it, so `Device::free` only drops it.
pub struct Buffer {
    pub(super) buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub size: u64,
    shared: bool,
}

impl Buffer {
    // The bytes of a buffer the host can read, which is `None` for a private one, as in the Vulkan backend.
    pub fn mapped(&self) -> Option<&[u8]> {
        // SAFETY: a shared buffer's contents are host memory of at least `size` bytes for
        // the buffer's whole life, and the borrow of `self` keeps the buffer alive. Every
        // submit has completed before `submit` returns, so no GPU write overlaps the read.
        self.shared
            .then(|| unsafe { std::slice::from_raw_parts(self.buffer.contents().as_ptr().cast(), self.size as usize) })
    }

    pub fn mapped_mut(&mut self) -> Option<&mut [u8]> {
        // SAFETY: as in `mapped`, and the mutable borrow of `self` makes this the only view of the bytes.
        self.shared.then(|| unsafe {
            std::slice::from_raw_parts_mut(self.buffer.contents().as_ptr().cast(), self.size as usize)
        })
    }
}

// What a buffer is for, which decides whether the host can read and write it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Usage {
    // Read and written by shaders.
    Storage,
    // Read and written by shaders, and copied from to read the results back.
    Results,
    // Written by the host through its mapping, and read by shaders.
    HostWritten,
    // The target of a copy, read by the host through its mapping.
    Readback,
}

impl Usage {
    fn is_shared(self) -> bool {
        matches!(self, Usage::HostWritten | Usage::Readback)
    }
}

impl Device {
    pub fn buffer(&mut self, name: &str, size: u64, usage: Usage) -> Result<Buffer, String> {
        self.make(name, size, usage.is_shared())
    }

    // Several storage buffers at once, or none of them, as in the Vulkan backend.
    pub fn storage(&mut self, requests: &[(&str, u64)]) -> Result<Vec<Buffer>, String> {
        requests
            .iter()
            .map(|(name, size)| self.make(name, *size, false))
            .collect()
    }

    pub fn free(&mut self, buffer: Buffer) {
        drop(buffer);
    }

    // The GPU reads host memory directly, so an upload is a shared buffer that the host writes, and no copy is staged.
    pub fn upload(&mut self, name: &str, data: &[u8]) -> Result<Buffer, String> {
        let mut buffer = self.make(name, data.len() as u64, true)?;

        buffer
            .mapped_mut()
            .expect("a shared buffer is mapped")
            .copy_from_slice(data);

        Ok(buffer)
    }

    pub fn upload_results(&mut self, name: &str, data: &[u8]) -> Result<Buffer, String> {
        self.upload(name, data)
    }

    fn make(&mut self, name: &str, size: u64, shared: bool) -> Result<Buffer, String> {
        let length = size.max(1);

        // A buffer past the largest Metal allows fails for want of
        // memory, as an allocation that is too large does in Vulkan.
        if length > self.device.maxBufferLength() as u64 {
            self.note_out_of_memory();

            return Err(format!(
                "{name} ({:.2} GB): larger than the largest buffer Metal allows",
                size as f64 / 1e9
            ));
        }

        let options = match shared {
            true => MTLResourceOptions::StorageModeShared,
            false => MTLResourceOptions::StorageModePrivate,
        };

        let Some(buffer) = self.device.newBufferWithLength_options(length as usize, options) else {
            self.note_out_of_memory();

            return Err(format!("{name} ({:.2} GB): out of memory", size as f64 / 1e9));
        };

        buffer.setLabel(Some(&NSString::from_str(name)));

        Ok(Buffer { buffer, size, shared })
    }
}
