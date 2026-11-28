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
use gpu_allocator::AllocationError;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme};

use crate::gpu::vulkan::device::Device;

// Uploads are staged in slices and not in one copy, because a high-poly's geometry can be gigabytes,
// and a staging buffer of that size would not fit beside the structure it is uploaded for.
const UPLOAD_CHUNK: usize = 64 << 20;

// `gpu-allocator` returns an `Allocation` that must be given back to it, so a buffer keeps its
// allocation with it, and only `Device::free` separates them. A build must release one object's
// geometry before the next object's structure is built, or the peak would not fit on the card.
pub struct Buffer {
    pub buffer: vk::Buffer,
    pub address: vk::DeviceAddress,
    pub size: u64,
    allocation: Option<Allocation>,
}

impl Buffer {
    // The mapped bytes of a host-visible allocation. `None` for a device-local
    // allocation, which means the caller asked the wrong buffer, and is not an error.
    pub fn mapped(&self) -> Option<&[u8]> {
        self.allocation.as_ref()?.mapped_slice()
    }

    pub fn mapped_mut(&mut self) -> Option<&mut [u8]> {
        self.allocation.as_mut()?.mapped_slice_mut()
    }
}

impl Drop for Buffer {
    // A buffer that still holds its allocation here was dropped and not freed, and its memory is leaked for the life of
    // the device. Reporting it is all this can do, because freeing needs the allocator, which belongs to the device.
    fn drop(&mut self) {
        if self.allocation.is_some() {
            eprintln!(
                "uven: a {:.2} MB GPU buffer was dropped rather than freed",
                self.size as f64 / 1e6
            );
        }
    }
}

// What a buffer is for, which decides its usage flags and where its memory is.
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
    fn flags(self) -> (vk::BufferUsageFlags, MemoryLocation) {
        match self {
            Usage::Storage => (vk::BufferUsageFlags::STORAGE_BUFFER, MemoryLocation::GpuOnly),
            Usage::Results => (
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                MemoryLocation::GpuOnly,
            ),
            Usage::HostWritten => (vk::BufferUsageFlags::STORAGE_BUFFER, MemoryLocation::CpuToGpu),
            Usage::Readback => (vk::BufferUsageFlags::TRANSFER_DST, MemoryLocation::GpuToCpu),
        }
    }
}

impl Device {
    pub fn buffer(&mut self, name: &str, size: u64, usage: Usage) -> Result<Buffer, String> {
        let (flags, location) = usage.flags();

        self.buffer_with(name, size, flags, location)
    }

    pub(super) fn buffer_with(
        &mut self,
        name: &str,
        size: u64,
        usage: vk::BufferUsageFlags,
        location: MemoryLocation,
    ) -> Result<Buffer, String> {
        // SAFETY: the buffer is bound to the allocation below and destroyed
        // by `free`. On the error path, it is destroyed before returning.
        unsafe {
            let info = vk::BufferCreateInfo::default()
                .size(size)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);

            let buffer = self
                .device
                .create_buffer(&info, None)
                .map_err(|error| format!("{name}: {}", self.noted(error)))?;
            let requirements = self.device.get_buffer_memory_requirements(buffer);

            let allocator = self.allocator.as_mut().expect("the allocator outlives every buffer");
            let allocation = match allocator.allocate(&AllocationCreateDesc {
                name,
                requirements,
                location,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            }) {
                Ok(allocation) => allocation,
                Err(error) => {
                    if matches!(error, AllocationError::OutOfMemory) {
                        self.note_out_of_memory();
                    }

                    self.device.destroy_buffer(buffer, None);

                    return Err(format!("{name} ({:.2} GB): {error}", size as f64 / 1e9));
                }
            };

            if let Err(error) = self
                .device
                .bind_buffer_memory(buffer, allocation.memory(), allocation.offset())
            {
                let _ = self.allocator.as_mut().expect("the allocator").free(allocation);
                self.device.destroy_buffer(buffer, None);

                return Err(format!("{name}: {}", self.noted(error)));
            }

            // Only the buffers a build reads need an address, but asking for one costs
            // nothing, and it keeps the type free of an `Option` that nothing branches on.
            let address = if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
                self.device
                    .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
            } else {
                0
            };

            Ok(Buffer {
                buffer,
                address,
                size,
                allocation: Some(allocation),
            })
        }
    }

    // Several device-local storage buffers at once, or none of them. A partly created set must be given back
    // before the error is returned, and doing that for each buffer at the call site is where a leak happens:
    // the buffer that failed is the one that is easy to forget to skip. The usage covers every pass.
    pub fn storage(&mut self, requests: &[(&str, u64)]) -> Result<Vec<Buffer>, String> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC;
        let mut made = Vec::with_capacity(requests.len());

        for (name, size) in requests {
            match self.buffer_with(name, *size, usage, MemoryLocation::GpuOnly) {
                Ok(buffer) => made.push(buffer),
                Err(error) => {
                    for buffer in made {
                        self.free(buffer);
                    }

                    return Err(error);
                }
            }
        }

        Ok(made)
    }

    pub fn free(&mut self, mut buffer: Buffer) {
        if let Some(allocation) = buffer.allocation.take() {
            let _ = self
                .allocator
                .as_mut()
                .expect("the allocator outlives every buffer")
                .free(allocation);
        }

        // SAFETY: the allocation behind it has been given back, and the
        // caller must make sure no work in flight still uses the buffer.
        unsafe { self.device.destroy_buffer(buffer.buffer, None) };
    }

    // Copies host bytes into a device-local storage buffer.
    pub fn upload(&mut self, name: &str, data: &[u8]) -> Result<Buffer, String> {
        self.upload_with(name, data, vk::BufferUsageFlags::STORAGE_BUFFER)
    }

    // Copies host bytes into a device-local buffer that shaders write, and that is copied from to read it back.
    pub fn upload_results(&mut self, name: &str, data: &[u8]) -> Result<Buffer, String> {
        self.upload_with(
            name,
            data,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
        )
    }

    // Copies host bytes into a device-local buffer, through a staging buffer no larger than `UPLOAD_CHUNK`.
    pub(super) fn upload_with(
        &mut self,
        name: &str,
        data: &[u8],
        usage: vk::BufferUsageFlags,
    ) -> Result<Buffer, String> {
        let destination = self.buffer_with(
            name,
            data.len().max(1) as u64,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuOnly,
        )?;

        if data.is_empty() {
            return Ok(destination);
        }

        let mut staging = match self.buffer_with(
            "staging",
            data.len().min(UPLOAD_CHUNK) as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryLocation::CpuToGpu,
        ) {
            Ok(staging) => staging,
            Err(error) => {
                self.free(destination);

                return Err(error);
            }
        };

        for (index, slice) in data.chunks(UPLOAD_CHUNK).enumerate() {
            let Some(mapped) = staging.mapped_mut() else {
                self.free(staging);
                self.free(destination);

                return Err(format!("{name}: the staging buffer is not host visible"));
            };

            mapped[..slice.len()].copy_from_slice(slice);

            let offset = (index * UPLOAD_CHUNK) as u64;
            let bytes = slice.len() as u64;

            if let Err(error) = self.submit(|commands| commands.copy(&staging, 0, &destination, offset, bytes)) {
                self.free(staging);
                self.free(destination);

                return Err(format!("{name}: {error}"));
            }
        }

        self.free(staging);

        Ok(destination)
    }
}
