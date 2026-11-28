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

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSOperatingSystemVersion, NSProcessInfo};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferError, MTLCommandBufferStatus, MTLCommandQueue, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily,
};

use crate::gpu::backend::{Capabilities, Vendor};
use crate::gpu::device::{Survey, survey};
use crate::gpu::metal::pipelines::Commands;

// The packer's tier. Apple7 is the M1, the first Apple silicon GPU, so every Mac the extension ships for has it.
const COMPUTE_FAMILY: MTLGPUFamily = MTLGPUFamily::Apple7;

// The ray queries in the baker's shaders need MSL 2.4, which macOS 12 introduced. The packer runs on older versions.
const RAY_TRACING_MACOS: NSOperatingSystemVersion = NSOperatingSystemVersion {
    majorVersion: 12,
    minorVersion: 0,
    patchVersion: 0,
};

pub fn inspect() -> Survey {
    let Some(device) = MTLCreateSystemDefaultDevice() else {
        return Survey {
            capabilities: Err("No Metal device was found".to_string()),
            ray_tracing: None,
        };
    };

    let name = device.name().to_string();

    if !device.supportsFamily(COMPUTE_FAMILY) {
        return Survey {
            capabilities: Err(format!(
                "{name} is not an Apple silicon GPU, which UVen requires on macOS"
            )),
            ray_tracing: None,
        };
    }

    let process = NSProcessInfo::processInfo();
    let system = process.operatingSystemVersionString().to_string();
    let ray_tracing = device.supportsRaytracing();

    let refusal = if !ray_tracing {
        Some(format!("{name} does not support ray tracing, which baking requires"))
    } else if !process.isOperatingSystemAtLeastVersion(RAY_TRACING_MACOS) {
        Some("Baking requires macOS 12 or newer. Update macOS".to_string())
    } else {
        None
    };

    Survey {
        capabilities: Ok(Capabilities {
            device_name: name,
            driver: format!("Metal, macOS {system}"),
            vendor: Vendor::Apple,
            ray_tracing,
        }),
        ray_tracing: refusal,
    }
}

// A live device. Metal objects are reference counted, so a field releases its
// object when the device is dropped, and nothing here needs a `Drop` of its own.
pub struct Device {
    pub(super) device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    // Each shader's pipeline, compiled the first time a pass asks for it. A pass creates
    // its pipeline for every tile, and the cache saves parsing the MSL again each time.
    pub(super) pipelines: RefCell<HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
    // Whether an allocation or a submit failed for want of memory since this was last taken. Every failure
    // reaches the bake as a message, so this is how it tells a full device from any other failure.
    out_of_memory: Cell<bool>,
}

impl Device {
    pub fn open() -> Result<Device, String> {
        // The device is refused on the survey's own result, as the Vulkan backend's is.
        survey().as_ref().map_err(Clone::clone)?;

        let device = MTLCreateSystemDefaultDevice().ok_or("No Metal device was found")?;
        let queue = device
            .newCommandQueue()
            .ok_or("the Metal command queue could not be created")?;

        Ok(Device {
            device,
            queue,
            pipelines: RefCell::new(HashMap::new()),
            out_of_memory: Cell::new(false),
        })
    }

    // The GPU shares the system's memory, and Metal recommends a working set, which is most of
    // it. What this process has not yet allocated of that is what a build can plan against.
    pub fn available_bytes(&self) -> Option<u64> {
        let allocated = self.device.currentAllocatedSize() as u64;

        Some(self.device.recommendedMaxWorkingSetSize().saturating_sub(allocated))
    }

    pub fn note_out_of_memory(&self) {
        self.out_of_memory.set(true);
    }

    pub fn take_out_of_memory(&self) -> bool {
        self.out_of_memory.replace(false)
    }

    // One command buffer, recorded, committed and waited on, as `Device::submit` does in the Vulkan backend.
    pub fn submit<F: FnOnce(&mut Commands)>(&self, record: F) -> Result<(), String> {
        // The command buffer and its encoders are autoreleased, and a worker thread has no pool
        // of its own, so without this one every submit would leak them until the thread ends.
        autoreleasepool(|_| {
            let buffer = self
                .queue
                .commandBuffer()
                .ok_or("the Metal command buffer could not be created")?;
            let mut commands = Commands::new(&buffer);

            record(&mut commands);
            commands.finish();

            buffer.commit();
            buffer.waitUntilCompleted();

            self.completed(&buffer)
        })
    }

    fn completed(&self, buffer: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<(), String> {
        if buffer.status() != MTLCommandBufferStatus::Error {
            return Ok(());
        }

        let Some(error) = buffer.error() else {
            return Err("submit: the command buffer failed without an error".to_string());
        };

        if error.code() == MTLCommandBufferError::OutOfMemory.0 as isize {
            self.note_out_of_memory();
        }

        Err(format!("submit: {}", error.localizedDescription()))
    }
}
