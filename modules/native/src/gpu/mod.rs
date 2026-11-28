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

pub mod backend;
pub mod bevel;
pub mod device;
pub mod occlude;
pub mod pack;
pub mod probe;
pub mod project;
pub mod raster;
#[cfg(test)]
pub mod reflect;
pub mod resolve;
pub mod shaders;
pub mod trace;

// macOS uses Metal and every other platform uses Vulkan. The Vulkan backend is still compiled on macOS, and
// not used there, so the checks on a Mac also check it. Nothing calls it there, so it would warn as dead code.
#[cfg(target_os = "macos")]
pub mod metal;
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub mod vulkan;

#[cfg(target_os = "macos")]
pub use crate::gpu::metal as api;
#[cfg(not(target_os = "macos"))]
pub use crate::gpu::vulkan as api;

pub use crate::gpu::api::accel::{self, Instance, Reference, Structure};
pub use crate::gpu::api::alloc::{Buffer, Usage};
pub use crate::gpu::api::device::Device;
pub use crate::gpu::api::pipelines::{Barrier, Binding, Commands, Compute};
// Only Vulkan rasterizes with a graphics pipeline. Metal has no conservative rasterizer, and bins in compute instead.
#[cfg(not(target_os = "macos"))]
pub use crate::gpu::api::pipelines::Graphics;

// Every compute shader declares the same workgroup size, `WORKGROUP_SIZE` in `shared/gpu.slang`.
pub const WORKGROUP: u32 = 64;

// A ray's distance if nothing was hit. It is finite and not infinite, so a host reading it
// back never has to handle a NaN comparison, and it is large enough that no scene reaches it.
pub const MISS: f32 = 1e30;
