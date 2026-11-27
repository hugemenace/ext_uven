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

use crate::gpu::metal::device::Device;

// Metal's acceleration structures come with baking on macOS. Until then no structure can exist: `Structure`
// and `Reference` hold a `Never`, which has no values, and every build reports that baking is unsupported.
// The field is private, so the code that uses either type still compiles as reachable, and does not warn.
const UNSUPPORTED: &str = "Baking is not supported on macOS yet";

pub(super) enum Never {}

pub struct Reference {
    never: Never,
}

pub struct Structure {
    never: Never,
}

impl Structure {
    pub fn reference(&self, _device: &Device) -> Reference {
        match self.never {}
    }

    pub fn bytes(&self) -> u64 {
        match self.never {}
    }

    pub fn destroy(self, _device: &mut Device) {
        match self.never {}
    }

    pub(super) fn unreachable(&self) -> ! {
        match self.never {}
    }
}

pub struct Instance {
    pub blas: Reference,
    pub custom_index: u32,
    pub transform: [f32; 12],
}

impl Instance {
    pub fn identity(blas: Reference, _custom_index: u32) -> Instance {
        match blas.never {}
    }
}

pub fn build_blas(_device: &mut Device, _positions: &[u8], _triangles: &[u8]) -> Result<Structure, String> {
    Err(UNSUPPORTED.to_string())
}

pub fn build_peak(_device: &Device, _vertex_count: usize, _triangle_count: usize) -> u64 {
    0
}

pub fn build_tlas(_device: &mut Device, _instances: &[Instance]) -> Result<Structure, String> {
    Err(UNSUPPORTED.to_string())
}
