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

// The settings of the occlusion and thickness gathers. Each gather traces its hemisphere on the GPU, one invocation
// per sample. `occlude.slang` accumulates the occlusion and the bent normal, and `thicken.slang` the thickness.
//
// `bias` exists because a ray that starts exactly on the surface it left hits that surface at once about half the time,
// which shows as speckle. It is a setting and not a constant, because the right size depends on the asset's scale.
#[derive(Clone, Copy, Debug)]
pub struct OcclusionSettings {
    pub rays: u32,
    pub distance: f32,
    pub thickness_distance: f32,
    // The cosine of the cone's half-angle. 0 is the full hemisphere.
    pub cone_cosine: f32,
    pub bias: f32,
    pub cull_backfaces: bool,
}

impl Default for OcclusionSettings {
    fn default() -> Self {
        OcclusionSettings {
            rays: 64,
            distance: 1.0,
            thickness_distance: 1.0,
            cone_cosine: 0.0,
            bias: 0.001,
            cull_backfaces: false,
        }
    }
}
