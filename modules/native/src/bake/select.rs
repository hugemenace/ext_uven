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

use std::f32::consts::PI;

// Which crossing of the high-poly a cage ray takes. A ray crosses more than once wherever
// the cage is thicker than the detail, and the right crossing depends on the asset.
//
// The projection shader tests every candidate without committing any of them, because `BestAligned` and
// `MatchId` are not decided by the nearest hit, and committing a hit would shorten the ray past the best one.
//
// The order matches the `HIT_*` constants in `input.rs` and Blender's own enum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HitPolicy {
    Closest,
    FrontFacing,
    BestAligned,
    MatchId,
}

// `max_angle` is in radians, between the hit's normal and the direction the ray came from. The default accepts every
// hit. The limit exists to reject grazing hits on a badly fitted cage, not to do the work of `cull_backfaces`.
//
// It is measured against the hit's interpolated shading normal and not its geometric normal. The geometric
// normal is not kept on the GPU, and keeping it would cost another twelve bytes per high-poly triangle, which
// is hundreds of megabytes on a dense asset. The shading normal is already read for the result, and it is the
// orientation the map records. `cull_backfaces` is not affected, because it is the hardware's own ray flag.
#[derive(Clone, Copy, Debug)]
pub struct HitSelection {
    pub policy: HitPolicy,
    pub max_angle: f32,
    pub cull_backfaces: bool,
}

impl Default for HitSelection {
    fn default() -> Self {
        HitSelection {
            policy: HitPolicy::FrontFacing,
            max_angle: PI,
            cull_backfaces: false,
        }
    }
}
