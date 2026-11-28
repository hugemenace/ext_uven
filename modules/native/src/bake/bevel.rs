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

// Rounds the high-poly's hard edges at the hit, so a boolean model with split
// normals at every edge bakes a chamfer that was never modelled. The hit's normal is
// averaged over a ball of `radius`. Neither the low-poly nor the hit point changes.
//
// The bevel is set per group and not per set, because a set with a large panel and a small bolt needs a
// different radius on each. A group whose high-poly is already bevelled sets zero, which costs nothing.
//
// `radius` is in scene units, so one value means the same on a large part and on a small one.
//
// `convex_only` leaves out of the average any neighbouring surface that faces toward the shading point, so only
// convex edges are rounded. The bevel then agrees with the occlusion gather: an open convex edge reads the same
// in both, and a concave crease stays as dark as it was, because the shading point is still inside the crease.
#[derive(Clone, Copy, Debug)]
pub struct Bevel {
    pub radius: f32,
    pub samples: u32,
    pub convex_only: bool,
}

impl Bevel {
    pub fn none() -> Self {
        Bevel {
            radius: 0.0,
            samples: 0,
            convex_only: false,
        }
    }

    // If the radius or the sample count is zero, the shader returns before
    // taking a sample, so the result is bit-identical to a bake with no bevel.
    pub fn is_wanted(&self) -> bool {
        self.radius > 0.0 && self.samples > 0
    }
}

impl Default for Bevel {
    fn default() -> Self {
        Bevel::none()
    }
}
