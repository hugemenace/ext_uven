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

use std::f32::consts::TAU;

use crate::math::vec2::Vec2;
use crate::pack::input::{PackSettings, ROTATION_AXIS_ALIGNED, ROTATION_STEPS};
use crate::pack::island::Island;

#[derive(Clone, Copy, Debug)]
pub struct Orientation {
    pub angle: f32,
    pub mirrored: bool,
}

// The rotation happens with U stretched by `aspect`, so it is a rotation in texels and not in
// UVs. Rotating raw UVs on a 2:1 image would stretch the island along one axis and squash it
// along the other. For the same reason, an island is always transformed before it is rasterised.
#[derive(Clone, Copy, Debug)]
pub struct IslandTransform {
    center: Vec2,
    cosine: f32,
    sine: f32,
    mirrored: bool,
    scale: f32,
    aspect: f32,
}

// Texels per UV unit along U over texels per UV unit along V.
pub fn aspect(resolution_x: u32, resolution_y: u32) -> f32 {
    resolution_x as f32 / resolution_y as f32
}

impl IslandTransform {
    pub fn new(center: Vec2, orientation: Orientation, scale: f32, aspect: f32) -> Self {
        let (mut sine, mut cosine) = orientation.angle.sin_cos();

        // A quarter turn must be exact, or the float error would add a
        // whole cell of conservative raster to an axis-aligned island.
        if sine.abs() < 1e-6 {
            sine = 0.0;
            cosine = cosine.signum();
        } else if cosine.abs() < 1e-6 {
            cosine = 0.0;
            sine = sine.signum();
        }

        IslandTransform {
            center,
            cosine,
            sine,
            mirrored: orientation.mirrored,
            scale,
            aspect,
        }
    }

    pub fn apply(&self, point: Vec2) -> Vec2 {
        let mut local = point - self.center;
        local.x *= self.aspect;

        if self.mirrored {
            local.x = -local.x;
        }

        let mut turned = local.rotated(self.cosine, self.sine) * self.scale;
        turned.x /= self.aspect;

        turned + self.center
    }
}

pub fn candidates(settings: &PackSettings, island: &Island) -> Vec<Orientation> {
    let angles: Vec<f32> = match settings.rotation_mode {
        ROTATION_AXIS_ALIGNED => vec![island.obb_angle(aspect(settings.resolution_x, settings.resolution_y))],
        ROTATION_STEPS => (0..settings.rotation_steps)
            .map(|step| step as f32 * TAU / settings.rotation_steps as f32)
            .collect(),
        _ => vec![0.0],
    };

    let mut orientations = Vec::with_capacity(angles.len() * 2);

    for angle in angles {
        orientations.push(Orientation { angle, mirrored: false });

        if settings.allow_mirror {
            orientations.push(Orientation { angle, mirrored: true });
        }
    }

    orientations
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn a_quarter_turn_keeps_the_islands_texel_shape_on_a_non_square_sheet() {
        let texels = |uv: Vec2| Vec2::new(uv.x * 2.0, uv.y);
        let center = Vec2::new(0.5, 0.5);
        let orientation = Orientation {
            angle: FRAC_PI_2,
            mirrored: false,
        };
        let transform = IslandTransform::new(center, orientation, 1.0, aspect(2048, 1024));
        let corners = [
            Vec2::new(0.4, 0.3),
            Vec2::new(0.6, 0.3),
            Vec2::new(0.6, 0.7),
            Vec2::new(0.45, 0.55),
        ];

        for index in 0..corners.len() {
            let next = (index + 1) % corners.len();
            let before = (texels(corners[next]) - texels(corners[index])).length();
            let after = (texels(transform.apply(corners[next])) - texels(transform.apply(corners[index]))).length();

            assert!((after - before).abs() < 1e-5, "edge {index}: {before} became {after}");
        }
    }
}
