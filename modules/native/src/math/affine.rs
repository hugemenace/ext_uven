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

use crate::math::vec3::Vec3;

// A 3 × 4 row-major transform. Directions need the inverse transpose of the linear
// part, so a caller holds two of these and not one matrix with two methods.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine {
    pub rows: [[f32; 4]; 3],
}

impl Affine {
    pub const IDENTITY: Affine = Affine {
        rows: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
    };

    pub fn point(&self, point: Vec3) -> Vec3 {
        Vec3::new(
            self.rows[0][0] * point.x + self.rows[0][1] * point.y + self.rows[0][2] * point.z + self.rows[0][3],
            self.rows[1][0] * point.x + self.rows[1][1] * point.y + self.rows[1][2] * point.z + self.rows[1][3],
            self.rows[2][0] * point.x + self.rows[2][1] * point.y + self.rows[2][2] * point.z + self.rows[2][3],
        )
    }

    pub fn is_finite(&self) -> bool {
        self.rows.iter().all(|row| row.iter().all(|value| value.is_finite()))
    }
}

impl Default for Affine {
    fn default() -> Self {
        Affine::IDENTITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transform() -> Affine {
        Affine {
            rows: [[2.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -3.0]],
        }
    }

    #[test]
    fn the_identity_leaves_a_point_where_it_found_it() {
        let point = Vec3::new(1.0, -2.0, 3.0);

        assert_eq!(Affine::IDENTITY.point(point), point);
    }

    #[test]
    fn a_point_takes_the_scale_and_the_translation() {
        let transform = transform();

        assert_eq!(transform.point(Vec3::new(1.0, 1.0, 1.0)), Vec3::new(7.0, 1.0, -2.0));
    }

    #[test]
    fn a_transform_carrying_a_nan_is_reported_rather_than_used() {
        let mut broken = transform();
        broken.rows[1][2] = f32::NAN;

        assert!(transform().is_finite());
        assert!(!broken.is_finite());
    }
}
