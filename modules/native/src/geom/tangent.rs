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

// Below this length, the interpolated tangent has collapsed onto the normal and has no direction.
const DEGENERATE_TANGENT: f32 = 1e-6;

// The shading basis a game engine rebuilds at shade time: Blender's MikkTSpace tangent
// interpolated per texel, then orthonormalised against the interpolated normal. Tangents are never
// recomputed here, because Blender owns them, and a different result would not match the engine's.
#[derive(Clone, Copy, Debug)]
pub struct TangentBasis {
    pub tangent: Vec3,
    pub bitangent: Vec3,
    pub normal: Vec3,
}

impl TangentBasis {
    // `bitangent_sign` is Blender's handedness flag per corner. Only its
    // sign is read, so an interpolated value works as well as a raw one.
    pub fn new(normal: Vec3, tangent: Vec3, bitangent_sign: f32) -> Self {
        let normal = normal.normalised();
        let projected = tangent - normal * normal.dot(tangent);

        let tangent = if projected.length() > DEGENERATE_TANGENT {
            projected.normalised()
        } else {
            fallback_tangent(normal)
        };

        let sign = if bitangent_sign < 0.0 { -1.0 } else { 1.0 };

        TangentBasis {
            tangent,
            bitangent: normal.cross(tangent) * sign,
            normal,
        }
    }

    pub fn to_tangent(&self, world: Vec3) -> Vec3 {
        Vec3::new(
            world.dot(self.tangent),
            world.dot(self.bitangent),
            world.dot(self.normal),
        )
    }
}

// A missing or collapsed tangent must still give an orthonormal basis, or the encode
// divides by zero. Crossing with the axis most nearly perpendicular to the normal is never
// degenerate, and is deterministic, so two texels with the same normal get the same basis.
fn fallback_tangent(normal: Vec3) -> Vec3 {
    let axis = if normal.x.abs() <= normal.y.abs() && normal.x.abs() <= normal.z.abs() {
        Vec3::new(1.0, 0.0, 0.0)
    } else if normal.y.abs() <= normal.z.abs() {
        Vec3::new(0.0, 1.0, 0.0)
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };

    normal.cross(axis).normalised()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::reflect;

    #[test]
    fn the_shaders_degenerate_tangent_is_this_one() {
        assert_eq!(
            reflect::constant("shared/tangent.slang", "DEGENERATE_TANGENT"),
            f64::from(DEGENERATE_TANGENT)
        );
    }

    fn orthonormal(basis: &TangentBasis) -> bool {
        let unit = (basis.tangent.length() - 1.0).abs() < 1e-5
            && (basis.bitangent.length() - 1.0).abs() < 1e-5
            && (basis.normal.length() - 1.0).abs() < 1e-5;

        unit && basis.tangent.dot(basis.normal).abs() < 1e-5
            && basis.bitangent.dot(basis.normal).abs() < 1e-5
            && basis.tangent.dot(basis.bitangent).abs() < 1e-5
    }

    #[test]
    fn a_skewed_tangent_is_orthonormalised_against_the_normal() {
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let basis = TangentBasis::new(normal, Vec3::new(1.0, 0.0, 0.7), 1.0);

        assert!(orthonormal(&basis));
        assert!((basis.tangent.x - 1.0).abs() < 1e-5);
        assert!((basis.bitangent.y - 1.0).abs() < 1e-5);
    }

    #[test]
    fn the_bitangent_sign_turns_the_handedness_over() {
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let tangent = Vec3::new(1.0, 0.0, 0.0);

        let right = TangentBasis::new(normal, tangent, 1.0);
        let left = TangentBasis::new(normal, tangent, -1.0);

        assert!((right.bitangent.y - 1.0).abs() < 1e-5);
        assert!((left.bitangent.y + 1.0).abs() < 1e-5);
        assert!(orthonormal(&left));
    }

    #[test]
    fn a_degenerate_tangent_falls_back_to_an_orthonormal_basis() {
        for normal in [
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.3, -0.6, 0.2).normalised(),
        ] {
            for tangent in [Vec3::ZERO, normal, normal * -2.0] {
                let basis = TangentBasis::new(normal, tangent, 1.0);

                assert!(orthonormal(&basis), "{normal:?} / {tangent:?} left no basis");
            }
        }
    }

    #[test]
    fn the_normal_itself_lands_on_the_z_axis() {
        let normal = Vec3::new(0.2, 0.4, 1.0).normalised();
        let basis = TangentBasis::new(normal, Vec3::new(1.0, 0.0, 0.0), 1.0);
        let local = basis.to_tangent(normal);

        assert!(local.x.abs() < 1e-5);
        assert!(local.y.abs() < 1e-5);
        assert!((local.z - 1.0).abs() < 1e-5);
    }

    #[test]
    fn a_world_vector_keeps_its_length_through_the_basis() {
        let basis = TangentBasis::new(Vec3::new(0.0, 0.3, 1.0).normalised(), Vec3::new(1.0, 0.2, 0.0), -1.0);
        let world = Vec3::new(0.4, -0.7, 0.5);

        assert!((basis.to_tangent(world).length() - world.length()).abs() < 1e-5);
    }
}
