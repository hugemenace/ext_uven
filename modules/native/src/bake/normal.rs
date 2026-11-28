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

use crate::geom::tangent::TangentBasis;
use crate::math::vec3::Vec3;

// The encoded flat normal: a texel whose high-poly surface is parallel to the low-poly one.
pub const FLAT: [f32; 3] = [0.5, 0.5, 1.0];

// The flat slope, which is the middle of the range a derivative map is encoded into.
pub const FLAT_SLOPE: [f32; 3] = [0.5, 0.5, 0.0];

// How close to the surface's own plane an encoded normal can lean before its slope is
// no longer divided by, which is the only way a derivative map can produce an infinity.
const MINIMUM_SLOPE_HEIGHT: f32 = 1e-4;

// A convention is only a set of channel flips on the encoded result: OpenGL flips nothing, and
// DirectX flips green. The presets are set in Python, so Rust never needs to know them by name.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NormalConvention {
    pub flip_x: bool,
    pub flip_y: bool,
    pub flip_z: bool,
}

impl NormalConvention {
    pub const OPEN_GL: NormalConvention = NormalConvention {
        flip_x: false,
        flip_y: false,
        flip_z: false,
    };

    pub const DIRECT_X: NormalConvention = NormalConvention {
        flip_x: false,
        flip_y: true,
        flip_z: false,
    };
}

// World space in, encoded tangent-space RGB out. The vector is normalised
// again, because it is a resolved average and not a single sample.
pub fn encode(basis: &TangentBasis, world_normal: Vec3, convention: NormalConvention) -> [f32; 3] {
    let local = basis.to_tangent(world_normal).normalised();

    let signed = [
        if convention.flip_x { -local.x } else { local.x },
        if convention.flip_y { -local.y } else { local.y },
        if convention.flip_z { -local.z } else { local.z },
    ];

    [signed[0] * 0.5 + 0.5, signed[1] * 0.5 + 0.5, signed[2] * 0.5 + 0.5]
}

// The inverse of `encode`. Only dilation calls it: a texel copied across a UV seam was encoded against the other
// island's tangent basis, so it is decoded to world space before it is encoded against this island's basis.
pub fn decode(basis: &TangentBasis, encoded: [f32; 3], convention: NormalConvention) -> Vec3 {
    let signed = [encoded[0] * 2.0 - 1.0, encoded[1] * 2.0 - 1.0, encoded[2] * 2.0 - 1.0];

    let local = [
        if convention.flip_x { -signed[0] } else { signed[0] },
        if convention.flip_y { -signed[1] } else { signed[1] },
        if convention.flip_z { -signed[2] } else { signed[2] },
    ];

    (basis.tangent * local[0] + basis.bitangent * local[1] + basis.normal * local[2]).normalised()
}

// An encoded tangent-space normal read as the slope of the height field it describes. A derivative map holds this
// slope, which is why derivative maps can be added together where normal maps cannot. The convention's flips are
// already in the channels and stay there, so a slope has the same handedness as the normal it came from.
pub fn slope_from_normal(encoded: [f32; 3], scale: f32) -> [f32; 3] {
    let signed = [encoded[0] * 2.0 - 1.0, encoded[1] * 2.0 - 1.0, encoded[2] * 2.0 - 1.0];

    // A normal in the surface's own plane is an infinite slope, so this check keeps a grazing texel from writing one.
    if signed[2].abs() < MINIMUM_SLOPE_HEIGHT {
        return FLAT_SLOPE;
    }

    [
        (-signed[0] / signed[2] * scale).clamp(-1.0, 1.0) * 0.5 + 0.5,
        (-signed[1] / signed[2] * scale).clamp(-1.0, 1.0) * 0.5 + 0.5,
        0.0,
    ]
}

// The inverse, apart from the clamp and from normals that leaned away from the surface. Only dilation calls it: a
// derivative copied across a UV seam is turned back into its normal before it is expressed against the other island's
// basis. A scale of zero flattened every texel when it was encoded, so nothing can be recovered and the result is flat.
pub fn normal_from_slope(encoded: [f32; 3], scale: f32) -> [f32; 3] {
    if scale <= 0.0 {
        return FLAT;
    }

    let slope = [(encoded[0] * 2.0 - 1.0) / scale, (encoded[1] * 2.0 - 1.0) / scale];
    let normal = Vec3::new(-slope[0], -slope[1], 1.0).normalised();

    [normal.x * 0.5 + 0.5, normal.y * 0.5 + 0.5, normal.z * 0.5 + 0.5]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::mesh::BakeMesh;

    // A flat triangle with corner normals tilted off it. Its tangents
    // run along +x, which is the axis the encoded red channel reports.
    fn low_poly() -> BakeMesh {
        BakeMesh {
            vertex_positions: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(2.0, 0.0, 0.0),
                Vec3::new(0.0, 2.0, 0.0),
            ],
            triangle_vertices: vec![[0, 1, 2]],
            triangle_loops: vec![[0, 1, 2]],
            triangle_polygons: vec![0],
            corner_normals: vec![
                Vec3::new(-1.0, -1.0, 0.5).normalised(),
                Vec3::new(1.0, -0.2, 0.3).normalised(),
                Vec3::new(-0.2, 1.0, 0.3).normalised(),
            ],
            corner_tangents: vec![Vec3::new(1.0, 0.0, 0.0); 3],
            bitangent_signs: vec![1.0; 3],
            ..Default::default()
        }
    }

    // The basis a texel encodes against comes from the shading normal, never from the ray
    // direction. It is rebuilt from the mesh here the same way the device's passes rebuild it.
    fn basis_at(mesh: &BakeMesh, bary: [f32; 2]) -> (Vec3, TangentBasis) {
        let shading = mesh.shading_normal(0, bary);

        (shading, mesh.tangent_basis(0, bary, shading).expect("tangents"))
    }

    #[test]
    fn a_high_poly_matching_the_shading_normal_encodes_flat() {
        let mesh = low_poly();
        let (shading, basis) = basis_at(&mesh, [0.3, 0.4]);
        let encoded = encode(&basis, shading, NormalConvention::OPEN_GL);

        for channel in 0..3 {
            assert!((encoded[channel] - FLAT[channel]).abs() < 1e-5);
        }
    }

    #[test]
    fn tilting_along_the_tangent_moves_the_red_channel() {
        let mesh = low_poly();
        let (shading, basis) = basis_at(&mesh, [0.3, 0.4]);

        let along = encode(
            &basis,
            (shading + basis.tangent * 0.5).normalised(),
            NormalConvention::OPEN_GL,
        );
        let across = encode(
            &basis,
            (shading + basis.bitangent * 0.5).normalised(),
            NormalConvention::OPEN_GL,
        );

        assert!(along[0] > 0.6 && (along[1] - 0.5).abs() < 1e-5);
        assert!(across[1] > 0.6 && (across[0] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn the_directx_convention_flips_only_green() {
        let mesh = low_poly();
        let (shading, basis) = basis_at(&mesh, [0.3, 0.4]);
        let leaning = (shading + basis.tangent * 0.4 + basis.bitangent * 0.6).normalised();

        let open_gl = encode(&basis, leaning, NormalConvention::OPEN_GL);
        let direct_x = encode(&basis, leaning, NormalConvention::DIRECT_X);

        assert_eq!(open_gl[0], direct_x[0]);
        assert_eq!(open_gl[2], direct_x[2]);
        assert!((open_gl[1] + direct_x[1] - 1.0).abs() < 1e-6);
    }

    // The basis comes from the shading normal and not from the direction the ray was cast, because the skew
    // correction moves the ray and not the frame. A basis built from a ray direction encodes a different normal.
    #[test]
    fn a_basis_taken_off_the_ray_direction_encodes_differently() {
        let mesh = low_poly();
        let (shading, basis) = basis_at(&mesh, [0.3, 0.4]);
        let detail = Vec3::new(0.2, -0.5, 1.0).normalised();

        // An axis leaning off the shading normal, which is the direction a skewed ray takes.
        let skewed = (shading + basis.tangent * 0.35).normalised();
        let wrong = TangentBasis::new(skewed, basis.tangent, 1.0);

        assert!(basis.normal.dot(shading) > 1.0 - 1e-6);
        assert!(encode(&wrong, detail, NormalConvention::OPEN_GL) != encode(&basis, detail, NormalConvention::OPEN_GL));
    }

    // The seam fill reads a derivative back as the normal it came from,
    // so the pair must round-trip anything the clamp did not cut off.
    #[test]
    fn a_slope_round_trips_through_the_normal_it_was_read_off() {
        let mesh = low_poly();
        let (shading, basis) = basis_at(&mesh, [0.3, 0.4]);
        let leaning = (shading + basis.tangent * 0.4 - basis.bitangent * 0.25).normalised();

        for scale in [0.5, 1.0, 2.0] {
            let encoded = encode(&basis, leaning, NormalConvention::OPEN_GL);
            let slope = slope_from_normal(encoded, scale);

            // A surface leaning along the tangent descends across it, so the
            // slope has the opposite sign. A derivative only uses red and green.
            assert!(slope[0] < 0.5 && slope[1] > 0.5 && slope[2] == 0.0);

            let recovered = slope_from_normal(normal_from_slope(slope, scale), scale);

            for channel in 0..3 {
                assert!((recovered[channel] - slope[channel]).abs() < 1e-5);
            }
        }
    }

    // A grazing normal is an unbounded slope, and a scale of zero discarded the
    // slope, so neither one divides, and both stay at the map's flat neutral.
    #[test]
    fn a_slope_with_nothing_to_divide_by_reads_flat() {
        assert_eq!(slope_from_normal([1.0, 0.5, 0.5], 1.0), FLAT_SLOPE);
        assert_eq!(normal_from_slope([0.9, 0.2, 0.0], 0.0), FLAT);
        assert_eq!(slope_from_normal(FLAT, 1.0), FLAT_SLOPE);
        assert_eq!(normal_from_slope(FLAT_SLOPE, 1.0), FLAT);
    }
}
