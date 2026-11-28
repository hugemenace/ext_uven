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

use crate::math::vec3::Vec3;

// The 2D Sobol' sequence, Owen-scrambled per texel. A low-discrepancy sequence makes an occlusion
// bake look clean at ray counts where a pseudo-random sequence would still be grainy. The scramble
// stops every texel tracing the same pattern, which would turn the grain into a visible tile.
//
// The sampler is seeded from the texel's coordinate alone, so a sample depends only on the
// texel and the sample index, and not on time, dispatch order or atomics. A texel's subtexels
// share one sampler, and each takes its own slice of the sequence instead of a seed of its own.
//
// `shaders/shared/sampling.slang` has the same functions, because a shader cannot import Rust. `tests/gpu_occlude.rs`
// checks that the two agree by computing a tile's occlusion here and comparing the device's result with it. A
// sequence that differed by one bit would send its rays elsewhere, and the occluded count would show it.
//
// A Cranley-Patterson rotation is not applied on top of the scramble, on purpose. A rotation decorrelates by
// shifting the whole sequence and wrapping it, which moves points out of the strata they were placed in: the
// first points of a rotated sequence leave some cells of a coarse grid empty and put two in others, where
// the scrambled sequence puts exactly one in each. Owen's scramble already decorrelates and keeps the
// stratification, so adding a rotation would lose the property the sequence was chosen for and gain nothing.

// Laine–Karras. Four rounds of xor-multiply is where the permutation stops improving. Fewer
// rounds leave visible structure in the low bits, which are the bits the scramble exists to mix.
const LAINE_KARRAS: [u32; 4] = [0x6c50_b47c, 0xb82f_1e52, 0xc7af_e638, 0x8d22_f6e6];

// A float has 24 mantissa bits, so the top 24 bits of the scrambled word are
// every bit of the sample a float can hold, and the result is strictly below 1.
const UNIT: f32 = 1.0 / 16_777_216.0;

#[derive(Clone, Copy)]
pub struct Sampler {
    scramble: [u32; 2],
}

impl Sampler {
    // `x` and `y` are absolute texel coordinates, so a bake at a
    // different tile size draws the same sequence for the same texel.
    pub fn new(x: u32, y: u32) -> Self {
        let seed = hash(hash(x).wrapping_add(0x9e37_79b1).wrapping_add(y));

        Sampler {
            // Each dimension has its own seed. With one seed, the scramble would
            // move both dimensions together and keep the sequence on its diagonal.
            scramble: [hash(seed ^ 0x5163_3e2d), hash(seed ^ 0x68bc_21eb)],
        }
    }

    // One point of the sequence, in the unit square.
    pub fn point(&self, index: u32) -> [f32; 2] {
        [
            unit(owen(van_der_corput(index), self.scramble[0])),
            unit(owen(sobol(index), self.scramble[1])),
        ]
    }
}

// A cosine-weighted direction around `normal`, restricted to a cone of the given half-angle. `cone_cosine` is
// that angle's cosine, so a full hemisphere is 0, and the expression becomes the plain cosine-weighted sample.
pub fn cosine_cone(normal: Vec3, point: [f32; 2], cone_cosine: f32) -> Vec3 {
    let (tangent, bitangent) = normal.orthonormal_basis();

    // cos²θ uniform over [cos²α, 1] is the cosine-weighted distribution inside the cone.
    let cosine = (1.0 - point[0] * (1.0 - cone_cosine * cone_cosine)).max(0.0).sqrt();
    let sine = (1.0 - cosine * cosine).max(0.0).sqrt();
    let phi = TAU * point[1];

    tangent * (sine * phi.cos()) + bitangent * (sine * phi.sin()) + normal * cosine
}

// Dimension 0: the radical inverse in base 2, which is the reversed index.
fn van_der_corput(index: u32) -> u32 {
    index.reverse_bits()
}

// Dimension 1: the Sobol' sequence for the primitive polynomial x² + x + 1, whose
// direction numbers come from the running xor-shift below instead of a table.
fn sobol(mut index: u32) -> u32 {
    let mut result = 0;
    let mut direction = 1 << 31;

    while index != 0 {
        if index & 1 != 0 {
            result ^= direction;
        }

        direction ^= direction >> 1;
        index >>= 1;
    }

    result
}

// Owen's nested uniform scramble as a hash on the reversed word, after Burley. Reversing puts the most significant bit
// last, where the permutation's carries can reach every bit below it, which makes the scramble nested and not per bit.
fn owen(value: u32, seed: u32) -> u32 {
    let mut scrambled = value.reverse_bits().wrapping_add(seed);

    for constant in LAINE_KARRAS {
        scrambled ^= scrambled.wrapping_mul(constant);
    }

    scrambled.reverse_bits()
}

fn hash(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^= value >> 16;

    value
}

fn unit(value: u32) -> f32 {
    (value >> 8) as f32 * UNIT
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::reflect;

    #[test]
    fn the_shaders_sampler_constants_are_these() {
        for (index, constant) in LAINE_KARRAS.iter().enumerate() {
            let name = format!("LAINE_KARRAS_{index}");

            assert_eq!(
                reflect::constant("shared/sampling.slang", &name),
                f64::from(*constant),
                "{name}"
            );
        }

        assert_eq!(reflect::constant("shared/sampling.slang", "UNIT"), f64::from(UNIT));
    }

    #[test]
    fn every_point_lands_inside_the_unit_square() {
        let sampler = Sampler::new(37, 11);

        for index in 0..4096 {
            let point = sampler.point(index);

            assert!((0.0..1.0).contains(&point[0]), "{point:?}");
            assert!((0.0..1.0).contains(&point[1]), "{point:?}");
        }
    }

    // Every cell of a coarse grid is visited before any cell is visited twice, which
    // a pseudo-random sequence would fail at this count. This is checked on several
    // texels, because it must hold for every scramble seed, not only for one.
    #[test]
    fn the_sequence_covers_every_cell_of_a_grid_before_repeating() {
        for texel in 0..16u32 {
            let sampler = Sampler::new(texel * 7, texel * 13 + 1);
            let mut cells = [0u32; 64];

            for index in 0..64 {
                let point = sampler.point(index);
                let cell = (point[1] * 8.0) as usize * 8 + (point[0] * 8.0) as usize;

                cells[cell] += 1;
            }

            assert!(cells.iter().all(|count| *count == 1), "texel {texel}: {cells:?}");
        }
    }

    // The same property over a supersampled texel, which is how a bake draws: each subtexel
    // takes its own slice of the one sampler, and the slices pooled together are still the
    // stratified sequence. A sampler per subtexel could not give this, because at high
    // supersampling a subtexel's share is a single ray, and the pool would be unrelated draws.
    #[test]
    fn a_texels_pooled_subtexel_shares_stay_stratified() {
        for ssaa in [4u32, 8] {
            let share = 64 / (ssaa * ssaa);
            let sampler = Sampler::new(ssaa * 31, ssaa * 17 + 5);
            let mut cells = [0u32; 64];

            for subtexel in 0..ssaa * ssaa {
                let first = subtexel * share;

                for index in first..first + share {
                    let point = sampler.point(index);
                    let cell = (point[1] * 8.0) as usize * 8 + (point[0] * 8.0) as usize;

                    cells[cell] += 1;
                }
            }

            assert!(cells.iter().all(|count| *count == 1), "{ssaa}×: {cells:?}");
        }
    }

    // Two texels must not trace the same pattern. Otherwise the grain stops being
    // noise and becomes a repeating tile, which is far more visible than the noise.
    #[test]
    fn neighbouring_texels_draw_different_sequences() {
        let one = Sampler::new(64, 64);
        let next = Sampler::new(65, 64);
        let below = Sampler::new(64, 65);

        for index in 0..16 {
            assert_ne!(one.point(index), next.point(index));
            assert_ne!(one.point(index), below.point(index));
        }
    }

    // The sequence comes from the coordinate alone, so two bakes of the
    // same texel agree, whatever order the tiles were scheduled in.
    #[test]
    fn the_same_coordinate_always_draws_the_same_sequence() {
        for index in 0..32 {
            assert_eq!(Sampler::new(12, 34).point(index), Sampler::new(12, 34).point(index));
        }
    }

    #[test]
    fn a_full_hemisphere_stays_on_the_normals_side_of_the_surface() {
        let normal = Vec3::new(0.3, -0.7, 0.2).normalised();
        let sampler = Sampler::new(3, 4);

        for index in 0..512 {
            let direction = cosine_cone(normal, sampler.point(index), 0.0);

            assert!((direction.length() - 1.0).abs() < 1e-4);
            assert!(direction.dot(normal) >= -1e-5, "{direction:?}");
        }
    }

    // A narrow cone measures contact shadow and not the whole sky.
    #[test]
    fn a_cone_keeps_every_direction_inside_its_own_angle() {
        let normal = Vec3::new(0.0, 0.0, 1.0);
        let sampler = Sampler::new(8, 8);
        let cone_cosine = 45f32.to_radians().cos();
        let mut widest = 1.0f32;

        for index in 0..512 {
            let direction = cosine_cone(normal, sampler.point(index), cone_cosine);

            widest = widest.min(direction.dot(normal));
        }

        assert!(widest >= cone_cosine - 1e-4, "{widest} reached past the cone");

        // The directions also reach the edge of the cone, and do not bunch around the normal.
        assert!(widest < cone_cosine + 0.01, "{widest} never reached the cone");
    }
}
