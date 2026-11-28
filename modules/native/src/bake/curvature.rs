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

use rayon::prelude::*;

use crate::math::vec3::Vec3;

// How many times longer one side of a central difference may be
// than the other before the two sides no longer form a pair.
const BALANCED: f32 = 4.0;

// A step this short means two texels resolved to the same point, so the step has no direction.
const DEGENERATE_STEP: f32 = 1e-6;

// How collinear the two texture axes may be before no basis is left to hold two principal
// curvatures. With both axes scaled to unit length, the determinant of the first fundamental form is
// the square of the sine of the angle between them, so this is a thousandth of a radian. Unscaled,
// it would have units of length to the fourth, and no fixed threshold would suit every object size.
const DEGENERATE_METRIC: f32 = 1e-6;

// The furthest the resolved normal may turn between two adjacent texels on one smooth surface,
// as a cosine. A hard edge in the high-poly turns the normal further than any smooth surface
// can at texel spacing, and differentiating across one puts a bright rim along every crease.
const CREASE_COSINE: f32 = 0.5;

// One texel's sample of the surface it resolved to, in world
// space, for passes that need a neighbourhood and not a sample.
//
// `chart` is numbered across the whole bake set, so two groups never share a chart. It is
// the only way to tell whether two adjacent texels are on the same surface: the rasteriser
// is conservative, so the borders of islands packed a couple of texels apart touch, and
// their neighbours are unrelated parts of the model that may be very close in world space.
#[derive(Clone, Copy, Debug, Default)]
pub struct Guide {
    pub normal: Vec3,
    pub position: Vec3,
    pub chart: u32,
}

// One texel's step to a neighbour, always along the positive axis, because the
// mixed term of the second fundamental form needs both axes oriented the same way.
#[derive(Clone, Copy)]
struct Step {
    position: Vec3,
    normal: Vec3,
}

// The signed mean curvature per texel, in inverse scene units.
//
// `valid` covers fewer texels than the input: a texel whose two axes cannot both
// be measured is left uncovered for dilation to fill, because a plane reads zero.
pub struct Measurement {
    pub curvature: Vec<f32>,
    pub valid: Vec<bool>,
}

// `whole` is whether the island covers the texel entirely. It decides which texels
// may read which, and not which texels are measured. `neighbour` has the rule.
struct Field<'a> {
    guides: &'a [Guide],
    valid: &'a [bool],
    whole: &'a [bool],
    width: u32,
    height: u32,
}

pub fn measure(guides: &[Guide], valid: &[bool], whole: &[bool], width: u32, height: u32) -> Measurement {
    let field = Field {
        guides,
        valid,
        whole,
        width,
        height,
    };

    let (curvature, covered) = (0..height)
        .into_par_iter()
        .flat_map_iter(|y| {
            let field = &field;

            (0..width).map(move |x| {
                let centre = (y * width + x) as usize;

                if !valid[centre] {
                    return (0.0, false);
                }

                let u = field.derivative(x, y, 1, 0);
                let v = field.derivative(x, y, 0, 1);

                match (u, v) {
                    (Some(u), Some(v)) => match mean_curvature(u, v) {
                        Some(curvature) => (curvature, true),
                        None => (0.0, false),
                    },
                    _ => (0.0, false),
                }
            })
        })
        .unzip();

    Measurement {
        curvature,
        valid: covered,
    }
}

// The signed mean curvature of the surface the two steps span, from the first and second
// fundamental forms. It is positive where an outward-facing normal field is convex.
//
// Averaging the two axes' directional curvatures instead would only be right where the axes
// meet at a right angle in world space. A sheared UV layout would read half again too bright.
fn mean_curvature(u: Step, v: Step) -> Option<f32> {
    let u = unit(u)?;
    let v = unit(v)?;

    // The first fundamental form, whose diagonal is one by construction. `f` is the cosine of the angle
    // between the two texture axes in world space, and the determinant is the square of its sine.
    let f = u.position.dot(v.position);
    let metric = 1.0 - f * f;

    if metric < DEGENERATE_METRIC {
        return None;
    }

    // The second fundamental form: `l` and `n` are the directional curvatures along
    // each axis, and `m` is the mixed term, which only the two axes together have.
    let l = u.normal.dot(u.position);
    let m = 0.5 * (u.normal.dot(v.position) + v.normal.dot(u.position));
    let n = v.normal.dot(v.position);

    Some((l - 2.0 * f * m + n) / (2.0 * metric))
}

// A step scaled to a unit move in world space. Mean curvature does not change with a scale on one axis, so
// this changes no result. It lets a central difference on one axis combine with a one-sided difference on the
// other, and dividing by the world-space step makes a stretched or non-square layout read the same curvature.
fn unit(step: Step) -> Option<Step> {
    let travelled = step.position.length();

    if travelled < DEGENERATE_STEP {
        return None;
    }

    let scale = 1.0 / travelled;

    Some(Step {
        position: step.position * scale,
        normal: step.normal * scale,
    })
}

impl Field<'_> {
    fn guide(&self, x: u32, y: u32) -> Guide {
        self.guides[(y * self.width + x) as usize]
    }

    // A central difference where both neighbours are readable and
    // balanced, and a one-sided difference where only one is.
    fn derivative(&self, x: u32, y: u32, offset_x: i32, offset_y: i32) -> Option<Step> {
        let forward = self.step(x, y, offset_x, offset_y);
        let backward = self.step(x, y, -offset_x, -offset_y);

        match (forward, backward) {
            (Some(forward), Some(backward)) if balanced(&forward, &backward) => Some(central(forward, backward)),
            // The nearer side is the better measurement, and a one-sided difference
            // toward it is better than a central difference across the jump.
            (Some(forward), Some(backward)) => match forward.position.length() <= backward.position.length() {
                true => self.one_sided(x, y, offset_x, offset_y),
                false => self.one_sided(x, y, -offset_x, -offset_y).map(reverse),
            },
            (Some(_), None) => self.one_sided(x, y, offset_x, offset_y),
            (None, Some(_)) => self.one_sided(x, y, -offset_x, -offset_y).map(reverse),
            (None, None) => None,
        }
    }

    // A one-sided difference that still reads at the centre texel. A plain secant is the derivative at the
    // midpoint of the step, and half a texel of offset is a visible bias wherever the curvature changes quickly.
    // The quadratic through three texels moves the result back to the centre, if the third texel is readable.
    fn one_sided(&self, x: u32, y: u32, offset_x: i32, offset_y: i32) -> Option<Step> {
        let near = self.step(x, y, offset_x, offset_y)?;

        match self.extension(x, y, offset_x, offset_y) {
            Some(far) => Some(extended(near, far)),
            None => Some(near),
        }
    }

    // The texel two steps out, as a step from the centre. Its crease check is against the
    // neighbour and not against the centre, because the threshold is a turn per texel,
    // and a chamfer that passes it one texel at a time would fail it measured over two.
    fn extension(&self, x: u32, y: u32, offset_x: i32, offset_y: i32) -> Option<Step> {
        let near = self.neighbour(x, y, offset_x, offset_y)?;
        let far = self.neighbour(x, y, offset_x * 2, offset_y * 2)?;

        continuous(&near, &far).then(|| difference(self.guide(x, y), far))
    }

    fn step(&self, x: u32, y: u32, offset_x: i32, offset_y: i32) -> Option<Step> {
        let centre = self.guide(x, y);
        let sample = self.neighbour(x, y, offset_x, offset_y)?;

        continuous(&centre, &sample).then(|| difference(centre, sample))
    }

    // A wholly covered texel does not read a partly covered neighbour. The resolve samples a texel
    // that the border crosses at the centroid of its covered part, and along a diagonal border, that
    // inward shift repeats with the stair steps and makes the curvature ripple along the island edge.
    //
    // A partly covered texel reads whatever it can reach. Otherwise the island's outermost row would be
    // left to dilation, and a fill cannot follow a curvature that halves from one texel to the next.
    fn neighbour(&self, x: u32, y: u32, offset_x: i32, offset_y: i32) -> Option<Guide> {
        let sample_x = x as i32 + offset_x;
        let sample_y = y as i32 + offset_y;

        if sample_x < 0 || sample_y < 0 || sample_x >= self.width as i32 || sample_y >= self.height as i32 {
            return None;
        }

        let slot = (sample_y as u32 * self.width + sample_x as u32) as usize;

        if !self.valid[slot] {
            return None;
        }

        if self.whole[(y * self.width + x) as usize] && !self.whole[slot] {
            return None;
        }

        Some(self.guides[slot])
    }
}

// Whether one guide may be differentiated into the next. A different chart is a different part of
// the model, however close the two are in world space. The crease check covers what the chart ID
// cannot: the charts belong to the target, and a hard edge in the high-poly only splits the normal.
fn continuous(from: &Guide, to: &Guide) -> bool {
    if to.chart != from.chart {
        return false;
    }

    to.normal.dot(from.normal) >= CREASE_COSINE
}

fn difference(centre: Guide, sample: Guide) -> Step {
    Step {
        position: sample.position - centre.position,
        normal: sample.normal - centre.normal,
    }
}

// The quadratic through the centre and its next two texels, differentiated at the
// centre. It is left unscaled, as `central` is, because `unit` divides out the factor.
fn extended(near: Step, far: Step) -> Step {
    Step {
        position: near.position * 4.0 - far.position,
        normal: near.normal * 4.0 - far.normal,
    }
}

fn reverse(step: Step) -> Step {
    Step {
        position: -step.position,
        normal: -step.normal,
    }
}

// Left unhalved, because `unit` divides out the factor.
fn central(forward: Step, backward: Step) -> Step {
    Step {
        position: forward.position - backward.position,
        normal: forward.normal - backward.normal,
    }
}

fn balanced(forward: &Step, backward: &Step) -> bool {
    let near = forward.position.length();
    let far = backward.position.length();

    near.max(far) <= near.min(far) * BALANCED
}

#[cfg(test)]
mod tests {
    use std::f32::consts::FRAC_PI_4;

    use super::*;
    use crate::math::vec3::Vec3;

    // `u` is how far one texel step along the image's x axis moves around and along the barrel, and
    // `v` the same for its y axis, both in scene units. The mean curvature is 1/2r in any basis.
    fn cylinder_basis(size: u32, radius: f32, u: [f32; 2], v: [f32; 2]) -> (Vec<Guide>, Vec<bool>) {
        let mut guides = Vec::with_capacity((size * size) as usize);

        for y in 0..size {
            for x in 0..size {
                let (x, y) = (x as f32, y as f32);
                let arc = x * u[0] + y * v[0];
                let axial = x * u[1] + y * v[1];
                let angle = arc / radius;
                let normal = Vec3::new(angle.cos(), angle.sin(), 0.0);

                guides.push(Guide {
                    normal,
                    position: normal * radius + Vec3::new(0.0, 0.0, axial),
                    chart: 1,
                });
            }
        }

        (guides, vec![true; (size * size) as usize])
    }

    fn cylinder(size: u32, radius: f32, step: f32) -> (Vec<Guide>, Vec<bool>) {
        cylinder_basis(size, radius, [step, 0.0], [0.0, step])
    }

    // Sampled around the equator: x runs around in azimuth and y toward the pole, both in arc length.
    fn sphere(size: u32, radius: f32, step: f32) -> (Vec<Guide>, Vec<bool>) {
        let mut guides = Vec::with_capacity((size * size) as usize);
        let centre = (size as f32 - 1.0) * 0.5;

        for y in 0..size {
            for x in 0..size {
                let azimuth = (x as f32 - centre) * step / radius;
                let polar = (y as f32 - centre) * step / radius;

                let normal = Vec3::new(polar.cos() * azimuth.cos(), polar.cos() * azimuth.sin(), polar.sin());

                guides.push(Guide {
                    normal,
                    position: normal * radius,
                    chart: 1,
                });
            }
        }

        (guides, vec![true; (size * size) as usize])
    }

    fn plane(size: u32, step: f32) -> (Vec<Guide>, Vec<bool>) {
        let mut guides = Vec::with_capacity((size * size) as usize);

        for y in 0..size {
            for x in 0..size {
                guides.push(Guide {
                    normal: Vec3::new(0.0, 0.0, 1.0),
                    position: Vec3::new(x as f32 * step, y as f32 * step, 0.0),
                    chart: 1,
                });
            }
        }

        (guides, vec![true; (size * size) as usize])
    }

    // The bend of the parabolic cylinder below: z = a·y² extruded along x.
    //
    // It is the only fixture whose curvature changes along the direction it is differentiated in, which
    // both border tests need. A secant across a circular arc reads the arc's radius exactly, whatever
    // its length, so on a sphere or a cylinder, a stencil half a texel off centre still passes.
    const PARABOLA_BEND: f32 = 1.0;

    fn parabola_guide(x: f32, y: f32, step: f32) -> Guide {
        let along = y * step;
        let slope = 2.0 * PARABOLA_BEND * along;

        Guide {
            normal: Vec3::new(0.0, -slope, 1.0) * (1.0 / (1.0 + slope * slope).sqrt()),
            position: Vec3::new(x * step, along, PARABOLA_BEND * along * along),
            chart: 1,
        }
    }

    fn parabola(size: u32, step: f32) -> (Vec<Guide>, Vec<bool>) {
        let mut guides = Vec::with_capacity((size * size) as usize);

        for y in 0..size {
            for x in 0..size {
                guides.push(parabola_guide(x as f32, y as f32, step));
            }
        }

        (guides, vec![true; (size * size) as usize])
    }

    // Negative, because the normal above points into the cup.
    fn parabola_curvature(y: f32, step: f32) -> f32 {
        let slope = 2.0 * PARABOLA_BEND * y * step;

        -PARABOLA_BEND / (1.0 + slope * slope).powf(1.5)
    }

    fn every(count: usize) -> Vec<bool> {
        vec![true; count]
    }

    fn interior(measured: &Measurement, size: u32) -> Vec<f32> {
        (2..size - 2)
            .flat_map(|y| (2..size - 2).map(move |x| (y * size + x) as usize))
            .map(|texel| {
                assert!(measured.valid[texel], "texel {texel} of the interior went unmeasured");

                measured.curvature[texel]
            })
            .collect()
    }

    fn assert_reads(measured: &Measurement, size: u32, expected: f32, tolerance: f32, what: &str) {
        for value in interior(measured, size) {
            assert!(
                (value - expected).abs() <= tolerance,
                "{what} read {value}, expected {expected}"
            );
        }
    }

    #[test]
    fn a_flat_surface_has_no_curvature() {
        let (guides, valid) = plane(16, 0.01);
        let measured = measure(&guides, &valid, &every(valid.len()), 16, 16);

        assert_reads(&measured, 16, 0.0, 1e-4, "a plane");
    }

    #[test]
    fn a_cylinder_reads_its_own_mean_curvature() {
        for radius in [0.25f32, 1.0, 4.0] {
            let (guides, valid) = cylinder(32, radius, radius * 0.02);
            let measured = measure(&guides, &valid, &every(valid.len()), 32, 32);
            let expected = 1.0 / (2.0 * radius);

            assert_reads(&measured, 32, expected, expected * 0.01, &format!("radius {radius}"));
        }
    }

    // This separates a mean curvature from a single principal curvature:
    // a sphere reads 1/r, where a cylinder of the same radius reads 1/2r.
    #[test]
    fn a_sphere_reads_its_own_mean_curvature() {
        for radius in [0.25f32, 1.0, 4.0] {
            let (guides, valid) = sphere(32, radius, radius * 0.02);
            let measured = measure(&guides, &valid, &every(valid.len()), 32, 32);
            let expected = 1.0 / radius;

            assert_reads(&measured, 32, expected, expected * 0.01, &format!("radius {radius}"));
        }
    }

    #[test]
    fn a_concave_surface_reads_the_opposite_sign() {
        let (mut guides, valid) = cylinder(32, 1.0, 0.02);
        let convex = measure(&cylinder(32, 1.0, 0.02).0, &valid, &every(valid.len()), 32, 32);

        for guide in &mut guides {
            guide.normal = -guide.normal;
        }

        let concave = measure(&guides, &valid, &every(valid.len()), 32, 32);

        for texel in 0..(32 * 32) {
            assert_eq!(convex.valid[texel], concave.valid[texel]);
            assert!((convex.curvature[texel] + concave.curvature[texel]).abs() < 1e-4);
        }

        assert!(interior(&convex, 32)[0] > 0.0);
        assert!(interior(&concave, 32)[0] < 0.0);
    }

    #[test]
    fn a_finer_sampling_reads_the_same_curvature() {
        let coarse = measure(&cylinder(16, 1.0, 0.02).0, &every(16 * 16), &every(16 * 16), 16, 16);
        let fine = measure(&cylinder(32, 1.0, 0.01).0, &every(32 * 32), &every(32 * 32), 32, 32);

        let one = interior(&coarse, 16)[0];
        let other = interior(&fine, 32)[0];

        assert!((one - other).abs() < 1e-3, "{one} against {other}");
    }

    // Four times the texel density on one axis as the other.
    #[test]
    fn a_non_uniform_uv_density_reads_the_same_curvature() {
        let (guides, valid) = cylinder_basis(32, 1.0, [0.02, 0.0], [0.0, 0.08]);
        let measured = measure(&guides, &valid, &every(valid.len()), 32, 32);

        assert_reads(&measured, 32, 0.5, 0.005, "a stretched basis");
    }

    // The axes are still perpendicular to each other, so this is the easy case, unlike the shear test below.
    #[test]
    fn a_rotated_uv_basis_reads_the_same_curvature() {
        let diagonal = 0.02 / 2.0f32.sqrt();
        let (guides, valid) = cylinder_basis(32, 1.0, [diagonal, diagonal], [-diagonal, diagonal]);
        let measured = measure(&guides, &valid, &every(valid.len()), 32, 32);

        assert_reads(&measured, 32, 0.5, 0.005, "a rotated basis");
    }

    // Both texture axes move partly around the barrel, so they meet at 45 degrees in world space.
    // Averaging their directional curvatures would read 0.75/r, where the mean curvature is 0.5/r.
    #[test]
    fn a_sheared_uv_basis_reads_the_same_curvature() {
        let step = 0.02;
        let skewed = step / 2.0f32.sqrt();
        let (guides, valid) = cylinder_basis(32, 1.0, [step, 0.0], [skewed, skewed]);
        let measured = measure(&guides, &valid, &every(valid.len()), 32, 32);

        assert_reads(&measured, 32, 0.5, 0.005, "a sheared basis");

        for value in interior(&measured, 32) {
            assert!(
                (value - 0.75).abs() > 0.2,
                "the average of the two axes leaked through: {value}"
            );
        }
    }

    // Two charts side by side on the image and one texel step apart in world space: a cylinder in
    // the left half, and a plane in the right half leaning 45 degrees off it. The boundary is a
    // balanced, plausible step by every world-space measure, so only the chart ID can reject it.
    fn adjacent_charts(size: u32, radius: f32, step: f32) -> (Vec<Guide>, Vec<bool>) {
        let half = size / 2;
        let seam = (half - 1) as f32 * step / radius;
        let outward = Vec3::new(seam.cos(), seam.sin(), 0.0);
        // One step out along the cylinder's normal, so the gap between the
        // charts is the same length as every step inside either chart.
        let origin = outward * (radius + step);
        let leaning = seam + FRAC_PI_4;
        let normal = Vec3::new(leaning.cos(), leaning.sin(), 0.0);
        let across = Vec3::new(-normal.y, normal.x, 0.0);
        let mut guides = Vec::with_capacity((size * size) as usize);

        for y in 0..size {
            for x in 0..size {
                let along = Vec3::new(0.0, 0.0, y as f32 * step);

                if x < half {
                    let angle = x as f32 * step / radius;
                    let barrel = Vec3::new(angle.cos(), angle.sin(), 0.0);

                    guides.push(Guide {
                        normal: barrel,
                        position: barrel * radius + along,
                        chart: 1,
                    });

                    continue;
                }

                guides.push(Guide {
                    normal,
                    position: origin + across * ((x - half) as f32 * step) + along,
                    chart: 2,
                });
            }
        }

        (guides, vec![true; (size * size) as usize])
    }

    #[test]
    fn a_neighbour_in_another_chart_is_not_differentiated_against() {
        let (guides, valid) = adjacent_charts(16, 1.0, 0.02);
        let measured = measure(&guides, &valid, &every(valid.len()), 16, 16);

        for y in 2..14 {
            let barrel = measured.curvature[(y * 16 + 7) as usize];
            assert!((barrel - 0.5).abs() < 0.005, "the chart boundary leaked in: {barrel}");

            let flat = measured.curvature[(y * 16 + 8) as usize];
            assert!(flat.abs() < 1e-3, "the chart boundary leaked out: {flat}");
        }
    }

    #[test]
    fn a_hard_normal_edge_is_not_differentiated_across() {
        let (mut guides, valid) = plane(16, 0.02);

        for (texel, guide) in guides.iter_mut().enumerate() {
            if texel % 16 >= 8 {
                guide.normal = Vec3::new(1.0, 0.0, 0.0);
            }
        }

        let measured = measure(&guides, &valid, &every(valid.len()), 16, 16);

        for y in 2..14 {
            for x in [7usize, 8] {
                let value = measured.curvature[y * 16 + x];

                assert!(measured.valid[y * 16 + x], "({x}, {y}) went unmeasured");
                assert!(value.abs() < 1e-3, "the crease leaked into ({x}, {y}): {value}");
            }
        }
    }

    #[test]
    fn an_invalid_texel_has_no_curvature_to_read() {
        let (guides, mut valid) = cylinder(16, 1.0, 0.02);
        valid[16 * 8 + 8] = false;

        // A position that no surface of this radius could have, so reading
        // through the hole is obvious and not only slightly wrong.
        let mut guides = guides;
        guides[16 * 8 + 8].position = Vec3::splat(500.0);

        let measured = measure(&guides, &valid, &every(valid.len()), 16, 16);

        assert!(!measured.valid[16 * 8 + 8]);
        assert_eq!(measured.curvature[16 * 8 + 8], 0.0);

        for (x, y) in [(7usize, 8usize), (9, 8), (8, 7), (8, 9)] {
            let value = measured.curvature[y * 16 + x];

            assert!(measured.valid[y * 16 + x], "({x}, {y}) went unmeasured");
            assert!((value - 0.5).abs() < 0.005, "({x}, {y}) read through the hole: {value}");
        }
    }

    #[test]
    fn a_texel_with_only_one_axis_goes_unmeasured() {
        let (guides, valid) = cylinder(16, 1.0, 0.02);
        let measured = measure(&guides, &valid, &every(valid.len()), 16, 1);

        for x in 0..16 {
            assert!(!measured.valid[x], "a strip one texel tall measured column {x}");
        }
    }

    // Both texture axes map to the same world direction, as in a fold or a pinched projection.
    #[test]
    fn a_degenerate_basis_goes_unmeasured() {
        let size = 16;
        let mut guides = Vec::with_capacity((size * size) as usize);

        for y in 0..size {
            for x in 0..size {
                // The position and the normal depend only on x + y, so the two axes span no surface.
                let angle = (x + y) as f32 * 0.02;
                let normal = Vec3::new(angle.cos(), angle.sin(), 0.0);

                guides.push(Guide {
                    normal,
                    position: normal,
                    chart: 1,
                });
            }
        }

        let valid = vec![true; (size * size) as usize];
        let measured = measure(&guides, &valid, &every(valid.len()), size, size);

        for y in 2..size - 2 {
            for x in 2..size - 2 {
                let texel = (y * size + x) as usize;

                assert!(!measured.valid[texel], "({x}, {y}) measured a collinear basis");
                assert_eq!(measured.curvature[texel], 0.0);
            }
        }
    }

    #[test]
    fn a_parabolic_cylinder_reads_its_own_varying_mean_curvature() {
        let step = 0.02;
        let (guides, valid) = parabola(32, step);
        let measured = measure(&guides, &valid, &every(valid.len()), 32, 32);

        for y in 2..30 {
            let expected = parabola_curvature(y as f32, step);

            for x in 2..30 {
                let value = measured.curvature[(y * 32 + x) as usize];

                assert!(
                    (value - expected).abs() <= expected.abs() * 0.01,
                    "({x}, {y}) read {value}, expected {expected}"
                );
            }
        }
    }

    // The rule runs one way: a partly covered texel still gets a reading, but no wholly covered texel reads it.
    #[test]
    fn a_partly_covered_texel_is_measured_and_not_read() {
        let size = 16;
        let step = 0.05;
        let (mut guides, valid) = parabola(size, step);
        let mut whole = every(valid.len());
        let partial = (4 * size + 8) as usize;

        // Where a real border texel's guide is: on the same surface, a fraction of a texel off the lattice.
        guides[partial] = parabola_guide(8.0, 4.45, step);
        whole[partial] = false;

        let measured = measure(&guides, &valid, &whole, size, size);
        let reference = reference(size, step);

        assert!(measured.valid[partial], "the border texel went unmeasured");

        for (x, y) in [(7u32, 4u32), (9, 4), (8, 3), (8, 5)] {
            let texel = (y * size + x) as usize;
            let value = measured.curvature[texel];
            let expected = reference.curvature[texel];

            assert!(measured.valid[texel], "({x}, {y}) went unmeasured");
            assert!(
                (value - expected).abs() <= 0.02,
                "the border texel leaked into ({x}, {y}): {value} against {expected}"
            );
        }
    }

    // The same surface with no border. The test does not check that a texel beside a border reads
    // some analytic value, but that it reads what it would have read if the image had continued.
    fn reference(size: u32, step: f32) -> Measurement {
        let (guides, valid) = parabola(size, step);

        measure(&guides, &valid, &every(valid.len()), size, size)
    }

    // Nothing is displaced: one cut, on the lattice, so only the stencil is under test. A
    // one-sided difference must read what the central difference it replaces reads, or the
    // choice of stencil is itself a bias that a staircase alternates from texel to texel.
    #[test]
    fn a_one_sided_difference_reads_what_a_central_one_does() {
        let size = 16;
        let step = 0.025;
        let (guides, valid) = parabola(size, step);
        let mut whole = every(valid.len());

        for x in 0..size {
            whole[(4 * size + x) as usize] = false;
        }

        let measured = measure(&guides, &valid, &whole, size, size);
        let reference = reference(size, step);

        for x in 2..size - 2 {
            for y in [3u32, 5] {
                let texel = (y * size + x) as usize;
                let value = measured.curvature[texel];
                let expected = reference.curvature[texel];

                assert!(measured.valid[texel], "({x}, {y}) went unmeasured");
                assert!(
                    (value - expected).abs() <= 0.008,
                    "({x}, {y}) read {value} one-sided against {expected} central"
                );
            }
        }
    }

    // An island border that steps one texel in three, so each of the three border texels is sampled
    // a different distance off the lattice: a displaced border row and a changing stencil at once.
    fn stair_stepped_border(size: u32, step: f32, offset: [f32; 3]) -> (Vec<Guide>, Vec<bool>, Vec<bool>) {
        let (mut guides, mut valid) = parabola(size, step);
        let mut whole = vec![true; (size * size) as usize];

        for x in 0..size {
            let border = 3 + x / 3;

            for y in 0..border {
                valid[(y * size + x) as usize] = false;
                whole[(y * size + x) as usize] = false;
            }

            let texel = (border * size + x) as usize;

            guides[texel] = parabola_guide(x as f32, border as f32 + offset[(x % 3) as usize], step);
            whole[texel] = false;
        }

        (guides, valid, whole)
    }

    #[test]
    fn a_stair_stepped_border_does_not_undulate_inside_the_island() {
        let size = 20;
        let step = 0.0125;
        let (guides, valid, whole) = stair_stepped_border(size, step, [0.45, 0.25, 0.05]);
        let measured = measure(&guides, &valid, &whole, size, size);
        let reference = reference(size, step);

        for x in 2..size - 4 {
            let border = 3 + x / 3;

            // The border row reads its own displaced neighbours, so there is no tight value to
            // check it against. What matters is that none of its error reaches the rows behind it.
            assert!(
                measured.valid[(border * size + x) as usize],
                "the border row went unmeasured"
            );

            // The first whole row, which lost a neighbour, and the row
            // after it, which would have differentiated through the first.
            for y in [border + 1, border + 2] {
                let texel = (y * size + x) as usize;
                let value = measured.curvature[texel];
                let expected = reference.curvature[texel];

                assert!(measured.valid[texel], "({x}, {y}) went unmeasured");
                assert!(
                    (value - expected).abs() <= 0.002,
                    "the border undulated into ({x}, {y}): {value} against {expected}"
                );
            }
        }
    }
}
