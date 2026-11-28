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

use crate::math::vec2::Vec2;

// Clipping a square by three half-planes can add one vertex per plane,
// so a result has at most seven vertices. The buffer has room for eight.
const MAX_CLIP_VERTICES: usize = 8;

pub fn signed_area(triangle: &[Vec2; 3]) -> f32 {
    (triangle[1] - triangle[0]).cross(triangle[2] - triangle[0]) * 0.5
}

// The weights are (1 - u - v, u, v). Callers check for degenerate triangles before calling this.
pub fn barycentric(triangle: &[Vec2; 3], point: Vec2) -> [f32; 2] {
    let edge1 = triangle[1] - triangle[0];
    let edge2 = triangle[2] - triangle[0];
    let offset = point - triangle[0];
    let determinant = edge1.cross(edge2);

    [offset.cross(edge2) / determinant, edge1.cross(offset) / determinant]
}

pub fn is_inside(bary: [f32; 2]) -> bool {
    bary[0] >= 0.0 && bary[1] >= 0.0 && bary[0] + bary[1] <= 1.0
}

// The barycentric of the nearest point on the triangle, for a point outside it. The result is clamped, and not assumed
// to be in range after the projection's rounding, because everything after this interpolates with these weights.
pub fn closest_point_barycentric(triangle: &[Vec2; 3], point: Vec2) -> [f32; 2] {
    let mut best = Vec2::ZERO;
    let mut best_distance = f32::INFINITY;

    for corner in 0..3 {
        let start = triangle[corner];
        let end = triangle[(corner + 1) % 3];
        let edge = end - start;
        let length_squared = edge.dot(edge);

        let position = if length_squared > 0.0 {
            start + edge * (edge.dot(point - start) / length_squared).clamp(0.0, 1.0)
        } else {
            start
        };

        let offset = point - position;
        let distance = offset.dot(offset);

        if distance < best_distance {
            best_distance = distance;
            best = position;
        }
    }

    clamp_to_triangle(barycentric(triangle, best))
}

pub fn clamp_to_triangle(bary: [f32; 2]) -> [f32; 2] {
    let u = bary[0].clamp(0.0, 1.0);
    let v = bary[1].clamp(0.0, 1.0);
    let total = u + v;

    if total > 1.0 {
        return [u / total, v / total];
    }

    [u, v]
}

// The exact area of the overlap between the triangle and the unit square whose lower
// corner is `minimum`. It is exact and not sub-sampled, because a sliver that misses every
// sample point would read as no coverage at all, and leave a hole along the island border.
pub fn unit_square_overlap(triangle: &[Vec2; 3], minimum: Vec2) -> f32 {
    let mut polygon = [
        minimum,
        Vec2::new(minimum.x + 1.0, minimum.y),
        Vec2::new(minimum.x + 1.0, minimum.y + 1.0),
        Vec2::new(minimum.x, minimum.y + 1.0),
        Vec2::ZERO,
        Vec2::ZERO,
        Vec2::ZERO,
        Vec2::ZERO,
    ];
    let mut count = 4;

    // Sutherland–Hodgman keeps whatever is to the left of each edge, so a clockwise
    // triangle must be reversed first, or every corner would clip everything away.
    let wound = if signed_area(triangle) < 0.0 {
        [triangle[0], triangle[2], triangle[1]]
    } else {
        *triangle
    };

    if polygon[..4]
        .iter()
        .all(|&corner| is_inside(barycentric(&wound, corner)))
    {
        return 1.0;
    }

    for corner in 0..3 {
        count = clip_to_edge(&mut polygon, count, wound[corner], wound[(corner + 1) % 3]);

        if count < 3 {
            return 0.0;
        }
    }

    polygon_area(&polygon[..count])
}

fn clip_to_edge(polygon: &mut [Vec2; MAX_CLIP_VERTICES], count: usize, start: Vec2, end: Vec2) -> usize {
    let mut output = [Vec2::ZERO; MAX_CLIP_VERTICES];
    let mut written = 0;
    let edge = end - start;

    for index in 0..count {
        let current = polygon[index];
        let next = polygon[(index + 1) % count];
        let current_side = edge.cross(current - start);
        let next_side = edge.cross(next - start);

        if current_side >= 0.0 && written < MAX_CLIP_VERTICES {
            output[written] = current;
            written += 1;
        }

        if (current_side >= 0.0) != (next_side >= 0.0) && written < MAX_CLIP_VERTICES {
            let fraction = current_side / (current_side - next_side);
            output[written] = current + (next - current) * fraction;
            written += 1;
        }
    }

    polygon[..written].copy_from_slice(&output[..written]);

    written
}

// Shifted onto the first vertex, so every term stays the size of the polygon, which is never
// wider than a subtexel. On absolute coordinates, the cross products reach millions on a 4K map,
// where an f32 step is coarser than a border sliver, and the area quantizes to noise or to zero.
fn polygon_area(polygon: &[Vec2]) -> f32 {
    let origin = polygon[0];
    let mut total = 0.0;

    for index in 0..polygon.len() {
        let current = polygon[index] - origin;
        let next = polygon[(index + 1) % polygon.len()] - origin;
        total += current.cross(next);
    }

    (total * 0.5).abs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::reflect;

    #[test]
    fn the_shaders_clip_limit_is_this_one() {
        assert_eq!(
            reflect::constant("shared/raster.slang", "MAX_CLIP_VERTICES"),
            MAX_CLIP_VERTICES as f64
        );
    }

    fn pseudo_random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;

        *state
    }

    fn random_unit(state: &mut u64) -> f32 {
        (pseudo_random(state) >> 40) as f32 / (1u64 << 24) as f32
    }

    fn sampled_overlap(triangle: &[Vec2; 3], minimum: Vec2, steps: u32) -> f32 {
        let mut inside = 0;

        for y in 0..steps {
            for x in 0..steps {
                let point = minimum + Vec2::new((x as f32 + 0.5) / steps as f32, (y as f32 + 0.5) / steps as f32);

                if is_inside(barycentric(triangle, point)) {
                    inside += 1;
                }
            }
        }

        inside as f32 / (steps * steps) as f32
    }

    #[test]
    fn a_square_inside_the_triangle_is_fully_covered() {
        let triangle = [Vec2::new(-10.0, -10.0), Vec2::new(20.0, -10.0), Vec2::new(-10.0, 20.0)];

        assert_eq!(unit_square_overlap(&triangle, Vec2::new(0.0, 0.0)), 1.0);
    }

    #[test]
    fn a_square_outside_the_triangle_is_uncovered() {
        let triangle = [Vec2::new(5.0, 5.0), Vec2::new(6.0, 5.0), Vec2::new(5.0, 6.0)];

        assert_eq!(unit_square_overlap(&triangle, Vec2::new(0.0, 0.0)), 0.0);
    }

    #[test]
    fn a_diagonal_cut_covers_exactly_half_the_square() {
        let triangle = [Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0), Vec2::new(0.0, 1.0)];

        assert!((unit_square_overlap(&triangle, Vec2::new(0.0, 0.0)) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn a_clipped_corner_matches_its_analytic_area() {
        // The edge from (1.5, 0) to (0, 1.5) leaves a right isosceles corner with legs of 0.5.
        let triangle = [Vec2::new(1.5, 0.0), Vec2::new(0.0, 1.5), Vec2::new(5.0, 5.0)];
        let overlap = unit_square_overlap(&triangle, Vec2::new(0.0, 0.0));

        assert!((overlap - 0.5 * 0.5 * 0.5).abs() < 1e-6, "{overlap}");
    }

    #[test]
    fn winding_does_not_change_the_area() {
        let clockwise = [Vec2::new(0.0, 0.0), Vec2::new(0.0, 1.0), Vec2::new(1.0, 1.0)];
        let counterclockwise = [Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0), Vec2::new(0.0, 1.0)];

        let first = unit_square_overlap(&clockwise, Vec2::new(0.0, 0.0));
        let second = unit_square_overlap(&counterclockwise, Vec2::new(0.0, 0.0));

        assert!((first - second).abs() < 1e-6);
        assert!((first - 0.5).abs() < 1e-6);
    }

    #[test]
    fn overlap_matches_dense_sampling_on_random_triangles() {
        let mut state = 0x51ed_2701_a3f7_9c4bu64;

        for _ in 0..200 {
            let triangle = [
                Vec2::new(random_unit(&mut state) * 3.0 - 1.0, random_unit(&mut state) * 3.0 - 1.0),
                Vec2::new(random_unit(&mut state) * 3.0 - 1.0, random_unit(&mut state) * 3.0 - 1.0),
                Vec2::new(random_unit(&mut state) * 3.0 - 1.0, random_unit(&mut state) * 3.0 - 1.0),
            ];

            if signed_area(&triangle).abs() < 0.05 {
                continue;
            }

            let exact = unit_square_overlap(&triangle, Vec2::ZERO);
            let sampled = sampled_overlap(&triangle, Vec2::ZERO, 128);

            assert!((exact - sampled).abs() < 0.01, "exact {exact}, sampled {sampled}");
        }
    }

    // A border texel of an island packed into the far corner of a 4K map.
    #[test]
    fn a_sliver_far_from_the_origin_keeps_its_area() {
        for corner in [8.0, 1360.0, 2024.0, 4088.0] {
            let width = 0.047;
            let edge = corner + 1.0 - width;

            let triangle = [
                Vec2::new(edge, corner - 1.0),
                Vec2::new(edge + 8.0, corner - 1.0),
                Vec2::new(edge, corner + 2.0),
            ];

            let covered = unit_square_overlap(&triangle, Vec2::new(corner, corner));

            // Loose enough for f32 to represent `edge` at all four magnitudes,
            // and tight enough that a quantized or collapsed area fails.
            assert!(
                (covered - width).abs() < 1e-3,
                "at {corner} the sliver measured {covered}"
            );
        }
    }

    #[test]
    fn a_point_inside_keeps_its_own_barycentric() {
        let triangle = [Vec2::new(0.0, 0.0), Vec2::new(4.0, 0.0), Vec2::new(0.0, 4.0)];
        let bary = barycentric(&triangle, Vec2::new(1.0, 2.0));

        assert!(is_inside(bary));
        assert!((bary[0] - 0.25).abs() < 1e-6);
        assert!((bary[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn a_point_outside_is_clamped_onto_the_triangle() {
        let triangle = [Vec2::new(0.0, 0.0), Vec2::new(4.0, 0.0), Vec2::new(0.0, 4.0)];

        for point in [Vec2::new(3.0, 3.0), Vec2::new(-2.0, -2.0), Vec2::new(2.0, -5.0)] {
            let bary = closest_point_barycentric(&triangle, point);

            assert!(is_inside(bary), "{bary:?}");
        }
    }

    #[test]
    fn the_clamped_point_is_the_nearest_one_on_the_triangle() {
        let triangle = [Vec2::new(0.0, 0.0), Vec2::new(4.0, 0.0), Vec2::new(0.0, 4.0)];
        let point = Vec2::new(3.0, 3.0);
        let bary = closest_point_barycentric(&triangle, point);
        let position = triangle[0] * (1.0 - bary[0] - bary[1]) + triangle[1] * bary[0] + triangle[2] * bary[1];

        assert!((position - Vec2::new(2.0, 2.0)).length() < 1e-5, "{position:?}");
    }
}
