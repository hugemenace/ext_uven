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

// Below this, the ray is parallel to the triangle's plane and the barycentric solve is degenerate.
const PARALLEL_EPSILON: f32 = 1e-9;

#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
}

impl Ray {
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        Ray { origin, direction }
    }
}

// Back-facing hits are recorded and not culled, so a ray that
// left the surface can be told from a ray that found nothing.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub distance: f32,
    pub u: f32,
    pub v: f32,
    pub front_facing: bool,
}

// Stored in edge form, because Möller–Trumbore uses the edges.
#[derive(Clone, Copy, Debug)]
pub struct Triangle {
    pub origin: Vec3,
    pub edge1: Vec3,
    pub edge2: Vec3,
}

impl Triangle {
    pub fn new(a: Vec3, b: Vec3, c: Vec3) -> Self {
        Triangle {
            origin: a,
            edge1: b - a,
            edge2: c - a,
        }
    }

    pub fn geometric_normal(&self) -> Vec3 {
        self.edge1.cross(self.edge2).normalised()
    }

    // Möller–Trumbore, two-sided.
    pub fn intersect(&self, ray: &Ray, near: f32, far: f32) -> Option<Hit> {
        let pvec = ray.direction.cross(self.edge2);
        let determinant = self.edge1.dot(pvec);

        if determinant.abs() < PARALLEL_EPSILON {
            return None;
        }

        let inverse_determinant = 1.0 / determinant;
        let tvec = ray.origin - self.origin;
        let u = tvec.dot(pvec) * inverse_determinant;

        if !(0.0..=1.0).contains(&u) {
            return None;
        }

        let qvec = tvec.cross(self.edge1);
        let v = ray.direction.dot(qvec) * inverse_determinant;

        if v < 0.0 || u + v > 1.0 {
            return None;
        }

        let distance = self.edge2.dot(qvec) * inverse_determinant;

        if distance < near || distance > far {
            return None;
        }

        Some(Hit {
            distance,
            u,
            v,
            front_facing: determinant > 0.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_triangle() -> Triangle {
        Triangle::new(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        )
    }

    fn downward_ray(x: f32, y: f32) -> Ray {
        Ray::new(Vec3::new(x, y, 1.0), Vec3::new(0.0, 0.0, -1.0))
    }

    #[test]
    fn hits_report_distance_and_barycentrics() {
        let triangle = unit_triangle();
        let hit = triangle
            .intersect(&downward_ray(0.25, 0.5), 0.0, f32::INFINITY)
            .unwrap();

        assert!((hit.distance - 1.0).abs() < 1e-6);
        assert!((hit.u - 0.25).abs() < 1e-6);
        assert!((hit.v - 0.5).abs() < 1e-6);
    }

    #[test]
    fn points_outside_the_triangle_miss() {
        let triangle = unit_triangle();

        assert!(
            triangle
                .intersect(&downward_ray(0.6, 0.6), 0.0, f32::INFINITY)
                .is_none()
        );
        assert!(
            triangle
                .intersect(&downward_ray(-0.1, 0.5), 0.0, f32::INFINITY)
                .is_none()
        );
        assert!(
            triangle
                .intersect(&downward_ray(0.5, -0.1), 0.0, f32::INFINITY)
                .is_none()
        );
    }

    #[test]
    fn winding_decides_front_facing() {
        let triangle = unit_triangle();
        let front = triangle
            .intersect(&downward_ray(0.25, 0.25), 0.0, f32::INFINITY)
            .unwrap();

        let from_below = Ray::new(Vec3::new(0.25, 0.25, -1.0), Vec3::new(0.0, 0.0, 1.0));
        let back = triangle.intersect(&from_below, 0.0, f32::INFINITY).unwrap();

        assert!(front.front_facing);
        assert!(!back.front_facing);
        assert!(triangle.geometric_normal().z > 0.0);
    }

    #[test]
    fn parallel_rays_miss() {
        let triangle = unit_triangle();
        let ray = Ray::new(Vec3::new(-1.0, 0.25, 0.0), Vec3::new(1.0, 0.0, 0.0));

        assert!(triangle.intersect(&ray, 0.0, f32::INFINITY).is_none());
    }

    #[test]
    fn the_interval_clips_hits_at_both_ends() {
        let triangle = unit_triangle();
        let ray = downward_ray(0.25, 0.25);

        assert!(triangle.intersect(&ray, 0.0, 0.5).is_none());
        assert!(triangle.intersect(&ray, 1.5, f32::INFINITY).is_none());
        assert!(triangle.intersect(&ray, 0.5, 1.5).is_some());
    }
}
