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

use std::collections::HashSet;

use rayon::prelude::*;

use crate::geom::mesh::BakeMesh;
use crate::math::aabb::Aabb3;
use crate::math::vec3::Vec3;

// The orientations the contact count is taken over. 512 keeps the brightness along a straight edge within a
// few percent, and the edge-to-corner ratio moves by less than a percent between 256 and 2048 orientations.
pub const CONTACT_DIRECTIONS: usize = 512;

// The directions whose support points the hull is built from. A hull vertex is missed only if its normal cone
// holds none of them, which on a curved surface moves the hull inward by about 0.08% of the curve's radius.
pub const HULL_DIRECTIONS: usize = 2048;

// A falloff of zero is this fraction of the largest side of the high-polys' bounds.
pub const AUTOMATIC_FALLOFF: f32 = 0.01;

// The smallest falloff, so a set with no size still divides by a number above zero.
const MINIMUM_FALLOFF: f32 = 1e-6;

// The hull's tolerance, as a fraction of its size. A point closer than this to a face's plane is not outside it.
const COPLANAR: f64 = 1e-9;

// Two hull faces with normals closer than this are one plane, so a flat
// face that the hull split into triangles is tested once in the shader.
const SAME_NORMAL: f64 = 1e-9;

// Vertices per parallel task when the supports are measured.
const SUPPORT_CHUNK: usize = 4096;

// A sample this close to the support point of an orientation needs no tipping to touch in that orientation.
pub const MINIMUM_REACH: f32 = 1e-12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExposureMode {
    Contact,
    Distance,
}

// One hull, as the resolve reads it. `directions` is each contact orientation with its support in `w`, and `points` is
// the vertex that is lowest in that orientation. `planes` are the hull's faces, as an outward normal and an offset.
//
// A hull with no planes is flat, or a line or a point. Every point of the high-poly is on such a hull.
#[derive(Clone, Debug, Default)]
pub struct Hull {
    pub directions: Vec<[f32; 4]>,
    pub points: Vec<[f32; 4]>,
    pub planes: Vec<[f32; 4]>,
}

impl Hull {
    pub fn of(highs: &[&BakeMesh]) -> Hull {
        let positions: Vec<&[Vec3]> = highs.iter().map(|high| high.vertex_positions.as_slice()).collect();

        Hull::from_positions(&positions)
    }

    pub fn from_positions(positions: &[&[Vec3]]) -> Hull {
        let contact = fibonacci(CONTACT_DIRECTIONS);
        let directions: Vec<Vec3> = contact.iter().chain(&fibonacci(HULL_DIRECTIONS)).copied().collect();
        let supports = supports(positions, &directions);

        if supports.is_empty() {
            return Hull::default();
        }

        let mut corners: Vec<Vec3> = supports.iter().map(|(_, point)| *point).collect();

        corners.sort_by(|one, other| {
            one.x
                .total_cmp(&other.x)
                .then(one.y.total_cmp(&other.y))
                .then(one.z.total_cmp(&other.z))
        });
        corners.dedup();

        Hull {
            directions: contact
                .iter()
                .zip(&supports)
                .map(|(direction, (support, _))| [direction.x, direction.y, direction.z, *support])
                .collect(),
            points: supports[..CONTACT_DIRECTIONS]
                .iter()
                .map(|(_, point)| [point.x, point.y, point.z, 0.0])
                .collect(),
            planes: hull_planes(&corners),
        }
    }

    // How far inside the hull a point is. A point outside the hull, which only rounding
    // can produce for a point of the high-poly, is on it. For a point inside a convex
    // hull, the distance to its surface is the distance to the nearest face's plane.
    pub fn depth(&self, point: Vec3) -> f32 {
        let nearest = self
            .planes
            .iter()
            .map(|plane| plane[3] - (plane[0] * point.x + plane[1] * point.y + plane[2] * point.z))
            .fold(f32::INFINITY, f32::min);

        match nearest.is_finite() {
            true => nearest.max(0.0),
            false => 0.0,
        }
    }

    // The mean, over every contact orientation, of how near the object is to touching the floor at `point` in that
    // orientation. The angle the object must tip through is estimated from the orientation's support point alone: the
    // object must turn far enough that `point` is as low as that vertex. It is a lower bound, since another vertex can
    // also hold `point` off the floor, so the count fades from an edge onto its faces and does not drop at the edge.
    //
    // `resolve_exposure.slang` makes the same estimate. This copy measures the corner that the map is normalised to.
    pub fn contact(&self, point: Vec3, spread: f32) -> f32 {
        let total: f32 = self
            .directions
            .iter()
            .zip(&self.points)
            .map(|(direction, support)| {
                let gap = (direction[3] - Vec3::new(direction[0], direction[1], direction[2]).dot(point)).max(0.0);
                let reach = (Vec3::new(support[0], support[1], support[2]) - point).length();
                let tip = match reach > MINIMUM_REACH {
                    true => (gap / reach).min(1.0).asin(),
                    false => 0.0,
                };

                (1.0 - tip / spread).clamp(0.0, 1.0)
            })
            .sum();

        total / self.directions.len().max(1) as f32
    }
}

// The contact count at a corner of a box. The map is divided by this, so white is as exposed
// as a right-angled corner whatever the spread is, and a sharper spike than that clips.
pub fn corner_contact(spread: f32) -> f32 {
    let corners: Vec<Vec3> = (0..8)
        .map(|index| Vec3::new((index & 1) as f32, ((index >> 1) & 1) as f32, ((index >> 2) & 1) as f32))
        .collect();
    let hull = Hull::from_positions(&[&corners]);

    hull.contact(Vec3::splat(1.0), spread)
}

// The falloff of a set whose falloff is zero. It comes from every high-poly in the set and not
// from one hull, so an isolated group's falloff is the same depth as the rest of the set's.
pub fn automatic_falloff(bounds: &Aabb3) -> f32 {
    let size = bounds.size();

    (size.x.max(size.y).max(size.z) * AUTOMATIC_FALLOFF).max(MINIMUM_FALLOFF)
}

// Evenly spread directions over the sphere, in a fixed order, so every bake samples the same orientations.
pub fn fibonacci(count: usize) -> Vec<Vec3> {
    let golden_angle = std::f32::consts::PI * (3.0 - 5.0f32.sqrt());

    (0..count)
        .map(|index| {
            let z = 1.0 - 2.0 * (index as f32 + 0.5) / count as f32;
            let radius = (1.0 - z * z).max(0.0).sqrt();
            let angle = golden_angle * index as f32;

            Vec3::new(radius * angle.cos(), radius * angle.sin(), z)
        })
        .collect()
}

// The furthest vertex along each direction, and how far along it the vertex is. The chunks are
// combined in parallel, so a tie goes to the lower vertex index, to give the same point on every run.
fn supports(positions: &[&[Vec3]], directions: &[Vec3]) -> Vec<(f32, Vec3)> {
    let chunks: Vec<(usize, &[Vec3])> = positions
        .iter()
        .flat_map(|slice| slice.chunks(SUPPORT_CHUNK))
        .scan(0, |start, chunk| {
            let first = *start;

            *start += chunk.len();

            Some((first, chunk))
        })
        .collect();

    if chunks.is_empty() {
        return Vec::new();
    }

    let best = chunks
        .par_iter()
        .map(|(first, chunk)| {
            directions
                .iter()
                .map(|direction| {
                    let mut best = (f32::NEG_INFINITY, usize::MAX);

                    for (offset, position) in chunk.iter().enumerate() {
                        let along = direction.dot(*position);

                        if along > best.0 {
                            best = (along, first + offset);
                        }
                    }

                    best
                })
                .collect::<Vec<(f32, usize)>>()
        })
        .reduce_with(|one, other| {
            one.into_iter()
                .zip(other)
                .map(
                    |(one, other)| match other.0 > one.0 || (other.0 == one.0 && other.1 < one.1) {
                        true => other,
                        false => one,
                    },
                )
                .collect()
        })
        .unwrap_or_default();
    let all: Vec<Vec3> = chunks.iter().flat_map(|(_, chunk)| chunk.iter().copied()).collect();

    best.into_iter().map(|(support, index)| (support, all[index])).collect()
}

type Point = [f64; 3];

fn subtract(one: Point, other: Point) -> Point {
    [one[0] - other[0], one[1] - other[1], one[2] - other[2]]
}

fn dot(one: Point, other: Point) -> f64 {
    one[0] * other[0] + one[1] * other[1] + one[2] * other[2]
}

fn cross(one: Point, other: Point) -> Point {
    [
        one[1] * other[2] - one[2] * other[1],
        one[2] * other[0] - one[0] * other[2],
        one[0] * other[1] - one[1] * other[0],
    ]
}

fn length(vector: Point) -> f64 {
    dot(vector, vector).sqrt()
}

struct Face {
    corners: [usize; 3],
    normal: Point,
    offset: f64,
}

impl Face {
    // `None` for a face with no area, which has no plane. Its neighbours still enclose the hull.
    fn new(points: &[Point], corners: [usize; 3], inside: Point) -> Option<Face> {
        let [a, b, c] = corners.map(|corner| points[corner]);
        let normal = cross(subtract(b, a), subtract(c, a));
        let area = length(normal);

        if area <= 0.0 {
            return None;
        }

        let normal = normal.map(|component| component / area);
        let offset = dot(normal, a);

        // The corners are wound so the normal faces out. The check against a point
        // inside the hull corrects a face whose winding rounding has flipped.
        match dot(normal, inside) > offset {
            true => Some(Face {
                corners: [corners[0], corners[2], corners[1]],
                normal: normal.map(|component| -component),
                offset: -offset,
            }),
            false => Some(Face {
                corners,
                normal,
                offset,
            }),
        }
    }

    fn above(&self, point: Point) -> f64 {
        dot(self.normal, point) - self.offset
    }
}

// The planes of the convex hull of a few thousand points, built one point at a time. Each point removes
// the faces it can see and joins the edge around them to itself. Points that are not all in one plane
// can still be too few or too close together to enclose any volume, and then there are no planes.
fn hull_planes(corners: &[Vec3]) -> Vec<[f32; 4]> {
    let points: Vec<Point> = corners
        .iter()
        .map(|corner| [f64::from(corner.x), f64::from(corner.y), f64::from(corner.z)])
        .collect();

    if points.len() < 4 {
        return Vec::new();
    }

    let low = points.iter().fold([f64::INFINITY; 3], |low, point| {
        [low[0].min(point[0]), low[1].min(point[1]), low[2].min(point[2])]
    });
    let high = points.iter().fold([f64::NEG_INFINITY; 3], |high, point| {
        [high[0].max(point[0]), high[1].max(point[1]), high[2].max(point[2])]
    });
    let tolerance = length(subtract(high, low)) * COPLANAR;
    let Some(simplex) = simplex(&points, tolerance) else {
        return Vec::new();
    };
    let inside = simplex
        .iter()
        .fold([0.0; 3], |sum, corner| {
            let point = points[*corner];

            [sum[0] + point[0], sum[1] + point[1], sum[2] + point[2]]
        })
        .map(|component| component / 4.0);
    let [a, b, c, d] = simplex;
    let mut faces: Vec<Face> = [[a, b, c], [a, b, d], [a, c, d], [b, c, d]]
        .into_iter()
        .filter_map(|corners| Face::new(&points, corners, inside))
        .collect();

    for (index, point) in points.iter().enumerate() {
        if simplex.contains(&index) {
            continue;
        }

        let visible: Vec<bool> = faces.iter().map(|face| face.above(*point) > tolerance).collect();

        if !visible.contains(&true) {
            continue;
        }

        // An edge of a visible face is on the horizon if the face across it is hidden,
        // which is when no visible face holds the same edge in the other direction.
        let edges: HashSet<(usize, usize)> = faces
            .iter()
            .zip(&visible)
            .filter(|(_, seen)| **seen)
            .flat_map(|(face, _)| {
                let [a, b, c] = face.corners;

                [(a, b), (b, c), (c, a)]
            })
            .collect();
        let mut horizon: Vec<(usize, usize)> = edges
            .iter()
            .filter(|(from, to)| !edges.contains(&(*to, *from)))
            .copied()
            .collect();

        // The set has no order, so the horizon is sorted, to build the same faces on every run.
        horizon.sort_unstable();

        let mut kept: Vec<Face> = faces
            .into_iter()
            .zip(visible)
            .filter(|(_, seen)| !seen)
            .map(|(face, _)| face)
            .collect();

        kept.extend(
            horizon
                .into_iter()
                .filter_map(|(from, to)| Face::new(&points, [from, to, index], inside)),
        );
        faces = kept;
    }

    let mut planes: Vec<(Point, f64)> = Vec::new();

    for face in &faces {
        let repeated = planes.iter().any(|(normal, offset)| {
            dot(*normal, face.normal) > 1.0 - SAME_NORMAL && (offset - face.offset).abs() <= tolerance
        });

        if !repeated {
            planes.push((face.normal, face.offset));
        }
    }

    planes
        .into_iter()
        .map(|(normal, offset)| [normal[0] as f32, normal[1] as f32, normal[2] as f32, offset as f32])
        .collect()
}

// Four points that enclose a volume: the two furthest apart along X, the point furthest
// from the line between them, and the point furthest from the plane through all three.
fn simplex(points: &[Point], tolerance: f64) -> Option<[usize; 4]> {
    let furthest = |score: &dyn Fn(Point) -> f64| {
        points
            .iter()
            .enumerate()
            .map(|(index, point)| (score(*point), index))
            .fold(
                (f64::NEG_INFINITY, 0),
                |best, next| if next.0 > best.0 { next } else { best },
            )
    };
    let (_, a) = furthest(&|point| -point[0]);
    let (_, b) = furthest(&|point| length(subtract(point, points[a])));
    let line = subtract(points[b], points[a]);
    let (along, c) =
        furthest(&|point| length(cross(line, subtract(point, points[a]))) / length(line).max(f64::MIN_POSITIVE));

    if along <= tolerance {
        return None;
    }

    let normal = cross(line, subtract(points[c], points[a]));
    let normal = normal.map(|component| component / length(normal));
    let (height, d) = furthest(&|point| dot(normal, subtract(point, points[a])).abs());

    if height <= tolerance {
        return None;
    }

    Some([a, b, c, d])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_points(low: Vec3, high: Vec3, steps: usize) -> Vec<Vec3> {
        let mut points = Vec::new();

        for x in 0..steps {
            for y in 0..steps {
                for z in 0..steps {
                    let fraction = |step: usize| step as f32 / (steps - 1) as f32;

                    points.push(Vec3::new(
                        low.x + (high.x - low.x) * fraction(x),
                        low.y + (high.y - low.y) * fraction(y),
                        low.z + (high.z - low.z) * fraction(z),
                    ));
                }
            }
        }

        points
    }

    fn cube() -> Hull {
        Hull::from_positions(&[&box_points(Vec3::splat(-0.5), Vec3::splat(0.5), 6)])
    }

    // An L: a block with a quarter cut from one corner, so its notch is inside the hull.
    fn l_shape() -> Hull {
        let long = box_points(Vec3::new(-0.5, -0.5, -0.5), Vec3::new(0.5, 0.0, 0.5), 6);
        let short = box_points(Vec3::new(-0.5, 0.0, -0.5), Vec3::new(0.0, 0.5, 0.5), 6);

        Hull::from_positions(&[&long, &short])
    }

    fn cylinder() -> Vec<Vec3> {
        let mut points = Vec::new();

        for ring in 0..5 {
            for step in 0..48 {
                let angle = step as f32 / 48.0 * std::f32::consts::TAU;

                points.push(Vec3::new(
                    0.3 * angle.cos(),
                    0.3 * angle.sin(),
                    ring as f32 * 0.25 - 0.5,
                ));
            }
        }

        points
    }

    fn contact(hull: &Hull, point: Vec3) -> f32 {
        hull.contact(point, 15f32.to_radians()) / corner_contact(15f32.to_radians())
    }

    #[test]
    fn the_directions_are_unit_length_and_cover_both_poles() {
        let directions = fibonacci(CONTACT_DIRECTIONS);

        assert!(
            directions
                .iter()
                .all(|direction| (direction.length() - 1.0).abs() < 1e-5)
        );
        assert!(directions.iter().any(|direction| direction.z > 0.99));
        assert!(directions.iter().any(|direction| direction.z < -0.99));
    }

    // A face split into triangles is one plane, so the shader tests each of the cube's faces once.
    #[test]
    fn a_cubes_hull_is_its_six_faces() {
        assert_eq!(cube().planes.len(), 6);
    }

    #[test]
    fn every_point_of_the_shape_is_inside_its_hull() {
        for points in [box_points(Vec3::splat(-0.5), Vec3::splat(0.5), 6), cylinder()] {
            let hull = Hull::from_positions(&[&points]);

            for point in &points {
                for plane in &hull.planes {
                    let above = plane[0] * point.x + plane[1] * point.y + plane[2] * point.z - plane[3];

                    assert!(above < 1e-5, "{point:?} is {above} outside a face");
                }
            }
        }
    }

    // Every point of a flat face is on the hull, however large the face is.
    #[test]
    fn a_face_of_the_hull_is_at_zero_depth() {
        let hull = cube();

        assert!(hull.depth(Vec3::new(0.5, 0.0, 0.0)) < 1e-6);
        assert!(hull.depth(Vec3::new(0.5, 0.3, -0.2)) < 1e-6);
        assert!((hull.depth(Vec3::new(0.4, 0.0, 0.0)) - 0.1).abs() < 1e-5);
    }

    #[test]
    fn the_notch_of_an_l_is_inside_its_hull() {
        let hull = l_shape();
        // The middle of the notch's inner edge, which is nearer the face across the notch than the top or bottom.
        let expected = 0.5 / 2f32.sqrt();

        assert!((hull.depth(Vec3::new(0.0, 0.0, 0.0)) - expected).abs() < 1e-5);
        assert!(hull.depth(Vec3::new(0.5, -0.5, 0.0)) < 1e-6);
    }

    #[test]
    fn a_flat_or_degenerate_shape_has_no_planes_and_no_depth() {
        let square = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.5, 0.5, 0.0),
        ];
        let line = [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(2.0, 2.0, 2.0),
        ];

        for points in [&square[..], &line[..], &[Vec3::splat(1.0)][..]] {
            let hull = Hull::from_positions(&[points]);

            assert!(hull.planes.is_empty());
            assert_eq!(hull.depth(Vec3::new(0.5, 0.5, 0.0)), 0.0);
        }

        assert!(Hull::from_positions(&[]).directions.is_empty());
    }

    // The values the prototype of the map measured, at a spread of 15°.
    #[test]
    fn a_corner_is_white_and_an_edge_is_brighter_than_a_face() {
        let hull = cube();
        let corner = contact(&hull, Vec3::splat(0.5));
        let edge = contact(&hull, Vec3::new(0.5, 0.5, 0.0));
        let face = contact(&hull, Vec3::new(0.5, 0.0, 0.0));

        assert!((corner - 1.0).abs() < 1e-5, "{corner}");
        assert!((0.15..0.35).contains(&edge), "{edge}");
        assert!(face < 0.1, "{face}");
    }

    // Contact is relative to a corner, so the same shape at any size reads the same.
    #[test]
    fn contact_does_not_depend_on_the_shapes_size() {
        let small = Hull::from_positions(&[&box_points(Vec3::splat(-0.05), Vec3::splat(0.05), 6)]);
        let large = cube();

        let one = contact(&small, Vec3::new(0.05, 0.05, 0.0));
        let other = contact(&large, Vec3::new(0.5, 0.5, 0.0));

        assert!((one - other).abs() < 1e-3, "{one} against {other}");
    }

    #[test]
    fn a_wider_spread_brightens_an_edge_against_its_corner() {
        let hull = cube();
        let edge = Vec3::new(0.5, 0.5, 0.0);
        let ratio = |degrees: f32| {
            let spread = degrees.to_radians();

            hull.contact(edge, spread) / hull.contact(Vec3::splat(0.5), spread)
        };

        assert!(ratio(10.0) < ratio(15.0));
        assert!(ratio(15.0) < ratio(25.0));
    }

    #[test]
    fn two_runs_build_the_same_hull() {
        let points = cylinder();
        let one = Hull::from_positions(&[&points]);
        let other = Hull::from_positions(&[&points]);

        assert_eq!(one.planes, other.planes);
        assert_eq!(one.points, other.points);
    }

    // A mesh larger than one chunk, so the supports are combined across tasks.
    #[test]
    fn the_supports_are_the_same_split_across_meshes() {
        let points = box_points(Vec3::splat(-0.5), Vec3::splat(0.5), 24);
        let (first, second) = points.split_at(points.len() / 3);
        let whole = Hull::from_positions(&[&points]);
        let split = Hull::from_positions(&[first, second]);

        assert_eq!(whole.directions, split.directions);
        assert_eq!(whole.planes, split.planes);
    }

    #[test]
    fn the_automatic_falloff_is_a_hundredth_of_the_largest_side() {
        let mut bounds = Aabb3::empty();

        bounds.expand(Vec3::new(0.0, 0.0, 0.0));
        bounds.expand(Vec3::new(2.0, 0.5, 1.0));

        assert!((automatic_falloff(&bounds) - 0.02).abs() < 1e-6);
    }
}
