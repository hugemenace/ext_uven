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

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::math::vec2::Vec2;
use crate::pack::island::IslandSet;

// Points are rounded to this many steps per unit, so the two copies of an edge that two triangles share compare equal.
const QUANTISE_STEPS: f64 = 4096.0;

#[derive(Clone, Copy, Debug)]
struct Point {
    x: f64,
    y: f64,
}

#[derive(Clone, Copy, Debug)]
struct Segment {
    start: Point,
    end: Point,
    island: u32,
}

impl Segment {
    fn bounds(&self) -> (Point, Point) {
        (
            Point {
                x: self.start.x.min(self.end.x),
                y: self.start.y.min(self.end.y),
            },
            Point {
                x: self.start.x.max(self.end.x),
                y: self.start.y.max(self.end.y),
            },
        )
    }
}

pub struct Gaps {
    // The smallest distance found between two islands, or infinity if no
    // two islands came within `reach` of each other. Zero means an overlap.
    pub minimum: f64,
    // Per island, the distance to its nearest neighbour. Infinity for an
    // island that was not measured, or that has no neighbour within `reach`.
    pub nearest: Vec<f64>,
    pub overlapping: Vec<(u32, u32)>,
    // The smallest distance from any measured island to the image edge. Negative if an island crosses the edge.
    pub border: f64,
}

fn cross(origin: Point, first: Point, second: Point) -> f64 {
    (first.x - origin.x) * (second.y - origin.y) - (first.y - origin.y) * (second.x - origin.x)
}

fn point_segment_squared(point: Point, start: Point, end: Point) -> f64 {
    let dx = end.x - start.x;
    let dy = end.y - start.y;
    let length_squared = dx * dx + dy * dy;
    let along = if length_squared > 0.0 {
        (((point.x - start.x) * dx + (point.y - start.y) * dy) / length_squared).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let x = start.x + dx * along - point.x;
    let y = start.y + dy * along - point.y;

    x * x + y * y
}

fn segments_cross(first: &Segment, second: &Segment) -> bool {
    let a = cross(first.start, first.end, second.start);
    let b = cross(first.start, first.end, second.end);
    let c = cross(second.start, second.end, first.start);
    let d = cross(second.start, second.end, first.end);

    (a > 0.0) != (b > 0.0) && (c > 0.0) != (d > 0.0) && a != 0.0 && b != 0.0 && c != 0.0 && d != 0.0
}

fn segment_distance(first: &Segment, second: &Segment) -> f64 {
    if segments_cross(first, second) {
        return 0.0;
    }

    point_segment_squared(first.start, second.start, second.end)
        .min(point_segment_squared(first.end, second.start, second.end))
        .min(point_segment_squared(second.start, first.start, first.end))
        .min(point_segment_squared(second.end, first.start, first.end))
        .sqrt()
}

fn inside_triangle(point: Point, triangle: [Point; 3]) -> bool {
    let first = cross(triangle[0], triangle[1], point);
    let second = cross(triangle[1], triangle[2], point);
    let third = cross(triangle[2], triangle[0], point);

    (first >= 0.0 && second >= 0.0 && third >= 0.0) || (first <= 0.0 && second <= 0.0 && third <= 0.0)
}

type Key = (i64, i64);

fn quantise(point: Point) -> Key {
    (
        (point.x * QUANTISE_STEPS).round() as i64,
        (point.y * QUANTISE_STEPS).round() as i64,
    )
}

// The edges that only one of an island's triangles uses. The distance between two separate
// polygons is always reached on their boundaries, so interior edges would only cost time.
fn boundary(triangles: &[[Point; 3]], island: u32) -> Vec<Segment> {
    let mut counts: HashMap<(Key, Key), (u32, Point, Point)> = HashMap::new();

    for triangle in triangles {
        for corner in 0..3 {
            let start = triangle[corner];
            let end = triangle[(corner + 1) % 3];
            let (low, high) = (quantise(start), quantise(end));

            if low == high {
                continue;
            }

            let key = if low < high { (low, high) } else { (high, low) };
            counts.entry(key).or_insert((0, start, end)).0 += 1;
        }
    }

    counts
        .into_values()
        .filter(|&(count, _, _)| count == 1)
        .map(|(_, start, end)| Segment { start, end, island })
        .collect()
}

struct Measured {
    triangles: Vec<[Point; 3]>,
    minimum: Point,
    maximum: Point,
}

// Measures a finished layout on its polygons, in texels, with no grid in between, which is how the
// padding is defined. `uvs` is indexed like `set.uvs`. Only islands with `include` set are measured,
// so a caller can leave out stacked members, and `reach` is how far to look for a neighbour.
pub fn measure(set: &IslandSet, uvs: &[Vec2], include: &[bool], width: u32, height: u32, reach: f64) -> Gaps {
    let scale = Point {
        x: width as f64,
        y: height as f64,
    };
    let to_texels = |uv: Vec2| Point {
        x: uv.x as f64 * scale.x,
        y: uv.y as f64 * scale.y,
    };

    let measured: Vec<Option<Measured>> = set
        .islands
        .par_iter()
        .enumerate()
        .map(|(index, island)| {
            if !include[index] || island.triangles.is_empty() {
                return None;
            }

            let triangles: Vec<[Point; 3]> = island
                .triangles
                .iter()
                .map(|&triangle| set.triangles[triangle as usize].map(|corner| to_texels(uvs[corner as usize])))
                .collect();

            let mut minimum = Point {
                x: f64::INFINITY,
                y: f64::INFINITY,
            };
            let mut maximum = Point {
                x: f64::NEG_INFINITY,
                y: f64::NEG_INFINITY,
            };

            for point in triangles.iter().flatten() {
                minimum.x = minimum.x.min(point.x);
                minimum.y = minimum.y.min(point.y);
                maximum.x = maximum.x.max(point.x);
                maximum.y = maximum.y.max(point.y);
            }

            Some(Measured {
                triangles,
                minimum,
                maximum,
            })
        })
        .collect();

    let border = measured
        .iter()
        .flatten()
        .map(|island| {
            island
                .minimum
                .x
                .min(island.minimum.y)
                .min(scale.x - island.maximum.x)
                .min(scale.y - island.maximum.y)
        })
        .fold(f64::INFINITY, f64::min);

    let segments: Vec<Segment> = measured
        .par_iter()
        .enumerate()
        .flat_map_iter(|(index, island)| {
            island
                .as_ref()
                .map(|island| boundary(&island.triangles, index as u32))
                .unwrap_or_default()
        })
        .collect();

    let cell = reach.max(1.0);
    let cell_of = |value: f64| (value / cell).floor() as i64;
    let mut grid: HashMap<(i64, i64), Vec<u32>> = HashMap::new();

    for (index, segment) in segments.iter().enumerate() {
        let (low, high) = segment.bounds();

        for cell_y in cell_of(low.y)..=cell_of(high.y) {
            for cell_x in cell_of(low.x)..=cell_of(high.x) {
                grid.entry((cell_x, cell_y)).or_default().push(index as u32);
            }
        }
    }

    let mut nearest = vec![f64::INFINITY; set.islands.len()];
    let per_segment: Vec<(u32, f64, Vec<u32>)> = segments
        .par_iter()
        .map(|segment| {
            let (low, high) = segment.bounds();
            let mut best = f64::INFINITY;
            let mut crossed: Vec<u32> = Vec::new();

            for cell_y in cell_of(low.y - reach)..=cell_of(high.y + reach) {
                for cell_x in cell_of(low.x - reach)..=cell_of(high.x + reach) {
                    let Some(bucket) = grid.get(&(cell_x, cell_y)) else {
                        continue;
                    };

                    for &other_index in bucket {
                        let other = &segments[other_index as usize];

                        if other.island == segment.island {
                            continue;
                        }

                        let (other_low, other_high) = other.bounds();

                        if other_low.x > high.x + reach
                            || other_high.x < low.x - reach
                            || other_low.y > high.y + reach
                            || other_high.y < low.y - reach
                        {
                            continue;
                        }

                        let distance = segment_distance(segment, other);

                        if distance == 0.0 {
                            crossed.push(other.island);
                        }

                        if distance <= reach {
                            best = best.min(distance);
                        }
                    }
                }
            }

            (segment.island, best, crossed)
        })
        .collect();

    let mut overlapping: HashSet<(u32, u32)> = HashSet::new();

    for (island, best, crossed) in per_segment {
        let slot = &mut nearest[island as usize];
        *slot = slot.min(best);

        for other in crossed {
            overlapping.insert((island.min(other), island.max(other)));
        }
    }

    // An island entirely inside another crosses none of its edges, so
    // containment is tested separately, on the pairs whose boxes overlap.
    let mut order: Vec<usize> = (0..measured.len()).filter(|&index| measured[index].is_some()).collect();
    order.sort_by(|&left, &right| {
        let left = measured[left].as_ref().expect("filtered").minimum.x;
        let right = measured[right].as_ref().expect("filtered").minimum.x;

        left.total_cmp(&right)
    });

    for (position, &first) in order.iter().enumerate() {
        let outer = measured[first].as_ref().expect("filtered");

        for &second in &order[position + 1..] {
            let inner = measured[second].as_ref().expect("filtered");

            if inner.minimum.x > outer.maximum.x {
                break;
            }

            if inner.minimum.y > outer.maximum.y || inner.maximum.y < outer.minimum.y {
                continue;
            }

            let contains = |container: &Measured, contained: &Measured| {
                let probe = contained.triangles[0][0];

                container
                    .triangles
                    .iter()
                    .any(|&triangle| inside_triangle(probe, triangle))
            };

            if contains(outer, inner) || contains(inner, outer) {
                overlapping.insert((first.min(second) as u32, first.max(second) as u32));
            }
        }
    }

    let mut overlapping: Vec<(u32, u32)> = overlapping.into_iter().collect();
    overlapping.sort_unstable();

    for &(first, second) in &overlapping {
        nearest[first as usize] = 0.0;
        nearest[second as usize] = 0.0;
    }

    let minimum = nearest.iter().copied().fold(f64::INFINITY, f64::min);

    Gaps {
        minimum,
        nearest,
        overlapping,
        border,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::input::PackMesh;
    use crate::pack::island::extract;

    // One island per quad, each given in texels on a 1000 × 1000 image.
    fn quads(rectangles: &[(f32, f32, f32, f32)]) -> (IslandSet, Vec<Vec2>) {
        let mut triangle_loops = Vec::new();
        let mut triangle_vertices = Vec::new();
        let mut triangle_polygons = Vec::new();
        let mut corner_uvs = Vec::new();
        let mut vertex_positions = Vec::new();

        for (index, &(x, y, width, height)) in rectangles.iter().enumerate() {
            let base = corner_uvs.len() as u32;

            for (u, v) in [(x, y), (x + width, y), (x + width, y + height), (x, y + height)] {
                corner_uvs.push(Vec2::new(u / 1000.0, v / 1000.0));
                vertex_positions.push([u, v, 0.0]);
            }

            triangle_loops.push([base, base + 1, base + 2]);
            triangle_loops.push([base, base + 2, base + 3]);
            triangle_vertices.push([base, base + 1, base + 2]);
            triangle_vertices.push([base, base + 2, base + 3]);
            triangle_polygons.push(index as u32);
            triangle_polygons.push(index as u32);
        }

        let corner_count = corner_uvs.len();
        let mesh = PackMesh {
            triangle_loops,
            triangle_vertices,
            triangle_polygons,
            corner_uvs,
            vertex_positions,
            polygon_selection: vec![true; rectangles.len()],
            corner_pinned: vec![false; corner_count],
            corner_selected: vec![false; corner_count],
            polygon_stack_group: vec![0; rectangles.len()],
        };
        let set = extract(&[mesh], false);
        let uvs = set.uvs.clone();

        (set, uvs)
    }

    fn gaps(rectangles: &[(f32, f32, f32, f32)]) -> Gaps {
        let (set, uvs) = quads(rectangles);
        let include = vec![true; set.islands.len()];

        measure(&set, &uvs, &include, 1000, 1000, 64.0)
    }

    #[test]
    fn two_squares_side_by_side_are_their_axis_gap_apart() {
        let result = gaps(&[(100.0, 100.0, 50.0, 50.0), (166.0, 120.0, 50.0, 50.0)]);

        assert!((result.minimum - 16.0).abs() < 1e-3, "{}", result.minimum);
        assert!(result.overlapping.is_empty());
        assert!((result.border - 100.0).abs() < 1e-3);
    }

    #[test]
    fn diagonal_neighbours_are_measured_corner_to_corner() {
        let result = gaps(&[(100.0, 100.0, 50.0, 50.0), (162.0, 159.0, 50.0, 50.0)]);

        assert!((result.minimum - 15.0).abs() < 1e-3, "{}", result.minimum);
    }

    #[test]
    fn a_neighbour_beyond_the_reach_is_not_reported() {
        let result = gaps(&[(100.0, 100.0, 50.0, 50.0), (400.0, 400.0, 50.0, 50.0)]);

        assert!(result.minimum.is_infinite());
    }

    #[test]
    fn crossing_islands_overlap() {
        let result = gaps(&[(100.0, 100.0, 50.0, 50.0), (140.0, 120.0, 50.0, 50.0)]);

        assert_eq!(result.minimum, 0.0);
        assert_eq!(result.overlapping.len(), 1);
    }

    #[test]
    fn an_island_wholly_inside_another_overlaps() {
        let result = gaps(&[(100.0, 100.0, 300.0, 300.0), (200.0, 200.0, 10.0, 10.0)]);

        assert_eq!(result.minimum, 0.0);
        assert_eq!(result.overlapping.len(), 1);
    }

    #[test]
    fn an_island_crossing_the_sheet_edge_has_a_negative_border() {
        let result = gaps(&[(-5.0, 100.0, 50.0, 50.0)]);

        assert!((result.border + 5.0).abs() < 1e-3);
    }

    #[test]
    fn the_minimum_matches_a_brute_force_scan() {
        let mut state = 0x2545f4914f6cdd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;

            (state % 10_000) as f32 / 10_000.0
        };

        let rectangles: Vec<(f32, f32, f32, f32)> = (0..40)
            .map(|_| (next() * 900.0, next() * 900.0, 5.0 + next() * 40.0, 5.0 + next() * 40.0))
            .collect();

        let (set, uvs) = quads(&rectangles);
        let include = vec![true; set.islands.len()];
        let result = measure(&set, &uvs, &include, 1000, 1000, 2000.0);

        let mut brute = f64::INFINITY;

        for first in 0..rectangles.len() {
            for second in first + 1..rectangles.len() {
                let (ax, ay, aw, ah) = rectangles[first];
                let (bx, by, bw, bh) = rectangles[second];
                let dx = (bx - (ax + aw)).max(ax - (bx + bw)).max(0.0) as f64;
                let dy = (by - (ay + ah)).max(ay - (by + bh)).max(0.0) as f64;

                brute = brute.min((dx * dx + dy * dy).sqrt());
            }
        }

        assert!(
            (result.minimum - brute).abs() < 1e-2,
            "{} against {}",
            result.minimum,
            brute
        );
    }
}
