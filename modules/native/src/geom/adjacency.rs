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

use std::collections::HashMap;

use crate::geom::average;
use crate::math::vec2::Vec2;
use crate::math::vec3::Vec3;

// Two UVs closer than this are the same point. An unsplit corner is bit-identical
// on both sides, so this only has to cover the marshalling round trip.
const WELD_EPSILON: f32 = 1e-6;

// One 3D edge shared by two triangles whose UV corners do not coincide,
// which is the only place a fill may cross from one island into another.
//
// `corners` holds each side's two edge corners in the same 3D vertex order, so a point along one side maps to
// the matching point along the other. `opposite` is each side's third corner, and only says which way is inward.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeamEdge {
    pub corners: [[u32; 2]; 2],
    pub opposite: [u32; 2],
    pub triangles: [u32; 2],
}

#[derive(Clone, Copy)]
struct Side {
    corners: [u32; 2],
    opposite: u32,
    triangle: u32,
}

// Every seam edge on the mesh. An edge with one triangle is an open border, and
// an edge with three or more is non-manifold. Neither has a single other side to
// cross to, so both are left out, and the caller uses a distance transform there.
//
// Vertices are welded by position first, so a mesh that an Edge Split modifier left as
// coincident pairs still has its edges, and does not read as all border and no seam.
pub fn seam_edges(
    positions: &[Vec3],
    triangle_vertices: &[[u32; 3]],
    triangle_loops: &[[u32; 3]],
    uvs: &[Vec2],
) -> Vec<SeamEdge> {
    let edges = edge_sides(positions, triangle_vertices, triangle_loops);

    let mut seams: Vec<SeamEdge> = edges
        .values()
        .filter(|(sides, count)| *count == 2 && !meets(uvs, &sides[0], &sides[1]))
        .map(|(sides, _)| SeamEdge {
            corners: [sides[0].corners, sides[1].corners],
            opposite: [sides[0].opposite, sides[1].opposite],
            triangles: [sides[0].triangle, sides[1].triangle],
        })
        .collect();

    // The map's iteration order is not stable across runs, and a bake must be.
    seams.sort_unstable_by_key(|seam| (seam.corners[0][0], seam.corners[0][1]));

    seams
}

// Which UV chart each triangle belongs to: the connected components of the mesh once every seam edge is cut.
//
// Curvature uses this to reject a derivative between texels of two different charts. The
// rasteriser is conservative, so islands grow by about a texel, and two islands packed close
// together get touching borders whose neighbours are unrelated parts of the model. World-space
// distance cannot tell those from a real step, because the two surfaces may be millimetres apart.
//
// Charts are numbered by their lowest triangle index and not by the union-find representative,
// so the numbers do not change when the disjoint set roots a component the other way round.
pub fn chart_ids(
    positions: &[Vec3],
    triangle_vertices: &[[u32; 3]],
    triangle_loops: &[[u32; 3]],
    uvs: &[Vec2],
) -> Vec<u32> {
    let edges = edge_sides(positions, triangle_vertices, triangle_loops);
    let mut charts = DisjointSet::new(triangle_vertices.len());

    for (sides, count) in edges.values() {
        if *count == 2 && meets(uvs, &sides[0], &sides[1]) {
            charts.union(sides[0].triangle, sides[1].triangle);
        }
    }

    let mut numbers = vec![u32::MAX; triangle_vertices.len()];
    let mut next = 0;

    for triangle in 0..triangle_vertices.len() as u32 {
        let root = charts.find(triangle);

        if numbers[root as usize] == u32::MAX {
            numbers[root as usize] = next;
            next += 1;
        }

        numbers[triangle as usize] = numbers[root as usize];
    }

    numbers
}

// `count` is kept with the two sides, so callers can reject
// border and non-manifold edges, which have no single other side.
fn edge_sides(
    positions: &[Vec3],
    triangle_vertices: &[[u32; 3]],
    triangle_loops: &[[u32; 3]],
) -> HashMap<(u32, u32), ([Side; 2], u32)> {
    let groups = average::weld(positions);
    let mut edges: HashMap<(u32, u32), ([Side; 2], u32)> = HashMap::new();

    for (triangle, vertices) in triangle_vertices.iter().enumerate() {
        let loops = triangle_loops[triangle];

        for corner in 0..3 {
            let next = (corner + 1) % 3;
            let (first, second) = (groups[vertices[corner] as usize], groups[vertices[next] as usize]);

            // Two triangles wind opposite ways along a shared edge, so each side's corners
            // are ordered by the key's vertex order, to make the sides comparable.
            let side = Side {
                corners: if first <= second {
                    [loops[corner], loops[next]]
                } else {
                    [loops[next], loops[corner]]
                },
                opposite: loops[(corner + 2) % 3],
                triangle: triangle as u32,
            };

            let entry = edges
                .entry((first.min(second), first.max(second)))
                .or_insert(([side; 2], 0));

            if entry.1 < 2 {
                entry.0[entry.1 as usize] = side;
            }

            entry.1 += 1;
        }
    }

    edges
}

// Union by size with path halving. The packer has its own over UV vertices,
// and sharing one would couple the bake to the packer to save thirty lines.
struct DisjointSet {
    parents: Vec<u32>,
    sizes: Vec<u32>,
}

impl DisjointSet {
    fn new(count: usize) -> Self {
        DisjointSet {
            parents: (0..count as u32).collect(),
            sizes: vec![1; count],
        }
    }

    fn find(&mut self, mut index: u32) -> u32 {
        while self.parents[index as usize] != index {
            let grandparent = self.parents[self.parents[index as usize] as usize];
            self.parents[index as usize] = grandparent;
            index = grandparent;
        }

        index
    }

    fn union(&mut self, left: u32, right: u32) {
        let mut left = self.find(left);
        let mut right = self.find(right);

        if left == right {
            return;
        }

        if self.sizes[left as usize] < self.sizes[right as usize] {
            std::mem::swap(&mut left, &mut right);
        }

        self.parents[right as usize] = left;
        self.sizes[left as usize] += self.sizes[right as usize];
    }
}

fn meets(uvs: &[Vec2], first: &Side, second: &Side) -> bool {
    (0..2).all(|end| {
        let offset = uvs[first.corners[end] as usize] - uvs[second.corners[end] as usize];

        offset.x.abs() < WELD_EPSILON && offset.y.abs() < WELD_EPSILON
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Mesh {
        positions: Vec<Vec3>,
        triangle_vertices: Vec<[u32; 3]>,
        triangle_loops: Vec<[u32; 3]>,
        uvs: Vec<Vec2>,
    }

    fn seams_of(mesh: &Mesh) -> Vec<SeamEdge> {
        seam_edges(
            &mesh.positions,
            &mesh.triangle_vertices,
            &mesh.triangle_loops,
            &mesh.uvs,
        )
    }

    // Two triangles sharing the edge from vertex 1 to vertex 2. `split` moves the
    // second triangle's UVs away from the first's, which makes the shared edge a seam.
    fn pair(split: bool) -> Mesh {
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
        ];
        let triangle_vertices = vec![[0, 1, 2], [3, 2, 1]];
        let triangle_loops = vec![[0, 1, 2], [3, 4, 5]];
        let offset = if split { 0.5 } else { 0.0 };

        let uvs = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0 + offset, 1.0),
            Vec2::new(0.0 + offset, 1.0),
            Vec2::new(1.0 + offset, 0.0),
        ];

        Mesh {
            positions,
            triangle_vertices,
            triangle_loops,
            uvs,
        }
    }

    #[test]
    fn a_shared_edge_whose_uvs_agree_is_not_a_seam() {
        assert!(seams_of(&pair(false)).is_empty());
    }

    #[test]
    fn a_shared_edge_whose_uvs_disagree_is_a_seam() {
        let seams = seams_of(&pair(true));

        assert_eq!(seams.len(), 1);

        // Both sides list the edge in the same 3D vertex order, so the corners pair up and do not cross over.
        let seam = seams[0];
        assert_eq!(seam.corners[0], [1, 2]);
        assert_eq!(seam.corners[1], [5, 4]);
        assert_eq!(seam.opposite, [0, 3]);
        assert_eq!(seam.triangles, [0, 1]);
    }

    #[test]
    fn an_open_border_has_no_other_side_to_cross_to() {
        let positions = vec![Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)];
        let uvs = vec![Vec2::ZERO, Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)];

        assert!(seam_edges(&positions, &[[0, 1, 2]], &[[0, 1, 2]], &uvs).is_empty());
    }

    #[test]
    fn a_non_manifold_edge_is_left_out() {
        let positions = vec![
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];
        let triangle_vertices = vec![[0, 1, 2], [3, 2, 1], [4, 1, 2]];
        let triangle_loops = vec![[0, 1, 2], [3, 4, 5], [6, 7, 8]];
        let uvs: Vec<Vec2> = (0..9).map(|index| Vec2::new(index as f32, 0.0)).collect();

        assert!(seam_edges(&positions, &triangle_vertices, &triangle_loops, &uvs).is_empty());
    }

    #[test]
    fn coincident_vertices_are_one_edge() {
        let mut mesh = pair(true);

        // Vertices 1 and 2 are duplicated in place and the second triangle
        // is given the copies, which is what an Edge Split modifier leaves.
        mesh.positions.push(mesh.positions[1]);
        mesh.positions.push(mesh.positions[2]);
        mesh.triangle_vertices[1] = [3, 5, 4];

        let seams = seams_of(&mesh);

        assert_eq!(seams.len(), 1);
        assert_eq!(seams[0].corners, [[1, 2], [5, 4]]);
    }

    fn charts_of(mesh: &Mesh) -> Vec<u32> {
        chart_ids(
            &mesh.positions,
            &mesh.triangle_vertices,
            &mesh.triangle_loops,
            &mesh.uvs,
        )
    }

    #[test]
    fn two_triangles_across_a_seam_are_two_charts() {
        assert_eq!(charts_of(&pair(true)), vec![0, 1]);
    }

    #[test]
    fn two_triangles_whose_uvs_agree_are_one_chart() {
        assert_eq!(charts_of(&pair(false)), vec![0, 0]);
    }

    #[test]
    fn a_chart_crosses_coincident_vertices() {
        let mut mesh = pair(false);

        mesh.positions.push(mesh.positions[1]);
        mesh.positions.push(mesh.positions[2]);
        mesh.triangle_vertices[1] = [3, 5, 4];

        assert_eq!(charts_of(&mesh), vec![0, 0]);
    }

    #[test]
    fn the_seam_list_does_not_depend_on_the_hash_order() {
        let mut positions = Vec::new();
        let mut triangle_vertices = Vec::new();
        let mut triangle_loops = Vec::new();
        let mut uvs = Vec::new();

        // Enough split quads that a hash map's order is clearly arbitrary,
        // far enough apart that each one contributes exactly one shared edge.
        for quad in 0..64u32 {
            let vertex = quad * 4;
            let loop_index = quad * 6;
            let origin = quad as f32 * 10.0;

            positions.push(Vec3::new(origin, 0.0, 0.0));
            positions.push(Vec3::new(origin + 1.0, 0.0, 0.0));
            positions.push(Vec3::new(origin, 1.0, 0.0));
            positions.push(Vec3::new(origin + 1.0, 1.0, 0.0));

            triangle_vertices.push([vertex, vertex + 1, vertex + 2]);
            triangle_vertices.push([vertex + 3, vertex + 2, vertex + 1]);
            triangle_loops.push([loop_index, loop_index + 1, loop_index + 2]);
            triangle_loops.push([loop_index + 3, loop_index + 4, loop_index + 5]);

            for corner in 0..6 {
                uvs.push(Vec2::new(quad as f32 + corner as f32 * 0.1, corner as f32));
            }
        }

        let first = seam_edges(&positions, &triangle_vertices, &triangle_loops, &uvs);
        let second = seam_edges(&positions, &triangle_vertices, &triangle_loops, &uvs);

        assert_eq!(first.len(), 64);
        assert_eq!(first, second);
    }
}
