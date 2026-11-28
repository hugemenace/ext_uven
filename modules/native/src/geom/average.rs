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

use crate::math::aabb::Aabb3;
use crate::math::vec3::Vec3;

// The weld radius, as a fraction of the low-poly's bounding box diagonal. Small enough that two distinct vertices
// never merge, and large enough to cover the float error between corners that Blender treats as coincident.
const WELD_FRACTION: f32 = 1e-5;

// One normal per vertex, in `positions` order, that does not depend on how the mesh is
// split. Blender only returns split normals once an edge is sharp or a face is flat-shaded,
// and a cage built from those splits into separate slabs at every convex edge. So this is
// derived from the positions and the triangulation alone, which no smoothing split changes.
//
// Vertices are welded by position first, then each triangle around a vertex adds its
// geometric normal, weighted by its angle at that corner. The angle is used and not the area,
// so one long thin triangle cannot outweigh a fan of small ones around the same vertex.
pub fn averaged_normals(positions: &[Vec3], triangles: &[[u32; 3]]) -> Vec<Vec3> {
    let groups = weld(positions);
    let mut accumulated = vec![Vec3::ZERO; positions.len()];

    for triangle in triangles {
        let corners = [
            positions[triangle[0] as usize],
            positions[triangle[1] as usize],
            positions[triangle[2] as usize],
        ];

        let normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]);
        let length = normal.length();

        if length <= 0.0 {
            continue;
        }

        let normal = normal * (1.0 / length);

        for corner in 0..3 {
            let angle = corner_angle(corners, corner);

            if angle > 0.0 {
                let group = groups[triangle[corner] as usize] as usize;
                accumulated[group] = accumulated[group] + normal * angle;
            }
        }
    }

    // A group whose contributions cancelled, or that no triangle
    // uses, is left at zero, which callers read as no direction.
    (0..positions.len())
        .map(|vertex| {
            let normal = accumulated[groups[vertex] as usize];

            if normal.length() > 0.0 {
                normal.normalised()
            } else {
                Vec3::ZERO
            }
        })
        .collect()
}

// Maps every vertex to the index of the first vertex it coincides with, so a group is identified by its lowest member.
//
// Cells are one weld radius across, and each vertex checks all 27 cells around it.
// Checking only its own cell would be cheaper and wrong: a coincident pair on either side
// of a cell boundary would stay unwelded, at exactly the hard edges this exists to close.
pub fn weld(positions: &[Vec3]) -> Vec<u32> {
    let radius = weld_radius(positions);
    let mut cells: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
    let mut groups = vec![0u32; positions.len()];

    for (index, position) in positions.iter().enumerate() {
        let cell = cell_of(*position, radius);
        let mut group = index as u32;

        'probe: for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    let neighbour = [cell[0] + x, cell[1] + y, cell[2] + z];

                    let Some(members) = cells.get(&neighbour) else {
                        continue;
                    };

                    for &member in members {
                        if (positions[member as usize] - *position).length() <= radius {
                            group = groups[member as usize];
                            break 'probe;
                        }
                    }
                }
            }
        }

        groups[index] = group;
        cells.entry(cell).or_default().push(index as u32);
    }

    groups
}

fn weld_radius(positions: &[Vec3]) -> f32 {
    let mut bounds = Aabb3::empty();

    for position in positions {
        bounds.expand(*position);
    }

    if !bounds.is_valid() {
        return WELD_FRACTION;
    }

    // The minimum keeps a mesh collapsed to a single point from welding with a zero radius.
    (bounds.size().length() * WELD_FRACTION).max(f32::MIN_POSITIVE)
}

fn cell_of(position: Vec3, radius: f32) -> [i32; 3] {
    [
        (position.x / radius).floor() as i32,
        (position.y / radius).floor() as i32,
        (position.z / radius).floor() as i32,
    ]
}

// Only reached for triangles with area, so neither edge can be zero length.
fn corner_angle(corners: [Vec3; 3], corner: usize) -> f32 {
    let apex = corners[corner];
    let first = (corners[(corner + 1) % 3] - apex).normalised();
    let second = (corners[(corner + 2) % 3] - apex).normalised();

    first.dot(second).clamp(-1.0, 1.0).acos()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Two unit quads meeting at a right angle, split along the shared edge so the faces
    // share no vertex indices, which is what flat shading or a sharp edge produces.
    fn split_roof() -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let positions = vec![
            Vec3::new(-1.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 1.0, 1.0),
            Vec3::new(-1.0, 1.0, 1.0),
            // Coincident with the two vertices above it, but with separate indices.
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 1.0, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
        ];

        let triangles = vec![[0, 1, 2], [0, 2, 3], [4, 7, 6], [4, 6, 5]];

        (positions, triangles)
    }

    fn welded_roof() -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let positions = vec![
            Vec3::new(-1.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 1.0, 1.0),
            Vec3::new(-1.0, 1.0, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 0.0),
        ];

        let triangles = vec![[0, 1, 2], [0, 2, 3], [1, 5, 4], [1, 4, 2]];

        (positions, triangles)
    }

    #[test]
    fn a_flat_sheet_averages_to_its_own_normal() {
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let normals = averaged_normals(&positions, &[[0, 1, 2], [0, 2, 3]]);

        for normal in normals {
            assert!((normal.z - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn a_split_edge_averages_across_the_split() {
        let (positions, triangles) = split_roof();
        let normals = averaged_normals(&positions, &triangles);

        // Vertices 1, 2, 4 and 5 are the ridge: two coincident pairs,
        // which must all agree on the bisector and not on either face.
        let bisector = Vec3::new(1.0, 0.0, 1.0).normalised();

        for ridge in [1, 2, 4, 5] {
            assert!(
                normals[ridge].dot(bisector) > 1.0 - 1e-5,
                "vertex {ridge} is {:?}",
                normals[ridge]
            );
        }

        assert!((normals[0].z - 1.0).abs() < 1e-5);
        assert!((normals[7].x - 1.0).abs() < 1e-5);
    }

    #[test]
    fn splitting_a_mesh_does_not_change_its_averaged_normals() {
        let (split_positions, split_triangles) = split_roof();
        let (welded_positions, welded_triangles) = welded_roof();

        let split = averaged_normals(&split_positions, &split_triangles);
        let welded = averaged_normals(&welded_positions, &welded_triangles);

        // The same points with different indices, so they are compared by position.
        for (position, normal) in welded_positions.iter().zip(&welded) {
            let matched = split_positions
                .iter()
                .zip(&split)
                .find(|(candidate, _)| (**candidate - *position).length() < 1e-6)
                .expect("every welded vertex exists in the split mesh");

            assert!(matched.1.dot(*normal) > 1.0 - 1e-5, "at {position:?}");
        }
    }

    // Area weighting fails this test.
    #[test]
    fn the_weighting_ignores_how_a_face_was_triangulated() {
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(4.0, 1.0, 1.0),
            Vec3::new(0.0, 1.0, 1.0),
        ];

        let one_way = averaged_normals(&positions, &[[0, 1, 2], [0, 2, 3]]);
        let other_way = averaged_normals(&positions, &[[0, 1, 3], [1, 2, 3]]);

        for vertex in 0..positions.len() {
            assert!(one_way[vertex].dot(other_way[vertex]) > 1.0 - 1e-5, "vertex {vertex}");
        }
    }

    #[test]
    fn a_vertex_no_triangle_uses_has_no_direction() {
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(5.0, 5.0, 5.0),
        ];
        let normals = averaged_normals(&positions, &[[0, 1, 2]]);

        assert!((normals[0].z - 1.0).abs() < 1e-6);
        assert_eq!(normals[3], Vec3::ZERO);
    }

    #[test]
    fn degenerate_triangles_contribute_nothing() {
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(2.0, 0.0, 0.0),
        ];

        // The second triangle is a sliver of zero area.
        let normals = averaged_normals(&positions, &[[0, 1, 2], [0, 1, 3]]);

        assert!((normals[0].z - 1.0).abs() < 1e-6);
        assert!((normals[1].z - 1.0).abs() < 1e-6);
    }

    // A ridge at the origin is on a cell boundary, so this case does happen.
    #[test]
    fn coincident_vertices_weld_across_a_cell_boundary() {
        let positions = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(-1e-9, -1e-9, -1e-9),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];

        let normals = averaged_normals(&positions, &[[0, 2, 3], [1, 4, 2]]);

        assert!(normals[0].dot(normals[1]) > 1.0 - 1e-6);
    }
}
