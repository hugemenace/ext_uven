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
use crate::geom::triangle::Triangle;
use crate::math::aabb::Aabb3;
use crate::math::vec2::Vec2;
use crate::math::vec3::Vec3;

// Loop triangles as Blender marshals them, in world space, so the rasteriser uses the
// triangulation the tangents were built from. `triangle_vertices` and `triangle_loops` are in
// step: the first indexes the vertex-domain arrays, and the second the corner-domain arrays.
//
// Several fields below are empty and not optional. An empty array means the
// caller marshalled nothing for it, and each reader handles that in its own way.
#[derive(Clone, Default)]
pub struct BakeMesh {
    pub vertex_positions: Vec<Vec3>,
    pub triangle_vertices: Vec<[u32; 3]>,
    pub triangle_loops: Vec<[u32; 3]>,
    pub triangle_polygons: Vec<u32>,
    pub corner_uvs: Vec<Vec2>,
    pub corner_normals: Vec<Vec3>,
    // Vertex normals averaged across split edges. `geom::average` computes
    // them, and only for a low-poly, which is the only mesh rays are cast from.
    pub vertex_averaged_normals: Vec<Vec3>,
    // Blender's MikkTSpace tangents, for the low-poly only.
    pub corner_tangents: Vec<Vec3>,
    pub bitangent_signs: Vec<f32>,
    pub polygon_materials: Vec<i32>,
    // One named attribute of the high-poly, widened to RGBA whatever its type was on the
    // mesh. It is indexed by corner if `attribute_corners` is set, and by vertex otherwise.
    pub attribute: Vec<[f32; 4]>,
    pub attribute_corners: bool,
    // Which source object each triangle came from. `merge` fills it,
    // and it is empty on a mesh marshalled from a single object.
    pub triangle_objects: Vec<u32>,
}

impl BakeMesh {
    pub fn triangle_count(&self) -> usize {
        self.triangle_vertices.len()
    }

    // Several marshalled meshes as one, so a group of high-poly meshes builds a single BVH,
    // and a set of low-poly meshes forms one topology for dilation to work across. Every index
    // is rebased as it is copied. A triangle left pointing at its old mesh's corners reads a
    // neighbour's value without crashing, so the offset arithmetic is kept in one place.
    //
    // This copies everything, so a caller with one mesh should use that mesh directly.
    pub fn merge(meshes: &[&BakeMesh]) -> BakeMesh {
        let mut merged = BakeMesh {
            attribute_corners: meshes.first().is_some_and(|mesh| mesh.attribute_corners),
            ..Default::default()
        };

        // A field missing from any one mesh must be missing from the merge, because a
        // half-filled corner array would be indexed by triangles whose own mesh never had it.
        let uvs = meshes.iter().all(|mesh| !mesh.corner_uvs.is_empty());
        let tangents = meshes.iter().all(|mesh| !mesh.corner_tangents.is_empty());
        let averaged = meshes.iter().all(|mesh| !mesh.vertex_averaged_normals.is_empty());
        let materials = meshes.iter().all(|mesh| !mesh.polygon_materials.is_empty());
        let attributes = meshes.iter().all(|mesh| !mesh.attribute.is_empty());

        // Counted and not read from `polygon_materials`, which is empty if any mesh lacks it.
        // Taking the offset from there would rebase every mesh after the first onto polygon zero.
        let mut polygons = 0u32;

        for (index, mesh) in meshes.iter().enumerate() {
            let vertices = merged.vertex_positions.len() as u32;
            let corners = merged.corner_normals.len() as u32;

            merged.vertex_positions.extend_from_slice(&mesh.vertex_positions);
            merged.corner_normals.extend_from_slice(&mesh.corner_normals);

            merged.triangle_vertices.extend(
                mesh.triangle_vertices
                    .iter()
                    .map(|triangle| triangle.map(|v| v + vertices)),
            );
            merged
                .triangle_loops
                .extend(mesh.triangle_loops.iter().map(|triangle| triangle.map(|c| c + corners)));
            merged
                .triangle_polygons
                .extend(mesh.triangle_polygons.iter().map(|polygon| polygon + polygons));
            merged
                .triangle_objects
                .extend(std::iter::repeat_n(index as u32, mesh.triangle_count()));

            polygons += mesh.polygon_count();

            if uvs {
                merged.corner_uvs.extend_from_slice(&mesh.corner_uvs);
            }

            if tangents {
                merged.corner_tangents.extend_from_slice(&mesh.corner_tangents);
                merged.bitangent_signs.extend_from_slice(&mesh.bitangent_signs);
            }

            if averaged {
                merged
                    .vertex_averaged_normals
                    .extend_from_slice(&mesh.vertex_averaged_normals);
            }

            if materials {
                merged.polygon_materials.extend_from_slice(&mesh.polygon_materials);
            }

            if attributes {
                merged.attribute.extend_from_slice(&mesh.attribute);
            }
        }

        merged
    }

    fn polygon_count(&self) -> u32 {
        self.triangle_polygons
            .iter()
            .max()
            .map_or(0, |highest| highest + 1)
            .max(self.polygon_materials.len() as u32)
    }

    pub fn triangle(&self, index: usize) -> Triangle {
        let vertices = self.triangle_vertices[index];

        Triangle::new(
            self.vertex_positions[vertices[0] as usize],
            self.vertex_positions[vertices[1] as usize],
            self.vertex_positions[vertices[2] as usize],
        )
    }

    pub fn bounds(&self) -> Aabb3 {
        let mut bounds = Aabb3::empty();
        for position in &self.vertex_positions {
            bounds.expand(*position);
        }

        bounds
    }

    pub fn shading_normal(&self, triangle: usize, bary: [f32; 2]) -> Vec3 {
        let loops = self.triangle_loops[triangle];

        interpolate_vec3(
            bary,
            [
                self.corner_normals[loops[0] as usize],
                self.corner_normals[loops[1] as usize],
                self.corner_normals[loops[2] as usize],
            ],
        )
        .normalised()
    }

    // The basis a tangent-space encode writes against. `normal` must be the sample's interpolated shading normal,
    // never the averaged normal or the ray direction, because the engine rebuilds the shading normal at shade time.
    pub fn tangent_basis(&self, triangle: usize, bary: [f32; 2], normal: Vec3) -> Option<TangentBasis> {
        if self.corner_tangents.is_empty() {
            return None;
        }

        let loops = self.triangle_loops[triangle];

        let tangent = interpolate_vec3(
            bary,
            [
                self.corner_tangents[loops[0] as usize],
                self.corner_tangents[loops[1] as usize],
                self.corner_tangents[loops[2] as usize],
            ],
        );

        let sign = interpolate_scalar(
            bary,
            [
                self.bitangent_signs[loops[0] as usize],
                self.bitangent_signs[loops[1] as usize],
                self.bitangent_signs[loops[2] as usize],
            ],
        );

        Some(TangentBasis::new(normal, tangent, sign))
    }

    pub fn geometric_normal(&self, triangle: usize) -> Vec3 {
        self.triangle(triangle).geometric_normal()
    }

    pub fn triangle_material(&self, triangle: usize) -> Option<i32> {
        if self.polygon_materials.is_empty() {
            return None;
        }

        Some(self.polygon_materials[self.triangle_polygons[triangle] as usize])
    }
}

fn interpolate_vec3(bary: [f32; 2], values: [Vec3; 3]) -> Vec3 {
    values[0] * (1.0 - bary[0] - bary[1]) + values[1] * bary[0] + values[2] * bary[1]
}

fn interpolate_scalar(bary: [f32; 2], values: [f32; 3]) -> f32 {
    values[0] * (1.0 - bary[0] - bary[1]) + values[1] * bary[0] + values[2] * bary[1]
}

#[cfg(test)]
mod tests {
    use super::*;

    // The corner normals fan outward, so an interpolated normal differs from the geometric one.
    fn fanned_triangle() -> BakeMesh {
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
                Vec3::new(-1.0, 0.0, 1.0).normalised(),
                Vec3::new(1.0, 0.0, 1.0).normalised(),
                Vec3::new(0.0, 1.0, 1.0).normalised(),
            ],
            ..Default::default()
        }
    }

    #[test]
    fn merging_rebases_every_index_onto_the_combined_arrays() {
        let mut first = fanned_triangle();
        first.polygon_materials = vec![7];

        let mut second = fanned_triangle();
        second.polygon_materials = vec![9];

        let merged = BakeMesh::merge(&[&first, &second]);

        assert_eq!(merged.triangle_count(), 2);
        assert_eq!(merged.vertex_positions.len(), 6);
        assert_eq!(merged.corner_normals.len(), 6);

        assert_eq!(merged.triangle_vertices, vec![[0, 1, 2], [3, 4, 5]]);
        assert_eq!(merged.triangle_loops, vec![[0, 1, 2], [3, 4, 5]]);

        assert_eq!(merged.triangle_polygons, vec![0, 1]);
        assert_eq!(merged.triangle_material(0), Some(7));
        assert_eq!(merged.triangle_material(1), Some(9));
    }

    #[test]
    fn a_merged_triangle_remembers_which_mesh_it_came_from() {
        let mesh = fanned_triangle();
        let merged = BakeMesh::merge(&[&mesh, &mesh, &mesh]);

        assert_eq!(merged.triangle_objects, vec![0, 1, 2]);
        assert!(mesh.triangle_objects.is_empty());
    }

    #[test]
    fn a_field_absent_from_one_mesh_is_absent_from_the_merge() {
        let mut tangented = fanned_triangle();
        tangented.corner_tangents = vec![Vec3::new(1.0, 0.0, 0.0); 3];
        tangented.bitangent_signs = vec![1.0; 3];

        let merged = BakeMesh::merge(&[&tangented, &fanned_triangle()]);

        assert!(merged.corner_tangents.is_empty());
        assert!(merged.tangent_basis(0, [0.0, 0.0], Vec3::new(0.0, 0.0, 1.0)).is_none());

        let both = BakeMesh::merge(&[&tangented, &tangented]);

        assert_eq!(both.corner_tangents.len(), 6);
        assert_eq!(both.bitangent_signs.len(), 6);
    }

    #[test]
    fn polygons_are_rebased_even_when_no_mesh_carries_materials() {
        let mesh = fanned_triangle();
        let merged = BakeMesh::merge(&[&mesh, &mesh]);

        assert!(merged.polygon_materials.is_empty());
        assert_eq!(merged.triangle_polygons, vec![0, 1]);
    }

    #[test]
    fn barycentrics_interpolate_the_shading_normal() {
        let mesh = fanned_triangle();

        assert!(mesh.shading_normal(0, [1.0, 0.0]).dot(mesh.corner_normals[1]) > 1.0 - 1e-6);
        assert!(mesh.shading_normal(0, [0.0, 1.0]).dot(mesh.corner_normals[2]) > 1.0 - 1e-6);
    }

    #[test]
    fn the_geometric_normal_ignores_the_corner_normals() {
        let mesh = fanned_triangle();
        let geometric = mesh.geometric_normal(0);

        assert!((geometric.z - 1.0).abs() < 1e-6);
        assert!(mesh.shading_normal(0, [0.0, 0.0]).x < 0.0);
    }

    #[test]
    fn a_mesh_without_tangents_has_no_basis() {
        let mesh = fanned_triangle();

        assert!(mesh.tangent_basis(0, [0.3, 0.4], Vec3::new(0.0, 0.0, 1.0)).is_none());
    }

    #[test]
    fn the_tangent_basis_interpolates_the_corner_tangents() {
        let mut mesh = fanned_triangle();
        mesh.corner_tangents = vec![
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        mesh.bitangent_signs = vec![1.0, 1.0, 1.0];

        let normal = Vec3::new(0.0, 0.0, 1.0);
        let corner = mesh.tangent_basis(0, [0.0, 1.0], normal).unwrap();
        let midpoint = mesh.tangent_basis(0, [0.0, 0.5], normal).unwrap();

        assert!((corner.tangent.y - 1.0).abs() < 1e-5);
        assert!((midpoint.tangent.x - midpoint.tangent.y).abs() < 1e-5);
    }
}
