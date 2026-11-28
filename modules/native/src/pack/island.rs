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

use crate::math::aabb::Aabb2;
use crate::math::vec2::Vec2;
use crate::pack::input::PackMesh;
use crate::pack::mask::rasterize;

// How far apart two UVs at one vertex may be and still be the same UV vertex,
// so corners meeting at a shared vertex are welded while a seam stays split.
const UV_WELD_EPSILON: f32 = 1e-5;

// The grid an island's footprint is measured on, over its own bounding box. Fine enough that a fold is clearly
// larger than the boundary bias, and relative to the island itself, so it does not depend on the image resolution.
const FOOTPRINT_CELLS: u32 = 256;

// How far the summed and signed areas may differ and still count as one winding. A clean
// island matches exactly, and the tolerance covers rounding in the sum, not a real fold.
const WINDING_EPSILON: f32 = 1e-4;

pub struct Island {
    pub triangles: Vec<u32>,
    pub loops: Vec<u32>,
    pub bounds: Aabb2,
    pub uv_area: f32,
    // What the island covers, as opposed to what its triangles sum to. The two only
    // differ where the island overlaps itself, and density is measured on this one.
    pub footprint_area: f32,
    pub area_3d: f32,
    pub hull_perimeter: f32,
    pub hull: Vec<Vec2>,
    pub stack_group: i32,
}

impl Island {
    // Squares the island up in texels and not in raw UVs, which differ on a non-square image. It is computed per aspect
    // and not once at extraction, because the size solver reuses one island set across images of different shapes.
    pub fn obb_angle(&self, aspect: f32) -> f32 {
        let stretched: Vec<Vec2> = self
            .hull
            .iter()
            .map(|point| Vec2::new(point.x * aspect, point.y))
            .collect();

        minimum_area_box_angle(&stretched)
    }
}

pub struct IslandSet {
    pub uvs: Vec<Vec2>,
    pub corner_pinned: Vec<bool>,
    pub corner_selected: Vec<bool>,
    pub mesh_loop_offsets: Vec<usize>,
    pub triangles: Vec<[u32; 3]>,
    // (mesh, polygon) per triangle. Triangles are filtered as they are
    // read, so this is the only way back to the face an island covers.
    pub triangle_sources: Vec<(u32, u32)>,
    pub islands: Vec<Island>,
}

impl IslandSet {
    // The part of an island inside a rectangle. A locked island keeps the UVs the user
    // pinned it at, which may be in the border margin or outside the tile, and
    // counting its whole area against the usable image would report a fill above 100%.
    pub fn clipped_uv_area(&self, island: &Island, low: Vec2, high: Vec2) -> f64 {
        island
            .triangles
            .iter()
            .map(|&triangle_index| {
                let triangle = self.triangles[triangle_index as usize];

                clipped_area(
                    [
                        self.uvs[triangle[0] as usize],
                        self.uvs[triangle[1] as usize],
                        self.uvs[triangle[2] as usize],
                    ],
                    low,
                    high,
                )
            })
            .sum()
    }
}

// Sutherland–Hodgman against the four edges of an axis-aligned rectangle.
// The result stays convex, so a fan from its first corner gives the area.
fn clipped_area(corners: [Vec2; 3], low: Vec2, high: Vec2) -> f64 {
    let mut polygon = corners.to_vec();

    for (axis, bound, keep_greater) in [
        (0, low.x, true),
        (0, high.x, false),
        (1, low.y, true),
        (1, high.y, false),
    ] {
        if polygon.len() < 3 {
            return 0.0;
        }

        let along = |point: Vec2| if axis == 0 { point.x } else { point.y };
        let inside = |point: Vec2| {
            if keep_greater {
                along(point) >= bound
            } else {
                along(point) <= bound
            }
        };
        let mut clipped = Vec::with_capacity(polygon.len() + 1);

        for index in 0..polygon.len() {
            let current = polygon[index];
            let next = polygon[(index + 1) % polygon.len()];
            let current_inside = inside(current);

            if current_inside {
                clipped.push(current);
            }

            if current_inside != inside(next) {
                let span = along(next) - along(current);
                let fraction = if span == 0.0 {
                    0.0
                } else {
                    (bound - along(current)) / span
                };

                clipped.push(current + (next - current) * fraction);
            }
        }

        polygon = clipped;
    }

    if polygon.len() < 3 {
        return 0.0;
    }

    let twice_area: f64 = (1..polygon.len() - 1)
        .map(|index| (polygon[index] - polygon[0]).cross(polygon[index + 1] - polygon[0]) as f64)
        .sum();

    (twice_area * 0.5).abs()
}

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

// Andrew's monotone chain. Returns the hull in counter-clockwise order.
fn convex_hull(points: &[Vec2]) -> Vec<Vec2> {
    let mut sorted: Vec<Vec2> = points.iter().copied().filter(|point| point.is_finite()).collect();
    sorted.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    sorted.dedup();

    if sorted.len() < 3 {
        return sorted;
    }

    let mut hull: Vec<Vec2> = Vec::with_capacity(sorted.len() * 2);

    for pass in 0..2 {
        let lower_bound = hull.len();

        for step in 0..sorted.len() {
            let point = if pass == 0 {
                sorted[step]
            } else {
                sorted[sorted.len() - 1 - step]
            };

            while hull.len() >= lower_bound + 2 {
                let last = hull[hull.len() - 1];
                let before = hull[hull.len() - 2];

                if (last - before).cross(point - before) > 0.0 {
                    break;
                }

                hull.pop();
            }

            hull.push(point);
        }

        hull.pop();
    }

    hull
}

// The minimum-area box always has a side along a hull edge, so projecting every
// hull point onto each edge's frame and keeping the smallest box is exact.
fn minimum_area_box_angle(hull: &[Vec2]) -> f32 {
    if hull.len() < 3 {
        return 0.0;
    }

    let mut best_area = f32::INFINITY;
    let mut best_angle = 0.0;

    for index in 0..hull.len() {
        let edge = hull[(index + 1) % hull.len()] - hull[index];
        let length = edge.length();

        if length < 1e-9 {
            continue;
        }

        let axis = edge * (1.0 / length);
        let normal = axis.perpendicular();

        let mut along_minimum = f32::INFINITY;
        let mut along_maximum = f32::NEG_INFINITY;
        let mut across_minimum = f32::INFINITY;
        let mut across_maximum = f32::NEG_INFINITY;

        for &point in hull {
            let along = point.dot(axis);
            let across = point.dot(normal);
            along_minimum = along_minimum.min(along);
            along_maximum = along_maximum.max(along);
            across_minimum = across_minimum.min(across);
            across_maximum = across_maximum.max(across);
        }

        let area = (along_maximum - along_minimum) * (across_maximum - across_minimum);

        if area < best_area {
            best_area = area;
            best_angle = -axis.y.atan2(axis.x);
        }
    }

    best_angle
}

fn triangle_area_3d(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> f32 {
    let first = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let second = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let cross = [
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    ];

    (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt() * 0.5
}

// What an island covers, for islands that overlap themselves. Summing triangle areas counts a fold's shared
// region once per layer, so the island reads as denser than it is, and normalisation shrinks it too much.
// Rasterising over the island's own bounds and counting the cells it covers measures the footprint instead.
//
// The count has a positive bias, since a cell that the boundary crosses counts whole, so it is
// only used if it is smaller than the summed area. So a clean island is never corrected, whatever
// its shape, and a folded island is corrected by slightly less than its real overlap, which is
// the safe direction: a density that reads low only leaves an island larger than it needed to be.
fn footprint_area(uvs: &[Vec2], triangles: &[[u32; 3]], island: &Island, signed_area: f32) -> f32 {
    let size = island.bounds.size();

    if island.uv_area <= 0.0 || size.x <= 0.0 || size.y <= 0.0 {
        return island.uv_area;
    }

    // Rasterising costs far more than the rest of extraction, so it only runs on an
    // island that could overlap itself. Two cheap tests detect this: the triangles do
    // not all wind the same way, or they sum to more than the bounding box could hold.
    //
    // An overlap that keeps its winding and stays inside the box passes both tests. That
    // is a much rarer unwrap, and missing it only leaves the island measured as before.
    let folded = signed_area.abs() < island.uv_area * (1.0 - WINDING_EPSILON);

    if !folded && island.uv_area <= size.x * size.y {
        return island.uv_area;
    }

    let cells = FOOTPRINT_CELLS as f32;
    let mut rasterised: Vec<[Vec2; 3]> = Vec::with_capacity(island.triangles.len());

    for &triangle_index in &island.triangles {
        let triangle = triangles[triangle_index as usize];
        let mut points = [Vec2::ZERO; 3];

        for corner in 0..3 {
            let uv = uvs[triangle[corner] as usize];
            points[corner] = Vec2::new(
                (uv.x - island.bounds.minimum.x) / size.x * cells,
                (uv.y - island.bounds.minimum.y) / size.y * cells,
            );
        }

        rasterised.push(points);
    }

    let claimed = rasterize(&rasterised, (0, 0), FOOTPRINT_CELLS, FOOTPRINT_CELLS).count() as f32;
    let cell_area = size.x * size.y / (cells * cells);

    island.uv_area.min(claimed * cell_area)
}

fn hull_perimeter(hull: &[Vec2]) -> f32 {
    if hull.len() < 2 {
        return 0.0;
    }

    (0..hull.len())
        .map(|index| (hull[(index + 1) % hull.len()] - hull[index]).length())
        .sum()
}

// Connected components over corners that share both a vertex and a UV coordinate, which handles
// seams with no extra logic: a seam is where the two sides share the vertex and differ in UV.
pub fn extract(meshes: &[PackMesh], selected_faces_only: bool) -> IslandSet {
    let mut uvs: Vec<Vec2> = Vec::new();
    let mut corner_pinned: Vec<bool> = Vec::new();
    let mut corner_selected: Vec<bool> = Vec::new();
    let mut mesh_loop_offsets: Vec<usize> = Vec::with_capacity(meshes.len() + 1);
    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let mut triangle_keys: Vec<(u32, [u32; 3])> = Vec::new();
    let mut triangle_areas_3d: Vec<f32> = Vec::new();
    let mut triangle_stack_groups: Vec<i32> = Vec::new();
    let mut triangle_sources: Vec<(u32, u32)> = Vec::new();

    for (mesh_index, mesh) in meshes.iter().enumerate() {
        mesh_loop_offsets.push(uvs.len());
        let loop_offset = uvs.len() as u32;
        uvs.extend_from_slice(&mesh.corner_uvs);
        corner_pinned.extend_from_slice(&mesh.corner_pinned);
        corner_selected.extend_from_slice(&mesh.corner_selected);

        for (triangle_index, triangle_loops) in mesh.triangle_loops.iter().enumerate() {
            let polygon = mesh.triangle_polygons[triangle_index] as usize;

            if selected_faces_only && !mesh.polygon_selection.get(polygon).copied().unwrap_or(false) {
                continue;
            }

            let vertices = mesh.triangle_vertices[triangle_index];

            triangles.push([
                triangle_loops[0] + loop_offset,
                triangle_loops[1] + loop_offset,
                triangle_loops[2] + loop_offset,
            ]);
            triangle_keys.push((mesh_index as u32, vertices));
            triangle_areas_3d.push(triangle_area_3d(
                mesh.vertex_positions[vertices[0] as usize],
                mesh.vertex_positions[vertices[1] as usize],
                mesh.vertex_positions[vertices[2] as usize],
            ));
            triangle_stack_groups.push(mesh.polygon_stack_group.get(polygon).copied().unwrap_or(0));
            triangle_sources.push((mesh_index as u32, polygon as u32));
        }
    }

    mesh_loop_offsets.push(uvs.len());

    let mut disjoint_set = DisjointSet::new(uvs.len());

    // Keyed on the vertex alone, with the UVs of the corners at that vertex compared within a
    // tolerance. Rounding the UV into the key would split two corners just either side of a
    // bucket boundary, and UVs that have been through a pack, a rotation or a scale are exactly
    // the ones with that drift. A vertex has only a few corners, so the scan costs nothing.
    let mut uv_vertices: HashMap<(u32, u32), Vec<(Vec2, u32)>> = HashMap::new();

    for (triangle, (mesh_index, vertices)) in triangles.iter().zip(triangle_keys.iter()) {
        disjoint_set.union(triangle[0], triangle[1]);
        disjoint_set.union(triangle[0], triangle[2]);

        for corner in 0..3 {
            let loop_index = triangle[corner];
            let uv = uvs[loop_index as usize];
            let seen = uv_vertices.entry((*mesh_index, vertices[corner])).or_default();
            let matched = seen
                .iter()
                .find(|(existing, _)| {
                    (existing.x - uv.x).abs() <= UV_WELD_EPSILON && (existing.y - uv.y).abs() <= UV_WELD_EPSILON
                })
                .map(|&(_, existing_loop)| existing_loop);

            match matched {
                Some(existing) => disjoint_set.union(existing, loop_index),
                None => seen.push((uv, loop_index)),
            }
        }
    }

    let mut island_of_root: HashMap<u32, usize> = HashMap::new();
    let mut islands: Vec<Island> = Vec::new();

    for (triangle_index, triangle) in triangles.iter().enumerate() {
        let root = disjoint_set.find(triangle[0]);
        let island_index = match island_of_root.get(&root) {
            Some(&index) => index,
            None => {
                islands.push(Island {
                    triangles: Vec::new(),
                    loops: Vec::new(),
                    bounds: Aabb2::empty(),
                    uv_area: 0.0,
                    footprint_area: 0.0,
                    area_3d: 0.0,
                    hull_perimeter: 0.0,
                    hull: Vec::new(),
                    stack_group: 0,
                });
                island_of_root.insert(root, islands.len() - 1);

                islands.len() - 1
            }
        };

        islands[island_index].triangles.push(triangle_index as u32);
        islands[island_index].loops.extend_from_slice(triangle);

        // Stacks are marked per island, so every face of an island has the same group. Taking the first
        // group that is not zero keeps a hand-edited attribute from splitting an island without warning.
        if islands[island_index].stack_group <= 0 {
            islands[island_index].stack_group = triangle_stack_groups[triangle_index];
        }
    }

    for island in islands.iter_mut() {
        island.loops.sort_unstable();
        island.loops.dedup();

        let mut points: Vec<Vec2> = Vec::with_capacity(island.loops.len());

        for &loop_index in &island.loops {
            let uv = uvs[loop_index as usize];
            island.bounds.expand(uv);
            points.push(uv);
        }

        let mut signed_area = 0.0;

        for &triangle_index in &island.triangles {
            let triangle = triangles[triangle_index as usize];
            let a = uvs[triangle[0] as usize];
            let b = uvs[triangle[1] as usize];
            let c = uvs[triangle[2] as usize];
            let doubled = (b - a).cross(c - a);
            island.uv_area += doubled.abs() * 0.5;
            signed_area += doubled * 0.5;
            island.area_3d += triangle_areas_3d[triangle_index as usize];
        }

        island.hull = convex_hull(&points);
        island.hull_perimeter = hull_perimeter(&island.hull);
        island.footprint_area = footprint_area(&uvs, &triangles, island, signed_area);
    }

    IslandSet {
        uvs,
        corner_pinned,
        corner_selected,
        mesh_loop_offsets,
        triangles,
        triangle_sources,
        islands,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Each quad is one square metre in 3D and 0.1 × 0.1 in UV,
    // so its texel density is a round number at any resolution.
    fn quad_mesh(offsets: &[(f32, f32)]) -> PackMesh {
        let mut triangle_loops = Vec::new();
        let mut triangle_vertices = Vec::new();
        let mut triangle_polygons = Vec::new();
        let mut corner_uvs = Vec::new();
        let mut vertex_positions = Vec::new();

        for (quad_index, &(x, y)) in offsets.iter().enumerate() {
            let base = quad_index as u32 * 4;
            corner_uvs.push(Vec2::new(x, y));
            corner_uvs.push(Vec2::new(x + 0.1, y));
            corner_uvs.push(Vec2::new(x + 0.1, y + 0.1));
            corner_uvs.push(Vec2::new(x, y + 0.1));

            let offset = quad_index as f32 * 4.0;
            vertex_positions.push([offset, 0.0, 0.0]);
            vertex_positions.push([offset + 1.0, 0.0, 0.0]);
            vertex_positions.push([offset + 1.0, 1.0, 0.0]);
            vertex_positions.push([offset, 1.0, 0.0]);

            triangle_loops.push([base, base + 1, base + 2]);
            triangle_loops.push([base, base + 2, base + 3]);
            triangle_vertices.push([base, base + 1, base + 2]);
            triangle_vertices.push([base, base + 2, base + 3]);
            triangle_polygons.push(quad_index as u32);
            triangle_polygons.push(quad_index as u32);
        }

        let corner_count = corner_uvs.len();

        PackMesh {
            triangle_loops,
            triangle_vertices,
            triangle_polygons,
            corner_uvs,
            vertex_positions,
            polygon_selection: vec![true; offsets.len()],
            corner_pinned: vec![false; corner_count],
            corner_selected: vec![false; corner_count],
            polygon_stack_group: vec![0; offsets.len()],
        }
    }

    #[test]
    fn separated_quads_become_separate_islands() {
        let mesh = quad_mesh(&[(0.0, 0.0), (0.5, 0.5), (0.8, 0.1)]);
        let set = extract(&[mesh], false);

        assert_eq!(set.islands.len(), 3);
        for island in &set.islands {
            assert!((island.uv_area - 0.01).abs() < 1e-6);
            assert!((island.area_3d - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn the_obb_angle_rotates_a_tilted_quad_back_to_axis_aligned() {
        let mut mesh = quad_mesh(&[(0.0, 0.0)]);
        let center = Vec2::new(0.05, 0.05);
        let (sine, cosine) = std::f32::consts::FRAC_PI_4.sin_cos();

        for uv in mesh.corner_uvs.iter_mut() {
            *uv = (*uv - center).rotated(cosine, sine) + center;
        }

        let set = extract(&[mesh], false);
        let island = &set.islands[0];
        let (sine, cosine) = island.obb_angle(1.0).sin_cos();
        let mut bounds = Aabb2::empty();

        for &loop_index in &island.loops {
            bounds.expand(set.uvs[loop_index as usize].rotated(cosine, sine));
        }

        let size = bounds.size();

        assert!((size.x * size.y - island.uv_area).abs() < 1e-6);
    }

    // A quad that is square in texels on a 2:1 image and rotated there reads as a tilted
    // rectangle in raw UVs, and an angle taken from those UVs would leave it tilted.
    #[test]
    fn the_obb_angle_squares_a_tilted_quad_up_in_texels_on_a_non_square_sheet() {
        let aspect = 2.0;
        let mut mesh = quad_mesh(&[(0.0, 0.0)]);
        let center = Vec2::new(0.05, 0.05);
        let (sine, cosine) = std::f32::consts::FRAC_PI_6.sin_cos();

        for uv in mesh.corner_uvs.iter_mut() {
            let mut local = *uv - center;
            local.x *= aspect;
            local = local.rotated(cosine, sine);
            local.x /= aspect;
            *uv = local + center;
        }

        let set = extract(&[mesh], false);
        let island = &set.islands[0];
        let (sine, cosine) = island.obb_angle(aspect).sin_cos();
        let mut bounds = Aabb2::empty();

        for &loop_index in &island.loops {
            let uv = set.uvs[loop_index as usize];
            bounds.expand(Vec2::new(uv.x * aspect, uv.y).rotated(cosine, sine));
        }

        let size = bounds.size();

        assert!((size.x * size.y - island.uv_area * aspect).abs() < 1e-6, "{size:?}");
    }

    #[test]
    fn selected_faces_only_skips_unselected_polygons() {
        let mut mesh = quad_mesh(&[(0.0, 0.0), (0.5, 0.5)]);
        mesh.polygon_selection[1] = false;

        let set = extract(&[mesh], true);

        assert_eq!(set.islands.len(), 1);
    }

    // Two quads sharing an edge whose UVs differ by far less than a texel are
    // one island, wherever that difference falls against a rounding boundary.
    #[test]
    fn corners_a_hair_apart_across_a_bucket_boundary_weld_into_one_island() {
        let mut mesh = quad_mesh(&[(0.0, 0.0), (0.1, 0.0)]);

        // The two sides are a thousandth of a texel apart, but on either side of the midpoint
        // between two weld buckets, so rounding would put them in different buckets.
        for corner in [1, 2] {
            mesh.corner_uvs[corner].x = 0.100_004_9;
        }

        for corner in [4, 7] {
            mesh.corner_uvs[corner].x = 0.100_005_1;
        }

        // Corners 4 and 7 share their vertices with corners 1 and 2.
        mesh.triangle_vertices[2][0] = 1;
        mesh.triangle_vertices[3][0] = 1;
        mesh.triangle_vertices[3][2] = 2;

        let set = extract(&[mesh], false);

        assert_eq!(
            set.islands.len(),
            1,
            "a hair of drift split one island into {}",
            set.islands.len()
        );
    }

    // A quad folded exactly onto itself covers half what its triangle areas sum
    // to, and must not measure as dense as an unfolded quad of twice the area.
    #[test]
    fn a_folded_island_measures_what_it_covers_rather_than_twice_it() {
        let mut mesh = quad_mesh(&[(0.4, 0.4)]);

        // Moving corner 3 onto corner 1 puts the quad's second triangle exactly over its first.
        mesh.corner_uvs[3] = mesh.corner_uvs[1];

        let set = extract(&[mesh], false);
        let island = &set.islands[0];

        assert_eq!(set.islands.len(), 1);
        assert!((island.uv_area - 0.01).abs() < 1e-7, "summed {}", island.uv_area);
        assert!(
            (island.footprint_area - 0.005).abs() < 1e-4,
            "footprint {}",
            island.footprint_area
        );
    }

    // The correction is only used if it is smaller, so an island that does not
    // overlap itself measures exactly what its triangles sum to, whatever its shape.
    #[test]
    fn a_clean_island_keeps_its_summed_area_as_its_footprint() {
        let set = extract(&[quad_mesh(&[(0.4, 0.4), (0.7, 0.2)])], false);

        for island in &set.islands {
            assert_eq!(island.footprint_area, island.uv_area);
        }
    }

    // Only the part inside the usable rectangle may be counted, or a pinned
    // island across the tile edge would push the reported fill past 100%.
    #[test]
    fn a_clipped_island_counts_only_what_lands_inside_the_rectangle() {
        let whole = Vec2::new(0.0, 0.0);
        let unit = Vec2::new(1.0, 1.0);

        // Entirely inside, so the clip changes nothing.
        let set = extract(&[quad_mesh(&[(0.4, 0.4)])], false);
        assert!((set.clipped_uv_area(&set.islands[0], whole, unit) - 0.01).abs() < 1e-7);

        // Half across the tile edge, and half inside a border that cuts it the other way.
        let set = extract(&[quad_mesh(&[(0.95, 0.4)])], false);
        assert!((set.clipped_uv_area(&set.islands[0], whole, unit) - 0.005).abs() < 1e-7);

        let set = extract(&[quad_mesh(&[(0.4, 0.4)])], false);
        let inset = Vec2::new(0.45, 0.0);
        assert!((set.clipped_uv_area(&set.islands[0], inset, unit) - 0.005).abs() < 1e-7);

        // Placed in the next tile, so it uses none of this image.
        let set = extract(&[quad_mesh(&[(2.0, 2.0)])], false);
        assert_eq!(set.clipped_uv_area(&set.islands[0], whole, unit), 0.0);
    }
}
