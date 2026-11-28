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

// Fixtures and checks on the packed result, for the tests that need a card. The mesh builders match
// `pack/test_support.rs`, which the unit tests use and which an integration test cannot import.

#![allow(dead_code)]

use _native::math::vec2::Vec2;
use _native::pack::input::{PackMesh, PackSettings, SCALE_PRESERVE};
use _native::pack::island::IslandSet;
use _native::pack::mask::{dilate_disc, rasterize};

// A grid of separate quads. Each is `size` × `size` in UV and exactly one square metre in 3D, so
// an island's texel density is a round number, and the two areas can be reasoned about separately.
pub fn grid_of_quads(columns: usize, rows: usize, size: f32) -> PackMesh {
    let mut triangle_loops = Vec::new();
    let mut triangle_vertices = Vec::new();
    let mut triangle_polygons = Vec::new();
    let mut corner_uvs = Vec::new();
    let mut vertex_positions = Vec::new();

    for row in 0..rows {
        for column in 0..columns {
            let base = corner_uvs.len() as u32;
            let x = column as f32 * size * 2.0;
            let y = row as f32 * size * 2.0;
            corner_uvs.push(Vec2::new(x, y));
            corner_uvs.push(Vec2::new(x + size, y));
            corner_uvs.push(Vec2::new(x + size, y + size));
            corner_uvs.push(Vec2::new(x, y + size));

            let offset_x = column as f32 * 4.0;
            let offset_y = row as f32 * 4.0;
            vertex_positions.push([offset_x, offset_y, 0.0]);
            vertex_positions.push([offset_x + 1.0, offset_y, 0.0]);
            vertex_positions.push([offset_x + 1.0, offset_y + 1.0, 0.0]);
            vertex_positions.push([offset_x, offset_y + 1.0, 0.0]);

            let polygon = triangle_polygons.len() as u32 / 2;
            triangle_loops.push([base, base + 1, base + 2]);
            triangle_loops.push([base, base + 2, base + 3]);
            triangle_vertices.push([base, base + 1, base + 2]);
            triangle_vertices.push([base, base + 2, base + 3]);
            triangle_polygons.push(polygon);
            triangle_polygons.push(polygon);
        }
    }

    let corner_count = corner_uvs.len();

    PackMesh {
        triangle_loops,
        triangle_vertices,
        triangle_polygons,
        corner_uvs,
        vertex_positions,
        polygon_selection: vec![true; columns * rows],
        corner_pinned: vec![false; corner_count],
        corner_selected: vec![false; corner_count],
        polygon_stack_group: vec![0; columns * rows],
    }
}

// Quads of different shapes, each separate from the next, so each one is extracted
// as its own island. A grid of identical squares hides every failure that comes
// from islands of unequal shape competing for one image, which is most of them.
pub fn varied_quads(sizes: &[(f32, f32)]) -> PackMesh {
    let mut triangle_loops = Vec::new();
    let mut triangle_vertices = Vec::new();
    let mut triangle_polygons = Vec::new();
    let mut corner_uvs = Vec::new();
    let mut vertex_positions = Vec::new();
    let mut cursor = 0.0f32;

    for (index, &(width, height)) in sizes.iter().enumerate() {
        let base = corner_uvs.len() as u32;
        corner_uvs.push(Vec2::new(cursor, 0.0));
        corner_uvs.push(Vec2::new(cursor + width, 0.0));
        corner_uvs.push(Vec2::new(cursor + width, height));
        corner_uvs.push(Vec2::new(cursor, height));

        cursor += width * 2.0 + 1.0;

        let offset = index as f32 * 4.0;
        vertex_positions.push([offset, 0.0, 0.0]);
        vertex_positions.push([offset + 1.0, 0.0, 0.0]);
        vertex_positions.push([offset + 1.0, 1.0, 0.0]);
        vertex_positions.push([offset, 1.0, 0.0]);

        let polygon = index as u32;
        triangle_loops.push([base, base + 1, base + 2]);
        triangle_loops.push([base, base + 2, base + 3]);
        triangle_vertices.push([base, base + 1, base + 2]);
        triangle_vertices.push([base, base + 2, base + 3]);
        triangle_polygons.push(polygon);
        triangle_polygons.push(polygon);
    }

    let corner_count = corner_uvs.len();

    PackMesh {
        triangle_loops,
        triangle_vertices,
        triangle_polygons,
        corner_uvs,
        vertex_positions,
        polygon_selection: vec![true; sizes.len()],
        corner_pinned: vec![false; corner_count],
        corner_selected: vec![false; corner_count],
        polygon_stack_group: vec![0; sizes.len()],
    }
}

pub fn mark_stack_group(mesh: &mut PackMesh, group: i32, quads: &[usize]) {
    for &quad in quads {
        mesh.polygon_stack_group[quad] = group;
    }
}

pub fn pin_quads(mesh: &mut PackMesh, quads: &[usize]) {
    for &quad in quads {
        for corner in 0..4 {
            mesh.corner_pinned[quad * 4 + corner] = true;
        }
    }
}

pub fn settings(resolution_x: u32, resolution_y: u32, padding: u32) -> PackSettings {
    PackSettings {
        resolution_x,
        resolution_y,
        // A limit on rounds and not on time, so a test gives the same result every run.
        search_seconds: 0.0,
        stall_seconds: 0.0,
        round_limit: 4,
        seed: 0,
        padding_texels: padding,
        border_texels: padding,
        grid_factor: 0.0,
        rotation_mode: 0,
        rotation_steps: 4,
        allow_mirror: false,
        scale_mode: SCALE_PRESERVE,
        normalize_density: false,
        density_mode: 0,
        density_target: 0.0,
        stack_enabled: false,
        stack_offset: 0,
        lock_mode: 0,
        selected_faces_only: false,
        thread_count: 0,
    }
}

// Rasterises the packed result again and checks every island's core against every other island's core
// dilated by the padding. This checks the separation without using the masks the packer itself used.
pub fn assert_padding_holds(set: &IslandSet, uvs: &[Vec2], settings: &PackSettings) {
    // Always checked at texel resolution, whatever grid the search
    // ran on, because the settle pass makes the packed result exact.
    let cells = settings.texel_grid();
    let padding = cells.padding;
    let grid = Vec2::new(cells.width as f32, cells.height as f32);
    let mut cores = Vec::new();

    for island in &set.islands {
        let mut triangles = Vec::new();

        for &triangle_index in &island.triangles {
            let triangle = set.triangles[triangle_index as usize];
            let mut points = [Vec2::ZERO; 3];

            for corner in 0..3 {
                let uv = uvs[triangle[corner] as usize];
                points[corner] = Vec2::new(uv.x * grid.x, uv.y * grid.y);
            }

            triangles.push(points);
        }

        cores.push(rasterize(
            &triangles,
            (0, 0),
            cells.width + padding * 2,
            cells.height + padding * 2,
        ));
    }

    for (index, core) in cores.iter().enumerate() {
        let dilated = dilate_disc(core, padding);

        for (other_index, other) in cores.iter().enumerate() {
            if index == other_index {
                continue;
            }

            assert!(
                !dilated.collides(other, 0, 0),
                "islands {index} and {other_index} are closer than {padding} texels"
            );
        }
    }
}

// The packer's arithmetic is exact, so this is `>= border` with a float epsilon, and not a whole texel of tolerance.
// A texel of tolerance would hide exactly the off-by-one error that a border passed through three passes is prone to.
pub fn assert_inside_the_tile(set: &IslandSet, uvs: &[Vec2], settings: &PackSettings) {
    let cells = settings.texel_grid();
    let border = cells.border as f32;
    let grid = Vec2::new(cells.width as f32, cells.height as f32);
    let epsilon = 1e-3;

    for island in &set.islands {
        for &loop_index in &island.loops {
            let uv = uvs[loop_index as usize];

            assert!(uv.x * grid.x >= border - epsilon, "u out of tile: {}", uv.x * grid.x);
            assert!(
                uv.x * grid.x <= grid.x - border + epsilon,
                "u out of tile: {}",
                uv.x * grid.x
            );
            assert!(uv.y * grid.y >= border - epsilon, "v out of tile: {}", uv.y * grid.y);
            assert!(
                uv.y * grid.y <= grid.y - border + epsilon,
                "v out of tile: {}",
                uv.y * grid.y
            );
        }
    }
}

// The packed UVs as one flat array, in the extraction's corner order,
// which the checks above read and `Improvement::uvs` holds per mesh.
pub fn flatten(set: &IslandSet, meshes: &[Vec<f32>]) -> Vec<Vec2> {
    let mut uvs = Vec::with_capacity(set.uvs.len());

    for mesh in meshes {
        for pair in mesh.as_chunks::<2>().0 {
            uvs.push(Vec2::new(pair[0], pair[1]));
        }
    }

    uvs
}
