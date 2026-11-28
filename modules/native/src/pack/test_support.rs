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
use crate::pack::input::{PackMesh, PackSettings, SCALE_PRESERVE};

// A grid of separate quads, each `size` × `size` in UV and exactly
// one square metre in 3D, so texel densities are round numbers.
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

// Quads of different shapes, each separate from the next, so each one is extracted as its own island. A grid of
// identical squares hides the failures that only happen when islands of unequal shape compete for one image.
//
// The 3D quad stays one square metre whatever the UV size, so the islands
// arrive at different texel densities, and normalisation has something to do.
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

        // A gap wider than any island, so no two islands touch, whatever their sizes.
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

// Each quad is one island and one face, so a quad index is also the index of both.
pub fn mark_stack_group(mesh: &mut PackMesh, group: i32, quads: &[usize]) {
    for &quad in quads {
        mesh.polygon_stack_group[quad] = group;
    }
}

// Pins every corner of the given quads, which locks them under `LOCK_PINNED`.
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
