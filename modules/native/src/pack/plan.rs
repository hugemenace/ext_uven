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
use crate::pack::input::{
    LOCK_PINNED, LOCK_SELECTED, PackSettings, SORT_AREA, SORT_HEIGHT, SORT_MAX_DIMENSION, SORT_PERIMETER,
    STACK_OFFSET_X, STACK_OFFSET_Y,
};
use crate::pack::island::IslandSet;
use crate::pack::orient::{IslandTransform, aspect};
use crate::pack::stack::{self, Stack};

// The search uses all four sort metrics. Descending area is what makes a greedy packer work at all,
// and the other three give the best result often enough on sets of unequal shapes to be worth trying.
pub const SORT_ORDERS: usize = 4;

// One island's place in the finished layout. The GPU returns grid coordinates, and the transform
// and UV offset are derived from them here, because `apply` needs them and the shader does not.
#[derive(Clone, Copy)]
pub struct Placement {
    pub island: usize,
    pub transform: IslandTransform,
    pub offset: Vec2,
}

// One pinned corner locks the whole island, as in Blender's own packer.
pub fn lock_flags(set: &IslandSet, settings: &PackSettings) -> Vec<bool> {
    let flags: &[bool] = match settings.lock_mode {
        LOCK_PINNED => &set.corner_pinned,
        LOCK_SELECTED => &set.corner_selected,
        _ => return vec![false; set.islands.len()],
    };

    set.islands
        .iter()
        .map(|island| {
            island
                .loops
                .iter()
                .any(|&index| flags.get(index as usize).copied().unwrap_or(false))
        })
        .collect()
}

// Whole UV tiles along one axis, so the representative keeps the 0–1 tile and every
// member is placed outside it: a stack that is safe for lightmaps, and not a shared
// footprint. Ordinals count from 1, so no member is placed back on the representative.
pub fn tile_offset(settings: &PackSettings, ordinal: u32) -> Vec2 {
    let tiles = ordinal as f32;

    match settings.stack_offset {
        STACK_OFFSET_X => Vec2::new(tiles, 0.0),
        STACK_OFFSET_Y => Vec2::new(0.0, tiles),
        _ => Vec2::ZERO,
    }
}

fn sort_order(set: &IslandSet, metric: u8, excluded: &[bool]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..set.islands.len()).filter(|&index| !excluded[index]).collect();

    order.sort_by(|&left, &right| {
        let measure = |index: usize| -> f32 {
            let island = &set.islands[index];
            let size = island.bounds.size();

            match metric {
                SORT_HEIGHT => size.y,
                SORT_PERIMETER => island.hull_perimeter,
                SORT_MAX_DIMENSION => size.x.max(size.y),
                _ => island.uv_area,
            }
        };

        measure(right).total_cmp(&measure(left)).then(left.cmp(&right))
    });

    order
}

pub struct PackPlan {
    pub locked: Vec<bool>,
    pub stacks: Vec<Option<Stack>>,
    pub excluded: Vec<bool>,
    // Descending by each metric, and filtered to the islands that are placed. Every
    // candidate order the search generates is a perturbation of one of these.
    pub orders: [Vec<usize>; SORT_ORDERS],
    pub locked_count: usize,
    pub stacked_count: usize,
}

impl PackPlan {
    // Descending area: the order the analytic bound sums over, and the order a single unperturbed pass uses.
    pub fn order(&self) -> &[usize] {
        &self.orders[SORT_AREA as usize]
    }
}

pub fn plan(set: &IslandSet, settings: &PackSettings) -> PackPlan {
    // Stacking comes before density normalization, so a member takes its scale
    // from the representative it stacks onto, and is not normalized on its own.
    let locked = lock_flags(set, settings);
    let stacks: Vec<Option<Stack>> = if settings.stack_enabled {
        stack::groups(set, &locked, aspect(settings.resolution_x, settings.resolution_y))
    } else {
        set.islands.iter().map(|_| None).collect()
    };

    // Neither a locked island nor a stacked member is placed: the first keeps the UVs
    // the user pinned it at, and the second follows its representative. For the same
    // reason, both are left out of density normalization and out of the density report.
    let excluded: Vec<bool> = locked
        .iter()
        .zip(&stacks)
        .map(|(&is_locked, stack)| is_locked || stack.is_some())
        .collect();
    let locked_count = locked.iter().filter(|&&is_locked| is_locked).count();
    let stacked_count = stacks.iter().filter(|stack| stack.is_some()).count();

    let orders = [
        sort_order(set, SORT_AREA, &excluded),
        sort_order(set, SORT_HEIGHT, &excluded),
        sort_order(set, SORT_PERIMETER, &excluded),
        sort_order(set, SORT_MAX_DIMENSION, &excluded),
    ];

    PackPlan {
        locked,
        stacks,
        excluded,
        orders,
        locked_count,
        stacked_count,
    }
}

// Islands with neither a placement nor a stack are the locked islands, and they
// keep the UVs they arrived with, and are not placed back where they were.
pub fn apply(
    set: &IslandSet,
    placements: &[Placement],
    stacks: &[Option<Stack>],
    settings: &PackSettings,
) -> Vec<Vec2> {
    let mut uvs = set.uvs.clone();
    let mut placement_of: Vec<Option<usize>> = vec![None; set.islands.len()];

    for (slot, placement) in placements.iter().enumerate() {
        placement_of[placement.island] = Some(slot);

        for &loop_index in &set.islands[placement.island].loops {
            uvs[loop_index as usize] = placement.transform.apply(set.uvs[loop_index as usize]) + placement.offset;
        }
    }

    for (index, stack) in stacks.iter().enumerate() {
        let Some(stack) = stack else {
            continue;
        };

        let offset = tile_offset(settings, stack.ordinal);

        // A locked representative is never placed, so its members follow it to where it already is.
        let placement = placement_of[stack.representative].map(|slot| &placements[slot]);

        for &loop_index in &set.islands[index].loops {
            let aligned = stack.align.apply(set.uvs[loop_index as usize]);

            uvs[loop_index as usize] = match placement {
                Some(placement) => placement.transform.apply(aligned) + placement.offset + offset,
                None => aligned + offset,
            };
        }
    }

    uvs
}

// One flat (loop_count × 2) array per mesh, ready for `uv_layer.uv.foreach_set('vector', …)`.
pub fn per_mesh(set: &IslandSet, uvs: &[Vec2]) -> Vec<Vec<f32>> {
    let mut meshes = Vec::with_capacity(set.mesh_loop_offsets.len().saturating_sub(1));

    for window in set.mesh_loop_offsets.windows(2) {
        let mut flat = Vec::with_capacity((window[1] - window[0]) * 2);

        for uv in &uvs[window[0]..window[1]] {
            flat.push(uv.x);
            flat.push(uv.y);
        }

        meshes.push(flat);
    }

    meshes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::input::LOCK_PINNED;
    use crate::pack::island::extract;
    use crate::pack::test_support::{grid_of_quads, mark_stack_group, pin_quads, settings};

    #[test]
    fn every_sort_order_is_a_permutation_of_the_placeable_set() {
        let set = extract(&[grid_of_quads(3, 2, 0.05)], false);
        let plan = plan(&set, &settings(256, 256, 4));

        for order in &plan.orders {
            let mut sorted = order.clone();
            sorted.sort_unstable();

            assert_eq!(sorted, (0..set.islands.len()).collect::<Vec<usize>>());
        }
    }

    // Two islands of identical area must come out in a fixed order,
    // or a candidate built from this order is not reproducible.
    #[test]
    fn the_area_order_is_descending_and_breaks_ties_on_the_index() {
        let set = extract(&[grid_of_quads(2, 2, 0.05), grid_of_quads(1, 1, 0.3)], false);
        let plan = plan(&set, &settings(256, 256, 4));
        let order = plan.order();

        for pair in order.windows(2) {
            let left = set.islands[pair[0]].uv_area;
            let right = set.islands[pair[1]].uv_area;

            assert!(left > right || (left == right && pair[0] < pair[1]), "{pair:?}");
        }
    }

    #[test]
    fn neither_a_locked_island_nor_a_stacked_member_is_in_an_order() {
        let mut mesh = grid_of_quads(3, 1, 0.1);
        pin_quads(&mut mesh, &[0]);
        mark_stack_group(&mut mesh, 1, &[1, 2]);

        let set = extract(&[mesh], false);
        let mut options = settings(256, 256, 4);
        options.lock_mode = LOCK_PINNED;
        options.stack_enabled = true;

        let plan = plan(&set, &options);

        assert_eq!(plan.locked_count, 1);
        assert_eq!(plan.stacked_count, 1);

        for order in &plan.orders {
            assert_eq!(order.len(), 1, "one island of three is placeable");
        }
    }
}
