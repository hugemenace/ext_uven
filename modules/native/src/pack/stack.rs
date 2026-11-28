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
use std::f32::consts::{FRAC_PI_2, PI};

use crate::math::vec2::Vec2;
use crate::pack::island::{Island, IslandSet};

// Every candidate orientation is scored, and no single frame is trusted, because neither frame is reliable alone:
// a principal axis is unstable on a square or a disc, and a minimum-area box is ambiguous under quarter turns.
const QUARTER_TURNS: [f32; 4] = [0.0, FRAC_PI_2, PI, PI + FRAC_PI_2];

// Two copies of one island get their UV area through different arithmetic, and the results can differ
// by a ULP, so one must be clearly larger before it is preferred. Near-equal members then tie, and
// the tie goes to the lowest island index, which keeps the group's position stable across packs.
const AREA_MARGIN: f32 = 1e-4;

// The similarity that places a stack member on its representative. It has separate source and target centres, unlike
// `IslandTransform`, which rotates around one point. It rotates in texels the same way, with U stretched by `aspect`.
#[derive(Clone, Copy, Debug)]
pub struct Align {
    pub source_center: Vec2,
    pub target_center: Vec2,
    pub cosine: f32,
    pub sine: f32,
    pub mirrored: bool,
    pub scale: f32,
    pub aspect: f32,
}

impl Align {
    pub fn apply(&self, point: Vec2) -> Vec2 {
        let mut local = point - self.source_center;
        local.x *= self.aspect;

        if self.mirrored {
            local.x = -local.x;
        }

        let mut turned = local.rotated(self.cosine, self.sine) * self.scale;
        turned.x /= self.aspect;

        turned + self.target_center
    }
}

// `ordinal` counts from 1 in island order and is what the tile offset multiplies, so the
// representative keeps the first tile and each member is placed a whole tile further out.
pub struct Stack {
    pub representative: usize,
    pub align: Align,
    pub ordinal: u32,
}

// A uniform grid over the representative's points, sized for about one point per cell. A correct candidate only
// needs the neighbouring cells to be searched. A wrong candidate gets a penalty, which is enough to rank it last.
struct PointGrid {
    cell_size: f32,
    cells: HashMap<(i32, i32), Vec<Vec2>>,
}

impl PointGrid {
    fn new(points: &[Vec2], cell_size: f32) -> Self {
        let cell_size = cell_size.max(1e-9);
        let mut cells: HashMap<(i32, i32), Vec<Vec2>> = HashMap::new();

        for &point in points {
            cells.entry(cell_of(point, cell_size)).or_default().push(point);
        }

        PointGrid { cell_size, cells }
    }

    fn nearest_squared(&self, point: Vec2) -> Option<f32> {
        let (column, row) = cell_of(point, self.cell_size);
        let mut best = f32::INFINITY;

        for y in row - 1..=row + 1 {
            for x in column - 1..=column + 1 {
                let Some(bucket) = self.cells.get(&(x, y)) else {
                    continue;
                };

                for &other in bucket {
                    let offset = other - point;
                    best = best.min(offset.dot(offset));
                }
            }
        }

        best.is_finite().then_some(best)
    }
}

fn cell_of(point: Vec2, cell_size: f32) -> (i32, i32) {
    (
        (point.x / cell_size).floor() as i32,
        (point.y / cell_size).floor() as i32,
    )
}

fn island_points(set: &IslandSet, island: &Island) -> Vec<Vec2> {
    island.loops.iter().map(|&index| set.uvs[index as usize]).collect()
}

fn centroid(points: &[Vec2]) -> Vec2 {
    if points.is_empty() {
        return Vec2::ZERO;
    }

    points.iter().fold(Vec2::ZERO, |total, &point| total + point) * (1.0 / points.len() as f32)
}

// Angle of the principal axis, from the eigenvector of the covariance matrix.
fn principal_angle(points: &[Vec2], center: Vec2, aspect: f32) -> f32 {
    let mut xx = 0.0f64;
    let mut yy = 0.0f64;
    let mut xy = 0.0f64;

    for &point in points {
        let mut offset = point - center;
        offset.x *= aspect;
        xx += (offset.x * offset.x) as f64;
        yy += (offset.y * offset.y) as f64;
        xy += (offset.x * offset.y) as f64;
    }

    (0.5 * (2.0 * xy).atan2(xx - yy)) as f32
}

fn match_score(grid: &PointGrid, points: &[Vec2], align: &Align, penalty: f32) -> f64 {
    let ceiling = (penalty * penalty) as f64;

    points
        .iter()
        .map(|&point| {
            grid.nearest_squared(align.apply(point))
                .map_or(ceiling, |distance| (distance as f64).min(ceiling))
        })
        .sum()
}

// The user marked these two islands as one stack, so this always returns a transform, and there is no check that
// could fail. The scoring only picks which candidate frame places the member most nearly on top, and a member
// that is not really a duplicate is still placed sensibly by its bounding box, and not at a random rotation.
fn best_align(set: &IslandSet, representative: &Island, member: &Island, aspect: f32) -> Align {
    let target_points = island_points(set, representative);
    let source_points = island_points(set, member);
    let target_center = centroid(&target_points);
    let source_center = centroid(&source_points);

    let scale = if member.uv_area > 0.0 && representative.uv_area > 0.0 {
        (representative.uv_area / member.uv_area).sqrt()
    } else {
        1.0
    };

    // Reflecting about the local Y axis negates an island's own angle, so the mirrored
    // candidates need their own base angle, and not a quarter turn from the unmirrored one.
    let target_axis = principal_angle(&target_points, target_center, aspect);
    let source_axis = principal_angle(&source_points, source_center, aspect);
    let target_box = representative.obb_angle(aspect);
    let source_box = member.obb_angle(aspect);
    let bases: [(f32, bool); 4] = [
        (target_axis - source_axis, false),
        (target_axis + source_axis, true),
        (source_box - target_box, false),
        (-(target_box + source_box), true),
    ];

    let diagonal = representative.bounds.size().length();
    let cell = (diagonal / (target_points.len() as f32).sqrt().max(1.0))
        .max(diagonal * 1e-3)
        .max(1e-9);
    let grid = PointGrid::new(&target_points, cell);

    let mut best_score = f64::INFINITY;
    let mut best = Align {
        source_center,
        target_center,
        cosine: 1.0,
        sine: 0.0,
        mirrored: false,
        scale,
        aspect,
    };

    for &(base, mirrored) in &bases {
        for &turn in &QUARTER_TURNS {
            let (sine, cosine) = (base + turn).sin_cos();
            let align = Align {
                source_center,
                target_center,
                cosine,
                sine,
                mirrored,
                scale,
                aspect,
            };

            // Strictly less, so the first candidate wins a tie, and the result is reproducible.
            let score = match_score(&grid, &source_points, &align, cell);

            if score < best_score {
                best_score = score;
                best = align;
            }
        }
    }

    best
}

// A locked island cannot be moved, so it can only be the island the others stack
// onto. Otherwise, the largest island is chosen: it has the group's highest texel
// density, and the choice does not depend on the order the group was marked in.
fn choose_representative(set: &IslandSet, group: &[usize], locked: &[bool]) -> Option<usize> {
    let mut best: Option<usize> = None;
    let mut best_locked = false;

    for &index in group {
        let is_locked = locked[index];
        let better = match best {
            None => true,
            Some(current) => match (is_locked, best_locked) {
                (true, false) => true,
                (false, true) => false,
                _ => set.islands[index].uv_area > set.islands[current].uv_area * (1.0 + AREA_MARGIN),
            },
        };

        if better {
            best = Some(index);
            best_locked = is_locked;
        }
    }

    best
}

// One entry per island. `Some` marks an island that stacks onto another, so never
// a representative, and never an island whose group has no other island left.
pub fn groups(set: &IslandSet, locked: &[bool], aspect: f32) -> Vec<Option<Stack>> {
    let mut members: HashMap<i32, Vec<usize>> = HashMap::new();

    for (index, island) in set.islands.iter().enumerate() {
        if island.stack_group > 0 {
            members.entry(island.stack_group).or_default().push(index);
        }
    }

    let mut stacks: Vec<Option<Stack>> = set.islands.iter().map(|_| None).collect();

    for group in members.values() {
        let Some(representative) = choose_representative(set, group, locked) else {
            continue;
        };

        let mut ordinal = 0;

        for &index in group {
            if index == representative || locked[index] {
                continue;
            }

            ordinal += 1;
            stacks[index] = Some(Stack {
                representative,
                align: best_align(set, &set.islands[representative], &set.islands[index], aspect),
                ordinal,
            });
        }
    }

    stacks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::input::PackMesh;
    use crate::pack::island::extract;
    use crate::pack::test_support::{grid_of_quads, mark_stack_group};

    fn quad_center(mesh: &PackMesh, quad: usize) -> Vec2 {
        centroid(&mesh.corner_uvs[quad * 4..quad * 4 + 4])
    }

    fn rotate_quad(mesh: &mut PackMesh, quad: usize, degrees: f32) {
        let center = quad_center(mesh, quad);
        let (sine, cosine) = degrees.to_radians().sin_cos();

        for corner in quad * 4..quad * 4 + 4 {
            mesh.corner_uvs[corner] = (mesh.corner_uvs[corner] - center).rotated(cosine, sine) + center;
        }
    }

    fn rotate_quad_in_texels(mesh: &mut PackMesh, quad: usize, degrees: f32, aspect: f32) {
        let center = quad_center(mesh, quad);
        let (sine, cosine) = degrees.to_radians().sin_cos();

        for corner in quad * 4..quad * 4 + 4 {
            let mut local = mesh.corner_uvs[corner] - center;
            local.x *= aspect;
            local = local.rotated(cosine, sine);
            local.x /= aspect;
            mesh.corner_uvs[corner] = local + center;
        }
    }

    fn mirror_quad(mesh: &mut PackMesh, quad: usize) {
        let center = quad_center(mesh, quad);

        for corner in quad * 4..quad * 4 + 4 {
            mesh.corner_uvs[corner].x = 2.0 * center.x - mesh.corner_uvs[corner].x;
        }
    }

    // Not symmetric under reflection, unlike a quad, so a mirrored copy can only be matched by reflecting it.
    fn skew_quad(mesh: &mut PackMesh, quad: usize, amount: f32) {
        mesh.corner_uvs[quad * 4 + 2].x += amount;
    }

    fn scale_quad_y(mesh: &mut PackMesh, quad: usize, factor: f32) {
        let center = quad_center(mesh, quad);

        for corner in quad * 4..quad * 4 + 4 {
            mesh.corner_uvs[corner].y = center.y + (mesh.corner_uvs[corner].y - center.y) * factor;
        }
    }

    // Every point of the member must be on a point of the representative:
    // the whole island shares the footprint, not only its bounding box.
    fn assert_folds_onto(set: &IslandSet, stacks: &[Option<Stack>], member: usize, tolerance: f32) {
        let stack = stacks[member].as_ref().expect("member should be stacked");
        let target = island_points(set, &set.islands[stack.representative]);

        for point in island_points(set, &set.islands[member]) {
            let moved = stack.align.apply(point);
            let nearest = target
                .iter()
                .map(|&other| (other - moved).length())
                .fold(f32::INFINITY, f32::min);

            assert!(
                nearest <= tolerance,
                "point {moved:?} is {nearest} from the representative"
            );
        }
    }

    #[test]
    fn an_unmarked_island_is_never_stacked() {
        let set = extract(&[grid_of_quads(2, 1, 0.1)], false);
        let stacks = groups(&set, &[false; 2], 1.0);

        assert!(stacks.iter().all(|stack| stack.is_none()));
    }

    #[test]
    fn a_lone_marked_island_has_nothing_to_stack_onto() {
        let mut mesh = grid_of_quads(2, 1, 0.1);
        mark_stack_group(&mut mesh, 1, &[0]);

        let set = extract(&[mesh], false);
        let stacks = groups(&set, &[false; 2], 1.0);

        assert!(stacks.iter().all(|stack| stack.is_none()));
    }

    #[test]
    fn a_marked_pair_folds_the_member_onto_the_representative() {
        let mut mesh = grid_of_quads(2, 1, 0.1);
        mark_stack_group(&mut mesh, 1, &[0, 1]);

        let set = extract(&[mesh], false);
        let stacks = groups(&set, &[false; 2], 1.0);

        assert!(stacks[0].is_none(), "the representative does not fold onto anything");
        assert_eq!(stacks[1].as_ref().unwrap().representative, 0);
        assert_eq!(stacks[1].as_ref().unwrap().ordinal, 1);
        assert_folds_onto(&set, &stacks, 1, 1e-5);
    }

    #[test]
    fn separate_groups_stay_separate() {
        let mut mesh = grid_of_quads(4, 1, 0.1);
        mark_stack_group(&mut mesh, 1, &[0, 1]);
        mark_stack_group(&mut mesh, 2, &[2, 3]);

        let set = extract(&[mesh], false);
        let stacks = groups(&set, &[false; 4], 1.0);

        assert!(stacks[0].is_none() && stacks[2].is_none());
        assert_eq!(stacks[1].as_ref().unwrap().representative, 0);
        assert_eq!(stacks[3].as_ref().unwrap().representative, 2);
    }

    #[test]
    fn the_largest_island_is_the_representative() {
        let mut first = grid_of_quads(1, 1, 0.1);
        let mut second = grid_of_quads(1, 1, 0.25);
        mark_stack_group(&mut first, 7, &[0]);
        mark_stack_group(&mut second, 7, &[0]);

        let set = extract(&[first, second], false);
        let stacks = groups(&set, &[false; 2], 1.0);

        assert_eq!(stacks[0].as_ref().unwrap().representative, 1);
        assert!(stacks[1].is_none());
        assert_folds_onto(&set, &stacks, 0, 1e-5);
    }

    // A square has no stable principal axis, so this case fails if the candidates trust one frame alone.
    #[test]
    fn a_rotated_square_member_is_turned_back_onto_the_representative() {
        // Not a quarter turn, which maps a square onto itself, and would pass without the transform doing anything.
        let mut mesh = grid_of_quads(2, 1, 0.1);
        mark_stack_group(&mut mesh, 1, &[0, 1]);
        rotate_quad(&mut mesh, 1, 30.0);

        let set = extract(&[mesh], false);
        let stacks = groups(&set, &[false; 2], 1.0);

        assert_folds_onto(&set, &stacks, 1, 1e-4);
    }

    // A quarter turn in texels is a turn and a stretch in raw UVs on a 2:1 image,
    // so aligning in UVs would stack a stretched copy onto the representative.
    #[test]
    fn a_member_turned_in_texels_folds_back_on_a_non_square_sheet() {
        let mut mesh = grid_of_quads(2, 1, 0.1);
        scale_quad_y(&mut mesh, 0, 0.4);
        scale_quad_y(&mut mesh, 1, 0.4);
        mark_stack_group(&mut mesh, 1, &[0, 1]);
        rotate_quad_in_texels(&mut mesh, 1, 90.0, 2.0);

        let set = extract(&[mesh], false);
        let stacks = groups(&set, &[false; 2], 2.0);

        assert_folds_onto(&set, &stacks, 1, 1e-4);
    }

    #[test]
    fn a_rotated_rectangular_member_is_turned_back_onto_the_representative() {
        let mut mesh = grid_of_quads(2, 1, 0.1);
        scale_quad_y(&mut mesh, 0, 0.4);
        scale_quad_y(&mut mesh, 1, 0.4);
        mark_stack_group(&mut mesh, 1, &[0, 1]);
        rotate_quad(&mut mesh, 1, 90.0);

        let set = extract(&[mesh], false);
        let stacks = groups(&set, &[false; 2], 1.0);

        assert_folds_onto(&set, &stacks, 1, 1e-4);
    }

    #[test]
    fn a_mirrored_member_is_matched_by_reflection() {
        let mut mesh = grid_of_quads(2, 1, 0.1);
        skew_quad(&mut mesh, 0, 0.06);
        skew_quad(&mut mesh, 1, 0.06);
        mark_stack_group(&mut mesh, 1, &[0, 1]);
        mirror_quad(&mut mesh, 1);

        let set = extract(&[mesh], false);
        let stacks = groups(&set, &[false; 2], 1.0);

        assert!(stacks[1].as_ref().unwrap().align.mirrored);
        assert_folds_onto(&set, &stacks, 1, 1e-4);
    }

    // A member at a different UV scale is normalised onto the representative,
    // since a stack is one footprint at the representative's density.
    #[test]
    fn a_member_at_a_different_scale_is_normalised_onto_the_representative() {
        let mut first = grid_of_quads(1, 1, 0.2);
        let mut second = grid_of_quads(1, 1, 0.05);
        mark_stack_group(&mut first, 1, &[0]);
        mark_stack_group(&mut second, 1, &[0]);

        let set = extract(&[first, second], false);
        let stacks = groups(&set, &[false; 2], 1.0);

        assert_folds_onto(&set, &stacks, 1, 1e-5);
    }

    // Only one locked island can be the island the others stack onto. A second locked
    // island cannot move either, so it leaves the group, and is not moved off its pin.
    #[test]
    fn a_second_locked_member_drops_out_of_its_group() {
        let mut large = grid_of_quads(1, 1, 0.3);
        let mut small = grid_of_quads(1, 1, 0.1);
        let mut free = grid_of_quads(1, 1, 0.2);
        mark_stack_group(&mut large, 1, &[0]);
        mark_stack_group(&mut small, 1, &[0]);
        mark_stack_group(&mut free, 1, &[0]);

        let set = extract(&[large, small, free], false);
        let stacks = groups(&set, &[true, true, false], 1.0);

        assert!(stacks[0].is_none(), "the locked representative folds onto nothing");
        assert!(stacks[1].is_none(), "a second pinned island must keep its own UVs");
        assert_eq!(stacks[2].as_ref().unwrap().representative, 0);
    }

    // A pinned island is chosen over a larger one: the user placed that island where
    // they wanted it, so the rest of the group moves to it, and not the other way round.
    #[test]
    fn a_locked_island_becomes_the_representative_even_when_it_is_smaller() {
        let mut small = grid_of_quads(1, 1, 0.1);
        let mut large = grid_of_quads(1, 1, 0.3);
        mark_stack_group(&mut small, 1, &[0]);
        mark_stack_group(&mut large, 1, &[0]);

        let set = extract(&[small, large], false);
        let stacks = groups(&set, &[true, false], 1.0);

        assert!(stacks[0].is_none());
        assert_eq!(stacks[1].as_ref().unwrap().representative, 0);
        assert_folds_onto(&set, &stacks, 1, 1e-5);
    }
}
