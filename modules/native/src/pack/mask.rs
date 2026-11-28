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

// The CPU's bit maps hold one cell a bit, in `u64` words.
pub const WORD_BITS: u32 = u64::BITS;

// A disc is symmetric in its four quadrants.
const QUADRANTS: u64 = 4;

// Bit x of a row is at `1 << (x % WORD_BITS)` of word `x / WORD_BITS`, so shifting a row toward
// larger x is a left shift. Every operation that changes the mask ends by clearing the bits past
// `width` in the last word. Otherwise a spread would leak bits that collision tests then see.
#[derive(Clone, Debug)]
pub struct BitMask {
    width: u32,
    height: u32,
    words_per_row: usize,
    words: Vec<u64>,
}

impl BitMask {
    pub fn new(width: u32, height: u32) -> Self {
        let words_per_row = width.div_ceil(WORD_BITS) as usize;

        BitMask {
            width,
            height,
            words_per_row,
            words: vec![0; words_per_row * height as usize],
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn row(&self, y: u32) -> &[u64] {
        let start = y as usize * self.words_per_row;

        &self.words[start..start + self.words_per_row]
    }

    pub fn row_mut(&mut self, y: u32) -> &mut [u64] {
        let start = y as usize * self.words_per_row;

        &mut self.words[start..start + self.words_per_row]
    }

    pub fn get(&self, x: u32, y: u32) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }

        self.row(y)[(x / WORD_BITS) as usize] & (1u64 << (x % WORD_BITS)) != 0
    }

    pub fn set(&mut self, x: u32, y: u32) {
        if x >= self.width || y >= self.height {
            return;
        }

        self.row_mut(y)[(x / WORD_BITS) as usize] |= 1u64 << (x % WORD_BITS);
    }

    pub fn count(&self) -> u64 {
        self.words.iter().map(|word| word.count_ones() as u64).sum()
    }

    fn tail_mask(&self) -> u64 {
        let remainder = self.width % WORD_BITS;

        if remainder == 0 {
            u64::MAX
        } else {
            (1u64 << remainder) - 1
        }
    }

    fn clear_tail(&mut self) {
        let mask = self.tail_mask();
        let words_per_row = self.words_per_row;

        if words_per_row == 0 {
            return;
        }

        for y in 0..self.height as usize {
            self.words[y * words_per_row + words_per_row - 1] &= mask;
        }
    }

    // True if any bit of `other`, placed with its origin at (offset_x, offset_y), is
    // on a set bit of `self`. The caller must keep `other` inside `self`'s bounds.
    pub fn collides(&self, other: &BitMask, offset_x: u32, offset_y: u32) -> bool {
        let word_offset = (offset_x / WORD_BITS) as usize;
        let bit_offset = offset_x % WORD_BITS;

        for y in 0..other.height {
            let target_y = offset_y + y;
            if target_y >= self.height {
                return true;
            }

            let source = other.row(y);
            let target = self.row(target_y);
            let mut carry = 0u64;

            for (index, &word) in source.iter().enumerate() {
                let shifted = if bit_offset == 0 {
                    word
                } else {
                    (word << bit_offset) | carry
                };

                if bit_offset != 0 {
                    carry = word >> (WORD_BITS - bit_offset);
                }

                let target_index = index + word_offset;
                if shifted != 0 && target_index < self.words_per_row && shifted & target[target_index] != 0 {
                    return true;
                }
            }

            let target_index = source.len() + word_offset;
            if carry != 0 && target_index < self.words_per_row && carry & target[target_index] != 0 {
                return true;
            }
        }

        false
    }

    pub fn blit(&mut self, other: &BitMask, offset_x: u32, offset_y: u32) {
        let word_offset = (offset_x / WORD_BITS) as usize;
        let bit_offset = offset_x % WORD_BITS;
        let words_per_row = self.words_per_row;

        for y in 0..other.height {
            let target_y = offset_y + y;
            if target_y >= self.height {
                break;
            }

            let mut carry = 0u64;

            for index in 0..other.words_per_row {
                let word = other.row(y)[index];
                let shifted = if bit_offset == 0 {
                    word
                } else {
                    (word << bit_offset) | carry
                };

                if bit_offset != 0 {
                    carry = word >> (WORD_BITS - bit_offset);
                }

                let target_index = index + word_offset;
                if target_index < words_per_row {
                    self.row_mut(target_y)[target_index] |= shifted;
                }
            }

            let target_index = other.words_per_row + word_offset;
            if carry != 0 && target_index < words_per_row {
                self.row_mut(target_y)[target_index] |= carry;
            }
        }

        self.clear_tail();
    }
}

// Spreads every set bit of a row by one cell to the left and the right, so repeating it `radius`
// times grows the row by exactly `radius`. The caller owns `output`, so the spread can run on
// two buffers swapped in place, without allocating a row for each step of every row's dilation.
fn spread_once(source: &[u64], output: &mut [u64]) {
    for index in 0..source.len() {
        let word = source[index];
        let mut value = word | (word << 1) | (word >> 1);

        if index > 0 {
            value |= source[index - 1] >> (WORD_BITS - 1);
        }

        if index + 1 < source.len() {
            value |= source[index + 1] << (WORD_BITS - 1);
        }

        output[index] = value;
    }
}

// The half width of the disc's row at each vertical offset, so a disc can be
// built from horizontal spreads, without testing every cell against every other.
pub fn disc_half_widths(radius: u32) -> Vec<u32> {
    let squared = (radius * radius) as f32;

    (0..=radius)
        .map(|dy| {
            let remaining = squared - (dy * dy) as f32;

            if remaining <= 0.0 {
                0
            } else {
                remaining.sqrt().floor() as u32
            }
        })
        .collect()
}

// What the dilation adds at a convex region's corners, beyond what it adds along the
// sides. This is well under what a continuous disc would add, because `disc_half_widths`
// rounds every row down, which keeps the digital disc inside the round one.
//
// The size solver's bound must count this number and not the continuous one. Otherwise it
// would count cells the dilation never sets, and reject a texture size that would have fitted.
pub fn disc_corner_cells(radius: u32) -> u64 {
    disc_half_widths(radius)
        .iter()
        .skip(1)
        .map(|&half| QUADRANTS * half as u64)
        .sum()
}

// A disc and not a square, because a square leaves diagonal gaps narrower than the requested padding.
// The caller must have allocated `core` with a border of `radius`, or the result is clipped.
pub fn dilate_disc(core: &BitMask, radius: u32) -> BitMask {
    dilate(core, &disc_half_widths(radius))
}

// Dilates by any kernel that is symmetric on both axes, given as its half width on each row from the centre outward.
pub fn dilate(core: &BitMask, half_widths: &[u32]) -> BitMask {
    let mut output = BitMask::new(core.width, core.height);
    let radius = half_widths.len() as u32 - 1;

    if radius == 0 && half_widths[0] == 0 {
        output.words.copy_from_slice(&core.words);

        return output;
    }

    let mut spread = vec![0u64; core.words_per_row];
    let mut scratch = vec![0u64; core.words_per_row];

    for y in 0..core.height {
        let row = core.row(y);
        if row.iter().all(|&word| word == 0) {
            continue;
        }

        spread.copy_from_slice(row);

        for half in 0..=half_widths[0] {
            if half > 0 {
                spread_once(&spread, &mut scratch);
                std::mem::swap(&mut spread, &mut scratch);
            }

            for (dy, &required) in half_widths.iter().enumerate() {
                if required != half {
                    continue;
                }

                let dy = dy as u32;

                if let Some(target_y) = y.checked_sub(dy) {
                    for (index, &word) in spread.iter().enumerate() {
                        output.row_mut(target_y)[index] |= word;
                    }
                }

                if dy != 0 && y + dy < core.height {
                    for (index, &word) in spread.iter().enumerate() {
                        output.row_mut(y + dy)[index] |= word;
                    }
                }
            }
        }
    }

    output.clear_tail();

    output
}

// Separating-axis test between a triangle and an axis-aligned cell square.
// It is exact, so the raster is conservative without covering extra cells.
fn triangle_overlaps_box(triangle: &[Vec2; 3], box_minimum: Vec2, box_maximum: Vec2) -> bool {
    let minimum_x = triangle[0].x.min(triangle[1].x).min(triangle[2].x);
    let maximum_x = triangle[0].x.max(triangle[1].x).max(triangle[2].x);
    if maximum_x < box_minimum.x || minimum_x > box_maximum.x {
        return false;
    }

    let minimum_y = triangle[0].y.min(triangle[1].y).min(triangle[2].y);
    let maximum_y = triangle[0].y.max(triangle[1].y).max(triangle[2].y);
    if maximum_y < box_minimum.y || minimum_y > box_maximum.y {
        return false;
    }

    // A cell whose centre is inside the triangle always overlaps it, and inside an island
    // that is nearly every cell, so the axis tests below only run along the edges.
    let center = (box_minimum + box_maximum) * 0.5;
    let first = (triangle[1] - triangle[0]).cross(center - triangle[0]);
    let second = (triangle[2] - triangle[1]).cross(center - triangle[1]);
    let third = (triangle[0] - triangle[2]).cross(center - triangle[2]);

    if (first >= 0.0 && second >= 0.0 && third >= 0.0) || (first <= 0.0 && second <= 0.0 && third <= 0.0) {
        return true;
    }

    let corners = [
        box_minimum,
        Vec2::new(box_maximum.x, box_minimum.y),
        box_maximum,
        Vec2::new(box_minimum.x, box_maximum.y),
    ];

    for index in 0..3 {
        let edge = triangle[(index + 1) % 3] - triangle[index];
        let axis = edge.perpendicular();

        if axis.x == 0.0 && axis.y == 0.0 {
            continue;
        }

        let mut triangle_minimum = f32::INFINITY;
        let mut triangle_maximum = f32::NEG_INFINITY;
        for point in triangle {
            let projection = point.dot(axis);
            triangle_minimum = triangle_minimum.min(projection);
            triangle_maximum = triangle_maximum.max(projection);
        }

        let mut box_projection_minimum = f32::INFINITY;
        let mut box_projection_maximum = f32::NEG_INFINITY;
        for corner in corners {
            let projection = corner.dot(axis);
            box_projection_minimum = box_projection_minimum.min(projection);
            box_projection_maximum = box_projection_maximum.max(projection);
        }

        if triangle_maximum < box_projection_minimum || box_projection_maximum < triangle_minimum {
            return false;
        }
    }

    true
}

// Rasterises triangles given in grid-cell coordinates into a mask whose cell (0, 0) is the grid
// cell `origin`. Interior holes are left unset, so a small island can be placed inside a ring.
pub fn rasterize(triangles: &[[Vec2; 3]], origin: (i32, i32), width: u32, height: u32) -> BitMask {
    let mut mask = BitMask::new(width, height);

    for triangle in triangles {
        let mut minimum = triangle[0];
        let mut maximum = triangle[0];

        for point in &triangle[1..] {
            minimum = minimum.minimum(*point);
            maximum = maximum.maximum(*point);
        }

        if !minimum.is_finite() || !maximum.is_finite() {
            continue;
        }

        let start_x = (minimum.x.floor() as i64 - origin.0 as i64).max(0) as u32;
        let start_y = (minimum.y.floor() as i64 - origin.1 as i64).max(0) as u32;
        let end_x = ((maximum.x.ceil() as i64 - origin.0 as i64).max(0) as u32).min(width);
        let end_y = ((maximum.y.ceil() as i64 - origin.1 as i64).max(0) as u32).min(height);

        for y in start_y..end_y {
            for x in start_x..end_x {
                if mask.get(x, y) {
                    continue;
                }

                let cell_minimum = Vec2::new((origin.0 + x as i32) as f32, (origin.1 + y as i32) as f32);
                let cell_maximum = cell_minimum + Vec2::new(1.0, 1.0);

                if triangle_overlaps_box(triangle, cell_minimum, cell_maximum) {
                    mask.set(x, y);
                }
            }
        }
    }

    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_collides(atlas: &BitMask, other: &BitMask, offset_x: u32, offset_y: u32) -> bool {
        for y in 0..other.height() {
            for x in 0..other.width() {
                if other.get(x, y) && atlas.get(x + offset_x, y + offset_y) {
                    return true;
                }
            }
        }

        false
    }

    fn pseudo_random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;

        *state
    }

    #[test]
    fn collides_matches_a_naive_per_cell_scan() {
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut atlas = BitMask::new(211, 97);

        for y in 0..atlas.height() {
            for x in 0..atlas.width() {
                if pseudo_random(&mut state).is_multiple_of(5) {
                    atlas.set(x, y);
                }
            }
        }

        let mut island = BitMask::new(37, 11);
        for y in 0..island.height() {
            for x in 0..island.width() {
                if pseudo_random(&mut state).is_multiple_of(7) {
                    island.set(x, y);
                }
            }
        }

        for offset_y in 0..atlas.height() - island.height() {
            for offset_x in 0..atlas.width() - island.width() {
                assert_eq!(
                    atlas.collides(&island, offset_x, offset_y),
                    naive_collides(&atlas, &island, offset_x, offset_y),
                    "offset ({offset_x}, {offset_y})"
                );
            }
        }
    }

    #[test]
    fn blit_places_every_bit_at_the_requested_offset() {
        let mut island = BitMask::new(70, 3);
        island.set(0, 0);
        island.set(65, 1);
        island.set(69, 2);

        let mut atlas = BitMask::new(200, 10);
        atlas.blit(&island, 37, 4);

        assert!(atlas.get(37, 4));
        assert!(atlas.get(102, 5));
        assert!(atlas.get(106, 6));
        assert_eq!(atlas.count(), 3);
    }

    #[test]
    fn dilate_disc_sets_exactly_the_cells_within_the_radius() {
        let radius = 6;
        let mut core = BitMask::new(81, 81);
        core.set(40, 40);

        let dilated = dilate_disc(&core, radius);

        for y in 0..dilated.height() {
            for x in 0..dilated.width() {
                let dx = x as i32 - 40;
                let dy = y as i32 - 40;
                let inside = dx * dx + dy * dy <= (radius * radius) as i32;

                assert_eq!(dilated.get(x, y), inside, "cell ({x}, {y})");
            }
        }
    }

    #[test]
    fn dilate_disc_never_reaches_further_than_the_radius() {
        let radius = 9;
        let mut core = BitMask::new(128, 40);
        core.set(20, 20);
        core.set(100, 12);

        let dilated = dilate_disc(&core, radius);

        for y in 0..dilated.height() {
            for x in 0..dilated.width() {
                if !dilated.get(x, y) {
                    continue;
                }

                let nearest = [(20i32, 20i32), (100, 12)]
                    .iter()
                    .map(|&(sx, sy)| (x as i32 - sx).pow(2) + (y as i32 - sy).pow(2))
                    .min()
                    .unwrap();

                assert!(nearest <= (radius * radius) as i32, "cell ({x}, {y})");
            }
        }
    }

    // What the size solver's bound counts per island must be what the dilation
    // sets, and a continuous disc is much larger than that at small radii.
    #[test]
    fn the_corner_count_is_what_dilating_a_rectangle_adds() {
        let (width, height) = (10u32, 6u32);

        for radius in 0..8u32 {
            let margin = radius + 1;
            let mut core = BitMask::new(width + margin * 2, height + margin * 2);

            for y in 0..height {
                for x in 0..width {
                    core.set(margin + x, margin + y);
                }
            }

            let flanks = 2 * radius * (width + height);
            let expected = (width * height + flanks) as u64 + disc_corner_cells(radius);

            assert_eq!(dilate_disc(&core, radius).count(), expected, "radius {radius}");
        }
    }

    #[test]
    fn rasterize_leaves_interior_holes_unset() {
        // A square ring around an empty centre.
        let outer = 20.0f32;
        let inner = 8.0f32;
        let mut triangles = Vec::new();

        let bands = [
            (0.0, 0.0, outer, (outer - inner) / 2.0),
            (0.0, outer - (outer - inner) / 2.0, outer, (outer - inner) / 2.0),
            (0.0, (outer - inner) / 2.0, (outer - inner) / 2.0, inner),
            (
                outer - (outer - inner) / 2.0,
                (outer - inner) / 2.0,
                (outer - inner) / 2.0,
                inner,
            ),
        ];

        for (x, y, width, height) in bands {
            let a = Vec2::new(x, y);
            let b = Vec2::new(x + width, y);
            let c = Vec2::new(x + width, y + height);
            let d = Vec2::new(x, y + height);
            triangles.push([a, b, c]);
            triangles.push([a, c, d]);
        }

        let mask = rasterize(&triangles, (0, 0), 20, 20);

        assert!(mask.get(0, 0));
        assert!(mask.get(10, 0));
        assert!(!mask.get(10, 10));
    }
}
