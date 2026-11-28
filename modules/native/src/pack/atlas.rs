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

use crate::pack::grid::{Limits, PackGrid};
use crate::pack::mask::WORD_BITS;
use crate::pack::shape::Shape;

// The GPU's maps hold 32-bit words, so each of this map's words is that many of theirs.
const NARROW_PER_WORD: usize = (WORD_BITS / u32::BITS) as usize;

// One candidate's occupancy, and the bottom-left placement over it. `pack_scan.slang` is the
// same algorithm on 32-bit words, and the GPU tests check that the two give the same results.
//
// The map holds where a core may not go, and not where cores are: every commit blocks its core
// grown by the padding disc. A test then reads only the core's own runs, which for a small
// island is under half the rows its dilated mask would take. The two forms agree cell for
// cell, since a core fits a blocked map exactly when its dilated mask fits between the cores.
#[derive(Clone)]
pub struct Atlas {
    width: u32,
    height: u32,
    words_per_row: usize,
    words: Vec<u64>,
    // The longest unblocked run of each row, which is what the row prune reads.
    free: Vec<u32>,
    // Every row below this one is blocked end to end.
    frontier: u32,
}

impl Atlas {
    pub fn new(grid: &PackGrid) -> Atlas {
        Atlas::sized(grid.width, grid.height)
    }

    pub fn sized(width: u32, height: u32) -> Atlas {
        let words_per_row = width.div_ceil(WORD_BITS) as usize;

        Atlas {
            width,
            height,
            words_per_row,
            words: vec![0; words_per_row * height as usize],
            free: vec![width; height as usize],
            frontier: 0,
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn get(&self, x: u32, y: u32) -> bool {
        self.words[y as usize * self.words_per_row + (x / WORD_BITS) as usize] & (1u64 << (x % WORD_BITS)) != 0
    }

    pub fn free_runs(&self) -> &[u32] {
        &self.free
    }

    fn row(&self, row: u32) -> &[u64] {
        let start = row as usize * self.words_per_row;

        &self.words[start..start + self.words_per_row]
    }

    fn refresh(&mut self, row: u32) {
        let width = self.width;
        let mut longest = 0;
        let mut current = 0;

        for (index, &word) in self.row(row).iter().enumerate() {
            let bits = (width - index as u32 * WORD_BITS).min(WORD_BITS);

            if word == 0 {
                current += bits;
                longest = longest.max(current);
                continue;
            }

            let mut consumed = 0;

            while consumed < bits {
                let remaining = word >> consumed;
                let zeros = if remaining == 0 {
                    bits - consumed
                } else {
                    remaining.trailing_zeros().min(bits - consumed)
                };

                current += zeros;
                longest = longest.max(current);
                consumed += zeros;

                if consumed >= bits {
                    break;
                }

                let ones = (!(word >> consumed)).trailing_zeros().min(bits - consumed);

                current = 0;
                consumed += ones;
            }
        }

        self.free[row as usize] = longest;
    }

    fn advance(&mut self) {
        while self.frontier < self.height && self.free[self.frontier as usize] == 0 {
            self.frontier += 1;
        }
    }

    // The first bit at or after `from` whose value is `blocked`, or the row width if there is none.
    fn next(&self, row: u32, from: u32, blocked: bool) -> u32 {
        if from >= self.width {
            return self.width;
        }

        let words = self.row(row);
        let mut index = (from / WORD_BITS) as usize;
        let flip = if blocked { 0 } else { u64::MAX };
        let mut word = (words[index] ^ flip) & (u64::MAX << (from % WORD_BITS));

        loop {
            if word != 0 {
                return (index as u32 * WORD_BITS + word.trailing_zeros()).min(self.width);
            }

            index += 1;

            if index == words.len() {
                return self.width;
            }

            word = words[index] ^ flip;
        }
    }

    // The first `p ≥ from` with `[p, p + length)` unblocked, or `None`. Gaps that are too short
    // are skipped here a word at a time, and not by the caller one rejected position at a time.
    fn next_fit(&self, row: u32, from: u32, length: u32) -> Option<u32> {
        let mut start = self.next(row, from, false);

        while start + length <= self.width {
            let end = self.next(row, start, true);

            if end - start >= length {
                return Some(start);
            }

            start = self.next(row, end, false);
        }

        None
    }

    // Row `y` can hold the shape only if each of the shape's rows is on a map
    // row with an unblocked run at least as long as the shape row's longest run.
    pub fn row_admits(&self, shape: &Shape, y: u32) -> bool {
        shape
            .order
            .iter()
            .all(|&row| self.free[(y + row) as usize] >= shape.longest[row as usize])
    }

    // The first `x` in `[low, high]` at which the core fits the map on row `y`. `hot` is the index
    // into `shape.order` of the row that rejected the last position, and it is tried first at the
    // next position, because neighbouring positions are usually rejected by the same obstacle.
    pub fn first_in_row(&self, shape: &Shape, y: u32, low: u32, high: u32, hot: &mut usize) -> Option<u32> {
        let mut x = low;

        'position: while x <= high {
            for step in 0..shape.order.len() {
                let index = if step == 0 {
                    *hot
                } else if step <= *hot {
                    step - 1
                } else {
                    step
                };
                let row = shape.order[index];

                for run in shape.core_row(row) {
                    let start = self.next_fit(y + row, x + run.start, run.length)?;

                    if start != x + run.start {
                        x = start - run.start;
                        *hot = index;

                        continue 'position;
                    }
                }
            }

            return Some(x);
        }

        None
    }

    // Whether the core fits the map at exactly `(x, y)`.
    pub fn fits(&self, shape: &Shape, x: u32, y: u32) -> bool {
        if x + shape.core_width > self.width || y + shape.core_height > self.height {
            return false;
        }

        shape.order.iter().all(|&row| {
            shape
                .core_row(row)
                .iter()
                .all(|run| self.next_fit(y + row, x + run.start, run.length) == Some(x + run.start))
        })
    }

    // The first free core position in `(y, x)` order inside the limits, starting from `cursor`.
    pub fn bottom_left(&self, shape: &Shape, limits: &Limits, cursor: (u32, u32)) -> Option<(u32, u32)> {
        let (last_x, last_y) = limits.last(shape.core_width, shape.core_height)?;
        let first_y = cursor.0.max(limits.low_y).max(self.frontier);
        let mut hot = 0;

        for y in first_y..=last_y {
            if !self.row_admits(shape, y) {
                continue;
            }

            let low = if y == cursor.0 {
                cursor.1.max(limits.low_x)
            } else {
                limits.low_x
            };

            if let Some(x) = self.first_in_row(shape, y, low, last_x, &mut hot) {
                return Some((x, y));
            }
        }

        None
    }

    fn fill(&mut self, row: u32, start: u32, length: u32) {
        let base = row as usize * self.words_per_row;
        let end = start + length;
        let mut x = start;

        while x < end {
            let bit = x % WORD_BITS;
            let count = (WORD_BITS - bit).min(end - x);
            let mask = if count == WORD_BITS {
                u64::MAX
            } else {
                ((1u64 << count) - 1) << bit
            };

            self.words[base + (x / WORD_BITS) as usize] |= mask;
            x += count;
        }
    }

    // Signed, because a pinned island may be partly off the image.
    pub fn block(&mut self, shape: &Shape, x: i64, y: i64) {
        let radius = shape.radius as i64;

        for row in 0..shape.dilated_height() {
            let target = y - radius + row as i64;

            if target < 0 || target >= self.height as i64 {
                continue;
            }

            for run in shape.dilated_row(row) {
                let start = (x - radius + run.start as i64).max(0);
                let end = (x - radius + (run.start + run.length) as i64).min(self.width as i64);

                if start < end {
                    self.fill(target as u32, start as u32, (end - start) as u32);
                }
            }

            self.refresh(target as u32);
        }

        self.advance();
    }

    pub fn commit(&mut self, shape: &Shape, x: u32, y: u32) {
        self.block(shape, x as i64, y as i64);
    }

    // The map `factor` times coarser, with a coarse cell blocked if any of
    // its fine cells is. Cells past the last whole coarse cell are left out.
    pub fn coarsened(&self, factor: u32) -> Atlas {
        let mut coarse = Atlas::sized(self.width / factor, self.height / factor);

        for y in 0..coarse.height {
            for x in 0..coarse.width {
                let blocked = (0..factor).any(|dy| (0..factor).any(|dx| self.get(x * factor + dx, y * factor + dy)));

                if blocked {
                    coarse.words[y as usize * coarse.words_per_row + (x / WORD_BITS) as usize] |= 1 << (x % WORD_BITS);
                }
            }
        }

        for row in 0..coarse.height {
            coarse.refresh(row);
        }

        coarse.advance();
        coarse
    }

    pub fn to_words(&self) -> Vec<u32> {
        let narrow = self.width.div_ceil(u32::BITS) as usize;
        let mut words = Vec::with_capacity(narrow * self.height as usize);

        for row in 0..self.height {
            let wide = self.row(row);

            for index in 0..narrow {
                words.push((wide[index / NARROW_PER_WORD] >> (index % NARROW_PER_WORD * u32::BITS as usize)) as u32);
            }
        }

        words
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::mask::BitMask;

    fn pseudo_random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;

        *state
    }

    fn blob(state: &mut u64, width: u32, height: u32, radius: u32) -> Shape {
        let mut core = BitMask::new(width + radius * 2, height + radius * 2);

        for y in 0..height {
            for x in 0..width {
                // Notched, so rows hold more than one run.
                if !pseudo_random(state).is_multiple_of(4) || x == 0 || y == 0 {
                    core.set(x + radius, y + radius);
                }
            }
        }

        Shape::from_mask(&core, radius, 0, 0)
    }

    // The form that the blocked map replaces: the dilated mask tested against the placed cores.
    fn brute_collides(cores: &BitMask, shape: &Shape, x: u32, y: u32) -> bool {
        let radius = shape.radius as i64;

        for row in 0..shape.dilated_height() {
            for run in shape.dilated_row(row) {
                for column in run.start..run.start + run.length {
                    let cx = x as i64 - radius + column as i64;
                    let cy = y as i64 - radius + row as i64;

                    if cx >= 0 && cy >= 0 && cores.get(cx as u32, cy as u32) {
                        return true;
                    }
                }
            }
        }

        false
    }

    fn brute_bottom_left(cores: &BitMask, shape: &Shape, limits: &Limits) -> Option<(u32, u32)> {
        let (last_x, last_y) = limits.last(shape.core_width, shape.core_height)?;

        for y in limits.low_y..=last_y {
            for x in limits.low_x..=last_x {
                if !brute_collides(cores, shape, x, y) {
                    return Some((x, y));
                }
            }
        }

        None
    }

    fn brute_longest(atlas: &Atlas, row: u32) -> u32 {
        let mut longest = 0;
        let mut current = 0;

        for x in 0..atlas.width() {
            if atlas.get(x, row) {
                current = 0;
            } else {
                current += 1;
                longest = longest.max(current);
            }
        }

        longest
    }

    #[test]
    fn placement_matches_a_brute_force_scan_as_the_map_fills() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let radius = 2;
        let (width, height) = (150u32, 90u32);
        let mut atlas = Atlas::sized(width, height);
        let mut cores = BitMask::new(width, height);
        let limits = Limits {
            low_x: 1,
            low_y: 2,
            high_x: width - 1,
            high_y: height,
        };
        let mut placed = 0;

        for _ in 0..80 {
            let shape_width = 1 + (pseudo_random(&mut state) % 30) as u32;
            let shape_height = 1 + (pseudo_random(&mut state) % 20) as u32;
            let shape = blob(&mut state, shape_width, shape_height, radius);

            let expected = brute_bottom_left(&cores, &shape, &limits);
            let found = atlas.bottom_left(&shape, &limits, (0, 0));

            assert_eq!(
                found, expected,
                "a {shape_width} × {shape_height} shape after {placed} placements"
            );

            if let Some((x, y)) = found {
                atlas.commit(&shape, x, y);
                cores.blit(&shape.core_mask(), x, y);
                placed += 1;
            }

            for row in 0..atlas.height() {
                assert_eq!(atlas.free_runs()[row as usize], brute_longest(&atlas, row), "row {row}");
            }
        }

        assert!(
            placed > 20,
            "the test should fill a good part of the sheet, placed {placed}"
        );
    }

    #[test]
    fn a_resumed_scan_finds_what_a_fresh_one_does() {
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut atlas = Atlas::sized(80, 80);
        let limits = Limits {
            low_x: 0,
            low_y: 0,
            high_x: 80,
            high_y: 80,
        };
        let shape = blob(&mut state, 6, 4, 1);
        let mut cursor = (0, 0);

        while let Some((x, y)) = atlas.bottom_left(&shape, &limits, cursor) {
            assert_eq!(Some((x, y)), atlas.bottom_left(&shape, &limits, (0, 0)));

            atlas.commit(&shape, x, y);
            cursor = (y, x);
        }
    }

    #[test]
    fn committed_cores_never_come_closer_than_the_disc() {
        let radius = 3;
        let mut atlas = Atlas::sized(60, 60);
        let limits = Limits {
            low_x: 0,
            low_y: 0,
            high_x: 60,
            high_y: 60,
        };
        let shape = Shape::rectangle(5, 3, radius, 0, 0);
        let mut cores: Vec<(u32, u32)> = Vec::new();

        while let Some((x, y)) = atlas.bottom_left(&shape, &limits, (0, 0)) {
            atlas.commit(&shape, x, y);
            cores.push((x, y));
        }

        assert!(cores.len() > 10);

        for (index, &(ax, ay)) in cores.iter().enumerate() {
            for &(bx, by) in &cores[index + 1..] {
                // The nearest cells of the two boxes.
                let dx = (bx as i32 - (ax as i32 + 4)).max(ax as i32 - (bx as i32 + 4)).max(0);
                let dy = (by as i32 - (ay as i32 + 2)).max(ay as i32 - (by as i32 + 2)).max(0);

                assert!(
                    dx * dx + dy * dy > (radius * radius) as i32,
                    "({ax}, {ay}) and ({bx}, {by})"
                );
            }
        }
    }

    #[test]
    fn the_cards_narrower_words_hold_every_cell() {
        let mut state = 0xdead_beefu64;
        let mut atlas = Atlas::sized(131, 7);

        for _ in 0..200 {
            let x = (pseudo_random(&mut state) % 131) as u32;
            let y = (pseudo_random(&mut state) % 7) as u32;

            atlas.fill(y, x, 1);
        }

        let words = atlas.to_words();
        let narrow = 131u32.div_ceil(u32::BITS);

        assert_eq!(words.len(), (narrow * 7) as usize);

        for y in 0..7 {
            for x in 0..131 {
                let word = words[(y * narrow + x / u32::BITS) as usize];

                assert_eq!(word & (1 << (x % u32::BITS)) != 0, atlas.get(x, y), "({x}, {y})");
            }
        }
    }

    // What the host's replay of a GPU layout reads: a core may not sit on another core's padding,
    // so a placement next to a committed one is refused until it is the padding radius away.
    #[test]
    fn a_core_fits_only_clear_of_another_core_and_its_padding() {
        let mut atlas = Atlas::sized(64, 64);
        let shape = Shape::rectangle(8, 8, 2, 0, 0);

        assert!(atlas.fits(&shape, 10, 10));

        atlas.commit(&shape, 10, 10);

        assert!(!atlas.fits(&shape, 10, 10), "on top of the committed core");
        assert!(!atlas.fits(&shape, 19, 10), "inside its padding");
        assert!(atlas.fits(&shape, 20, 10), "the padding radius clear of it");

        let limits = Limits {
            low_x: 0,
            low_y: 0,
            high_x: 64,
            high_y: 64,
        };

        // The two tests must agree, or the replay would refuse what the bottom-left search returns.
        assert!(
            atlas
                .bottom_left(&shape, &limits, (0, 0))
                .is_some_and(|(x, y)| atlas.fits(&shape, x, y))
        );
    }

    #[test]
    fn a_core_past_the_edge_of_the_map_does_not_fit() {
        let atlas = Atlas::sized(64, 64);
        let shape = Shape::rectangle(8, 8, 2, 0, 0);

        assert!(atlas.fits(&shape, 56, 56));
        assert!(!atlas.fits(&shape, 57, 0));
        assert!(!atlas.fits(&shape, 0, 57));
    }
}
