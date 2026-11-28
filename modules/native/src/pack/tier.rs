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

use std::f64::consts::PI;

use crate::pack::input::PackSettings;
use crate::pack::island::IslandSet;

pub const SEARCHED_AREA_SHARE: f64 = 0.75;
pub const SEARCHED_CAP: usize = 150;
pub const SHAPED_SHORT_SIDE: f64 = 4.0;
pub const SHAPED_FILL_RATIO: f64 = 0.6;
// A shaped island costs several times as much to place as a boxed one, so only the largest islands keep their outline.
pub const SHAPED_CAP: usize = 1000;

// One placeable island's size in texels at a global scale of one, with its density multiplier applied.
#[derive(Clone, Copy, Debug)]
pub struct Footprint {
    pub island: usize,
    pub area: f64,
    pub perimeter: f64,
    pub short_side: f64,
    pub fill_ratio: f64,
}

impl Footprint {
    // Half the padding on every side, since two neighbours share the
    // padding between them. This is an estimate for ranking, not a bound.
    pub fn padded_area(&self, scale: f64, padding: f64) -> f64 {
        let half = padding * 0.5;

        self.area * scale * scale + self.perimeter * scale * half + PI * half * half
    }

    // Brunn–Minkowski: an island grown by a disc covers at least `(√A + √π·r)²`,
    // whatever its shape, so this is a hard lower bound and not an estimate.
    pub fn padded_bound(&self, scale: f64, padding: f64) -> f64 {
        let root = self.area.max(0.0).sqrt() * scale + PI.sqrt() * padding * 0.5;

        root * root
    }
}

pub fn footprints(set: &IslandSet, settings: &PackSettings, island_scales: &[f32], order: &[usize]) -> Vec<Footprint> {
    let width = settings.resolution_x as f64;
    let height = settings.resolution_y as f64;

    order
        .iter()
        .map(|&island| {
            let factor = island_scales[island] as f64;
            let source = &set.islands[island];
            let area = source.uv_area as f64 * width * height * factor * factor;
            let size = source.bounds.size();
            let box_width = size.x as f64 * width * factor;
            let box_height = size.y as f64 * height * factor;
            let box_area = box_width * box_height;

            Footprint {
                island,
                area,
                perimeter: source.hull_perimeter as f64 * (width * height).sqrt() * factor,
                short_side: box_width.min(box_height),
                fill_ratio: if box_area > 0.0 {
                    (area / box_area).min(1.0)
                } else {
                    1.0
                },
            }
        })
        .collect()
}

// Islands grown by half the padding do not overlap, and are inside the region grown
// by the same half on every side, so the sum of their bound areas cannot exceed this.
fn capacity(settings: &PackSettings, region: f64) -> f64 {
    let border = settings.border_texels as f64 * 2.0;
    let padding = settings.padding_texels as f64;
    let usable_width = (settings.resolution_x as f64 - border).max(0.0);
    let usable_height = (settings.resolution_y as f64 - border).max(0.0);

    (usable_width * region + padding) * (usable_height * region + padding)
}

fn demand(footprints: &[Footprint], settings: &PackSettings, scale: f64) -> f64 {
    let padding = settings.padding_texels as f64;

    footprints
        .iter()
        .map(|footprint| footprint.padded_bound(scale, padding))
        .sum()
}

// The smallest region the islands could fit in at this scale. Above one, nothing fits at all.
pub fn region_bound(footprints: &[Footprint], settings: &PackSettings, scale: f64) -> f64 {
    let need = demand(footprints, settings, scale);
    let (mut low, mut high) = (0.0f64, 1.0f64);

    if capacity(settings, high) < need {
        while capacity(settings, high) < need && high < 1e6 {
            high *= 2.0;
        }
    }

    for _ in 0..60 {
        let middle = (low + high) * 0.5;

        if capacity(settings, middle) >= need {
            high = middle;
        } else {
            low = middle;
        }
    }

    high
}

// The largest global scale that Scale to Fit could reach.
pub fn scale_bound(footprints: &[Footprint], settings: &PackSettings) -> f64 {
    let room = capacity(settings, 1.0);
    let (mut low, mut high) = (0.0f64, 1.0f64);

    if demand(footprints, settings, 0.0) > room {
        return 0.0;
    }

    while demand(footprints, settings, high) <= room && high < 1e9 {
        high *= 2.0;
    }

    for _ in 0..60 {
        let middle = (low + high) * 0.5;

        if demand(footprints, settings, middle) <= room {
            low = middle;
        } else {
            high = middle;
        }
    }

    low
}

#[derive(Clone, Debug, Default)]
pub struct Tiers {
    // Island indices, largest padded area first.
    pub searched: Vec<usize>,
    pub filled: Vec<usize>,
    // Whether each island's shape matters enough to place it exactly, and not as its padded box.
    pub shaped: Vec<bool>,
}

pub fn assign(footprints: &[Footprint], settings: &PackSettings, scale: f64, island_count: usize) -> Tiers {
    let padding = settings.padding_texels as f64;
    let mut ranked: Vec<(f64, &Footprint)> = footprints
        .iter()
        .map(|footprint| (footprint.padded_area(scale, padding), footprint))
        .collect();

    ranked.sort_by(|left, right| right.0.total_cmp(&left.0).then(left.1.island.cmp(&right.1.island)));

    let total: f64 = ranked.iter().map(|(area, _)| area).sum();
    let mut covered = 0.0;
    let mut shaped = 0;
    let mut tiers = Tiers {
        shaped: vec![false; island_count],
        ..Tiers::default()
    };

    for (area, footprint) in ranked {
        if tiers.searched.len() < SEARCHED_CAP && covered < total * SEARCHED_AREA_SHARE {
            covered += area;
            tiers.searched.push(footprint.island);
            tiers.shaped[footprint.island] = true;

            continue;
        }

        tiers.filled.push(footprint.island);
        tiers.shaped[footprint.island] = shaped < SHAPED_CAP
            && (footprint.short_side * scale > padding * SHAPED_SHORT_SIDE || footprint.fill_ratio < SHAPED_FILL_RATIO);
        shaped += usize::from(tiers.shaped[footprint.island]);
    }

    tiers
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::island::extract;
    use crate::pack::test_support::{grid_of_quads, settings, varied_quads};

    fn prepared(set: &IslandSet, options: &PackSettings) -> Vec<Footprint> {
        let order: Vec<usize> = (0..set.islands.len()).collect();

        footprints(set, options, &vec![1.0; set.islands.len()], &order)
    }

    #[test]
    fn the_padded_bound_never_exceeds_the_estimate_for_a_square() {
        let footprint = Footprint {
            island: 0,
            area: 100.0,
            perimeter: 40.0,
            short_side: 10.0,
            fill_ratio: 1.0,
        };

        for padding in [0.0, 2.0, 16.0] {
            assert!(footprint.padded_bound(1.0, padding) <= footprint.padded_area(1.0, padding) + 1e-9);
        }
    }

    #[test]
    fn the_searched_tier_takes_the_big_islands_and_stops_at_the_share() {
        let mut sizes = vec![(0.3f32, 0.3f32), (0.25, 0.2)];
        sizes.extend(std::iter::repeat_n((0.01, 0.01), 40));

        let set = extract(&[varied_quads(&sizes)], false);
        let options = settings(1024, 1024, 4);
        let tiers = assign(&prepared(&set, &options), &options, 1.0, set.islands.len());

        assert_eq!(tiers.searched.len(), 2);
        assert_eq!(tiers.filled.len(), 40);
        assert!(tiers.searched.iter().all(|&island| set.islands[island].uv_area > 0.01));
        assert!(
            tiers.filled.iter().all(|&island| !tiers.shaped[island]),
            "tiny squares are boxes"
        );
    }

    #[test]
    fn the_searched_tier_is_capped() {
        let set = extract(&[grid_of_quads(20, 20, 0.02)], false);
        let options = settings(4096, 4096, 4);
        let tiers = assign(&prepared(&set, &options), &options, 1.0, set.islands.len());

        assert_eq!(tiers.searched.len(), SEARCHED_CAP);
        assert_eq!(tiers.filled.len(), 400 - SEARCHED_CAP);
    }

    #[test]
    fn the_region_bound_is_below_what_a_real_pack_needs() {
        let set = extract(&[grid_of_quads(4, 4, 0.1)], false);
        let options = settings(1000, 1000, 4);
        let bound = region_bound(&prepared(&set, &options), &options, 1.0);

        assert!(bound < 0.45, "{bound}");
        assert!(bound > 0.39, "{bound}");
    }

    #[test]
    fn the_scale_bound_admits_what_fits_and_nothing_twice_as_large() {
        let set = extract(&[grid_of_quads(2, 2, 0.1)], false);
        let options = settings(1000, 1000, 0);
        let bound = scale_bound(&prepared(&set, &options), &options);

        // Four 0.1 quads fill a 1000-texel sheet at a scale of exactly 5.
        assert!(bound >= 5.0 - 1e-6, "{bound}");
        assert!(bound < 5.1, "{bound}");
    }
}
