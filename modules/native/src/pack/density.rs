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

use crate::pack::input::{DENSITY_LARGEST, DENSITY_MEAN, PackSettings, SCALE_TO_FIT};
use crate::pack::island::IslandSet;

#[derive(Clone, Copy, Debug, Default)]
pub struct DensityReport {
    pub minimum: f32,
    pub maximum: f32,
    pub mean: f32,
    pub target: f32,
}

// Texels per meter. The geometric mean of the two resolutions keeps this
// one number that does not change with rotation on a non-square image.
pub fn density(uv_area: f32, area_3d: f32, resolution_x: u32, resolution_y: u32) -> f32 {
    if uv_area <= 0.0 || area_3d <= 0.0 {
        return 0.0;
    }

    let texels = uv_area as f64 * resolution_x as f64 * resolution_y as f64;

    (texels.sqrt() / (area_3d as f64).sqrt()) as f32
}

fn island_densities(set: &IslandSet, settings: &PackSettings) -> Vec<f32> {
    set.islands
        .iter()
        .map(|island| {
            density(
                island.footprint_area,
                island.area_3d,
                settings.resolution_x,
                settings.resolution_y,
            )
        })
        .collect()
}

// Islands with no 3D area are left out, so they do not pull the mean to zero, and so are the excluded islands: a locked
// island was never normalized and a stacked member takes no space of its own, so neither describes what the pack did.
fn resolve_target(set: &IslandSet, settings: &PackSettings, densities: &[f32], excluded: &[bool], mode: u8) -> f32 {
    match mode {
        DENSITY_MEAN => {
            let measured: Vec<f32> = densities
                .iter()
                .enumerate()
                .filter(|&(index, &value)| value > 0.0 && !excluded[index])
                .map(|(_, &value)| value)
                .collect();

            if measured.is_empty() {
                return 0.0;
            }

            measured.iter().sum::<f32>() / measured.len() as f32
        }
        DENSITY_LARGEST => set
            .islands
            .iter()
            .zip(densities)
            .enumerate()
            .filter(|&(index, _)| !excluded[index])
            .max_by(|(_, (left, _)), (_, (right, _))| left.area_3d.total_cmp(&right.area_3d))
            .map_or(0.0, |(_, (_, &value))| value),
        _ => settings.density_target,
    }
}

// The multiplier per island that brings every island to the target density. Density scales
// linearly with the multiplier, so the factor is the target divided by the current density.
//
// An excluded island keeps a multiplier of 1.0: a pinned island cannot be rescaled without moving
// something the user placed, and a stacked member takes its scale from its representative.
//
// This only sets the islands' sizes relative to each other. The whole set
// is sized afterwards by the global factor that the scaling mode chooses.
pub fn island_scales(set: &IslandSet, settings: &PackSettings, excluded: &[bool]) -> (Vec<f32>, f32) {
    if !settings.normalize_density {
        return (vec![1.0; set.islands.len()], 0.0);
    }

    let densities = island_densities(set, settings);

    // Under Scale to Fit, the global search cancels an absolute target: a target k times larger gives
    // multipliers k times larger and a fitted factor k times smaller, for the same layout. Resolving against
    // the measured mean makes the reported target describe the pack, and not an input with no effect.
    let mode = if settings.scale_mode == SCALE_TO_FIT {
        DENSITY_MEAN
    } else {
        settings.density_mode
    };

    let target = resolve_target(set, settings, &densities, excluded, mode);

    // A target of zero leaves the layout as it is, and does not shrink every island to a point.
    if !target.is_finite() || target <= 0.0 {
        return (vec![1.0; set.islands.len()], target);
    }

    let scales = densities
        .iter()
        .enumerate()
        .map(|(index, &current)| {
            if current > 0.0 && !excluded[index] {
                target / current
            } else {
                1.0
            }
        })
        .collect();

    (scales, target)
}

// The density after the pack. The packed UVs need no measuring again: rotation, mirroring and
// translation all keep the UV area, so only the scale each island was placed at changed its density.
pub fn report(
    set: &IslandSet,
    settings: &PackSettings,
    scales: &[f32],
    global_scale: f32,
    target: f32,
    excluded: &[bool],
) -> DensityReport {
    let mut minimum = f32::INFINITY;
    let mut maximum = f32::NEG_INFINITY;
    let mut total = 0.0f64;
    let mut counted = 0usize;

    for (index, island) in set.islands.iter().enumerate() {
        let base = density(
            island.footprint_area,
            island.area_3d,
            settings.resolution_x,
            settings.resolution_y,
        );

        if base <= 0.0 || excluded[index] {
            continue;
        }

        let achieved = base * scales.get(index).copied().unwrap_or(1.0) * global_scale;
        minimum = minimum.min(achieved);
        maximum = maximum.max(achieved);
        total += achieved as f64;
        counted += 1;
    }

    if counted == 0 {
        return DensityReport::default();
    }

    DensityReport {
        minimum,
        maximum,
        mean: (total / counted as f64) as f32,
        target,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::input::DENSITY_TARGET;
    use crate::pack::island::extract;
    use crate::pack::test_support::{grid_of_quads, settings};

    #[test]
    fn a_unit_quad_filling_the_tile_is_one_texel_per_meter_per_axis() {
        assert!((density(1.0, 1.0, 512, 512) - 512.0).abs() < 1e-3);
        assert!((density(1.0, 4.0, 512, 512) - 256.0).abs() < 1e-3);

        // The same island on a non-square image of the same total area reads the same.
        assert!((density(1.0, 1.0, 1024, 256) - 512.0).abs() < 1e-3);
    }

    #[test]
    fn normalization_scales_every_island_onto_the_target() {
        // Two islands at different densities: a 0.1 UV quad and a 0.2 UV quad, both 1 m².
        let set = extract(&[grid_of_quads(2, 1, 0.1), grid_of_quads(1, 1, 0.2)], false);
        let mut options = settings(512, 512, 4);
        options.normalize_density = true;
        options.density_mode = DENSITY_TARGET;
        options.density_target = 64.0;

        let excluded = vec![false; set.islands.len()];
        let (scales, target) = island_scales(&set, &options, &excluded);

        assert!((target - 64.0).abs() < 1e-3);

        let achieved = report(&set, &options, &scales, 1.0, target, &excluded);

        assert!((achieved.minimum - 64.0).abs() < 1e-2, "{achieved:?}");
        assert!((achieved.maximum - 64.0).abs() < 1e-2, "{achieved:?}");
    }

    #[test]
    fn normalization_off_leaves_every_island_at_the_scale_it_arrived_with() {
        let set = extract(&[grid_of_quads(2, 2, 0.1)], false);
        let options = settings(512, 512, 4);
        let excluded = vec![false; set.islands.len()];
        let (scales, _) = island_scales(&set, &options, &excluded);

        assert!(scales.iter().all(|&scale| scale == 1.0));
    }

    #[test]
    fn an_excluded_island_keeps_its_scale_and_stays_out_of_the_report() {
        let set = extract(&[grid_of_quads(2, 1, 0.1), grid_of_quads(1, 1, 0.2)], false);
        let mut options = settings(512, 512, 4);
        options.normalize_density = true;
        options.density_mode = DENSITY_TARGET;
        options.density_target = 64.0;

        let mut excluded = vec![false; set.islands.len()];
        excluded[2] = true;

        let (scales, target) = island_scales(&set, &options, &excluded);

        assert_eq!(scales[2], 1.0);

        let achieved = report(&set, &options, &scales, 1.0, target, &excluded);

        assert!((achieved.minimum - 64.0).abs() < 1e-2, "{achieved:?}");
        assert!((achieved.maximum - 64.0).abs() < 1e-2, "{achieved:?}");
    }
}
