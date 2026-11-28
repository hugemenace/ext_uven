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

use std::sync::Arc;

use crate::bake::paint::PaintMap;
use crate::math::vec2::Vec2;

// How far the ray starts above the low-poly surface. The UI offers the painted map.
// `Uniform` is the fallback for a bake with no map, and is the maximum everywhere.
pub enum CageOffset {
    Uniform(f32),
    // The painted map, read at the texel and not at the vertex. It holds a weight between `minimum`
    // and `maximum`, not a distance. If the map scaled a single distance instead, a larger offset
    // for one bolt would need a larger distance, which would raise the offset everywhere else too.
    //
    // The two ends belong to the group and not the set, because the islands of every
    // group share one map, so white can mean a different distance in each group.
    Painted {
        map: Arc<PaintMap>,
        minimum: f32,
        maximum: f32,
    },
}

// A scalar distance field, and ray generation supplies the direction. The offset is along the direction the ray is then
// traced back along, because an offset in any other direction would move the ray off the surface point it samples.
//
// `inward` is how far past the low-poly surface the ray continues, so the traced length is the sum of the two.
pub struct Cage {
    pub offset: CageOffset,
    pub inward: f32,
}

impl Cage {
    pub fn uniform(outward: f32, inward: f32) -> Self {
        Cage {
            offset: CageOffset::Uniform(outward),
            inward,
        }
    }

    pub fn painted(map: Arc<PaintMap>, minimum: f32, maximum: f32, inward: f32) -> Self {
        Cage {
            offset: CageOffset::Painted { map, minimum, maximum },
            inward,
        }
    }

    // `uv` is the sample's own subtexel coordinate, which only the painted map reads.
    pub fn outward(&self, uv: Vec2) -> f32 {
        match &self.offset {
            CageOffset::Uniform(distance) => *distance,
            CageOffset::Painted { map, minimum, maximum } => minimum + (maximum - minimum) * map.sample(uv),
        }
    }

    // The two ends of the map's weight, which the projection pass interpolates between for each
    // sample. A uniform cage is a range whose ends are equal, so the shader has one path and no mode.
    pub fn range(&self) -> (f32, f32) {
        match &self.offset {
            CageOffset::Uniform(distance) => (*distance, *distance),
            CageOffset::Painted { minimum, maximum, .. } => (*minimum, *maximum),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_uniform_cage_is_the_same_everywhere() {
        let cage = Cage::uniform(0.05, 0.05);

        assert!((cage.outward(Vec2::ZERO) - 0.05).abs() < 1e-6);
        assert!((cage.outward(Vec2::new(0.3, 0.4)) - 0.05).abs() < 1e-6);
    }

    // The painted map is a weight between the two offsets, not a distance and not a scale on one.
    #[test]
    fn a_painted_cage_lerps_between_the_minimum_and_the_maximum() {
        let map = Arc::new(PaintMap::new(2, 1, vec![0.0, 1.0]).expect("map"));
        let cage = Cage::painted(map, 0.005, 0.02, 0.1);

        assert!((cage.outward(Vec2::new(0.25, 0.5)) - 0.005).abs() < 1e-6);
        assert!((cage.outward(Vec2::new(0.75, 0.5)) - 0.02).abs() < 1e-6);
        assert!((cage.outward(Vec2::new(0.5, 0.5)) - 0.0125).abs() < 1e-6);
    }

    // White is the map's neutral, so a white map is a uniform cage at exactly the maximum.
    #[test]
    fn a_neutral_cage_map_is_a_uniform_cage_at_the_maximum() {
        let unpainted = Arc::new(PaintMap::new(2, 1, vec![1.0, 1.0]).expect("map"));
        let cage = Cage::painted(unpainted, 0.005, 0.02, 0.1);

        assert!((cage.outward(Vec2::new(0.25, 0.5)) - 0.02).abs() < 1e-6);
        assert!((cage.outward(Vec2::new(0.75, 0.5)) - 0.02).abs() < 1e-6);
    }

    // This is why the shader needs no uniform branch: a cage with no map is a range whose
    // ends are equal, so the interpolation gives the same result whatever the map reads.
    #[test]
    fn a_uniform_cage_is_the_range_whose_ends_meet() {
        assert_eq!(Cage::uniform(0.05, 0.05).range(), (0.05, 0.05));

        let map = Arc::new(PaintMap::new(2, 1, vec![0.0, 1.0]).expect("map"));

        assert_eq!(Cage::painted(map, 0.005, 0.02, 0.1).range(), (0.005, 0.02));
    }
}
