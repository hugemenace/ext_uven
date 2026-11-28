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

use crate::bake::dilate::SeamFill;
use crate::bake::exposure::ExposureMode;
use crate::bake::input::DEFAULT_EXPOSURE_SPREAD;
use crate::bake::normal::NormalConvention;
use crate::geom::mesh::BakeMesh;
use crate::image::encode::{ColourSpace, Layout};
use crate::math::aabb::Aabb3;
use crate::math::affine::Affine;
use crate::math::vec3::Vec3;

// The values Python passes for each map, which `lib/bake_maps.py` mirrors. They are integers and
// not strings, so the enum identifiers stay the UI's values and the numbers stay the marshalling's.
pub const MAP_NORMAL: u8 = 0;
pub const MAP_NORMAL_OBJECT: u8 = 1;
pub const MAP_POSITION: u8 = 2;
pub const MAP_HEIGHT: u8 = 3;
pub const MAP_MATERIAL_ID: u8 = 4;
pub const MAP_WIREFRAME: u8 = 5;
pub const MAP_AMBIENT_OCCLUSION: u8 = 6;
pub const MAP_THICKNESS: u8 = 7;
pub const MAP_BENT_NORMAL: u8 = 8;
pub const MAP_CURVATURE: u8 = 9;
pub const MAP_CONVEXITY: u8 = 10;
pub const MAP_CONCAVITY: u8 = 11;
pub const MAP_DERIVATIVE: u8 = 12;
pub const MAP_TRANSFER: u8 = 13;
pub const MAP_OBJECT_ID: u8 = 14;
pub const MAP_EXPOSURE: u8 = 15;
pub const MAP_RAY_OUTCOME: u8 = 16;

// The golden ratio conjugate. Stepping a hue by it spreads any number of materials
// around the wheel, and two adjacent slots never get neighbouring colours.
const GOLDEN_RATIO: f32 = 0.618_034;

const ID_SATURATION: f32 = 0.65;
const ID_VALUE: f32 = 0.95;

// A high-poly exactly on the low-poly surface gives the auto-fit no range
// to normalise to, so it uses this value and does not divide by zero.
const MINIMUM_HEIGHT_EXTENT: f32 = 1e-6;

// A high-poly as flat as the low-poly gives the auto-fit nothing to
// normalise to, so it uses this value and does not divide by zero.
const MINIMUM_CURVATURE_EXTENT: f32 = 1e-6;

// Where the auto-fit puts full white. It is a quantile and not the maximum, because
// a single pinched UV texel reads a very large curvature and would flatten the
// whole image. Letting the very top clip keeps a gradient in everything below it.
const CURVATURE_FIT_QUANTILE: f32 = 0.995;

// Every map the bake can produce, all from one pass over the low-poly's UV layout. Most maps
// read the hit the projection found. The occlusion maps cast a second set of rays from that
// hit, and the curvature maps are measured over a neighbourhood once the whole image exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapKind {
    NormalTangent,
    NormalObject,
    Position,
    Height,
    MaterialId,
    ObjectId,
    Wireframe,
    AmbientOcclusion,
    Thickness,
    BentNormal,
    Curvature,
    Convexity,
    Concavity,
    Derivative,
    Transfer,
    Exposure,
    RayOutcome,
}

// Averaging two material colours across a texel gives a third colour that belongs to
// neither, so a boundary resolved by the mean is blurred. `Mode` takes the value with
// the most coverage instead, which keeps the boundary where the geometry put it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolveMode {
    Mean,
    Mode,
}

// Blender is Z-up and the engines UVen targets are Y-up, so an object-space or world-space
// map must say which convention it uses. It applies to positions, object-space normals and
// bent normals alike, since all three are vectors in the same frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxisConvention {
    ZUp,
    YUp,
}

impl AxisConvention {
    pub fn apply(&self, vector: Vec3) -> Vec3 {
        match self {
            AxisConvention::ZUp => vector,
            AxisConvention::YUp => Vec3::new(vector.x, vector.z, -vector.y),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    World,
    Object,
}

// Where an ID map's colours come from. `Slot` is a generated hue and needs nothing marshalled. `Viewport`
// is each material's viewport display colour, so a baked ID map matches what the user sees in the viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdSource {
    Slot,
    Viewport,
}

// Everything the maps need besides the hit. The whole set shares one struct, because most of
// it is engine convention, which is a property of the bake's target and not of any single map.
#[derive(Clone, Debug)]
pub struct MapOptions {
    pub convention: NormalConvention,
    pub axis: AxisConvention,
    pub object_from_world: Affine,
    pub object_normals_from_world: Affine,
    pub normal_space: Space,
    pub position_space: Space,
    // `None` fits the extent to the range the bake found. `Some` is a
    // manual extent, which makes two bakes of the same asset comparable.
    pub height_extent: Option<f32>,
    pub wireframe_thickness: f32,
    // Curvature is measured in inverse scene units and a derivative is a slope, so both need a scale
    // to fit the range an image can hold. `None` fits it automatically, as `height_extent` does.
    pub curvature_scale: Option<f32>,
    pub derivative_scale: f32,
    pub id_source: IdSource,
    pub material_colours: Vec<[f32; 3]>,
    // A bent normal is usually wanted in tangent space, where it combines with the normal map in
    // one basis. If this is off, it uses `normal_space`, as the object-space normal map does.
    pub bent_tangent_space: bool,
    // The bake fills this in, not the caller: the high-poly's bounds in the space the position map is written in.
    pub position_bounds: Aabb3,
    // `None` takes the cube from those bounds. `Some` is a manual side
    // length, which makes two bakes of the same asset comparable.
    pub position_scale: Option<f32>,
    pub exposure_mode: ExposureMode,
    // The bake fills this in from the high-polys' bounds if the caller passed zero.
    pub exposure_falloff: f32,
    // The angle the contact count lets the object tip through, in radians.
    pub exposure_spread: f32,
    // The bake fills this in: the contact count at a box's corner, which the contact count is divided by.
    pub exposure_corner: f32,
}

impl Default for MapOptions {
    fn default() -> Self {
        MapOptions {
            convention: NormalConvention::OPEN_GL,
            axis: AxisConvention::ZUp,
            object_from_world: Affine::IDENTITY,
            object_normals_from_world: Affine::IDENTITY,
            normal_space: Space::Object,
            position_space: Space::Object,
            height_extent: None,
            wireframe_thickness: 0.01,
            curvature_scale: None,
            derivative_scale: 1.0,
            id_source: IdSource::Slot,
            material_colours: Vec::new(),
            bent_tangent_space: true,
            position_bounds: Aabb3::empty(),
            position_scale: None,
            exposure_mode: ExposureMode::Contact,
            exposure_falloff: 0.0,
            exposure_spread: DEFAULT_EXPOSURE_SPREAD,
            exposure_corner: 1.0,
        }
    }
}
impl MapKind {
    pub fn from_id(id: u8) -> Option<MapKind> {
        match id {
            MAP_NORMAL => Some(MapKind::NormalTangent),
            MAP_NORMAL_OBJECT => Some(MapKind::NormalObject),
            MAP_POSITION => Some(MapKind::Position),
            MAP_HEIGHT => Some(MapKind::Height),
            MAP_MATERIAL_ID => Some(MapKind::MaterialId),
            MAP_OBJECT_ID => Some(MapKind::ObjectId),
            MAP_WIREFRAME => Some(MapKind::Wireframe),
            MAP_AMBIENT_OCCLUSION => Some(MapKind::AmbientOcclusion),
            MAP_THICKNESS => Some(MapKind::Thickness),
            MAP_BENT_NORMAL => Some(MapKind::BentNormal),
            MAP_CURVATURE => Some(MapKind::Curvature),
            MAP_CONVEXITY => Some(MapKind::Convexity),
            MAP_CONCAVITY => Some(MapKind::Concavity),
            MAP_DERIVATIVE => Some(MapKind::Derivative),
            MAP_TRANSFER => Some(MapKind::Transfer),
            MAP_EXPOSURE => Some(MapKind::Exposure),
            MAP_RAY_OUTCOME => Some(MapKind::RayOutcome),
            _ => None,
        }
    }

    pub fn resolve_mode(&self) -> ResolveMode {
        match self {
            MapKind::MaterialId | MapKind::ObjectId => ResolveMode::Mode,
            _ => ResolveMode::Mean,
        }
    }

    // Only a tangent-space map has a basis for a texel copied across a seam to be expressed
    // against. Every other map is a colour or a world-space vector, and is copied unchanged.
    pub fn seam_fill(&self, options: &MapOptions) -> SeamFill {
        match self {
            // A slope is not a direction, so the rebase goes back through the
            // normal it came from before the destination's basis can apply to it.
            MapKind::Derivative => SeamFill::RebaseDerivative(options.derivative_scale),
            _ if self.is_tangent_space(options) => SeamFill::Rebase,
            _ => SeamFill::Copy,
        }
    }

    pub fn is_tangent_space(&self, options: &MapOptions) -> bool {
        match self {
            // The derivative is the tangent normal read as a slope, so it has the same basis.
            MapKind::NormalTangent | MapKind::Derivative => true,
            MapKind::BentNormal => options.bent_tangent_space,
            _ => false,
        }
    }

    // A property of the map, never a setting. Every map here is data and not colour.
    pub fn space(&self) -> ColourSpace {
        ColourSpace::Linear
    }

    // A map with one value per texel is written as grey and alpha, which is the same image
    // at half the size, since the resolve copies the scalar to red, green and blue anyway.
    pub fn layout(&self) -> Layout {
        match self {
            MapKind::Height
            | MapKind::Wireframe
            | MapKind::AmbientOcclusion
            | MapKind::Thickness
            | MapKind::Curvature
            | MapKind::Convexity
            | MapKind::Concavity
            | MapKind::Exposure => Layout::GreyAlpha,
            _ => Layout::Rgba,
        }
    }

    pub fn needs_tangents(&self, options: &MapOptions) -> bool {
        self.is_tangent_space(options)
    }

    pub fn needs_thickness(&self) -> bool {
        matches!(self, MapKind::Thickness)
    }

    // Curvature is measured over a neighbourhood and not at a texel, so an image-space
    // pass fills it once the whole image exists, and not a resolve per tile.
    pub fn needs_curvature(&self) -> bool {
        matches!(self, MapKind::Curvature | MapKind::Convexity | MapKind::Concavity)
    }

    // The maps that read which surface the ray hit and not its shape, so the projection must keep the
    // triangle, the barycentric and the object with the hit. The ray outcome map reads how the ray found it.
    pub fn needs_surface(&self) -> bool {
        matches!(
            self,
            MapKind::MaterialId | MapKind::ObjectId | MapKind::Transfer | MapKind::RayOutcome
        )
    }

    // The ray outcome map describes each texel's own rays, so it is not
    // dilated, to keep a filled texel from showing an outcome that no ray had.
    pub fn dilates(&self) -> bool {
        !matches!(self, MapKind::RayOutcome)
    }

    // The only map that reads a marshalled attribute, and so the
    // only one that needs the high-poly's attribute array uploaded.
    pub fn needs_attribute(&self) -> bool {
        matches!(self, MapKind::Transfer)
    }

    // Height is the only map whose values are not already in range when
    // the trace ends, because it is a signed distance in scene units.
    pub fn needs_normalising(&self) -> bool {
        matches!(self, MapKind::Height)
    }
}

// One material slot's colour. The viewport source uses the generated hue for a slot with no marshalled
// colour, so an object with fewer colours than slots still bakes separate regions and not a black image.
//
// The colours are built into a palette on the host and uploaded, and not computed per texel, since
// the resolve finds the winning slot, and turning that into a colour is then a table lookup.
pub fn id_colour(options: &MapOptions, slot: usize) -> [f32; 3] {
    if options.id_source == IdSource::Viewport
        && let Some(colour) = options.material_colours.get(slot)
    {
        return *colour;
    }

    hue_colour(slot)
}

// Stepping around the wheel by the golden ratio conjugate never puts
// two consecutive slots close together, however many there are.
pub fn hue_colour(slot: usize) -> [f32; 3] {
    let hue = (slot as f32 * GOLDEN_RATIO).fract();
    let sector = hue * 6.0;
    let index = sector.floor() as u32 % 6;
    let fraction = sector - sector.floor();

    let peak = ID_VALUE;
    let trough = ID_VALUE * (1.0 - ID_SATURATION);
    let rising = ID_VALUE * (1.0 - ID_SATURATION * (1.0 - fraction));
    let falling = ID_VALUE * (1.0 - ID_SATURATION * fraction);

    match index {
        0 => [peak, rising, trough],
        1 => [falling, peak, trough],
        2 => [trough, peak, rising],
        3 => [trough, falling, peak],
        4 => [rising, trough, peak],
        _ => [peak, trough, falling],
    }
}

// Where a curvature in inverse scene units is converted to a value an image can hold. The signed map keeps both
// directions around a mid-grey midpoint, and each split output keeps one direction and clamps the other to zero.
pub fn encode_curvature(kind: MapKind, curvature: f32, scale: f32) -> [f32; 3] {
    let scaled = curvature * scale;

    let value = match kind {
        MapKind::Convexity => scaled.clamp(0.0, 1.0),
        MapKind::Concavity => (-scaled).clamp(0.0, 1.0),
        _ => scaled.clamp(-1.0, 1.0) * 0.5 + 0.5,
    };

    [value, value, value]
}

// The image-wide part of the height map. The auto-fit measures how far the bake
// reached and reports it, so a later bake can use the same value and match.
//
// The midpoint is always mid-grey, which means the low-poly's own surface, so a height map can be read at a
// glance and not only with the range it was written with. That is also why there is one extent and not two ends:
// the range is symmetric around the surface by construction, and the encoding could not use a second number.
pub fn normalise_heights(pixels: &mut [f32], valid: &[bool], channels: usize, locked: Option<f32>) -> f32 {
    let extent = locked
        .unwrap_or_else(|| {
            let (minimum, maximum) = measure_heights(pixels, valid, channels);

            minimum.abs().max(maximum.abs())
        })
        .max(MINIMUM_HEIGHT_EXTENT);

    for (texel, covered) in valid.iter().enumerate() {
        let start = texel * channels;

        if !covered {
            continue;
        }

        let encoded = (pixels[start] / extent) * 0.5 + 0.5;

        for channel in 0..3 {
            pixels[start + channel] = encoded;
        }
    }

    extent
}

// The counterpart to the height range: the auto-fit measures how much curvature the bake found, and
// returns the scale that puts it at the edge of the image's range, so a later bake can use the same value.
//
// The measurement is in inverse scene units, so the scale is in scene units, and a
// small asset gets a small scale. The user could not reasonably guess a value instead.
pub fn fit_curvature_scale(measured: &[f32], valid: &[bool]) -> f32 {
    let mut magnitudes: Vec<f32> = measured
        .iter()
        .zip(valid)
        .filter(|(_, covered)| **covered)
        .map(|(curvature, _)| curvature.abs())
        .collect();

    if magnitudes.is_empty() {
        return 1.0 / MINIMUM_CURVATURE_EXTENT;
    }

    magnitudes.sort_unstable_by(f32::total_cmp);

    let rank = ((magnitudes.len() - 1) as f32 * CURVATURE_FIT_QUANTILE).round() as usize;
    let extent = magnitudes[rank].max(MINIMUM_CURVATURE_EXTENT);

    1.0 / extent
}

fn measure_heights(pixels: &[f32], valid: &[bool], channels: usize) -> (f32, f32) {
    let mut minimum = f32::INFINITY;
    let mut maximum = f32::NEG_INFINITY;

    for (texel, covered) in valid.iter().enumerate() {
        if *covered {
            minimum = minimum.min(pixels[texel * channels]);
            maximum = maximum.max(pixels[texel * channels]);
        }
    }

    if minimum > maximum {
        return (0.0, 0.0);
    }

    (minimum, maximum)
}

// The high-poly's bounds in the space the position map is written in. Each vertex is transformed,
// and not the corners of the world-space box, because transforming a box makes it larger.
pub fn position_bounds(high: &BakeMesh, options: &MapOptions) -> Aabb3 {
    if options.position_space == Space::World {
        return high.bounds();
    }

    let mut bounds = Aabb3::empty();

    for position in &high.vertex_positions {
        bounds.expand(options.object_from_world.point(*position));
    }

    bounds
}

// The largest of the three sizes, so a scene unit spans the same range
// in every channel, and the map can be inverted with one number.
pub fn position_scale(bounds: &Aabb3) -> f32 {
    let size = bounds.size();

    size.x.max(size.y).max(size.z)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Two triangles with two material slots, so an ID map has a boundary to
    // keep sharp, and far enough apart that a hit can be aimed at either.
    fn high_poly() -> BakeMesh {
        BakeMesh {
            vertex_positions: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(4.0, 0.0, 0.0),
                Vec3::new(0.0, 4.0, 0.0),
                Vec3::new(0.0, 0.0, 2.0),
                Vec3::new(4.0, 0.0, 2.0),
                Vec3::new(0.0, 4.0, 2.0),
            ],
            triangle_vertices: vec![[0, 1, 2], [3, 4, 5]],
            triangle_loops: vec![[0, 1, 2], [3, 4, 5]],
            triangle_polygons: vec![0, 1],
            corner_normals: vec![Vec3::new(0.0, 0.0, 1.0); 6],
            polygon_materials: vec![0, 1],
            ..Default::default()
        }
    }

    #[test]
    fn every_map_id_round_trips_to_its_kind() {
        for (id, kind) in [
            (MAP_NORMAL, MapKind::NormalTangent),
            (MAP_NORMAL_OBJECT, MapKind::NormalObject),
            (MAP_POSITION, MapKind::Position),
            (MAP_HEIGHT, MapKind::Height),
            (MAP_MATERIAL_ID, MapKind::MaterialId),
            (MAP_WIREFRAME, MapKind::Wireframe),
            (MAP_AMBIENT_OCCLUSION, MapKind::AmbientOcclusion),
            (MAP_THICKNESS, MapKind::Thickness),
            (MAP_BENT_NORMAL, MapKind::BentNormal),
            (MAP_EXPOSURE, MapKind::Exposure),
            (MAP_RAY_OUTCOME, MapKind::RayOutcome),
        ] {
            assert_eq!(MapKind::from_id(id), Some(kind));
        }

        assert_eq!(MapKind::from_id(200), None);
    }

    // The auto-fit centres on the low-poly surface and not on the middle of the range it
    // found, so mid-grey means level with the low-poly, whatever the map was fitted to.
    #[test]
    fn auto_fitting_a_height_map_puts_the_low_poly_surface_at_grey() {
        let mut pixels = vec![
            -0.5, -0.5, -0.5, 1.0, //
            0.0, 0.0, 0.0, 1.0, //
            0.25, 0.25, 0.25, 1.0, //
            9.0, 9.0, 9.0, 0.0,
        ];
        let valid = [true, true, true, false];
        let extent = normalise_heights(&mut pixels, &valid, 4, None);

        assert_eq!(extent, 0.5);
        assert!((pixels[0] - 0.0).abs() < 1e-6);
        assert!((pixels[4] - 0.5).abs() < 1e-6);
        assert!((pixels[8] - 0.75).abs() < 1e-6);

        // The invalid texel has no sample, so it is left for dilation to fill.
        assert_eq!(pixels[12], 9.0);
    }

    #[test]
    fn a_locked_height_extent_is_used_instead_of_the_measured_one() {
        let mut pixels = vec![0.25, 0.25, 0.25, 1.0];
        let extent = normalise_heights(&mut pixels, &[true], 4, Some(1.0));

        assert_eq!(extent, 1.0);
        assert!((pixels[0] - 0.625).abs() < 1e-6);
    }

    #[test]
    fn a_flat_height_field_normalises_to_grey_rather_than_to_a_nan() {
        let mut pixels = vec![0.0, 0.0, 0.0, 1.0];
        normalise_heights(&mut pixels, &[true], 4, None);

        assert!((pixels[0] - 0.5).abs() < 1e-6);
    }

    // Curvature is measured in inverse scene units, so the same asset modelled ten
    // times larger reads a tenth of the curvature, and must still encode identically.
    #[test]
    fn auto_fitting_curvature_reads_the_same_at_any_scene_scale() {
        let measured: Vec<f32> = (0..200).map(|texel| texel as f32 * 0.5).collect();
        let scaled: Vec<f32> = measured.iter().map(|curvature| curvature * 0.1).collect();
        let valid = vec![true; measured.len()];

        let scale = fit_curvature_scale(&measured, &valid);
        let scaled_scale = fit_curvature_scale(&scaled, &valid);

        for texel in 0..measured.len() {
            let one = encode_curvature(MapKind::Curvature, measured[texel], scale);
            let other = encode_curvature(MapKind::Curvature, scaled[texel], scaled_scale);

            assert!(
                (one[0] - other[0]).abs() < 1e-6,
                "texel {texel}: {} against {}",
                one[0],
                other[0]
            );
        }
    }

    // A few pinched texels with a very large curvature must not flatten everything else.
    #[test]
    fn auto_fitting_curvature_lets_the_extremes_clip() {
        let mut measured = vec![1.0f32; 1000];

        measured[0] = 10_000.0;
        measured[1] = 5_000.0;

        let valid = vec![true; measured.len()];
        let scale = fit_curvature_scale(&measured, &valid);

        assert!((scale - 1.0).abs() < 1e-6, "{scale}");
        assert_eq!(encode_curvature(MapKind::Curvature, measured[0], scale)[0], 1.0);
    }

    // An asset with no curvature has nothing to fit to, and must return a finite scale and not a division by zero.
    #[test]
    fn auto_fitting_a_flat_asset_does_not_produce_a_nan() {
        let scale = fit_curvature_scale(&[0.0, 0.0, 0.0], &[true, true, true]);

        assert!(scale.is_finite());
        assert!((encode_curvature(MapKind::Curvature, 0.0, scale)[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn auto_fitting_curvature_ignores_texels_with_no_surface() {
        let measured = [1.0, 500.0, 1.0, 1.0];
        let scale = fit_curvature_scale(&measured, &[true, false, true, true]);

        assert!((scale - 1.0).abs() < 1e-6, "{scale}");
    }

    // One scale for all three axes, so the high-poly's short axis
    // stays inside its channel and is not stretched to the ends of it.
    #[test]
    fn the_position_cube_is_the_high_polys_longest_axis() {
        let high = high_poly();
        let options = MapOptions {
            position_space: Space::World,
            ..Default::default()
        };
        let bounds = position_bounds(&high, &options);

        assert_eq!(position_scale(&bounds), 4.0);
    }

    // The ID maps are the reason the resolve has a mode.
    #[test]
    fn only_the_id_maps_resolve_by_mode() {
        assert_eq!(MapKind::MaterialId.resolve_mode(), ResolveMode::Mode);

        for kind in [
            MapKind::NormalTangent,
            MapKind::NormalObject,
            MapKind::Position,
            MapKind::Height,
            MapKind::Wireframe,
            MapKind::AmbientOcclusion,
            MapKind::Thickness,
            MapKind::BentNormal,
        ] {
            assert_eq!(kind.resolve_mode(), ResolveMode::Mean);
        }
    }

    // Only a tangent-space map has a basis to express a seam-crossing texel against,
    // and for the bent normal, that is a setting and not a property of the map.
    #[test]
    fn only_a_tangent_space_map_rebases_across_a_seam() {
        let mut options = MapOptions::default();

        assert_eq!(MapKind::NormalTangent.seam_fill(&options), SeamFill::Rebase);
        assert_eq!(MapKind::NormalObject.seam_fill(&options), SeamFill::Copy);
        assert_eq!(MapKind::Position.seam_fill(&options), SeamFill::Copy);
        assert_eq!(MapKind::BentNormal.seam_fill(&options), SeamFill::Rebase);

        options.bent_tangent_space = false;

        assert_eq!(MapKind::BentNormal.seam_fill(&options), SeamFill::Copy);
        assert!(!MapKind::BentNormal.needs_tangents(&options));
    }

    // The derivative is the tangent normal read as a slope, so it needs the same basis
    // as the normal, and a seam fill that goes back through the normal to use it.
    #[test]
    fn a_derivative_is_tangent_space_data() {
        let options = MapOptions {
            derivative_scale: 2.0,
            ..Default::default()
        };

        assert!(MapKind::Derivative.needs_tangents(&options));
        assert_eq!(MapKind::Derivative.seam_fill(&options), SeamFill::RebaseDerivative(2.0));
    }

    // Thickness has its own gather, turned inward, which no other map needs.
    #[test]
    fn only_thickness_asks_for_the_inward_gather() {
        assert!(MapKind::Thickness.needs_thickness());

        for kind in [
            MapKind::AmbientOcclusion,
            MapKind::BentNormal,
            MapKind::NormalTangent,
            MapKind::Position,
            MapKind::Height,
            MapKind::Wireframe,
        ] {
            assert!(!kind.needs_thickness());
        }
    }
}
