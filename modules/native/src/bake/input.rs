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

use std::f32::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::bake::bevel::Bevel;
use crate::bake::cage::Cage;
use crate::bake::compose;
use crate::bake::dilate::{DilationSettings, SeamFill};
use crate::bake::exposure::ExposureMode;
use crate::bake::maps::{AxisConvention, IdSource, MapKind, MapOptions, ResolveMode, Space};
use crate::bake::normal::NormalConvention;
use crate::bake::occlusion::OcclusionSettings;
use crate::bake::paint::PaintMap;
use crate::bake::select::{HitPolicy, HitSelection};
use crate::bake::shade;
use crate::geom::average;
use crate::geom::mesh;
use crate::image::MAXIMUM_RESOLUTION;
use crate::image::encode::{EIGHT_BIT, SIXTEEN_BIT};
use crate::math::affine::Affine;
use crate::math::vec2::Vec2;
use crate::math::vec3::Vec3;
use crate::raster::texel::RasterSettings;

pub const HIT_CLOSEST: u8 = 0;
pub const HIT_FRONT_FACING: u8 = 1;
pub const HIT_BEST_ALIGNED: u8 = 2;
pub const HIT_MATCH_ID: u8 = 3;

pub const AXIS_Z_UP: u8 = 0;
pub const AXIS_Y_UP: u8 = 1;

pub const SPACE_WORLD: u8 = 0;
pub const SPACE_OBJECT: u8 = 1;

pub const ID_SOURCE_SLOT: u8 = 0;
pub const ID_SOURCE_VIEWPORT: u8 = 1;

pub const EXPOSURE_CONTACT: u8 = 0;
pub const EXPOSURE_DISTANCE: u8 = 1;

// The exposure spread's default, and its smallest value, which keeps the contact count from dividing by zero.
pub const DEFAULT_EXPOSURE_SPREAD: f32 = 15.0 * PI / 180.0;
pub const MINIMUM_EXPOSURE_SPREAD: f32 = PI / 180.0;

// Where one channel of an output texture takes its value from. `NONE` leaves an
// output's alpha out of the file, so that it is not present with no meaning.
pub const SOURCE_NONE: u8 = 0;
pub const SOURCE_CONSTANT: u8 = 1;
pub const SOURCE_BUFFER: u8 = 2;

pub const SWIZZLE_RED: u8 = 0;
pub const SWIZZLE_GREEN: u8 = 1;
pub const SWIZZLE_BLUE: u8 = 2;
pub const SWIZZLE_ALPHA: u8 = 3;
pub const SWIZZLE_LUMINANCE: u8 = 4;

pub const MAXIMUM_SSAA: u32 = 8;

// Each texel traces all of its rays or bevel samples in one loop, inside one dispatch per
// tile, and a cancel is only read between tiles. A value far past these keeps one dispatch
// running for many seconds, and a driver can end a dispatch that long by resetting the device.
pub const MAXIMUM_OCCLUSION_RAYS: u32 = 4096;
pub const MAXIMUM_BEVEL_SAMPLES: u32 = 256;

// A shader bake cannot tile its supersampling as the raytraced path does: Cycles renders the whole
// supersampled image at once, and the buffer is read back through Python, so it is in memory twice.
pub const MAXIMUM_SHADE_SSAA: u32 = 4;

// Marshalled from Blender's loop triangles, so Blender does the triangulation,
// and the rasteriser can never disagree with the tangents about it.
//
// The corner-domain arrays are optional, because a high-poly is traced and not rasterised,
// and needs none of them. A mesh that has one indexes it directly on the hot path, so the
// lengths are checked here, and the bake does not check them again per texel.
//
// The inner mesh is behind an `Arc`, so passing it to a job costs a
// reference count and not a copy of a high-poly with millions of triangles.
#[pyclass(module = "_native", name = "BakeMesh", from_py_object)]
#[derive(Clone)]
pub struct BakeMeshInput {
    pub mesh: Arc<mesh::BakeMesh>,
}

// One low-poly and the high-poly meshes it is baked from. Each high-poly is marshalled as its own mesh, so
// the BVH cache keeps the structure of an unchanged high-poly if another high-poly in the group changes.
//
// The cage distances are per group although the painted map is per set: each group has its own
// region of the image, so white can mean a different distance in each group, which a set of parts at
// very different scales needs. The bevel is per group because it is a property of the high-poly and
// not a bake mode, and a group whose high-poly is already bevelled sets zero, which costs nothing.
//
// `isolate` removes this group from the set's hemisphere rays in both directions, so it gathers exactly
// as it would on its own. This is for a part that moves at run time: a door baked with the frame's
// shadow on it, and the door's shadow baked onto the frame, are both wrong once the door opens.
#[pyclass(module = "_native", name = "BakeGroup", from_py_object)]
#[derive(Clone)]
pub struct BakeGroupInput {
    pub low: BakeMeshInput,
    pub highs: Vec<BakeMeshInput>,
    // Where a black and a white texel of the set's cage map start this
    // group's rays, and how far past the low-poly surface the rays continue.
    pub cage_minimum: f32,
    pub cage_maximum: f32,
    pub cage_inward: f32,
    // The bevel that rounds this group's high-poly at the hit, in scene units. Zero is no bevel,
    // and is the only value that leaves the projection bit-identical to a build without a bevel.
    pub bevel_radius: f32,
    pub bevel_samples: u32,
    pub bevel_convex_only: bool,
    pub isolate: bool,
}

#[pymethods]
impl BakeGroupInput {
    #[new]
    #[pyo3(signature = (
        low,
        highs,
        cage_minimum = 0.0,
        cage_maximum = 0.1,
        cage_inward = 0.1,
        bevel_radius = 0.0,
        bevel_samples = 4,
        bevel_convex_only = false,
        isolate = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        low: BakeMeshInput,
        highs: Vec<BakeMeshInput>,
        cage_minimum: f32,
        cage_maximum: f32,
        cage_inward: f32,
        bevel_radius: f32,
        bevel_samples: u32,
        bevel_convex_only: bool,
        isolate: bool,
    ) -> PyResult<Self> {
        if highs.is_empty() {
            return Err(PyValueError::new_err("a bake group needs at least one high-poly mesh"));
        }

        let distances = [cage_minimum, cage_maximum, cage_inward];

        if distances
            .iter()
            .any(|distance| !distance.is_finite() || *distance < 0.0)
        {
            return Err(PyValueError::new_err("cage distances must be finite and not negative"));
        }

        if !bevel_radius.is_finite() || bevel_radius < 0.0 {
            return Err(PyValueError::new_err(
                "the bevel radius must be finite and not negative",
            ));
        }

        if bevel_samples > MAXIMUM_BEVEL_SAMPLES {
            return Err(PyValueError::new_err(format!(
                "bevel_samples must be at most {MAXIMUM_BEVEL_SAMPLES}"
            )));
        }

        Ok(BakeGroupInput {
            low,
            highs,
            cage_minimum,
            cage_maximum,
            cage_inward,
            bevel_radius,
            bevel_samples,
            bevel_convex_only,
            isolate,
        })
    }
}

impl BakeGroupInput {
    // The bevel belongs to the group alone, unlike the cage, whose painted map belongs to the
    // set. So this is a method here, and not another `BakeSettings` method that takes a group.
    pub fn bevel(&self) -> Bevel {
        Bevel {
            radius: self.bevel_radius,
            samples: self.bevel_samples,
            convex_only: self.bevel_convex_only,
        }
    }
}

pub(crate) fn triples(values: &[i32], name: &str) -> PyResult<Vec<[u32; 3]>> {
    if !values.len().is_multiple_of(3) {
        return Err(PyValueError::new_err(format!("{name} must be a flat array of triples")));
    }

    let mut output = Vec::with_capacity(values.len() / 3);

    for triple in values.as_chunks::<3>().0 {
        if triple.iter().any(|&value| value < 0) {
            return Err(PyValueError::new_err(format!("{name} contains a negative index")));
        }

        output.push([triple[0] as u32, triple[1] as u32, triple[2] as u32]);
    }

    Ok(output)
}

// The size is passed with the buffer, because a flat array cannot say which axis is which. A
// size that does not match is rejected here, so the map is never indexed wrongly per texel.
fn paint_map(values: Option<PyReadonlyArray1<f32>>, size: (u32, u32), name: &str) -> PyResult<Option<Arc<PaintMap>>> {
    let Some(values) = values else {
        return Ok(None);
    };

    let map = PaintMap::new(size.0, size.1, values.as_slice()?.to_vec())
        .ok_or_else(|| PyValueError::new_err(format!("{name} does not hold one value per texel of {size:?}")))?;

    Ok(Some(Arc::new(map)))
}

// A 3 by 4 row-major transform, or the identity for a bake with nothing to transform into. Python
// builds it from `matrix_world`, where numpy already has the inversion that the point transform needs.
fn affine(values: Option<PyReadonlyArray1<f32>>, name: &str) -> PyResult<Affine> {
    let Some(values) = values else {
        return Ok(Affine::IDENTITY);
    };

    let values = values.as_slice()?;

    if values.len() != 12 {
        return Err(PyValueError::new_err(format!(
            "{name} must hold twelve values, row-major"
        )));
    }

    let mut rows = [[0.0f32; 4]; 3];

    for (row, chunk) in values.as_chunks::<4>().0.iter().enumerate() {
        rows[row] = *chunk;
    }

    let transform = Affine { rows };

    if !transform.is_finite() {
        return Err(PyValueError::new_err(format!("{name} is not a usable transform")));
    }

    Ok(transform)
}

pub(crate) fn vectors(values: &[f32], name: &str) -> PyResult<Vec<Vec3>> {
    if !values.len().is_multiple_of(3) {
        return Err(PyValueError::new_err(format!("{name} must be a flat array of triples")));
    }

    Ok(values
        .as_chunks::<3>()
        .0
        .iter()
        .map(|xyz| Vec3::new(xyz[0], xyz[1], xyz[2]))
        .collect())
}

#[pymethods]
impl BakeMeshInput {
    #[new]
    #[pyo3(signature = (
        triangle_loops,
        triangle_vertices,
        triangle_polygons,
        vertex_positions,
        corner_normals,
        corner_uvs = None,
        corner_tangents = None,
        bitangent_signs = None,
        polygon_materials = None,
        attribute = None,
        attribute_corners = false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        triangle_loops: PyReadonlyArray1<i32>,
        triangle_vertices: PyReadonlyArray1<i32>,
        triangle_polygons: PyReadonlyArray1<i32>,
        vertex_positions: PyReadonlyArray1<f32>,
        corner_normals: PyReadonlyArray1<f32>,
        corner_uvs: Option<PyReadonlyArray1<f32>>,
        corner_tangents: Option<PyReadonlyArray1<f32>>,
        bitangent_signs: Option<PyReadonlyArray1<f32>>,
        polygon_materials: Option<PyReadonlyArray1<i32>>,
        attribute: Option<PyReadonlyArray1<f32>>,
        attribute_corners: bool,
    ) -> PyResult<Self> {
        let triangle_loops = triples(triangle_loops.as_slice()?, "triangle_loops")?;
        let triangle_vertices = triples(triangle_vertices.as_slice()?, "triangle_vertices")?;
        let polygons = triangle_polygons.as_slice()?;

        let positions = vectors(vertex_positions.as_slice()?, "vertex_positions")?;
        let normals = vectors(corner_normals.as_slice()?, "corner_normals")?;

        let uvs = match &corner_uvs {
            Some(array) => array.as_slice()?,
            None => &[],
        };
        let tangents = match &corner_tangents {
            Some(array) => array.as_slice()?,
            None => &[],
        };
        let signs = match &bitangent_signs {
            Some(array) => array.as_slice()?,
            None => &[],
        };
        let materials = match &polygon_materials {
            Some(array) => array.as_slice()?,
            None => &[],
        };
        let attribute = match &attribute {
            Some(array) => array.as_slice()?,
            None => &[],
        };

        if triangle_loops.len() != triangle_vertices.len() || triangle_loops.len() != polygons.len() {
            return Err(PyValueError::new_err(
                "triangle arrays must all describe the same triangle count",
            ));
        }

        let corner_count = normals.len();

        for triple in &triangle_loops {
            if triple.iter().any(|&index| index as usize >= corner_count) {
                return Err(PyValueError::new_err(
                    "triangle_loops references a corner outside corner_normals",
                ));
            }
        }

        for triple in &triangle_vertices {
            if triple.iter().any(|&index| index as usize >= positions.len()) {
                return Err(PyValueError::new_err(
                    "triangle_vertices references a vertex outside vertex_positions",
                ));
            }
        }

        if !uvs.is_empty() && uvs.len() != corner_count * 2 {
            return Err(PyValueError::new_err("corner_uvs must be one pair per corner"));
        }

        if !tangents.is_empty() && tangents.len() != corner_count * 3 {
            return Err(PyValueError::new_err("corner_tangents must be one triple per corner"));
        }

        if !signs.is_empty() && signs.len() != corner_count {
            return Err(PyValueError::new_err("bitangent_signs must be one entry per corner"));
        }

        // The transfer map indexes this directly on the hot path, so the
        // domain's element count is checked once here and not per hit.
        let attribute_elements = if attribute_corners {
            corner_count
        } else {
            positions.len()
        };

        if !attribute.is_empty() && attribute.len() != attribute_elements * 4 {
            return Err(PyValueError::new_err(
                "attribute must hold RGBA for every element of its domain",
            ));
        }

        let mut triangle_polygons = Vec::with_capacity(polygons.len());

        for &polygon in polygons {
            if polygon < 0 || (!materials.is_empty() && polygon as usize >= materials.len()) {
                return Err(PyValueError::new_err(
                    "triangle_polygons references a face outside polygon_materials",
                ));
            }

            triangle_polygons.push(polygon as u32);
        }

        // Rays are only cast from the low-poly, and only the low-poly has UVs, so
        // averaging the normals of a mesh without UVs would be work that nothing reads.
        let vertex_averaged_normals = if uvs.is_empty() {
            Vec::new()
        } else {
            average::averaged_normals(&positions, &triangle_vertices)
        };

        Ok(BakeMeshInput {
            mesh: Arc::new(mesh::BakeMesh {
                triangle_objects: Vec::new(),
                vertex_positions: positions,
                triangle_vertices,
                triangle_loops,
                triangle_polygons,
                corner_uvs: uvs
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| Vec2::new(pair[0], pair[1]))
                    .collect(),
                corner_normals: normals,
                vertex_averaged_normals,
                corner_tangents: vectors(tangents, "corner_tangents")?,
                bitangent_signs: signs.to_vec(),
                polygon_materials: materials.to_vec(),
                attribute: attribute.as_chunks::<4>().0.to_vec(),
                attribute_corners,
            }),
        })
    }

    #[getter]
    fn triangle_count(&self) -> usize {
        self.mesh.triangle_count()
    }

    #[getter]
    fn corner_count(&self) -> usize {
        self.mesh.corner_normals.len()
    }

    #[getter]
    fn vertex_count(&self) -> usize {
        self.mesh.vertex_positions.len()
    }
}

// Everything the whole bake set needs besides its groups. The cage
// distances are on `BakeGroup`, and the map they span is here.
//
// The two painted maps arrive as single-channel buffers at their own resolutions, one value per texel of an image
// the bake never resizes. They are behind an `Arc`, because every tile reads them and the job outlives this struct.
//
// There is no colour space setting, because each map's colour
// space is part of its own definition and not a user choice.
//
// `maps` and `map_paths` are in step, and one bake writes one image per requested map from a single trace.
#[pyclass(module = "_native", from_py_object)]
#[derive(Clone)]
pub struct BakeSettings {
    pub maps: Vec<MapKind>,
    pub map_paths: Vec<String>,
    pub resolution_x: u32,
    pub resolution_y: u32,
    pub ssaa: u32,
    pub cage_map: Option<Arc<PaintMap>>,
    // Geometry that casts shadows onto the set and produces no maps of its own, such as
    // a floor, a wall or a neighbouring asset. It is on the set and not on a group for
    // the same reason as the painted maps: one texture set has one scene around it.
    pub occluders: Vec<BakeMeshInput>,
    pub average_sources: bool,
    // There is no weight setting beside this, because a painted map replaces a weight and does not scale one.
    pub skew_map: Option<Arc<PaintMap>>,
    pub hit_policy: u8,
    pub max_hit_angle: f32,
    pub cull_backfaces: bool,
    // A hard limit on how far a ray may travel, separate from the cage. Zero is no limit. It exists for a perforated
    // mesh, where a cage large enough for the surface would let rays reach unrelated geometry through a hole.
    pub max_ray_distance: f32,
    pub flip_x: bool,
    pub flip_y: bool,
    pub flip_z: bool,
    pub axis: u8,
    pub normal_space: u8,
    pub position_space: u8,
    pub height_extent: Option<f32>,
    pub wireframe_thickness: f32,
    pub curvature_scale: Option<f32>,
    pub position_scale: Option<f32>,
    pub derivative_scale: f32,
    pub id_source: u8,
    pub material_colours: Vec<[f32; 3]>,
    pub object_from_world: Affine,
    pub object_normals_from_world: Affine,
    pub bent_tangent_space: bool,
    pub bent_hemisphere: bool,
    pub occlusion_rays: u32,
    pub occlusion_distance: f32,
    pub occlusion_cone: f32,
    pub occlusion_bias: f32,
    pub occlusion_cull_backfaces: bool,
    pub thickness_distance: f32,
    pub exposure_mode: u8,
    // Zero is 1% of the high-polys' size, as `exposure::automatic_falloff` measures it.
    pub exposure_falloff: f32,
    pub exposure_spread: f32,
    pub seam_dilation: bool,
    pub smooth_dilation: bool,
    pub bit_depth: u8,
    pub thread_count: usize,
}

#[pymethods]
impl BakeSettings {
    // The enum defaults are written as literals, because the signature
    // attribute is copied unchanged into `__text_signature__`.
    #[new]
    #[pyo3(signature = (
        resolution_x,
        resolution_y,
        maps,
        map_paths,
        ssaa = 1,
        cage_map = None,
        cage_map_size = (0, 0),
        occluders = vec![],
        average_sources = false,
        skew_map = None,
        skew_map_size = (0, 0),
        hit_policy = 1,
        max_hit_angle = None,
        cull_backfaces = false,
        max_ray_distance = 0.0,
        flip_x = false,
        flip_y = false,
        flip_z = false,
        axis = 0,
        normal_space = 1,
        position_space = 1,
        height_extent = None,
        wireframe_thickness = 0.01,
        curvature_scale = None,
        position_scale = None,
        derivative_scale = 1.0,
        id_source = 0,
        material_colours = None,
        object_from_world = None,
        object_normals_from_world = None,
        bent_tangent_space = true,
        bent_hemisphere = true,
        occlusion_rays = 64,
        occlusion_distance = 0.0,
        occlusion_cone = None,
        occlusion_bias = 0.001,
        occlusion_cull_backfaces = false,
        thickness_distance = 0.0,
        exposure_mode = 0,
        exposure_falloff = 0.0,
        exposure_spread = None,
        seam_dilation = true,
        smooth_dilation = false,
        bit_depth = 8,
        thread_count = 0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        resolution_x: u32,
        resolution_y: u32,
        maps: Vec<u8>,
        map_paths: Vec<String>,
        ssaa: u32,
        cage_map: Option<PyReadonlyArray1<f32>>,
        cage_map_size: (u32, u32),
        occluders: Vec<BakeMeshInput>,
        average_sources: bool,
        skew_map: Option<PyReadonlyArray1<f32>>,
        skew_map_size: (u32, u32),
        hit_policy: u8,
        max_hit_angle: Option<f32>,
        cull_backfaces: bool,
        max_ray_distance: f32,
        flip_x: bool,
        flip_y: bool,
        flip_z: bool,
        axis: u8,
        normal_space: u8,
        position_space: u8,
        height_extent: Option<f32>,
        wireframe_thickness: f32,
        curvature_scale: Option<f32>,
        position_scale: Option<f32>,
        derivative_scale: f32,
        id_source: u8,
        material_colours: Option<PyReadonlyArray1<f32>>,
        object_from_world: Option<PyReadonlyArray1<f32>>,
        object_normals_from_world: Option<PyReadonlyArray1<f32>>,
        bent_tangent_space: bool,
        bent_hemisphere: bool,
        occlusion_rays: u32,
        occlusion_distance: f32,
        occlusion_cone: Option<f32>,
        occlusion_bias: f32,
        occlusion_cull_backfaces: bool,
        thickness_distance: f32,
        exposure_mode: u8,
        exposure_falloff: f32,
        exposure_spread: Option<f32>,
        seam_dilation: bool,
        smooth_dilation: bool,
        bit_depth: u8,
        thread_count: usize,
    ) -> PyResult<Self> {
        if resolution_x == 0 || resolution_y == 0 {
            return Err(PyValueError::new_err("resolution must be at least 1 on both axes"));
        }

        if resolution_x > MAXIMUM_RESOLUTION || resolution_y > MAXIMUM_RESOLUTION {
            return Err(PyValueError::new_err("resolution is beyond any usable texture size"));
        }

        if ssaa == 0 || ssaa > MAXIMUM_SSAA {
            return Err(PyValueError::new_err(format!(
                "ssaa must be between 1 and {MAXIMUM_SSAA}"
            )));
        }

        if occlusion_rays > MAXIMUM_OCCLUSION_RAYS {
            return Err(PyValueError::new_err(format!(
                "occlusion_rays must be at most {MAXIMUM_OCCLUSION_RAYS}"
            )));
        }

        if exposure_mode > EXPOSURE_DISTANCE {
            return Err(PyValueError::new_err("unknown exposure_mode"));
        }

        if hit_policy > HIT_MATCH_ID {
            return Err(PyValueError::new_err("unknown hit_policy"));
        }

        if bit_depth != EIGHT_BIT && bit_depth != SIXTEEN_BIT {
            return Err(PyValueError::new_err("bit_depth must be 8 or 16"));
        }

        if maps.is_empty() {
            return Err(PyValueError::new_err("maps must name at least one map to bake"));
        }

        if maps.len() != map_paths.len() {
            return Err(PyValueError::new_err("maps and map_paths must run in step"));
        }

        if map_paths.iter().any(|path| path.is_empty()) {
            return Err(PyValueError::new_err("every map must name a file to write"));
        }

        let mut kinds = Vec::with_capacity(maps.len());

        for id in &maps {
            let kind = MapKind::from_id(*id).ok_or_else(|| PyValueError::new_err(format!("unknown map {id}")))?;

            kinds.push(kind);
        }

        // The range is symmetric around the low-poly surface, so a manual extent is the single
        // distance it reaches in each direction. Zero would give an image of flat grey.
        if let Some(extent) = height_extent
            && (!extent.is_finite() || extent <= 0.0)
        {
            return Err(PyValueError::new_err(
                "a locked height extent must be finite and above zero, or None to auto-fit",
            ));
        }

        if let Some(scale) = curvature_scale
            && (!scale.is_finite() || scale <= 0.0)
        {
            return Err(PyValueError::new_err(
                "a locked curvature scale must be finite and above zero, or None to auto-fit",
            ));
        }

        // The manual cube the position map is normalised to, in scene units. Zero would put
        // every axis at grey, and `None` takes the cube from the high-poly's own bounds.
        if let Some(scale) = position_scale
            && (!scale.is_finite() || scale <= 0.0)
        {
            return Err(PyValueError::new_err(
                "a locked position scale must be finite and above zero, or None to fit the high-poly",
            ));
        }

        let colours = match &material_colours {
            Some(array) => array.as_slice()?,
            None => &[],
        };

        if !colours.len().is_multiple_of(3) {
            return Err(PyValueError::new_err(
                "material_colours must be a flat array of triples",
            ));
        }

        Ok(BakeSettings {
            maps: kinds,
            map_paths,
            resolution_x,
            resolution_y,
            ssaa,
            cage_map: paint_map(cage_map, cage_map_size, "cage_map")?,
            occluders,
            average_sources,
            skew_map: paint_map(skew_map, skew_map_size, "skew_map")?,
            hit_policy,
            // No limit: every hit a ray can reach is less than a half turn in front of the surface the ray came from.
            max_hit_angle: max_hit_angle.unwrap_or(PI),
            cull_backfaces,
            max_ray_distance: max_ray_distance.max(0.0),
            flip_x,
            flip_y,
            flip_z,
            axis,
            normal_space,
            position_space,
            height_extent,
            wireframe_thickness: wireframe_thickness.max(0.0),
            curvature_scale,
            position_scale,
            derivative_scale: derivative_scale.max(0.0),
            id_source,
            material_colours: colours.as_chunks::<3>().0.to_vec(),
            object_from_world: affine(object_from_world, "object_from_world")?,
            object_normals_from_world: affine(object_normals_from_world, "object_normals_from_world")?,
            bent_tangent_space,
            bent_hemisphere,
            occlusion_rays: occlusion_rays.max(1),
            occlusion_distance: occlusion_distance.max(0.0),
            // `None` is the full hemisphere. It is set here and not in the
            // signature, because a signature attribute can only hold a literal.
            occlusion_cone: occlusion_cone.unwrap_or(FRAC_PI_2).clamp(0.0, FRAC_PI_2),
            occlusion_bias: occlusion_bias.max(0.0),
            occlusion_cull_backfaces,
            thickness_distance: thickness_distance.max(0.0),
            exposure_mode,
            exposure_falloff: exposure_falloff.max(0.0),
            // `None` is the default spread, for the same reason as `occlusion_cone`.
            exposure_spread: exposure_spread
                .unwrap_or(DEFAULT_EXPOSURE_SPREAD)
                .clamp(MINIMUM_EXPOSURE_SPREAD, FRAC_PI_2),
            seam_dilation,
            smooth_dilation,
            bit_depth,
            thread_count,
        })
    }
}

impl BakeSettings {
    pub fn selection(&self) -> HitSelection {
        HitSelection {
            policy: policy(self.hit_policy),
            max_angle: self.max_hit_angle,
            cull_backfaces: self.cull_backfaces,
        }
    }

    // `distance` and `thickness_distance` can still be zero here, which means the caller wants them derived
    // from the high-poly's own size. The bake fills them in, because only the bake has the mesh to measure.
    pub fn occlusion(&self) -> OcclusionSettings {
        OcclusionSettings {
            rays: self.occlusion_rays,
            distance: self.occlusion_distance,
            thickness_distance: self.thickness_distance,
            cone_cosine: self.occlusion_cone.cos(),
            bias: self.occlusion_bias,
            cull_backfaces: self.occlusion_cull_backfaces,
        }
    }

    pub fn map_options(&self) -> MapOptions {
        MapOptions {
            convention: self.convention(),
            axis: axis(self.axis),
            object_from_world: self.object_from_world,
            object_normals_from_world: self.object_normals_from_world,
            normal_space: space(self.normal_space),
            position_space: space(self.position_space),
            height_extent: self.height_extent,
            wireframe_thickness: self.wireframe_thickness,
            curvature_scale: self.curvature_scale,
            position_scale: self.position_scale,
            derivative_scale: self.derivative_scale,
            id_source: id_source(self.id_source),
            material_colours: self.material_colours.clone(),
            bent_tangent_space: self.bent_tangent_space,
            exposure_mode: exposure_mode(self.exposure_mode),
            exposure_falloff: self.exposure_falloff,
            exposure_spread: self.exposure_spread,
            // The bake fills these in, because only the bake has the high-poly to measure.
            ..MapOptions::default()
        }
    }

    pub fn raster(&self) -> RasterSettings {
        RasterSettings::new(self.resolution_x, self.resolution_y, self.ssaa)
    }

    pub fn convention(&self) -> NormalConvention {
        NormalConvention {
            flip_x: self.flip_x,
            flip_y: self.flip_y,
            flip_z: self.flip_z,
        }
    }

    // Two of the three stages depend on the map and not on the user. Only a tangent-space map
    // has a basis to express a seam-crossing texel against, and smoothing cannot run on a map
    // resolved by mode, where taking the mode exists to prevent blending two material colours.
    pub fn dilation(&self, kind: MapKind, options: &MapOptions) -> DilationSettings {
        DilationSettings {
            seam_aware: self.seam_dilation,
            push_pull: self.smooth_dilation && kind.resolve_mode() == ResolveMode::Mean,
            seam_fill: kind.seam_fill(options),
            convention: self.convention(),
        }
    }

    // The set's painted map between the group's own distances, or the uniform
    // maximum if no map was passed, which is what a neutral map would mean anyway.
    pub fn cage(&self, group: &BakeGroupInput) -> Cage {
        match &self.cage_map {
            Some(map) => Cage::painted(
                Arc::clone(map),
                group.cage_minimum,
                group.cage_maximum,
                group.cage_inward,
            ),
            None => Cage::uniform(group.cage_maximum, group.cage_inward),
        }
    }
}

fn policy(value: u8) -> HitPolicy {
    match value {
        HIT_CLOSEST => HitPolicy::Closest,
        HIT_BEST_ALIGNED => HitPolicy::BestAligned,
        HIT_MATCH_ID => HitPolicy::MatchId,
        _ => HitPolicy::FrontFacing,
    }
}

fn axis(value: u8) -> AxisConvention {
    match value {
        AXIS_Y_UP => AxisConvention::YUp,
        _ => AxisConvention::ZUp,
    }
}

fn space(value: u8) -> Space {
    match value {
        SPACE_WORLD => Space::World,
        _ => Space::Object,
    }
}

fn exposure_mode(value: u8) -> ExposureMode {
    match value {
        EXPOSURE_DISTANCE => ExposureMode::Distance,
        _ => ExposureMode::Contact,
    }
}

fn id_source(value: u8) -> IdSource {
    match value {
        ID_SOURCE_VIEWPORT => IdSource::Viewport,
        _ => IdSource::Slot,
    }
}

// Everything a shader bake needs after Cycles has shaded. It is not a mode of `BakeSettings` on purpose: a bake to
// the mesh itself has no high-poly, cage, skew or hit policy, so half of that struct would be unused on every call.
//
// It belongs to the whole shader bake and not to one image. A shader bake writes output textures and not one file per
// socket, so the path, the bit depth, the colour space and the seam behaviour are arguments to `OutputBake::write`.
#[pyclass(module = "_native", from_py_object)]
#[derive(Clone)]
pub struct ShadeSettings {
    pub resolution_x: u32,
    pub resolution_y: u32,
    pub ssaa: u32,
    pub flip_x: bool,
    pub flip_y: bool,
    pub flip_z: bool,
    pub seam_dilation: bool,
    pub smooth_dilation: bool,
    pub thread_count: usize,
}

#[pymethods]
impl ShadeSettings {
    #[new]
    #[pyo3(signature = (
        resolution_x,
        resolution_y,
        ssaa = 1,
        flip_x = false,
        flip_y = false,
        flip_z = false,
        seam_dilation = true,
        smooth_dilation = false,
        thread_count = 0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        resolution_x: u32,
        resolution_y: u32,
        ssaa: u32,
        flip_x: bool,
        flip_y: bool,
        flip_z: bool,
        seam_dilation: bool,
        smooth_dilation: bool,
        thread_count: usize,
    ) -> PyResult<Self> {
        if resolution_x == 0 || resolution_y == 0 {
            return Err(PyValueError::new_err("resolution must be at least 1 on both axes"));
        }

        if resolution_x > MAXIMUM_RESOLUTION || resolution_y > MAXIMUM_RESOLUTION {
            return Err(PyValueError::new_err("resolution is beyond any usable texture size"));
        }

        // Cycles renders the whole supersampled image at once and not tile by tile,
        // so the buffer exists twice: once in Blender, and once on its way here.
        if ssaa == 0 || ssaa > MAXIMUM_SHADE_SSAA {
            return Err(PyValueError::new_err(format!(
                "ssaa must be between 1 and {MAXIMUM_SHADE_SSAA} for a shader bake"
            )));
        }

        Ok(ShadeSettings {
            resolution_x,
            resolution_y,
            ssaa,
            flip_x,
            flip_y,
            flip_z,
            seam_dilation,
            smooth_dilation,
            thread_count,
        })
    }
}

impl ShadeSettings {
    pub fn shade(&self) -> shade::ShadeSettings {
        shade::ShadeSettings::new(self.raster())
    }

    pub fn raster(&self) -> RasterSettings {
        RasterSettings::new(self.resolution_x, self.resolution_y, self.ssaa)
    }

    pub fn convention(&self) -> NormalConvention {
        NormalConvention {
            flip_x: self.flip_x,
            flip_y: self.flip_y,
            flip_z: self.flip_z,
        }
    }

    // `rebase_seams` belongs to the output, not to the bake: a colour crossing a seam is copied,
    // and only an output holding vectors in a tangent basis has anything to express them against.
    //
    // The convention is always OpenGL, whatever the panel set, because the buffer Cycles returns
    // is always OpenGL. The flips are channel flips on the encoded result, and are applied after
    // the seam fill: flipping on decode and again on encode against a different basis is not the
    // same transform, and would change a fill that has nothing to do with the convention.
    pub fn dilation(&self, rebase_seams: bool) -> DilationSettings {
        DilationSettings {
            seam_aware: self.seam_dilation,
            push_pull: self.smooth_dilation,
            seam_fill: if rebase_seams { SeamFill::Rebase } else { SeamFill::Copy },
            convention: NormalConvention::OPEN_GL,
        }
    }
}

// One channel of an output texture, as the panel sets it up. `key` names a source
// the caller added to the bake, and is only read if `source` is `SOURCE_BUFFER`.
#[pyclass(module = "_native", from_py_object)]
#[derive(Clone)]
pub struct OutputChannel {
    pub source: u8,
    pub key: String,
    pub swizzle: u8,
    pub invert: bool,
    pub constant: f32,
}

#[pymethods]
impl OutputChannel {
    #[new]
    #[pyo3(signature = (source = 0, key = None, swizzle = 0, invert = false, constant = 0.0))]
    fn new(source: u8, key: Option<String>, swizzle: u8, invert: bool, constant: f32) -> PyResult<Self> {
        if source > SOURCE_BUFFER {
            return Err(PyValueError::new_err("unknown channel source"));
        }

        if swizzle > SWIZZLE_LUMINANCE {
            return Err(PyValueError::new_err("unknown channel swizzle"));
        }

        let key = key.unwrap_or_default();

        if source == SOURCE_BUFFER && key.is_empty() {
            return Err(PyValueError::new_err("a buffer channel must name the source it reads"));
        }

        Ok(OutputChannel {
            source,
            key,
            swizzle,
            invert,
            constant,
        })
    }
}

impl OutputChannel {
    pub fn channel(&self) -> compose::Channel {
        match self.source {
            SOURCE_CONSTANT => compose::Channel::Constant(self.constant),
            SOURCE_BUFFER => compose::Channel::Source {
                key: self.key.clone(),
                swizzle: swizzle(self.swizzle),
                invert: self.invert,
            },
            _ => compose::Channel::Unassigned,
        }
    }
}

fn swizzle(value: u8) -> compose::Swizzle {
    match value {
        SWIZZLE_GREEN => compose::Swizzle::Green,
        SWIZZLE_BLUE => compose::Swizzle::Blue,
        SWIZZLE_ALPHA => compose::Swizzle::Alpha,
        SWIZZLE_LUMINANCE => compose::Swizzle::Luminance,
        _ => compose::Swizzle::Red,
    }
}
