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
// UVen: GPU UV packing and hardware ray-traced texture baking
// Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
// ~~~

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use ash::vk;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::bake::bevel::Bevel;
use crate::bake::cage::Cage;
use crate::bake::curvature::Guide;
use crate::bake::dilate;
use crate::bake::engine::Engine;
use crate::bake::exposure::{self, Hull};
use crate::bake::input::{
    BakeGroupInput, BakeMeshInput, BakeSettings, OutputChannel, SOURCE_NONE, ShadeSettings, triples, vectors,
};
use crate::bake::maps::{MapKind, MapOptions};
use crate::bake::occlusion::OcclusionSettings;
use crate::bake::scene::Residency;
use crate::bake::target::{BakeError, BakeImage, BakeStats, CHANNELS};
use crate::bake::{compose, curvature, engine, maps, schedule, shade};
use crate::geom::adjacency::{self, SeamEdge};
use crate::geom::average;
use crate::geom::mesh::BakeMesh;
use crate::gpu::alloc::Buffer;
use crate::gpu::device::Device;
use crate::gpu::vulkan::accel::Structure;
// Aliased because `bake::bevel` beside it holds the settings, and this module is the pass.
use crate::gpu::vulkan::bevel as bevel_pass;
use crate::gpu::vulkan::occlude::{self, Occlusions, Thicknesses};
use crate::gpu::vulkan::project::{
    self, HighAttributes, LowSurface, PaintSurfaces, Placement, Projection, RayCounts, RaySettings,
};
use crate::gpu::vulkan::raster::{self, RasterSample, UvTriangles, Visibility};
use crate::gpu::vulkan::resolve::{self, Accumulators, GuideTile, HullBuffers, Palettes, ResolvedTile};
use crate::image::dither::Dither;
use crate::image::encode::{ColourSpace, EIGHT_BIT, Layout, SIXTEEN_BIT, write_png};
use crate::math::aabb::Aabb3;
use crate::math::vec2::Vec2;
use crate::math::vec3::Vec3;
use crate::progress::Progress;
use crate::raster::conservative;
use crate::raster::texel::{RasterSettings, Tile};
use crate::threads::with_thread_count;
use crate::timing::{self, Counter, Phase};

// What the bake is doing, which the status bar names. While tracing, the step is the index of the
// group in the job's groups, and while writing, it is the index of the map in the settings' maps.
pub const STAGE_PREPARING: u32 = 0;
pub const STAGE_TRACING: u32 = 1;
pub const STAGE_CURVATURE: u32 = 2;
pub const STAGE_WRITING: u32 = 3;

fn error_code(error: BakeError) -> &'static str {
    match error {
        BakeError::Cancelled => "cancelled",
        BakeError::NoTriangles => "no_triangles",
        BakeError::NoUvs => "no_uvs",
        BakeError::NoTangents => "no_tangents",
        BakeError::NoMaps => "no_maps",
        BakeError::MissingSource => "missing_source",
        BakeError::WriteFailed => "write_failed",
        BakeError::OutOfMemory => "out_of_memory",
    }
}

// A failure is either a code that Python has a message for, or a message from the engine, on one channel.
// Python reports an unknown code unchanged, so a Vulkan failure reaches the user as it was written.
fn failure(error: BakeError) -> String {
    error_code(error).to_string()
}

struct BakeState {
    progress: Progress,
    result: Mutex<Option<Result<BakeOutcome, String>>>,
}

impl BakeState {
    fn new() -> Self {
        BakeState {
            progress: Progress::default(),
            result: Mutex::new(None),
        }
    }
}

// What survives the worker thread. The images do not: Rust writes them to
// disk and Python loads the files back, so no buffer crosses to Python.
//
// The counts are shared because the trace is: every map in the set came from one pass.
#[derive(Debug)]
pub struct BakeOutcome {
    pub resolution_x: u32,
    pub resolution_y: u32,
    pub output_paths: Vec<String>,
    pub stats: BakeStats,
    pub height_extent: Option<f32>,
    pub curvature_scale: Option<f32>,
    pub position_scale: Option<f32>,
}

// The outcome of a finished bake. `error` is `None` on success and one of the codes above
// otherwise, so a cage that does not reach its high-poly is a result and not an exception.
//
// The counts are the report after the bake: `misses` says the cage needs fixing, `overlaps` says
// the UVs are mirrored or stacked, and `triangles_outside` says an island was skipped because it
// is outside the tile. A recovered ray found the high-poly through one of the fallbacks and is a
// real sample. A miss found nothing and left a hole for dilation. `nearest` is between the two:
// a real surface point, but the closest one within the cage radius and not one a ray found.
//
// `output_paths` is in step with the `maps` the settings asked for. `height_extent`, `curvature_scale` and
// `position_scale` are the ranges an auto-fitted map was normalised to, each zero for a bake with no map of that kind.
#[pyclass(module = "_native")]
pub struct BakeResult {
    #[pyo3(get)]
    error: Option<String>,
    #[pyo3(get)]
    output_paths: Vec<String>,
    #[pyo3(get)]
    height_extent: f32,
    #[pyo3(get)]
    curvature_scale: f32,
    #[pyo3(get)]
    position_scale: f32,
    #[pyo3(get)]
    resolution_x: u32,
    #[pyo3(get)]
    resolution_y: u32,
    #[pyo3(get)]
    duration_ms: f64,
    #[pyo3(get)]
    valid_texels: usize,
    #[pyo3(get)]
    hits: usize,
    #[pyo3(get)]
    recovered: usize,
    #[pyo3(get)]
    nearest: usize,
    #[pyo3(get)]
    misses: usize,
    #[pyo3(get)]
    dilated_texels: usize,
    #[pyo3(get)]
    overlaps: u32,
    #[pyo3(get)]
    shared_texels: usize,
    #[pyo3(get)]
    triangles_outside: u32,
    #[pyo3(get)]
    triangles_degenerate: u32,
    // Where the time went, as (label, milliseconds, calls).
    #[pyo3(get)]
    timings: Vec<(String, f64, u64)>,
    #[pyo3(get)]
    counters: Vec<(String, u64)>,
}

// A bake runs for seconds to minutes, so the operator stays modal, and the GIL is released while the job runs.
#[pyclass(module = "_native")]
pub struct BakeJob {
    state: Arc<BakeState>,
    handle: Option<JoinHandle<()>>,
    inputs: Option<(Vec<BakeGroupInput>, BakeSettings)>,
    started_at: Option<Instant>,
}

#[pymethods]
impl BakeJob {
    #[new]
    fn new(groups: Vec<BakeGroupInput>, settings: BakeSettings) -> Self {
        BakeJob {
            state: Arc::new(BakeState::new()),
            handle: None,
            inputs: Some((groups, settings)),
            started_at: None,
        }
    }

    fn start(&mut self) -> PyResult<()> {
        let Some((groups, settings)) = self.inputs.take() else {
            return Err(PyRuntimeError::new_err("this job has already been started"));
        };

        let state = Arc::clone(&self.state);
        self.started_at = Some(Instant::now());
        self.handle = Some(std::thread::spawn(move || {
            let outcome = with_thread_count(settings.thread_count, || bake(&groups, &settings, &state.progress));

            if let Ok(mut slot) = state.result.lock() {
                *slot = Some(outcome);
            }
        }));

        Ok(())
    }

    // Tiles, not texels. The total is only set once the tile list exists, so
    // this reads (0, 0) while the acceleration structures are being built.
    fn progress(&self) -> (usize, usize) {
        (
            self.state.progress.done.load(Ordering::Relaxed),
            self.state.progress.total.load(Ordering::Relaxed),
        )
    }

    // `(stage, step)`, with the stage one of the `STAGE_` constants.
    fn stage(&self) -> (u32, u32) {
        self.state.progress.stage()
    }

    fn cancel(&self) {
        self.state.progress.cancelled.store(true, Ordering::Relaxed);
    }

    fn is_finished(&self) -> bool {
        self.handle.as_ref().is_some_and(|handle| handle.is_finished())
    }

    fn take_result(&mut self, py: Python<'_>) -> PyResult<BakeResult> {
        let Some(handle) = self.handle.take() else {
            return Err(PyRuntimeError::new_err("this job has no result to take"));
        };

        py.detach(|| handle.join())
            .map_err(|_| PyRuntimeError::new_err("the baking thread failed"))?;

        let duration_ms = self
            .started_at
            .map_or(0.0, |start| timing::milliseconds(start.elapsed()));
        let outcome = self
            .state
            .result
            .lock()
            .map_err(|_| PyRuntimeError::new_err("the baking thread failed"))?
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("the baking thread produced no result"))?;

        Ok(match outcome {
            Ok(outcome) => BakeResult::succeeded(
                outcome.output_paths,
                outcome.height_extent.unwrap_or(0.0),
                outcome.curvature_scale.unwrap_or(0.0),
                outcome.position_scale.unwrap_or(0.0),
                outcome.resolution_x,
                outcome.resolution_y,
                &outcome.stats,
                duration_ms,
            ),
            Err(code) => BakeResult::failed(&code, duration_ms),
        })
    }
}

#[pymethods]
impl BakeResult {
    // A shader channel writes one file, so this is its only path. A
    // raytraced bake writes a set, and this is the path of its first map.
    #[getter]
    fn output_path(&self) -> &str {
        self.output_paths.first().map(String::as_str).unwrap_or("")
    }
}

impl BakeResult {
    fn succeeded(
        output_paths: Vec<String>,
        height_extent: f32,
        curvature_scale: f32,
        position_scale: f32,
        resolution_x: u32,
        resolution_y: u32,
        stats: &BakeStats,
        duration_ms: f64,
    ) -> Self {
        BakeResult {
            error: None,
            output_paths,
            height_extent,
            curvature_scale,
            position_scale,
            resolution_x,
            resolution_y,
            duration_ms,
            valid_texels: stats.valid_texels,
            hits: stats.hits,
            recovered: stats.recovered,
            nearest: stats.nearest,
            misses: stats.misses,
            dilated_texels: stats.dilated_texels,
            overlaps: stats.overlaps,
            shared_texels: stats.shared_texels,
            triangles_outside: stats.survey.outside,
            triangles_degenerate: stats.survey.degenerate,
            timings: timing::phases(),
            counters: timing::counters(),
        }
    }

    fn failed(code: &str, duration_ms: f64) -> Self {
        BakeResult {
            error: Some(code.to_string()),
            output_paths: Vec::new(),
            height_extent: 0.0,
            curvature_scale: 0.0,
            position_scale: 0.0,
            resolution_x: 0,
            resolution_y: 0,
            duration_ms,
            valid_texels: 0,
            hits: 0,
            recovered: 0,
            nearest: 0,
            misses: 0,
            dilated_texels: 0,
            overlaps: 0,
            shared_texels: 0,
            triangles_outside: 0,
            triangles_degenerate: 0,
            // A cancelled or failed bake still measured whatever it reached, which is often
            // the useful part: a bake cancelled because it was slow has that in its profile.
            timings: timing::phases(),
            counters: timing::counters(),
        }
    }
}

// The averaged normals for the cage shell overlay. The viewport draws the shell the
// rays start from. Drawing it along Blender's own vertex normals would show a shell
// that splits at every hard edge, which the averaged normals exist to prevent.
#[pyfunction]
pub fn averaged_normals<'py>(
    py: Python<'py>,
    vertex_positions: PyReadonlyArray1<f32>,
    triangle_vertices: PyReadonlyArray1<i32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let positions = vectors(vertex_positions.as_slice()?, "vertex_positions")?;
    let triangles = triples(triangle_vertices.as_slice()?, "triangle_vertices")?;

    for triple in &triangles {
        if triple.iter().any(|&index| index as usize >= positions.len()) {
            return Err(PyValueError::new_err(
                "triangle_vertices references a vertex outside vertex_positions",
            ));
        }
    }

    let normals = py.detach(|| {
        average::averaged_normals(&positions, &triangles)
            .iter()
            .flat_map(|normal| [normal.x, normal.y, normal.z])
            .collect::<Vec<f32>>()
    });

    Ok(PyArray1::from_slice(py, &normals))
}

// One group's high-polys as a top-level structure over the bottom-level structures of each object, and the objects'
// keys. The bottom-level structures stay in the session's residency cache, so a later bake of an unchanged scene
// does not build them again. `keep` holds the keys of a structure the caller still traces, which no build may evict.
fn group_scene(
    device: &mut Device,
    residency: &mut Residency,
    highs: &[&BakeMesh],
    object_base: u32,
    keep: &[u64],
) -> Result<(Structure, Vec<u64>), String> {
    let mut keys = Vec::with_capacity(highs.len());

    {
        let _timed = timing::scope(Phase::BlasBuild);

        for high in highs {
            // This group's own structures as well, because the top-level structure below is built over all of them.
            let held: Vec<u64> = keep.iter().chain(&keys).copied().collect();

            keys.push(residency.structure(device, &high.vertex_positions, &high.triangle_vertices, &held)?);
        }
    }

    // The peak and not the sum: the cache holds what it holds, and
    // the global tier is what needs all of it resident at once.
    timing::count_peak(Counter::StructureBytes, residency.bytes());

    // The set's object numbering and not the group's, because an object ID map
    // reads it directly from `instanceCustomIndex`. Nothing else reads it: the
    // attribute lookup goes through the instance's slot in this structure instead.
    let indices: Vec<u32> = (0..keys.len() as u32).map(|index| object_base + index).collect();
    let _timed = timing::scope(Phase::TlasBuild);
    let scene = residency.top_level(device, &keys, &indices)?;

    Ok((scene, keys))
}

// One colour per slot in the table that Python numbered the materials against. It is sized
// to the larger of the colours the caller marshalled and the slots the high-polys use, so
// a slot with no colour still gets the generated hue and does not read past the end.
fn material_palette(inputs: &BakeInputs) -> Vec<[f32; 3]> {
    let mut slots = inputs.options.material_colours.len();

    for group in inputs.groups {
        for high in &group.highs {
            for material in &high.mesh.polygon_materials {
                slots = slots.max((*material).max(0) as usize + 1);
            }
        }
    }

    (0..slots).map(|slot| maps::id_colour(inputs.options, slot)).collect()
}

// One generated hue per source object across the whole set. The viewport source is not used
// on purpose: it holds a material's colour, and an object index must not index into it.
fn object_palette(inputs: &BakeInputs) -> Vec<[f32; 3]> {
    let objects: usize = inputs.groups.iter().map(|group| group.highs.len()).sum();

    (0..objects).map(maps::hue_colour).collect()
}

// The averaged normals are derived per marshalled object, so the weld that keeps the cast direction continuous
// across a hard edge stops at the object boundary. So a low-poly split into several objects along one
// continuous surface gets the gap between ray directions back at the join. Welding across the set closes it.
//
// Only the normals are shared. Each low-poly is still rasterised and traced against its own group's
// high-polys, so this changes only the direction each ray leaves the surface in, and not what it can hit.
fn welded_across_sources(lows: &[Arc<BakeMesh>]) -> Vec<Arc<BakeMesh>> {
    let positions: Vec<Vec3> = lows
        .iter()
        .flat_map(|low| low.vertex_positions.iter().copied())
        .collect();
    let mut triangles = Vec::new();
    let mut offset = 0u32;

    for low in lows {
        triangles.extend(
            low.triangle_vertices
                .iter()
                .map(|triangle| triangle.map(|vertex| vertex + offset)),
        );
        offset += low.vertex_positions.len() as u32;
    }

    let averaged = average::averaged_normals(&positions, &triangles);
    let mut start = 0usize;

    lows.iter()
        .map(|low| {
            let end = start + low.vertex_positions.len();
            let mut welded = (**low).clone();
            welded.vertex_averaged_normals = averaged[start..end].to_vec();
            start = end;

            Arc::new(welded)
        })
        .collect()
}

// A single low-poly has nothing to average across, so it keeps the marshalled mesh as it is, and needs no copy.
fn set_lows(lows: Vec<Arc<BakeMesh>>, average_sources: bool) -> Vec<Arc<BakeMesh>> {
    if !average_sources || lows.len() < 2 {
        return lows;
    }

    welded_across_sources(&lows)
}

// Everything a shader bake collects between Cycles shading a socket and the output textures being composed. Cycles
// shades one socket at a time, and the modal loop passes each one on as it finishes, but composition needs all of them
// at once. So the resolved buffers stay here, and do not go back to Python to be marshalled again for each output.
//
// Composition packs, dilates once, then encodes. Dilating each source separately would cost
// more and be wrong, since a constant channel has no validity mask of its own to dilate from.
#[pyclass(module = "_native")]
pub struct OutputBake {
    low: Arc<BakeMesh>,
    settings: ShadeSettings,
    sources: HashMap<String, compose::Source>,
    seams: Vec<SeamEdge>,
    uvs: Vec<Vec2>,
    // Every shaded socket shares these, so each socket assigns them and they are not summed.
    stats: BakeStats,
}

#[pymethods]
impl OutputBake {
    #[new]
    fn new(py: Python<'_>, low: BakeMeshInput, settings: ShadeSettings) -> Self {
        let mesh = Arc::clone(&low.mesh);
        let raster = settings.raster();

        // An unwrapped low-poly has nothing to fill across, and the seam search
        // would index UVs it does not have. `write` reports the missing UVs.
        let (seams, uvs) = py.detach(|| {
            if mesh.corner_uvs.is_empty() {
                return (Vec::new(), Vec::new());
            }

            (
                adjacency::seam_edges(
                    &mesh.vertex_positions,
                    &mesh.triangle_vertices,
                    &mesh.triangle_loops,
                    &mesh.corner_uvs,
                ),
                dilate::texel_space(&mesh.corner_uvs, &raster),
            )
        });

        OutputBake {
            low: mesh,
            settings,
            sources: HashMap::new(),
            seams,
            uvs,
            stats: BakeStats::default(),
        }
    }

    // A socket Cycles shaded, resolved onto the low-poly's layout through the same
    // coverage-weighted resolve as the raytraced maps. `shaded` is Blender's own supersampled RGBA
    // buffer of the image Cycles baked into, and its length is checked here and not per texel.
    fn add_socket(&mut self, py: Python<'_>, key: String, shaded: PyReadonlyArray1<f32>) -> PyResult<()> {
        let options = self.settings.shade();
        let buffer = shaded.as_slice()?;

        if buffer.len() != options.buffer_length() {
            return Err(PyValueError::new_err(format!(
                "shaded must hold RGBA for {} × {} subtexels",
                self.settings.resolution_x * self.settings.ssaa,
                self.settings.resolution_y * self.settings.ssaa,
            )));
        }

        let image = py
            .detach(|| self.run(|| shade::resolve(&self.low, buffer, &options)))
            .map_err(|error| PyValueError::new_err(error_code(error)))?;

        self.stats = image.stats;
        self.sources.insert(key, compose::Source::Shaded(image));

        Ok(())
    }

    // Nothing goes to Cycles and nothing is rasterised, but the source is still a
    // full-resolution image and not a single texel, because packing needs matching sizes.
    fn add_constant(&mut self, key: String, value: (f32, f32, f32)) {
        let image = shade::constant(
            self.settings.resolution_x,
            self.settings.resolution_y,
            [value.0, value.1, value.2],
        );

        self.sources.insert(key, compose::Source::Shaded(image));
    }

    // A finished image: a raytraced map loaded back, or an image the user chose. It has no validity mask
    // of its own, because it is already dilated, and it is resampled if it was baked at another size.
    fn add_sheet(&mut self, key: String, pixels: PyReadonlyArray1<f32>, width: u32, height: u32) -> PyResult<()> {
        let buffer = pixels.as_slice()?;

        if width == 0 || height == 0 || buffer.len() != (width * height) as usize * CHANNELS {
            return Err(PyValueError::new_err(format!(
                "{key} must hold RGBA for every texel of {width} × {height}"
            )));
        }

        self.sources.insert(
            key,
            compose::Source::Sheet {
                width,
                height,
                pixels: buffer.to_vec(),
            },
        );

        Ok(())
    }

    fn has_source(&self, key: &str) -> bool {
        self.sources.contains_key(key)
    }

    // One output texture: compose, dilate, encode. If nothing is assigned to alpha, the PNG has three channels.
    //
    // `normal_key` names the source that holds tangent-space vectors and not colours. It
    // decides both parts of the convention: the seam fill expresses those values against the
    // new basis instead of copying them, and the channel flips apply to the channels that read
    // the source. An output that does not use the source is only colours, and neither applies.
    #[pyo3(signature = (output_path, channels, bit_depth = 8, srgb = false, normal_key = None, dither = 0))]
    fn write(
        &self,
        py: Python<'_>,
        output_path: String,
        channels: Vec<OutputChannel>,
        bit_depth: u8,
        srgb: bool,
        normal_key: Option<String>,
        dither: u8,
    ) -> PyResult<BakeResult> {
        if channels.len() != CHANNELS {
            return Err(PyValueError::new_err(
                "an output texture needs one channel each for R, G, B and A",
            ));
        }

        if bit_depth != EIGHT_BIT && bit_depth != SIXTEEN_BIT {
            return Err(PyValueError::new_err("bit_depth must be 8 or 16"));
        }

        let Some(dither) = Dither::from_index(dither) else {
            return Err(PyValueError::new_err(
                "dither must be 0 (off), 1 (standard) or 2 (normal map)",
            ));
        };

        if output_path.is_empty() {
            return Err(PyValueError::new_err("output_path must name a file to write"));
        }

        let specs: [compose::Channel; CHANNELS] = std::array::from_fn(|index| channels[index].channel());
        let layout = if channels[3].source == SOURCE_NONE {
            Layout::Rgb
        } else {
            Layout::Rgba
        };
        let space = if srgb { ColourSpace::Srgb } else { ColourSpace::Linear };
        let normal_key = normal_key.unwrap_or_default();

        // An output texture is a separate piece of work, so it reports its own dilation and
        // encoding, and not what a raytraced bake left in the counters earlier in the session.
        timing::reset();

        let started_at = Instant::now();
        let outcome = py.detach(|| {
            self.run(|| self.compose_and_write(&specs, &output_path, bit_depth, space, layout, &normal_key, dither))
        });
        let duration_ms = timing::milliseconds(started_at.elapsed());

        Ok(match outcome {
            Ok(stats) => BakeResult::succeeded(
                vec![output_path],
                0.0,
                0.0,
                0.0,
                self.settings.resolution_x,
                self.settings.resolution_y,
                &stats,
                duration_ms,
            ),
            Err(error) => BakeResult::failed(error_code(error), duration_ms),
        })
    }

    #[getter]
    fn valid_texels(&self) -> usize {
        self.stats.valid_texels
    }

    // Subtexels inside the conservative coverage that Cycles did not shade, which dilation fills.
    #[getter]
    fn misses(&self) -> usize {
        self.stats.misses
    }

    #[getter]
    fn overlaps(&self) -> u32 {
        self.stats.overlaps
    }

    #[getter]
    fn skipped_triangles(&self) -> u32 {
        self.stats.survey.outside + self.stats.survey.degenerate
    }
}

impl OutputBake {
    fn compose_and_write(
        &self,
        specs: &[compose::Channel; CHANNELS],
        output_path: &str,
        bit_depth: u8,
        space: ColourSpace,
        layout: Layout,
        normal_key: &str,
        dither: Dither,
    ) -> Result<BakeStats, BakeError> {
        if self.low.triangle_count() == 0 {
            return Err(BakeError::NoTriangles);
        }

        if self.low.corner_uvs.is_empty() {
            return Err(BakeError::NoUvs);
        }

        let mut image = compose::compose(
            &self.sources,
            specs,
            self.settings.resolution_x,
            self.settings.resolution_y,
        )
        .ok_or(BakeError::MissingSource)?;

        let rebase_seams = !normal_key.is_empty()
            && specs
                .iter()
                .any(|channel| matches!(channel, compose::Channel::Source { key, .. } if key == normal_key));

        image.stats.dilated_texels = dilate::dilate(
            &mut image,
            &self.low,
            &self.seams,
            &self.uvs,
            &self.settings.dilation(rebase_seams),
        );

        compose::flip(&mut image, specs, normal_key, self.settings.convention());

        write_png(
            Path::new(output_path),
            image.width,
            image.height,
            &image.pixels,
            bit_depth,
            space,
            layout,
            dither,
        )
        .map_err(|_| BakeError::WriteFailed)?;

        Ok(image.stats)
    }

    fn run<T>(&self, work: impl FnOnce() -> T + Send) -> T
    where
        T: Send,
    {
        with_thread_count(self.settings.thread_count, work)
    }
}

// Frees every structure in the residency cache, and returns how many it freed. The structures are keyed by
// mesh contents, so clearing only frees memory. The name says BVH because the Python side uses that name.
#[pyfunction]
pub fn clear_bvh_cache() -> usize {
    engine::clear()
}

#[pyfunction]
pub fn bvh_cache_size() -> usize {
    engine::resident()
}

#[pyfunction]
pub fn bvh_cache_usage() -> Option<(usize, u64)> {
    engine::usage()
}

// The raytraced bake: two loops and an ownership rule. Everything per bake is uploaded once. Everything per
// tile is allocated, resolved and freed inside the loop, because a full-resolution float target per map would
// take gigabytes of video memory across a large set, where a tile's buffers take tens of megabytes on the host.
//
// Dilation, range normalisation and encoding all run afterwards on the host, over the assembled buffers.
pub fn bake(groups: &[BakeGroupInput], settings: &BakeSettings, progress: &Progress) -> Result<BakeOutcome, String> {
    timing::reset();

    if settings.maps.is_empty() {
        return Err(failure(BakeError::NoMaps));
    }

    if groups.is_empty() {
        return Err(failure(BakeError::NoTriangles));
    }

    // The two lists are in step when they reach Python, which pairs each written file with
    // its map by index, so a shorter list would write fewer files than `output_paths` lists.
    if settings.map_paths.len() != settings.maps.len() {
        return Err("every map in the set needs an output path".into());
    }

    let grid = settings.raster();
    let mut options = settings.map_options();
    let lows = set_lows(
        groups.iter().map(|group| Arc::clone(&group.low.mesh)).collect(),
        settings.average_sources,
    );
    let tangents = settings.maps.iter().any(|kind| kind.needs_tangents(&options));
    let mut stats = BakeStats::default();

    for low in &lows {
        if low.triangle_count() == 0 {
            return Err(failure(BakeError::NoTriangles));
        }

        if low.corner_uvs.is_empty() {
            return Err(failure(BakeError::NoUvs));
        }

        if tangents && low.corner_tangents.is_empty() {
            return Err(failure(BakeError::NoTangents));
        }

        stats
            .survey
            .merge(&conservative::survey(&low.corner_uvs, &low.triangle_loops, &grid));
    }

    if groups
        .iter()
        .any(|group| group.highs.iter().all(|high| high.mesh.triangle_count() == 0))
    {
        return Err(failure(BakeError::NoTriangles));
    }

    // The cube the position map is normalised to, over every high-poly in the set:
    // one texture set has one frame, so a group cannot have a cube of its own. It is
    // only measured if the map is requested, because it reads every high-poly vertex.
    if settings.maps.contains(&MapKind::Position) {
        let mut bounds = Aabb3::empty();

        for group in groups {
            for high in &group.highs {
                bounds.merge(&maps::position_bounds(&high.mesh, &options));
            }
        }

        options.position_bounds = bounds;
    }

    // One falloff for the whole set, so a depth reads the same in an isolated group as in the rest of the set.
    let wants_exposure = settings.maps.contains(&MapKind::Exposure);

    if wants_exposure {
        let mut bounds = Aabb3::empty();

        for group in groups {
            for high in &group.highs {
                bounds.merge(&high.mesh.bounds());
            }
        }

        if options.exposure_falloff <= 0.0 {
            options.exposure_falloff = exposure::automatic_falloff(&bounds);
        }

        options.exposure_corner = exposure::corner_contact(options.exposure_spread);
    }

    let wants_bent = settings.maps.contains(&MapKind::BentNormal);
    let wants_occlusion = settings.maps.contains(&MapKind::AmbientOcclusion);
    // The bent normal is the mean direction over the whole cosine hemisphere, which is the distribution an engine
    // assumes it was baked with, so it ignores a narrowed cone. If nothing else reads the gather, the cone is
    // widened. If an occlusion map shares the gather, the two cannot agree, so the bent normal takes a second set
    // of rays. A full hemisphere has a cone cosine of zero, so any value above zero is a narrowed cone.
    let widen = settings.bent_hemisphere && settings.occlusion().cone_cosine > 0.0;
    let tiles = schedule::tiles(grid.width, grid.height);
    let inputs = BakeInputs {
        groups,
        lows: &lows,
        settings,
        options: &options,
        grid,
        reached: lows
            .iter()
            .map(|low| schedule::reached(&tiles, &low.corner_uvs, &low.triangle_loops, &grid))
            .collect(),
        // Resolved per group below, because a distance of zero is derived from the
        // group's own high-polys. The same applies to the two settings beside it.
        occlusion: (wants_occlusion || wants_bent).then(|| {
            let mut resolved = settings.occlusion();

            if wants_bent && !wants_occlusion && widen {
                resolved.cone_cosine = 0.0;
            }

            resolved
        }),
        bent: (wants_bent && wants_occlusion && widen).then(|| OcclusionSettings {
            cone_cosine: 0.0,
            ..settings.occlusion()
        }),
        thickness: settings
            .maps
            .iter()
            .any(|kind| kind.needs_thickness())
            .then(|| settings.occlusion()),
        surfaces: settings.maps.iter().any(|kind| kind.needs_surface()),
        // The hull of every high-poly in groups that are not isolated. An isolated group builds its own.
        hull: wants_exposure.then(|| {
            let highs: Vec<&BakeMesh> = groups
                .iter()
                .filter(|group| !group.isolate)
                .flat_map(|group| group.highs.iter().map(|high| high.mesh.as_ref()))
                .collect();

            Hull::of(&highs)
        }),
    };

    progress.set_total(inputs.reached.iter().map(Vec::len).sum());
    progress.set_done(0);

    let mut images: Vec<BakeImage> = settings.maps.iter().map(|_| blank(&grid)).collect();
    let mut sheets = Sheets {
        images: &mut images,
        field: settings
            .maps
            .iter()
            .any(|kind| kind.needs_curvature())
            .then(|| Field::new(&grid)),
    };

    engine::with_engine(|engine| {
        // A note left by an earlier bake or a pack would make this bake's other failures read as a full card.
        engine.device.take_out_of_memory();

        let traced = trace_set(engine, &inputs, &mut sheets, &mut stats, progress);

        // A full card gets a code that Python has advice for, and the message is printed, because it names the
        // buffer that did not fit, which the advice cannot. Any other failure is reported as it was written.
        traced.map_err(|message| match engine.device.take_out_of_memory() {
            true => {
                eprintln!("uven: {message}");

                failure(BakeError::OutOfMemory)
            }
            false => message,
        })
    })?;

    let field = sheets.field;

    // This runs before `valid_texels` is counted, because the curvature maps mark their texels
    // here and not in a tile, and the count below would read zero for a set with no other maps.
    if let Some(field) = &field {
        progress.set_stage(STAGE_CURVATURE, 0);
        measure_curvature(&mut images, &inputs, field, &mut stats);
    }

    // Counted before dilation, which marks what it fills as valid. This counts the
    // texels a ray resolved, and every map in the set resolved the same texels.
    stats.valid_texels = images[0].valid.iter().filter(|valid| **valid).count();

    write_set(&mut images, &inputs, &mut stats, progress)?;

    Ok(BakeOutcome {
        resolution_x: grid.width,
        resolution_y: grid.height,
        output_paths: settings.map_paths.clone(),
        height_extent: stats.height_extent,
        curvature_scale: stats.curvature_scale,
        position_scale: stats.position_scale,
        stats,
    })
}

// Everything the tile loops read and nothing they write, so the functions below take one borrow.
struct BakeInputs<'a> {
    groups: &'a [BakeGroupInput],
    lows: &'a [Arc<BakeMesh>],
    settings: &'a BakeSettings,
    options: &'a MapOptions,
    grid: RasterSettings,
    // The tiles each group's low-poly reaches, in step with `lows`.
    reached: Vec<Vec<Tile>>,
    // `None` for a set that needs no gather, so a bake without one skips the pass. `distance` can still be zero here.
    occlusion: Option<OcclusionSettings>,
    // A second outward gather, only if the bent normal and an occlusion map cannot share one.
    bent: Option<OcclusionSettings>,
    // The inward gather. `thickness_distance` can still be zero here, as `distance` can.
    thickness: Option<OcclusionSettings>,
    // Whether a transfer map is in the set, and so whether the projection keeps the hit surface with every result.
    surfaces: bool,
    // `None` for a set with no exposure map.
    hull: Option<Hull>,
}

// What the tile loops write: one entry in `images` for each map the set asked for, and the curvature
// field if a curvature map is among them. The field is not an image and is not per map, because the
// three curvature maps are three encodings of one measurement, taken once the whole image exists.
struct Sheets<'a> {
    images: &'a mut [BakeImage],
    field: Option<Field>,
}

// The curvature field, at full resolution on the host. It takes tens of bytes per texel
// on top of every image, so it is only kept for a bake that asked for a curvature map.
struct Field {
    guides: Vec<Guide>,
    valid: Vec<bool>,
    // The texels an island covers entirely, which are the texels the measurement may differentiate from and against.
    whole: Vec<bool>,
}

impl Field {
    fn new(grid: &RasterSettings) -> Field {
        let texels = (grid.width * grid.height) as usize;

        Field {
            guides: vec![Guide::default(); texels],
            valid: vec![false; texels],
            whole: vec![false; texels],
        }
    }
}

// One group's structures, as the passes take them. `occluders` is the tier
// this group gathers against, which is not the structure it projects against.
struct Pass<'a> {
    scene: &'a Structure,
    occluders: &'a Structure,
    low: &'a BakeMesh,
    highs: &'a [&'a BakeMesh],
    // The instances of `scene`, in its order, which the high-polys' shading attributes are uploaded in.
    placements: &'a [Placement],
    // The tiles this group's low-poly reaches. The others have nothing of this group's to trace.
    tiles: &'a [Tile],
    // Which UV chart each of this group's low-poly triangles belongs to, numbered across the whole set
    // and not within the group. One image holds every group's islands, so two groups whose islands are
    // side by side must not share a chart ID, or the curvature pass would differentiate across the join.
    charts: &'a [u32],
    occlusion: Option<OcclusionSettings>,
    bent: Option<OcclusionSettings>,
    thickness: Option<OcclusionSettings>,
    // The set's painted map between this group's own distances. The map is uploaded once for
    // the whole bake, and only the two distances that black and white mean are per group.
    cage: Cage,
    // Per group for the same reason as the cage: one radius for a set with a panel and a bolt is right for neither.
    bevel: Bevel,
    painted: &'a PaintSurfaces,
    palettes: &'a Palettes,
    // Whether a transfer map is in the set, and so whether the group's
    // high-polys upload their marshalled attribute beside their normals.
    attributes: bool,
    // The hull this group's exposure is measured against: the set's, or the group's own if the group is isolated.
    hull: Option<&'a Hull>,
}

// What one group uploads once and all of its tiles read. It is freed with `free`
// and never dropped, like every other struct in the engine that holds buffers.
struct Uploads {
    uv: UvTriangles,
    // The group's UV chart per low-poly triangle, in the set's numbering. Only the guide resolve reads it, and only
    // a curvature bake has a guide. But it is one integer per low-poly triangle, from an edge map the seam-aware
    // dilation builds anyway, so taking it every time is cheaper than a buffer that is sometimes missing.
    charts: Buffer,
    surface: LowSurface,
    attributes: HighAttributes,
    // Hit and miss counters, per group because a group is the widest scope the
    // shader's counter covers. They are read back once the group's tiles are done.
    counts: RayCounts,
    hull: Option<HullBuffers>,
}

impl Uploads {
    fn open(device: &mut Device, inputs: &BakeInputs, pass: &Pass) -> Result<Uploads, String> {
        let _timed = timing::scope(Phase::Upload);
        let uv = raster::upload(device, &pass.low.corner_uvs, &pass.low.triangle_loops, &inputs.grid)?;
        let charts = device.upload(
            "guide-charts",
            bytemuck::cast_slice(pass.charts),
            vk::BufferUsageFlags::STORAGE_BUFFER,
        );
        let charts = match charts {
            Ok(charts) => charts,
            Err(error) => {
                uv.free(device);

                return Err(error);
            }
        };
        let surface = match project::upload_low(device, pass.low) {
            Ok(surface) => surface,
            Err(error) => {
                device.free(charts);
                uv.free(device);

                return Err(error);
            }
        };
        let attributes = match project::upload_high(device, pass.highs, pass.placements, pass.attributes) {
            Ok(attributes) => attributes,
            Err(error) => {
                surface.free(device);
                device.free(charts);
                uv.free(device);

                return Err(error);
            }
        };
        let counts = match RayCounts::open(device) {
            Ok(counts) => counts,
            Err(error) => {
                attributes.free(device);
                surface.free(device);
                device.free(charts);
                uv.free(device);

                return Err(error);
            }
        };

        let hull = match pass.hull.map(|hull| HullBuffers::open(device, hull)).transpose() {
            Ok(hull) => hull,
            Err(error) => {
                counts.free(device);
                attributes.free(device);
                surface.free(device);
                device.free(charts);
                uv.free(device);

                return Err(error);
            }
        };

        Ok(Uploads {
            uv,
            charts,
            surface,
            attributes,
            counts,
            hull,
        })
    }

    fn free(self, device: &mut Device) {
        if let Some(hull) = self.hull {
            hull.free(device);
        }

        self.counts.free(device);
        self.attributes.free(device);
        self.surface.free(device);
        device.free(self.charts);
        self.uv.free(device);
    }
}

// The global occluder tier, then every group against it. The tier is built and
// destroyed once per bake, which is the only reason this is a separate function.
fn trace_set(
    engine: &mut Engine<'_>,
    inputs: &BakeInputs,
    sheets: &mut Sheets,
    stats: &mut BakeStats,
    progress: &Progress,
) -> Result<(), String> {
    // Every occluder that the set's hemisphere rays can hit. An isolated group is left out
    // of the tier in both directions, so it gathers against its own high-polys instead.
    let mut shared: Vec<&BakeMesh> = inputs
        .groups
        .iter()
        .filter(|group| !group.isolate)
        .flat_map(|group| group.highs.iter().map(|high| high.mesh.as_ref()))
        .collect();

    // The set's own occluders, which are not any group's high-poly. They are only added to a tier that
    // will exist: if every group is isolated, a tier built only from occluders would never be read.
    if !shared.is_empty() {
        shared.extend(inputs.settings.occluders.iter().map(|occluder| occluder.mesh.as_ref()));
    }

    let (global, global_keys) = match (inputs.occlusion.is_some() || inputs.thickness.is_some()) && !shared.is_empty() {
        true => {
            let (global, keys) = group_scene(engine.device, engine.residency, &shared, 0, &[])?;

            (Some(global), keys)
        }
        false => (None, Vec::new()),
    };

    // Both painted maps, once for the whole bake: one bake set has one UV layout, and so one of each map.
    let painted = {
        let _timed = timing::scope(Phase::Upload);

        PaintSurfaces::open(
            engine.device,
            inputs.settings.cage_map.as_deref(),
            inputs.settings.skew_map.as_deref(),
        )
    };
    let painted = match painted {
        Ok(painted) => painted,
        Err(error) => {
            if let Some(global) = global {
                global.destroy(engine.device);
            }

            return Err(error);
        }
    };

    // The set's ID colours, once for the whole bake for the same reason. With each group's
    // own numbering, two groups would give the same colour to two different things.
    let palettes = Palettes::open(engine.device, &material_palette(inputs), &object_palette(inputs));
    let palettes = match palettes {
        Ok(palettes) => palettes,
        Err(error) => {
            painted.free(engine.device);

            if let Some(global) = global {
                global.destroy(engine.device);
            }

            return Err(error);
        }
    };

    let traced = trace_groups(
        engine,
        inputs,
        global.as_ref(),
        &global_keys,
        &painted,
        &palettes,
        sheets,
        stats,
        progress,
    );

    palettes.free(engine.device);
    painted.free(engine.device);

    if let Some(global) = global {
        global.destroy(engine.device);
    }

    traced
}

#[allow(clippy::too_many_arguments)]
fn trace_groups(
    engine: &mut Engine<'_>,
    inputs: &BakeInputs,
    global: Option<&Structure>,
    global_keys: &[u64],
    painted: &PaintSurfaces,
    palettes: &Palettes,
    sheets: &mut Sheets,
    stats: &mut BakeStats,
    progress: &Progress,
) -> Result<(), String> {
    // Where this group's objects start in the set's numbering, which
    // an object ID map reads: two groups must not share a colour.
    let mut object_base = 0u32;
    // The same, for the UV charts that the curvature pass differentiates within.
    let mut chart_base = 0u32;

    for (index, ((group, low), group_tiles)) in inputs.groups.iter().zip(inputs.lows).zip(&inputs.reached).enumerate() {
        progress.set_stage(STAGE_TRACING, index as u32);

        let highs: Vec<&BakeMesh> = group.highs.iter().map(|high| high.mesh.as_ref()).collect();
        let (scene, keys) = group_scene(engine.device, engine.residency, &highs, object_base, global_keys)?;
        let placements = match engine.residency.placements(&keys) {
            Ok(placements) => placements,
            Err(error) => {
                scene.destroy(engine.device);

                return Err(error);
            }
        };
        let occluders = match group.isolate {
            true => &scene,
            false => global.unwrap_or(&scene),
        };
        let mut charts = adjacency::chart_ids(
            &low.vertex_positions,
            &low.triangle_vertices,
            &low.triangle_loops,
            &low.corner_uvs,
        );
        let chart_count = charts.iter().max().map_or(0, |highest| highest + 1);
        let own_hull = (inputs.hull.is_some() && group.isolate).then(|| Hull::of(&highs));
        let hull = match group.isolate {
            true => own_hull.as_ref(),
            false => inputs.hull.as_ref(),
        };

        for chart in &mut charts {
            *chart += chart_base;
        }

        let pass = Pass {
            scene: &scene,
            occluders,
            low,
            highs: &highs,
            placements: &placements,
            tiles: group_tiles,
            charts: &charts,
            occlusion: inputs.occlusion.map(|settings| reached(settings, &highs)),
            bent: inputs.bent.map(|settings| reached(settings, &highs)),
            thickness: inputs.thickness.map(|settings| reached(settings, &highs)),
            cage: inputs.settings.cage(group),
            bevel: group.bevel(),
            painted,
            palettes,
            attributes: inputs.settings.maps.iter().any(|kind| kind.needs_attribute()),
            hull,
        };

        let traced = trace_group(engine, inputs, &pass, sheets, stats, progress);

        object_base += highs.len() as u32;
        chart_base += chart_count;
        scene.destroy(engine.device);
        traced?;
    }

    Ok(())
}

fn trace_group(
    engine: &mut Engine<'_>,
    inputs: &BakeInputs,
    pass: &Pass,
    sheets: &mut Sheets,
    stats: &mut BakeStats,
    progress: &Progress,
) -> Result<(), String> {
    let held = Uploads::open(engine.device, inputs, pass)?;
    let traced = trace_tiles(engine, inputs, pass, &held, sheets, stats, progress);

    // Only for a group that finished: a cancelled or failed group has counted some of its tiles
    // and not the others, and a partial count in a warning about the cage is worse than no count.
    if traced.is_ok() {
        let counted = held.counts.read(engine.device);

        match counted {
            Ok([hits, recovered, nearest, misses]) => {
                stats.hits += hits as usize;
                stats.recovered += recovered as usize;
                stats.nearest += nearest as usize;
                stats.misses += misses as usize;
            }
            Err(error) => {
                held.free(engine.device);

                return Err(error);
            }
        }
    }

    held.free(engine.device);

    traced
}

// Cancellation is checked between tiles and nowhere else: a command
// buffer is submitted per tile, so a cancel waits at most one tile.
fn trace_tiles(
    engine: &mut Engine<'_>,
    inputs: &BakeInputs,
    pass: &Pass,
    held: &Uploads,
    sheets: &mut Sheets,
    stats: &mut BakeStats,
    progress: &Progress,
) -> Result<(), String> {
    for tile in pass.tiles {
        if progress.is_cancelled() {
            return Err(failure(BakeError::Cancelled));
        }

        let visibility = {
            let _timed = timing::scope(Phase::Raster);

            raster::rasterise(engine.device, &held.uv, *tile)?
        };

        tally_tile(&visibility, inputs);

        let resolved = resolve_tile(engine.device, inputs, pass, held, &visibility, sheets.field.is_some());

        stats.overlaps += visibility.overlaps;
        visibility.free(engine.device);

        let _timed = timing::scope(Phase::Place);
        let resolved = resolved?;
        // Counted from the first map placed only: everything the tile resolved came from one trace
        // and takes the same texels, so counting every map would report the count once per map.
        let mut counted = false;

        if let (Some(field), Some(guide)) = (sheets.field.as_mut(), resolved.guide.as_ref()) {
            stats.shared_texels += place_guide(field, guide, inputs.grid.width);
            counted = true;
        }

        for (index, resolved) in resolved.maps.iter().enumerate() {
            // A curvature map resolves nothing per tile, so its slot is empty and not a placeholder.
            let Some(resolved) = resolved else {
                continue;
            };
            let shared = place(&mut sheets.images[index], resolved);

            if !counted {
                stats.shared_texels += shared;
                counted = true;
            }
        }

        progress.advance();
    }

    Ok(())
}

// One tile through the traced passes and out to the map set. The gather is shared, so a set with
// two hemisphere maps traces the hemisphere once. The passes are shared and the resolve is not.
fn resolve_tile(
    device: &mut Device,
    inputs: &BakeInputs,
    pass: &Pass,
    held: &Uploads,
    visibility: &Visibility,
    guided: bool,
) -> Result<ResolvedSet, String> {
    let projections = {
        let _timed = timing::scope(Phase::Project);

        project::project(
            device,
            pass.scene,
            &held.surface,
            &held.attributes,
            pass.painted,
            visibility,
            &held.counts,
            &RaySettings {
                grid: &inputs.grid,
                cage: &pass.cage,
                selection: &inputs.settings.selection(),
                wants_surface: inputs.surfaces,
                max_ray_distance: inputs.settings.max_ray_distance,
            },
        )?
    };
    let _gathering = (pass.occlusion.is_some() || pass.thickness.is_some()).then(|| timing::scope(Phase::Occlude));
    // The shared gather also writes the bent normal's directions, unless the bent normal
    // takes a second set of rays of its own, and then this gather has no need for them.
    let shares_bent = inputs.settings.maps.contains(&MapKind::BentNormal) && pass.bent.is_none();
    let gathered = match &pass.occlusion {
        Some(settings) => {
            match occlude::occlude(device, pass.occluders, visibility, &projections, settings, shares_bent) {
                Ok(occlusions) => Some(occlusions),
                Err(error) => {
                    projections.free(device);

                    return Err(error);
                }
            }
        }
        None => None,
    };
    let widened = match &pass.bent {
        Some(settings) => match occlude::occlude(device, pass.occluders, visibility, &projections, settings, true) {
            Ok(occlusions) => Some(occlusions),
            Err(error) => {
                free_gathers(device, gathered, None, None);
                projections.free(device);

                return Err(error);
            }
        },
        None => None,
    };
    let crossed = match &pass.thickness {
        Some(settings) => match occlude::thicken(device, pass.occluders, visibility, &projections, settings) {
            Ok(thicknesses) => Some(thicknesses),
            Err(error) => {
                free_gathers(device, gathered, widened, None);
                projections.free(device);

                return Err(error);
            }
        },
        None => None,
    };

    drop(_gathering);

    // The bevel runs after every gather and before every resolve, which
    // is why it is its own pass and not the end of the projection.
    //
    // A bevelled normal tilts the hemisphere the gather is built around, and part of a tilted hemisphere points
    // below the face the hit is on. Those rays go into the solid and come back blocked, darkening a convex edge
    // by a few percent, where a modelled chamfer would lose nothing. Running the bevel after the gather avoids
    // this: the gather sees the surface as modelled, and everything after it sees the rounded normal.
    //
    // It rewrites the buffer in place, so running it this late costs no memory.
    if pass.bevel.is_wanted() {
        let _timed = timing::scope(Phase::Project);
        let bevelled = bevel_pass::bevel(
            device,
            pass.scene,
            &held.attributes,
            visibility,
            &projections,
            &pass.bevel,
        );

        if let Err(error) = bevelled {
            free_gathers(device, gathered, widened, crossed);
            projections.free(device);

            return Err(error);
        }
    }

    let accumulators = Accumulators {
        projections: &projections,
        high: Some(&held.attributes),
        palettes: Some(pass.palettes),
        occlusions: gathered.as_ref(),
        bent: widened.as_ref().or(gathered.as_ref()),
        thicknesses: crossed.as_ref(),
        hull: held.hull.as_ref(),
    };
    let _timed = timing::scope(Phase::Resolve);
    let mut maps = Vec::with_capacity(inputs.settings.maps.len());
    let mut guide = None;
    let mut failed = None;

    for kind in &inputs.settings.maps {
        // A curvature map is measured over a neighbourhood that a tile does not have, so
        // its slot stays empty, and the guide below fills it once the whole image exists.
        if kind.needs_curvature() {
            maps.push(None);

            continue;
        }

        let tile = resolve::resolve(device, &held.surface, visibility, &accumulators, *kind, inputs.options);

        match tile {
            Ok(tile) => maps.push(Some(tile)),
            Err(error) => {
                failed = Some(error);

                break;
            }
        }
    }

    if failed.is_none() && guided {
        match resolve::guide(device, visibility, &accumulators, &held.charts) {
            Ok(resolved) => guide = Some(resolved),
            Err(error) => failed = Some(error),
        }
    }

    free_gathers(device, gathered, widened, crossed);
    projections.free(device);

    match failed {
        Some(error) => Err(error),
        None => Ok(ResolvedSet { maps, guide }),
    }
}

fn free_gathers(
    device: &mut Device,
    gathered: Option<Occlusions>,
    widened: Option<Occlusions>,
    crossed: Option<Thicknesses>,
) {
    if let Some(crossed) = crossed {
        crossed.free(device);
    }

    if let Some(widened) = widened {
        widened.free(device);
    }

    if let Some(gathered) = gathered {
        gathered.free(device);
    }
}

// `maps` is in step with `settings.maps` and holds nothing in a curvature map's slot. `guide`
// is the curvature field, resolved once per tile however many curvature maps asked for it.
struct ResolvedSet {
    maps: Vec<Option<ResolvedTile>>,
    guide: Option<GuideTile>,
}

// The half of the video memory budget that grows with supersampling and not with the mesh. The visibility
// buffer, the projections, the gather and the resolve's own scratch are all resident at the widest point.
// The peak and not the sum, because a tile's buffers are freed before the next tile's are allocated.
fn tally_tile(visibility: &Visibility, inputs: &BakeInputs) {
    let subtexels = u64::from(visibility.subtexels());
    let texels = u64::from(visibility.tile.width * visibility.tile.height);
    let gather = match inputs.occlusion {
        Some(_) => 4,
        None => 0,
    };
    let sample = size_of::<RasterSample>() as u64 + size_of::<Projection>() as u64 + gather;

    timing::count_peak(
        Counter::TileBytes,
        subtexels * sample + texels * (CHANNELS as u64 * 4 + 4),
    );
}

// Places one resolved tile into the map's full-resolution buffer. This is the only place that uses a tile's
// position in the image. Stacked islands across two low-polys are deliberate, so the first group to reach a
// texel keeps it, and a second group's texel is counted and not warned about. This returns how many it counted.
fn place(image: &mut BakeImage, resolved: &ResolvedTile) -> usize {
    let mut shared = 0;

    for y in 0..resolved.tile.height {
        for x in 0..resolved.tile.width {
            let index = ((resolved.tile.y + y) * image.width + resolved.tile.x + x) as usize;

            if image.valid[index] {
                if resolved.is_valid(x, y) {
                    shared += 1;
                }

                continue;
            }

            image.pixels[index * CHANNELS..(index + 1) * CHANNELS].copy_from_slice(resolved.texel(x, y));
            image.valid[index] = resolved.is_valid(x, y);
        }
    }

    shared
}

// The same placement for the curvature field, and it must be the same one: a texel two
// groups reach keeps the first group's value in the maps, so a field that kept the
// second group's would differentiate a normal that no map in the set was written from.
fn place_guide(field: &mut Field, resolved: &GuideTile, width: u32) -> usize {
    let mut shared = 0;

    for y in 0..resolved.tile.height {
        for x in 0..resolved.tile.width {
            let index = ((resolved.tile.y + y) * width + resolved.tile.x + x) as usize;
            let local = (y * resolved.tile.width + x) as usize;

            if field.valid[index] {
                if resolved.valid[local] {
                    shared += 1;
                }

                continue;
            }

            field.guides[index] = resolved.guides[local];
            field.valid[index] = resolved.valid[local];
            field.whole[index] = resolved.whole[local];
        }
    }

    shared
}

// The one thing in the map set that is not resolved per tile: the normals the
// whole image resolved to, differentiated across the image, then encoded.
//
// The encoding uses the measurement's own validity, not the field's. A texel that resolved
// to a surface can still have no mean curvature, and zero would be wrong, because a plane
// reads zero. So those texels are left out for the map's dilation to fill.
fn measure_curvature(images: &mut [BakeImage], inputs: &BakeInputs, field: &Field, stats: &mut BakeStats) {
    let _timed = timing::scope(Phase::Curvature);
    let grid = inputs.grid;
    let measured = curvature::measure(&field.guides, &field.valid, &field.whole, grid.width, grid.height);
    let scale = inputs
        .options
        .curvature_scale
        .unwrap_or_else(|| maps::fit_curvature_scale(&measured.curvature, &measured.valid));

    stats.curvature_scale = Some(scale);

    for (image, kind) in images.iter_mut().zip(&inputs.settings.maps) {
        if !kind.needs_curvature() {
            continue;
        }

        for (texel, covered) in measured.valid.iter().enumerate() {
            if !covered {
                continue;
            }

            let encoded = maps::encode_curvature(*kind, measured.curvature[texel], scale);

            image.pixels[texel * CHANNELS..texel * CHANNELS + 3].copy_from_slice(&encoded);
            image.pixels[texel * CHANNELS + 3] = 1.0;
            image.valid[texel] = true;
        }
    }
}

// A seam edge indexes the corners of its own mesh. The seam-aware fill needs one
// topology for the whole layout, so the low-polys are merged before the dilation.
fn write_set(
    images: &mut [BakeImage],
    inputs: &BakeInputs,
    stats: &mut BakeStats,
    progress: &Progress,
) -> Result<(), String> {
    let options = inputs.options;
    let borrowed: Vec<&BakeMesh> = inputs.lows.iter().map(|low| low.as_ref()).collect();
    let merged = match borrowed.as_slice() {
        [_] => Arc::clone(&inputs.lows[0]),
        _ => Arc::new(BakeMesh::merge(&borrowed)),
    };
    let seams = adjacency::seam_edges(
        &merged.vertex_positions,
        &merged.triangle_vertices,
        &merged.triangle_loops,
        &merged.corner_uvs,
    );
    let uvs = dilate::texel_space(&merged.corner_uvs, &inputs.grid);
    let settings = inputs.settings;

    for (index, ((image, kind), path)) in images
        .iter_mut()
        .zip(&settings.maps)
        .zip(&settings.map_paths)
        .enumerate()
    {
        progress.set_stage(STAGE_WRITING, index as u32);

        if kind.needs_normalising() {
            let extent = maps::normalise_heights(&mut image.pixels, &image.valid, CHANNELS, options.height_extent);

            stats.height_extent = Some(extent);
        }

        // Reported and not measured here: the resolve has already normalised to it, and
        // the panel needs the value that reproduces this bake when entered manually.
        if *kind == MapKind::Position {
            stats.position_scale = Some(
                options
                    .position_scale
                    .unwrap_or_else(|| maps::position_scale(&options.position_bounds)),
            );
        }

        // Every map of a set shares one trace, so its counts are the set's, except dilation, which
        // runs per map. The set's dilated count is the largest of the maps, and not the last map's.
        if kind.dilates() {
            let dilated = dilate::dilate(image, &merged, &seams, &uvs, &settings.dilation(*kind, options));

            stats.dilated_texels = stats.dilated_texels.max(dilated);
        }

        let _timed = timing::scope(Phase::Encode);

        write_png(
            Path::new(path),
            image.width,
            image.height,
            &image.pixels,
            settings.bit_depth,
            kind.space(),
            kind.layout(),
            // Dithering is a setting of the output textures and not of the set: the raytraced maps are written
            // at the set's own bit depth, and the output textures are where a bake can go down to eight bits.
            Dither::Off,
        )
        .map_err(|_| failure(BakeError::WriteFailed))?;
    }

    Ok(())
}

fn blank(grid: &RasterSettings) -> BakeImage {
    let texels = (grid.width * grid.height) as usize;

    BakeImage {
        width: grid.width,
        height: grid.height,
        pixels: vec![0.0; texels * CHANNELS],
        valid: vec![false; texels],
        stats: BakeStats::default(),
    }
}

// A gather's two distances, each derived from the group's own high-polys if the caller left it at zero.
// Only the bake has the mesh to measure. A ray as long as the diagonal of the group's bounding box can
// reach anything on it, so an occlusion bake works at any scale without a distance being entered. Both
// distances are resolved here, so zero means the same in both, and neither reaches a shader unresolved.
fn reached(mut settings: OcclusionSettings, highs: &[&BakeMesh]) -> OcclusionSettings {
    let measured = reach(highs);

    if settings.distance <= 0.0 {
        settings.distance = measured;
    }

    if settings.thickness_distance <= 0.0 {
        settings.thickness_distance = measured;
    }

    settings
}

fn reach(highs: &[&BakeMesh]) -> f32 {
    let mut bounds = Aabb3::empty();

    for high in highs {
        bounds.merge(&high.bounds());
    }

    match bounds.is_valid() {
        true => (bounds.maximum - bounds.minimum).length(),
        false => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Half of a roof: a quad from one edge to another, tilted between them. Two of these meeting along
    // their shared edge model a low-poly split into separate objects along one continuous surface.
    fn slab(from_y: f32, from_z: f32, to_y: f32, to_z: f32) -> Arc<BakeMesh> {
        let mut mesh = BakeMesh {
            vertex_positions: vec![
                Vec3::new(0.0, from_y, from_z),
                Vec3::new(1.0, from_y, from_z),
                Vec3::new(1.0, to_y, to_z),
                Vec3::new(0.0, to_y, to_z),
            ],
            triangle_vertices: vec![[0, 1, 2], [0, 2, 3]],
            ..Default::default()
        };

        // This is what marshalling does, and the reason the weld is needed: the
        // normals are derived per object, so neither slab can see the other.
        mesh.vertex_averaged_normals = average::averaged_normals(&mesh.vertex_positions, &mesh.triangle_vertices);

        Arc::new(mesh)
    }

    #[test]
    fn welding_across_sources_gives_two_objects_one_normal_along_the_edge_they_share() {
        let lows = vec![slab(0.0, 0.0, 1.0, 1.0), slab(1.0, 1.0, 2.0, 0.0)];

        // Marshalled separately, the two disagree at the join, which is the gap between
        // ray directions appearing at an object boundary instead of at a hard edge.
        assert!(lows[0].vertex_averaged_normals[3].dot(lows[1].vertex_averaged_normals[0]) < 0.99);

        let welded = welded_across_sources(&lows);

        assert!(welded[0].vertex_averaged_normals[3].dot(welded[1].vertex_averaged_normals[0]) > 1.0 - 1e-5);
        assert!(welded[0].vertex_averaged_normals[2].dot(welded[1].vertex_averaged_normals[1]) > 1.0 - 1e-5);
    }

    #[test]
    fn welding_leaves_a_vertex_no_other_source_touches_alone() {
        let lows = vec![slab(0.0, 0.0, 1.0, 1.0), slab(1.0, 1.0, 2.0, 0.0)];
        let welded = welded_across_sources(&lows);

        assert!(welded[0].vertex_averaged_normals[0].dot(lows[0].vertex_averaged_normals[0]) > 1.0 - 1e-5);
    }

    #[test]
    fn one_low_has_nothing_to_average_across_and_is_handed_back_as_it_is() {
        let lows = vec![slab(0.0, 0.0, 1.0, 1.0)];
        let resolved = set_lows(lows.clone(), true);

        assert!(Arc::ptr_eq(&lows[0], &resolved[0]));
    }

    #[test]
    fn the_option_off_hands_every_low_back_as_it_is() {
        let lows = vec![slab(0.0, 0.0, 1.0, 1.0), slab(1.0, 1.0, 2.0, 0.0)];
        let resolved = set_lows(lows.clone(), false);

        assert!(Arc::ptr_eq(&lows[0], &resolved[0]) && Arc::ptr_eq(&lows[1], &resolved[1]));
    }
}
