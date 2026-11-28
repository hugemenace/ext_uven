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

use pyo3::prelude::*;

pub mod bake;
pub mod decimate;
pub mod geom;
pub mod gpu;
pub mod image;
pub mod math;
pub mod pack;
pub mod progress;
pub mod raster;
pub mod threads;
pub mod timing;

use crate::bake::input::{BakeGroupInput, BakeMeshInput, BakeSettings, OutputChannel, ShadeSettings};
use crate::bake::job::{
    BakeJob, BakeResult, OutputBake, averaged_normals, bvh_cache_size, bvh_cache_usage, clear_bvh_cache,
};
use crate::decimate::{PlanarDecimation, planar_decimate};
use crate::pack::input::{PackMesh, PackSettings, SolveSettings, automatic_padding};
use crate::pack::job::{IslandSelection, PackJob, PackResult, SolveCandidate, SolveJob, SolveResult, island_selection};

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

// Why this machine cannot bake, or `None` if it can. Python calls this at UI redraw rate, so
// the survey runs once and is kept, and no logical device is created until the first bake.
#[pyfunction]
fn gpu_problem() -> Option<&'static str> {
    crate::gpu::device::problem()
}

// The same check for the packer, which only needs compute. A card that fails this also fails `gpu_problem`,
// with the same message, so a machine with no usable GPU gives one refusal and not two with different wording.
#[pyfunction]
fn gpu_compute_problem() -> Option<&'static str> {
    crate::gpu::device::compute_problem()
}

#[pyfunction]
fn start_gpu_survey() {
    crate::gpu::device::start_survey();
}

#[pyfunction]
fn finish_gpu_survey(py: Python<'_>) {
    py.detach(crate::gpu::device::finish_survey);
}

// The generated ID colour for one slot, so the legend stored on a baked
// ID map uses the bake's own palette and not a Python copy of it.
#[pyfunction]
fn hue_colour(slot: usize) -> [f32; 3] {
    crate::bake::maps::hue_colour(slot)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(hue_colour, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_problem, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_compute_problem, m)?)?;
    m.add_function(wrap_pyfunction!(start_gpu_survey, m)?)?;
    m.add_function(wrap_pyfunction!(finish_gpu_survey, m)?)?;
    m.add_function(wrap_pyfunction!(island_selection, m)?)?;
    m.add_function(wrap_pyfunction!(automatic_padding, m)?)?;
    m.add_function(wrap_pyfunction!(averaged_normals, m)?)?;
    m.add_function(wrap_pyfunction!(clear_bvh_cache, m)?)?;
    m.add_function(wrap_pyfunction!(bvh_cache_size, m)?)?;
    m.add_function(wrap_pyfunction!(bvh_cache_usage, m)?)?;
    m.add_function(wrap_pyfunction!(planar_decimate, m)?)?;
    m.add_class::<PackMesh>()?;
    m.add_class::<PackSettings>()?;
    m.add_class::<SolveSettings>()?;
    m.add_class::<PackJob>()?;
    m.add_class::<PackResult>()?;
    m.add_class::<SolveJob>()?;
    m.add_class::<SolveResult>()?;
    m.add_class::<SolveCandidate>()?;
    m.add_class::<IslandSelection>()?;
    m.add_class::<BakeMeshInput>()?;
    m.add_class::<BakeGroupInput>()?;
    m.add_class::<BakeSettings>()?;
    m.add_class::<ShadeSettings>()?;
    m.add_class::<OutputChannel>()?;
    m.add_class::<OutputBake>()?;
    m.add_class::<BakeJob>()?;
    m.add_class::<BakeResult>()?;
    m.add_class::<PlanarDecimation>()?;

    m.add("ROTATION_NONE", crate::pack::input::ROTATION_NONE)?;
    m.add("ROTATION_AXIS_ALIGNED", crate::pack::input::ROTATION_AXIS_ALIGNED)?;
    m.add("ROTATION_STEPS", crate::pack::input::ROTATION_STEPS)?;
    m.add("SCALE_TO_FIT", crate::pack::input::SCALE_TO_FIT)?;
    m.add("SCALE_PRESERVE", crate::pack::input::SCALE_PRESERVE)?;
    m.add("DENSITY_TARGET", crate::pack::input::DENSITY_TARGET)?;
    m.add("DENSITY_MEAN", crate::pack::input::DENSITY_MEAN)?;
    m.add("DENSITY_LARGEST", crate::pack::input::DENSITY_LARGEST)?;
    m.add("STACK_OFFSET_NONE", crate::pack::input::STACK_OFFSET_NONE)?;
    m.add("STACK_OFFSET_X", crate::pack::input::STACK_OFFSET_X)?;
    m.add("STACK_OFFSET_Y", crate::pack::input::STACK_OFFSET_Y)?;
    m.add("LOCK_NONE", crate::pack::input::LOCK_NONE)?;
    m.add("LOCK_PINNED", crate::pack::input::LOCK_PINNED)?;
    m.add("LOCK_SELECTED", crate::pack::input::LOCK_SELECTED)?;
    m.add("PADDING_MANUAL", crate::pack::input::PADDING_MANUAL)?;
    m.add("PADDING_AUTOMATIC", crate::pack::input::PADDING_AUTOMATIC)?;

    m.add("HIT_CLOSEST", crate::bake::input::HIT_CLOSEST)?;
    m.add("HIT_FRONT_FACING", crate::bake::input::HIT_FRONT_FACING)?;
    m.add("HIT_BEST_ALIGNED", crate::bake::input::HIT_BEST_ALIGNED)?;
    m.add("HIT_MATCH_ID", crate::bake::input::HIT_MATCH_ID)?;
    m.add("MAXIMUM_RESOLUTION", crate::image::MAXIMUM_RESOLUTION)?;
    m.add("MAXIMUM_SHADE_SSAA", crate::bake::input::MAXIMUM_SHADE_SSAA)?;
    m.add("MAXIMUM_OCCLUSION_RAYS", crate::bake::input::MAXIMUM_OCCLUSION_RAYS)?;
    m.add("MAXIMUM_BEVEL_SAMPLES", crate::bake::input::MAXIMUM_BEVEL_SAMPLES)?;
    m.add("AXIS_Z_UP", crate::bake::input::AXIS_Z_UP)?;
    m.add("AXIS_Y_UP", crate::bake::input::AXIS_Y_UP)?;
    m.add("SPACE_WORLD", crate::bake::input::SPACE_WORLD)?;
    m.add("SPACE_OBJECT", crate::bake::input::SPACE_OBJECT)?;
    m.add("ID_SOURCE_SLOT", crate::bake::input::ID_SOURCE_SLOT)?;
    m.add("ID_SOURCE_VIEWPORT", crate::bake::input::ID_SOURCE_VIEWPORT)?;
    m.add("EXPOSURE_CONTACT", crate::bake::input::EXPOSURE_CONTACT)?;
    m.add("EXPOSURE_DISTANCE", crate::bake::input::EXPOSURE_DISTANCE)?;
    m.add("SOURCE_NONE", crate::bake::input::SOURCE_NONE)?;
    m.add("SOURCE_CONSTANT", crate::bake::input::SOURCE_CONSTANT)?;
    m.add("SOURCE_BUFFER", crate::bake::input::SOURCE_BUFFER)?;
    m.add("SWIZZLE_RED", crate::bake::input::SWIZZLE_RED)?;
    m.add("SWIZZLE_GREEN", crate::bake::input::SWIZZLE_GREEN)?;
    m.add("SWIZZLE_BLUE", crate::bake::input::SWIZZLE_BLUE)?;
    m.add("SWIZZLE_ALPHA", crate::bake::input::SWIZZLE_ALPHA)?;
    m.add("SWIZZLE_LUMINANCE", crate::bake::input::SWIZZLE_LUMINANCE)?;
    m.add("DITHER_OFF", crate::image::dither::DITHER_OFF)?;
    m.add("DITHER_STANDARD", crate::image::dither::DITHER_STANDARD)?;
    m.add("DITHER_NORMAL_MAP", crate::image::dither::DITHER_NORMAL_MAP)?;

    m.add("BAKE_STAGE_PREPARING", crate::bake::job::STAGE_PREPARING)?;
    m.add("BAKE_STAGE_TRACING", crate::bake::job::STAGE_TRACING)?;
    m.add("BAKE_STAGE_CURVATURE", crate::bake::job::STAGE_CURVATURE)?;
    m.add("BAKE_STAGE_WRITING", crate::bake::job::STAGE_WRITING)?;

    m.add("MAP_NORMAL", crate::bake::maps::MAP_NORMAL)?;
    m.add("MAP_NORMAL_OBJECT", crate::bake::maps::MAP_NORMAL_OBJECT)?;
    m.add("MAP_POSITION", crate::bake::maps::MAP_POSITION)?;
    m.add("MAP_HEIGHT", crate::bake::maps::MAP_HEIGHT)?;
    m.add("MAP_MATERIAL_ID", crate::bake::maps::MAP_MATERIAL_ID)?;
    m.add("MAP_WIREFRAME", crate::bake::maps::MAP_WIREFRAME)?;
    m.add("MAP_AMBIENT_OCCLUSION", crate::bake::maps::MAP_AMBIENT_OCCLUSION)?;
    m.add("MAP_THICKNESS", crate::bake::maps::MAP_THICKNESS)?;
    m.add("MAP_BENT_NORMAL", crate::bake::maps::MAP_BENT_NORMAL)?;
    m.add("MAP_CURVATURE", crate::bake::maps::MAP_CURVATURE)?;
    m.add("MAP_CONVEXITY", crate::bake::maps::MAP_CONVEXITY)?;
    m.add("MAP_CONCAVITY", crate::bake::maps::MAP_CONCAVITY)?;
    m.add("MAP_DERIVATIVE", crate::bake::maps::MAP_DERIVATIVE)?;
    m.add("MAP_TRANSFER", crate::bake::maps::MAP_TRANSFER)?;
    m.add("MAP_OBJECT_ID", crate::bake::maps::MAP_OBJECT_ID)?;
    m.add("MAP_EXPOSURE", crate::bake::maps::MAP_EXPOSURE)?;
    m.add("MAP_RAY_OUTCOME", crate::bake::maps::MAP_RAY_OUTCOME)?;

    Ok(())
}
