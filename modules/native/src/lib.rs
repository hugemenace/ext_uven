// ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
// ██║   ██║██║   ██║██╔════╝████╗  ██║
// ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
// ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
// ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
//  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
// UVen: GPU UV packing and hardware ray-traced texture baking
// Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
// ~~~

use pyo3::prelude::*;

pub mod gpu;
pub mod math;
pub mod pack;
pub mod progress;
pub mod timing;

use crate::pack::input::{PackMesh, PackSettings, SolveSettings, automatic_padding};
use crate::pack::job::{IslandSelection, PackJob, PackResult, SolveCandidate, SolveJob, SolveResult, island_selection};

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

// Why this machine cannot bake, or `None` if it can. Python calls this at UI redraw rate, so the
// survey runs once and is kept, and no logical device is created until a job first needs one.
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

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_problem, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_compute_problem, m)?)?;
    m.add_function(wrap_pyfunction!(island_selection, m)?)?;
    m.add_function(wrap_pyfunction!(automatic_padding, m)?)?;
    m.add_class::<PackMesh>()?;
    m.add_class::<PackSettings>()?;
    m.add_class::<SolveSettings>()?;
    m.add_class::<PackJob>()?;
    m.add_class::<PackResult>()?;
    m.add_class::<SolveJob>()?;
    m.add_class::<SolveResult>()?;
    m.add_class::<SolveCandidate>()?;
    m.add_class::<IslandSelection>()?;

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

    Ok(())
}
