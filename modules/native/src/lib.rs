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
    Ok(())
}
