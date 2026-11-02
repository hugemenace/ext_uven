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

use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::bake::input::{triples, vectors};
use crate::geom::decimate::{self, Decimated, PlanarMesh};

// Each array is flat and ready for `foreach_set`, or for indexing an attribute's values in numpy.
#[pyclass(module = "_native")]
pub struct PlanarDecimation {
    decimated: Decimated,
}

#[pymethods]
impl PlanarDecimation {
    #[getter]
    fn vertex_sources<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.decimated.vertex_sources)
    }

    #[getter]
    fn triangle_vertices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, self.decimated.triangle_vertices.as_flattened())
    }

    #[getter]
    fn triangle_sources<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.decimated.triangle_sources)
    }

    #[getter]
    fn corner_sources<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> {
        PyArray1::from_slice(py, &self.decimated.corner_sources)
    }

    #[getter]
    fn corner_normals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        let normals: Vec<f32> = self
            .decimated
            .corner_normals
            .iter()
            .flat_map(|normal| [normal.x, normal.y, normal.z])
            .collect();

        PyArray1::from_slice(py, &normals)
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn planar_decimate(
    py: Python<'_>,
    vertex_positions: PyReadonlyArray1<f32>,
    triangle_vertices: PyReadonlyArray1<i32>,
    triangle_loops: PyReadonlyArray1<i32>,
    corner_normals: PyReadonlyArray1<f32>,
    triangle_groups: PyReadonlyArray1<i32>,
    sharp_edges: PyReadonlyArray1<i32>,
    max_angle: f32,
    margin: u32,
) -> PyResult<PlanarDecimation> {
    let positions = vectors(vertex_positions.as_slice()?, "vertex_positions")?;
    let triangles = triples(triangle_vertices.as_slice()?, "triangle_vertices")?;
    let loops = triples(triangle_loops.as_slice()?, "triangle_loops")?;
    let normals = vectors(corner_normals.as_slice()?, "corner_normals")?;
    let groups = triangle_groups.as_slice()?;
    let sharp = sharp_edges.as_slice()?;

    if loops.len() != triangles.len() || groups.len() != triangles.len() {
        return Err(PyValueError::new_err(
            "triangle_loops and triangle_groups must have one entry per triangle",
        ));
    }

    if triangles
        .iter()
        .flatten()
        .any(|&vertex| vertex as usize >= positions.len())
    {
        return Err(PyValueError::new_err(
            "triangle_vertices references a vertex outside vertex_positions",
        ));
    }

    if loops.iter().flatten().any(|&corner| corner as usize >= normals.len()) {
        return Err(PyValueError::new_err(
            "triangle_loops references a corner outside corner_normals",
        ));
    }

    if !sharp.len().is_multiple_of(2) || sharp.iter().any(|&vertex| vertex < 0) {
        return Err(PyValueError::new_err(
            "sharp_edges must be a flat array of vertex pairs",
        ));
    }

    if !(0.0..=std::f32::consts::FRAC_PI_2).contains(&max_angle) {
        return Err(PyValueError::new_err("max_angle must be between 0 and a quarter turn"));
    }

    let sharp_edges: Vec<[u32; 2]> = sharp
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| [pair[0] as u32, pair[1] as u32])
        .collect();

    let decimated = py.allow_threads(|| {
        decimate::decimate(
            &PlanarMesh {
                positions: &positions,
                triangle_vertices: &triangles,
                triangle_loops: &loops,
                corner_normals: &normals,
                triangle_groups: groups,
                sharp_edges: &sharp_edges,
            },
            max_angle,
            margin,
        )
    });

    Ok(PlanarDecimation { decimated })
}
