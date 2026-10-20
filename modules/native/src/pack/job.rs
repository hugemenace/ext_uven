// ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
// ██║   ██║██║   ██║██╔════╝████╗  ██║
// ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
// ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
// ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
//  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
// UVen: GPU UV packing and hardware ray-traced texture baking
// Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
// ~~~

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use numpy::PyArray1;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::pack::dump;
use crate::pack::input::{PackMesh, PackSettings};
use crate::pack::island::extract;
use crate::pack::search::{self, Improvement, PackError, SearchState};
use crate::timing;

// The best layout the search has found so far. The operator reads these on its
// timer and writes each one to the mesh, so Esc stops the search and does not
// cancel it: the last published layout is already on the mesh when the search ends.
#[pyclass(module = "_native")]
pub struct PackImprovement {
    uvs: Vec<Vec<f32>>,
    #[pyo3(get)]
    island_count: usize,
    #[pyo3(get)]
    stacked_count: usize,
    #[pyo3(get)]
    locked_count: usize,
    #[pyo3(get)]
    scale: f32,
    #[pyo3(get)]
    fill: f32,
    #[pyo3(get)]
    density_minimum: f32,
    #[pyo3(get)]
    density_maximum: f32,
    #[pyo3(get)]
    density_mean: f32,
    #[pyo3(get)]
    density_target: f32,
    // `None` if the settle pass completed. Otherwise the layout is the coarse one, so `fill` is
    // measured in search cells and not texels, and the padding is only correct to within a cell.
    #[pyo3(get)]
    settle_failure: Option<String>,
}

#[pymethods]
impl PackImprovement {
    #[getter]
    fn mesh_count(&self) -> usize {
        self.uvs.len()
    }

    // One flat (loop_count × 2) array per mesh, ready for `uv_layer.uv.foreach_set('vector', …)`.
    fn mesh_uvs<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let uvs = self
            .uvs
            .get(index)
            .ok_or_else(|| PyRuntimeError::new_err("mesh index out of range"))?;

        Ok(PyArray1::from_slice(py, uvs))
    }
}

impl PackImprovement {
    fn from(improvement: Improvement) -> PackImprovement {
        PackImprovement {
            uvs: improvement.uvs,
            island_count: improvement.island_count,
            stacked_count: improvement.stacked_count,
            locked_count: improvement.locked_count,
            scale: improvement.scale,
            fill: improvement.fill,
            density_minimum: improvement.density.minimum,
            density_maximum: improvement.density.maximum,
            density_mean: improvement.density.mean,
            density_target: improvement.density.target,
            settle_failure: improvement.settle_failure,
        }
    }
}

// How the search ended. The UVs were written to the mesh as the search found them, so
// this is only the report. `error` is `None` unless the search never placed anything.
#[pyclass(module = "_native")]
pub struct PackResult {
    #[pyo3(get)]
    error: Option<String>,
    // Which island had nowhere to go, as an index into the extracted set.
    #[pyo3(get)]
    error_island: Option<usize>,
    #[pyo3(get)]
    error_detail: Option<String>,
    #[pyo3(get)]
    island_count: usize,
    #[pyo3(get)]
    stacked_count: usize,
    #[pyo3(get)]
    locked_count: usize,
    #[pyo3(get)]
    packs_tried: usize,
    #[pyo3(get)]
    time_to_best_ms: f64,
    #[pyo3(get)]
    duration_ms: f64,
}

// What the stack operators need: which island each face belongs to, so a group can be written with one
// numpy assignment and not a loop over faces, and which islands are entirely selected in the UV editor.
#[pyclass(module = "_native")]
pub struct IslandSelection {
    polygons: Vec<Vec<i32>>,
    #[pyo3(get)]
    selected: Vec<bool>,
    #[pyo3(get)]
    stack_groups: Vec<i32>,
}

#[pymethods]
impl IslandSelection {
    #[getter]
    fn mesh_count(&self) -> usize {
        self.polygons.len()
    }

    #[getter]
    fn island_count(&self) -> usize {
        self.selected.len()
    }

    // One entry per face, holding its island index or -1 for a face outside the island set.
    fn mesh_polygons<'py>(&self, py: Python<'py>, index: usize) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let polygons = self
            .polygons
            .get(index)
            .ok_or_else(|| PyRuntimeError::new_err("mesh index out of range"))?;

        Ok(PyArray1::from_slice(py, polygons))
    }
}

#[pyfunction]
pub fn island_selection(py: Python<'_>, meshes: Vec<PackMesh>, settings: PackSettings) -> IslandSelection {
    py.allow_threads(|| {
        let set = extract(&meshes, settings.selected_faces_only);
        let mut polygons: Vec<Vec<i32>> = meshes
            .iter()
            .map(|mesh| vec![-1; mesh.polygon_selection.len()])
            .collect();

        for (index, island) in set.islands.iter().enumerate() {
            for &triangle_index in &island.triangles {
                let (mesh, polygon) = set.triangle_sources[triangle_index as usize];
                polygons[mesh as usize][polygon as usize] = index as i32;
            }
        }

        // Every corner, not any: a partly selected island is one the user
        // has not finished selecting, and marking it would be unexpected.
        let selected = set
            .islands
            .iter()
            .map(|island| {
                island
                    .loops
                    .iter()
                    .all(|&index| set.corner_selected.get(index as usize).copied().unwrap_or(false))
            })
            .collect();

        let stack_groups = set.islands.iter().map(|island| island.stack_group).collect();

        IslandSelection {
            polygons,
            selected,
            stack_groups,
        }
    })
}

// The search runs on its own thread, so the operator can stay modal and keep
// drawing. Nothing on that thread uses Python, so it never holds the GIL.
#[pyclass(module = "_native")]
pub struct PackJob {
    state: Arc<SearchState>,
    outcome: Arc<Mutex<Option<Result<search::Outcome, PackError>>>>,
    handle: Option<JoinHandle<()>>,
    inputs: Option<(Vec<PackMesh>, PackSettings)>,
    started_at: Option<Instant>,
}

#[pymethods]
impl PackJob {
    #[new]
    fn new(meshes: Vec<PackMesh>, settings: PackSettings) -> Self {
        PackJob {
            state: Arc::new(SearchState::default()),
            outcome: Arc::new(Mutex::new(None)),
            handle: None,
            inputs: Some((meshes, settings)),
            started_at: None,
        }
    }

    fn start(&mut self) -> PyResult<()> {
        let Some((meshes, settings)) = self.inputs.take() else {
            return Err(PyRuntimeError::new_err("this job has already been started"));
        };

        let state = Arc::clone(&self.state);
        let slot = Arc::clone(&self.outcome);

        self.started_at = Some(Instant::now());
        self.handle = Some(std::thread::spawn(move || {
            dump::write_if_requested(&meshes, &settings);

            let set = extract(&meshes, settings.selected_faces_only);
            let outcome = search::run(&set, &settings, &state);

            if let Ok(mut held) = slot.lock() {
                *held = Some(outcome);
            }
        }));

        Ok(())
    }

    // The search finishes its current round and exits. The best layout it found is
    // already on the mesh, so there is nothing to undo and nothing to wait for.
    fn stop(&self) {
        self.state.stop.store(true, Ordering::Relaxed);
    }

    // The status line reads this on every timer event, so none of it takes the lock that holds the improvement.
    fn stats(&self) -> (usize, u64, f32, f32, u64, usize) {
        (
            self.state.packs.load(Ordering::Relaxed),
            self.state.elapsed_ms.load(Ordering::Relaxed),
            f32::from_bits(self.state.best_fill.load(Ordering::Relaxed) as u32),
            f32::from_bits(self.state.best_scale.load(Ordering::Relaxed) as u32),
            self.state.time_to_best_ms.load(Ordering::Relaxed),
            self.state.improvements.load(Ordering::Relaxed),
        )
    }

    // The layout to write, if a better one was found since this was last called.
    // `None` means the search is still looking, which is the usual case.
    fn take_improvement(&self) -> Option<PackImprovement> {
        self.state.take().map(PackImprovement::from)
    }

    fn is_finished(&self) -> bool {
        self.handle.as_ref().is_some_and(|handle| handle.is_finished())
    }

    fn take_result(&mut self, py: Python<'_>) -> PyResult<PackResult> {
        let Some(handle) = self.handle.take() else {
            return Err(PyRuntimeError::new_err("this job has no result to take"));
        };

        py.allow_threads(|| handle.join())
            .map_err(|_| PyRuntimeError::new_err("the packing thread failed"))?;

        let duration_ms = self
            .started_at
            .map_or(0.0, |start| timing::milliseconds(start.elapsed()));
        let outcome = self
            .outcome
            .lock()
            .map_err(|_| PyRuntimeError::new_err("the packing thread failed"))?
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("the packing thread produced no result"))?;

        Ok(match outcome {
            Ok(outcome) => PackResult {
                error: None,
                error_island: None,
                error_detail: None,
                island_count: outcome.island_count,
                stacked_count: outcome.stacked_count,
                locked_count: outcome.locked_count,
                packs_tried: outcome.packs_tried,
                time_to_best_ms: outcome.time_to_best_ms,
                duration_ms,
            },
            Err(error) => PackResult {
                error: Some(error.code().to_string()),
                error_island: error.island(),
                error_detail: error.detail().map(str::to_string),
                island_count: 0,
                stacked_count: 0,
                locked_count: 0,
                packs_tried: self.state.packs.load(Ordering::Relaxed),
                time_to_best_ms: 0.0,
                duration_ms,
            },
        })
    }
}
