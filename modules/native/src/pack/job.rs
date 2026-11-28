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

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use numpy::PyArray1;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::pack::dump;
use crate::pack::input::{PackMesh, PackSettings, SolveSettings};
use crate::pack::island::extract;
use crate::pack::search::{self, Improvement, PackError, SearchState};
use crate::pack::solve::{Solution, solve};
use crate::progress::Progress;
use crate::threads::with_thread_count;
use crate::timing;

struct JobState<T> {
    progress: Progress,
    result: Mutex<Option<Result<T, &'static str>>>,
}

impl<T> JobState<T> {
    fn new() -> Self {
        JobState {
            progress: Progress::default(),
            result: Mutex::new(None),
        }
    }
}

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
    // Layouts from the card that would have overlapped, and were not used. A card that runs the shaders
    // correctly never returns one, so the operator reports any, and that report is what finds the card.
    #[pyo3(get)]
    rejected_layouts: usize,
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
    py.detach(|| {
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

// One row of the size solver's report, which only lists sizes that work. `status` is "fits",
// or "within_tolerance" for a size that only fits if the islands lose some texel density.
#[pyclass(module = "_native")]
pub struct SolveCandidate {
    #[pyo3(get)]
    resolution_x: u32,
    #[pyo3(get)]
    resolution_y: u32,
    #[pyo3(get)]
    padding_px: u32,
    #[pyo3(get)]
    border_px: u32,
    #[pyo3(get)]
    status: String,
    #[pyo3(get)]
    fill: f32,
    #[pyo3(get)]
    density: f32,
}

// `winner` indexes `candidates`, and is `None` if nothing fit, and then `message` names
// the cause. Both read the solution's reported rows, and not every size it considered.
#[pyclass(module = "_native")]
pub struct SolveResult {
    solution: Option<Solution>,
    #[pyo3(get)]
    error: Option<String>,
    #[pyo3(get)]
    duration_ms: f64,
}

#[pymethods]
impl SolveResult {
    #[getter]
    fn winner(&self) -> Option<usize> {
        let solution = self.solution.as_ref()?;
        let winner = solution.winner?;

        solution.rows.iter().position(|&index| index == winner)
    }

    #[getter]
    fn message(&self) -> Option<String> {
        self.solution.as_ref().and_then(|solution| solution.message.clone())
    }

    #[getter]
    fn packs_run(&self) -> usize {
        self.solution.as_ref().map_or(0, |solution| solution.packs_run)
    }

    #[getter]
    fn candidates(&self) -> Vec<SolveCandidate> {
        let Some(solution) = self.solution.as_ref() else {
            return Vec::new();
        };

        solution
            .rows
            .iter()
            .map(|&index| &solution.candidates[index])
            .map(|candidate| SolveCandidate {
                resolution_x: candidate.width,
                resolution_y: candidate.height,
                padding_px: candidate.padding,
                border_px: candidate.border,
                status: candidate.status.code().to_string(),
                fill: candidate.fill,
                density: candidate.density,
            })
            .collect()
    }
}

// The same threaded and cancellable form as `PackJob`, because a solve runs several real
// trial packs, and blocking the UI for them is not acceptable. Its progress counts trials.
#[pyclass(module = "_native")]
pub struct SolveJob {
    state: Arc<JobState<Solution>>,
    handle: Option<JoinHandle<()>>,
    inputs: Option<(Vec<PackMesh>, PackSettings, SolveSettings)>,
    started_at: Option<Instant>,
}

#[pymethods]
impl SolveJob {
    #[new]
    fn new(meshes: Vec<PackMesh>, settings: PackSettings, solve_settings: SolveSettings) -> Self {
        SolveJob {
            state: Arc::new(JobState::new()),
            handle: None,
            inputs: Some((meshes, settings, solve_settings)),
            started_at: None,
        }
    }

    fn start(&mut self) -> PyResult<()> {
        let Some((meshes, settings, solve_settings)) = self.inputs.take() else {
            return Err(PyRuntimeError::new_err("this job has already been started"));
        };

        let state = Arc::clone(&self.state);
        self.started_at = Some(Instant::now());
        self.handle = Some(std::thread::spawn(move || {
            let outcome = with_thread_count(settings.thread_count, || {
                let set = extract(&meshes, settings.selected_faces_only);

                solve(&set, &settings, &solve_settings, &state.progress).map_err(|error| error.code())
            });

            if let Ok(mut slot) = state.result.lock() {
                *slot = Some(outcome);
            }
        }));

        Ok(())
    }

    fn progress(&self) -> (usize, usize) {
        (
            self.state.progress.done.load(Ordering::Relaxed),
            self.state.progress.total.load(Ordering::Relaxed),
        )
    }

    fn cancel(&self) {
        self.state.progress.cancelled.store(true, Ordering::Relaxed);
    }

    fn is_finished(&self) -> bool {
        self.handle.as_ref().is_some_and(|handle| handle.is_finished())
    }

    fn take_result(&mut self, py: Python<'_>) -> PyResult<SolveResult> {
        let Some(handle) = self.handle.take() else {
            return Err(PyRuntimeError::new_err("this job has no result to take"));
        };

        py.detach(|| handle.join())
            .map_err(|_| PyRuntimeError::new_err("the solving thread failed"))?;

        let duration_ms = self
            .started_at
            .map_or(0.0, |start| timing::milliseconds(start.elapsed()));
        let outcome = self
            .state
            .result
            .lock()
            .map_err(|_| PyRuntimeError::new_err("the solving thread failed"))?
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("the solving thread produced no result"))?;

        Ok(match outcome {
            Ok(solution) => SolveResult {
                solution: Some(solution),
                error: None,
                duration_ms,
            },
            Err(code) => SolveResult {
                solution: None,
                error: Some(code.to_string()),
                duration_ms,
            },
        })
    }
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
    fn new(meshes: Vec<PackMesh>, settings: PackSettings) -> PyResult<Self> {
        settings.check_fits_texture()?;

        Ok(PackJob {
            state: Arc::new(SearchState::default()),
            outcome: Arc::new(Mutex::new(None)),
            handle: None,
            inputs: Some((meshes, settings)),
            started_at: None,
        })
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

            let outcome = with_thread_count(settings.thread_count, || {
                let set = extract(&meshes, settings.selected_faces_only);

                search::run(&set, &settings, &state)
            });

            if let Ok(mut held) = slot.lock() {
                *held = Some(outcome);
            }
        }));

        Ok(())
    }

    // The search finishes its current round and exits. The best layout it found is already on the
    // mesh, so there is nothing to undo and nothing to wait for. If a stop arrives while the settle
    // runs, the settle gives up, and the search's own layout is the one that stays on the mesh.
    fn stop(&self) {
        self.state.stop();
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

        py.detach(|| handle.join())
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
                rejected_layouts: outcome.rejected_layouts,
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
                rejected_layouts: self.state.rejected.load(Ordering::Relaxed),
                duration_ms,
            },
        })
    }
}
