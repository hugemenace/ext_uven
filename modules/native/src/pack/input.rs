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

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::image::MAXIMUM_RESOLUTION;
use crate::math::vec2::Vec2;

pub const ROTATION_NONE: u8 = 0;
pub const ROTATION_AXIS_ALIGNED: u8 = 1;
pub const ROTATION_STEPS: u8 = 2;

pub const SORT_AREA: u8 = 0;
pub const SORT_HEIGHT: u8 = 1;
pub const SORT_PERIMETER: u8 = 2;
pub const SORT_MAX_DIMENSION: u8 = 3;

// How the whole set is sized. How the islands are sized relative
// to each other is separate, and `normalize_density` decides it.
pub const SCALE_TO_FIT: u8 = 0;
pub const SCALE_PRESERVE: u8 = 1;

pub const DENSITY_TARGET: u8 = 0;
pub const DENSITY_MEAN: u8 = 1;
pub const DENSITY_LARGEST: u8 = 2;

pub const STACK_OFFSET_NONE: u8 = 0;
pub const STACK_OFFSET_X: u8 = 1;
pub const STACK_OFFSET_Y: u8 = 2;

pub const LOCK_NONE: u8 = 0;
pub const LOCK_PINNED: u8 = 1;
pub const LOCK_SELECTED: u8 = 2;

pub const PADDING_MANUAL: u8 = 0;
pub const PADDING_AUTOMATIC: u8 = 1;

pub const MAXIMUM_ROTATION_STEPS: u32 = 8;

// One mesh's UV topology, marshalled from Blender's loop triangles.
// Corner indices are local to the mesh, and `extract` offsets them.
//
// `vertex_positions` is in world space, so an unapplied object scale is already included in the 3D areas that
// texel density is measured against. It comes from the original mesh and not an evaluated one, because the
// packed UVs are written back to that same mesh, and an evaluated topology would not match it corner for corner.
//
// `polygon_stack_group` is 0 for an unstacked face, and a group number otherwise. Group numbers
// are shared across the whole scope and not per mesh, so one stack can span several objects.
#[pyclass(module = "_native", from_py_object)]
#[derive(Clone)]
pub struct PackMesh {
    pub triangle_loops: Vec<[u32; 3]>,
    pub triangle_vertices: Vec<[u32; 3]>,
    pub triangle_polygons: Vec<u32>,
    pub corner_uvs: Vec<Vec2>,
    pub vertex_positions: Vec<[f32; 3]>,
    pub polygon_selection: Vec<bool>,
    pub corner_pinned: Vec<bool>,
    pub corner_selected: Vec<bool>,
    pub polygon_stack_group: Vec<i32>,
}

fn triples(values: &[i32], name: &str) -> PyResult<Vec<[u32; 3]>> {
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

#[pymethods]
impl PackMesh {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        triangle_loops: PyReadonlyArray1<i32>,
        triangle_vertices: PyReadonlyArray1<i32>,
        triangle_polygons: PyReadonlyArray1<i32>,
        corner_uvs: PyReadonlyArray1<f32>,
        vertex_positions: PyReadonlyArray1<f32>,
        polygon_selection: PyReadonlyArray1<bool>,
        corner_pinned: PyReadonlyArray1<bool>,
        corner_selected: PyReadonlyArray1<bool>,
        polygon_stack_group: PyReadonlyArray1<i32>,
    ) -> PyResult<Self> {
        let triangle_loops = triples(triangle_loops.as_slice()?, "triangle_loops")?;
        let triangle_vertices = triples(triangle_vertices.as_slice()?, "triangle_vertices")?;
        let polygons = triangle_polygons.as_slice()?;
        let uvs = corner_uvs.as_slice()?;
        let positions = vertex_positions.as_slice()?;
        let selection = polygon_selection.as_slice()?;
        let pinned = corner_pinned.as_slice()?;
        let selected = corner_selected.as_slice()?;
        let stack_groups = polygon_stack_group.as_slice()?;

        if uvs.len() % 2 != 0 {
            return Err(PyValueError::new_err("corner_uvs must be a flat array of pairs"));
        }

        if positions.len() % 3 != 0 {
            return Err(PyValueError::new_err(
                "vertex_positions must be a flat array of triples",
            ));
        }

        if triangle_loops.len() != triangle_vertices.len() || triangle_loops.len() != polygons.len() {
            return Err(PyValueError::new_err(
                "triangle arrays must all describe the same triangle count",
            ));
        }

        let corner_count = uvs.len() / 2;
        let vertex_count = positions.len() / 3;

        if pinned.len() != corner_count || selected.len() != corner_count {
            return Err(PyValueError::new_err(
                "corner_pinned and corner_selected must be one entry per corner",
            ));
        }

        if stack_groups.len() != selection.len() {
            return Err(PyValueError::new_err("polygon_stack_group must be one entry per face"));
        }

        let corner_uvs: Vec<Vec2> = uvs
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| Vec2::new(pair[0], pair[1]))
            .collect();
        let vertex_positions: Vec<[f32; 3]> = positions.as_chunks::<3>().0.to_vec();

        for triple in &triangle_loops {
            if triple.iter().any(|&index| index as usize >= corner_count) {
                return Err(PyValueError::new_err(
                    "triangle_loops references a corner outside corner_uvs",
                ));
            }
        }

        for triple in &triangle_vertices {
            if triple.iter().any(|&index| index as usize >= vertex_count) {
                return Err(PyValueError::new_err(
                    "triangle_vertices references a vertex outside vertex_positions",
                ));
            }
        }

        let mut triangle_polygons = Vec::with_capacity(polygons.len());

        for &polygon in polygons {
            if polygon < 0 || polygon as usize >= selection.len() {
                return Err(PyValueError::new_err(
                    "triangle_polygons references a face outside polygon_selection",
                ));
            }

            triangle_polygons.push(polygon as u32);
        }

        Ok(PackMesh {
            triangle_loops,
            triangle_vertices,
            triangle_polygons,
            corner_uvs,
            vertex_positions,
            polygon_selection: selection.to_vec(),
            corner_pinned: pinned.to_vec(),
            corner_selected: selected.to_vec(),
            polygon_stack_group: stack_groups.to_vec(),
        })
    }

    #[getter]
    fn corner_count(&self) -> usize {
        self.corner_uvs.len()
    }

    #[getter]
    fn triangle_count(&self) -> usize {
        self.triangle_loops.len()
    }
}

// Padding arrives already resolved to texels, because the automatic rule
// only depends on the resolution, which is fixed for the whole pack.
//
// How much work to do is given as time and not as a quality setting, because
// the search chooses its own sort orders, perturbations and band phases.
#[pyclass(module = "_native", from_py_object)]
#[derive(Clone)]
pub struct PackSettings {
    pub resolution_x: u32,
    pub resolution_y: u32,
    // Wall time, in seconds. Zero on either one removes that limit. Zero on both leaves
    // stopping the search by hand as the only end, which is a valid way to use it.
    pub search_seconds: f32,
    pub stall_seconds: f32,
    // Rounds instead of seconds, for tests, where a time limit would not give the
    // same result each run. Zero is unlimited, and it is not shown in the UI.
    pub round_limit: u32,
    // The candidate orders are generated from this, so a run with a
    // fixed `round_limit` gives exactly the same result each time.
    pub seed: u64,
    pub padding_texels: u32,
    pub border_texels: u32,
    // Cells per texel on the placement grid, or zero to let `PackGrid::choose` derive it. A cell is the finest
    // step a placement can resolve, so this trades pack quality against how many packs fit in the time.
    pub grid_factor: f32,
    pub rotation_mode: u8,
    pub rotation_steps: u32,
    pub allow_mirror: bool,
    pub scale_mode: u8,
    pub normalize_density: bool,
    pub density_mode: u8,
    pub density_target: f32,
    pub stack_enabled: bool,
    pub stack_offset: u8,
    pub lock_mode: u8,
    pub selected_faces_only: bool,
    pub thread_count: usize,
}

#[pymethods]
impl PackSettings {
    // The enum defaults are written as literals and not as the constants above,
    // because the signature attribute is copied unchanged into `__text_signature__`.
    #[new]
    #[pyo3(signature = (
        resolution_x,
        resolution_y,
        search_seconds = 10.0,
        stall_seconds = 3.0,
        round_limit = 0,
        seed = 0,
        padding_texels = 16,
        border_texels = 16,
        grid_factor = 0.0,
        rotation_mode = 0,
        rotation_steps = 4,
        allow_mirror = false,
        scale_mode = 0,
        normalize_density = false,
        density_mode = 0,
        density_target = 2048.0,
        stack_enabled = false,
        stack_offset = 0,
        lock_mode = 0,
        selected_faces_only = false,
        thread_count = 0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        resolution_x: u32,
        resolution_y: u32,
        search_seconds: f32,
        stall_seconds: f32,
        round_limit: u32,
        seed: u64,
        padding_texels: u32,
        border_texels: u32,
        grid_factor: f32,
        rotation_mode: u8,
        rotation_steps: u32,
        allow_mirror: bool,
        scale_mode: u8,
        normalize_density: bool,
        density_mode: u8,
        density_target: f32,
        stack_enabled: bool,
        stack_offset: u8,
        lock_mode: u8,
        selected_faces_only: bool,
        thread_count: usize,
    ) -> PyResult<Self> {
        if resolution_x == 0 || resolution_y == 0 {
            return Err(PyValueError::new_err("resolution must be at least 1 on both axes"));
        }

        if resolution_x > MAXIMUM_RESOLUTION || resolution_y > MAXIMUM_RESOLUTION {
            return Err(PyValueError::new_err("resolution is beyond any usable texture size"));
        }

        // Only the absolute limit is checked here, because the size solver is given these settings at the packer's
        // resolution and tries other sizes. `check_fits_texture` checks a pack against its own resolution.
        if padding_texels > MAXIMUM_RESOLUTION || border_texels > MAXIMUM_RESOLUTION {
            return Err(PyValueError::new_err(
                "the padding or border is beyond any usable texture size",
            ));
        }

        if !search_seconds.is_finite() || search_seconds < 0.0 || !stall_seconds.is_finite() || stall_seconds < 0.0 {
            return Err(PyValueError::new_err(
                "the time budget must be a non-negative number of seconds",
            ));
        }

        if !grid_factor.is_finite() || !(0.0..=1.0).contains(&grid_factor) {
            return Err(PyValueError::new_err(
                "grid_factor must be between 0 (automatic) and 1 cell per texel",
            ));
        }

        if rotation_mode > ROTATION_STEPS {
            return Err(PyValueError::new_err("unknown rotation_mode"));
        }

        if scale_mode > SCALE_PRESERVE {
            return Err(PyValueError::new_err("unknown scale_mode"));
        }

        if density_mode > DENSITY_LARGEST {
            return Err(PyValueError::new_err("unknown density_mode"));
        }

        if !density_target.is_finite() || density_target < 0.0 {
            return Err(PyValueError::new_err(
                "density_target must be a non-negative texels-per-metre value",
            ));
        }

        if stack_offset > STACK_OFFSET_Y {
            return Err(PyValueError::new_err("unknown stack_offset"));
        }

        if lock_mode > LOCK_SELECTED {
            return Err(PyValueError::new_err("unknown lock_mode"));
        }

        Ok(PackSettings {
            resolution_x,
            resolution_y,
            search_seconds,
            stall_seconds,
            round_limit,
            seed,
            padding_texels,
            border_texels,
            grid_factor,
            rotation_mode,
            // Clamped and not rejected, so a file saved with a larger step count still loads.
            rotation_steps: rotation_steps.clamp(1, MAXIMUM_ROTATION_STEPS),
            allow_mirror,
            scale_mode,
            normalize_density,
            density_mode,
            density_target,
            stack_enabled,
            stack_offset,
            lock_mode,
            selected_faces_only,
            thread_count,
        })
    }
}

impl PackSettings {
    // A padding wider than the texture leaves no room for a second island, and a border wider than
    // the texture leaves none for the first. A padding that wide also makes each island's shape so
    // large that the first search round, which always runs whatever the time limit, can take minutes.
    pub fn check_fits_texture(&self) -> PyResult<()> {
        let longest = self.resolution_x.max(self.resolution_y);

        if self.padding_texels > longest || self.border_texels > longest {
            return Err(PyValueError::new_err(
                "the padding and border cannot be wider than the texture",
            ));
        }

        Ok(())
    }
}

// What the size solver needs besides a `PackSettings`. Padding is why it exists: a pack takes
// the padding already resolved, because its resolution never changes, but a solver changes
// the resolution with every candidate, so it must derive the padding again for each size.
// Manual values still come from the `PackSettings` it is given, so they have one source.
#[pyclass(module = "_native", from_py_object)]
#[derive(Clone)]
pub struct SolveSettings {
    pub padding_mode: u8,
    pub smallest_useful_size: u32,
    pub safety_gutter: u32,
    pub allow_non_pot: bool,
    pub minimum_size: u32,
    pub maximum_size: u32,
    // Its own time limit and not the pack's two, because a solve
    // is run once and waited for, where a pack is run many times.
    pub search_seconds: f32,
    // How far past its image a size may be and still be offered, as a fraction of the image's
    // area. A size within the tolerance fits if the islands lose that much texel area.
    pub tolerance: f32,
}

#[pymethods]
impl SolveSettings {
    #[new]
    #[pyo3(signature = (
        padding_mode = 1,
        smallest_useful_size = 128,
        safety_gutter = 2,
        allow_non_pot = false,
        minimum_size = 128,
        maximum_size = 8192,
        search_seconds = 15.0,
        tolerance = 0.0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        padding_mode: u8,
        smallest_useful_size: u32,
        safety_gutter: u32,
        allow_non_pot: bool,
        minimum_size: u32,
        maximum_size: u32,
        search_seconds: f32,
        tolerance: f32,
    ) -> PyResult<Self> {
        if padding_mode > PADDING_AUTOMATIC {
            return Err(PyValueError::new_err("unknown padding mode"));
        }

        if !search_seconds.is_finite() || search_seconds < 0.0 {
            return Err(PyValueError::new_err(
                "the time budget must be a non-negative number of seconds",
            ));
        }

        if !tolerance.is_finite() || !(0.0..=1.0).contains(&tolerance) {
            return Err(PyValueError::new_err("the tolerance must be between 0 and 1"));
        }

        if smallest_useful_size == 0 {
            return Err(PyValueError::new_err("the smallest useful size must be at least 1"));
        }

        if minimum_size == 0 || maximum_size < minimum_size {
            return Err(PyValueError::new_err("maximum_size must be at least minimum_size"));
        }

        if maximum_size > MAXIMUM_RESOLUTION {
            return Err(PyValueError::new_err("maximum_size is beyond any usable texture size"));
        }

        Ok(SolveSettings {
            padding_mode,
            smallest_useful_size,
            safety_gutter,
            allow_non_pot,
            minimum_size,
            maximum_size,
            search_seconds,
            tolerance,
        })
    }
}

// How many times a size can halve before the next mip would be smaller than `smallest_useful`.
fn mip_steps(size: u32, smallest_useful: u32) -> u32 {
    let mut steps = 0;
    let mut current = size;

    while current > 1 && current / 2 >= smallest_useful {
        current /= 2;
        steps += 1;
    }

    steps
}

// The gutter must stay `safety_gutter` texels wide down to the deepest mip whose longest
// axis is still useful, so it doubles once for each level above that mip. It is exported
// so that Python resolves a pack's padding with this rule and not with a copy of it.
#[pyfunction]
pub fn automatic_padding(width: u32, height: u32, smallest_useful_size: u32, safety_gutter: u32) -> (u32, u32) {
    let steps = mip_steps(width.max(height), smallest_useful_size);
    let padding = safety_gutter.saturating_mul(1 << steps);

    (padding, padding.div_ceil(2))
}

impl SolveSettings {
    fn automatic(&self, width: u32, height: u32) -> (u32, u32) {
        automatic_padding(width, height, self.smallest_useful_size, self.safety_gutter)
    }

    pub fn padding_texels(&self, settings: &PackSettings, width: u32, height: u32) -> u32 {
        if self.padding_mode == PADDING_MANUAL {
            return settings.padding_texels;
        }

        self.automatic(width, height).0
    }

    pub fn border_texels(&self, settings: &PackSettings, width: u32, height: u32) -> u32 {
        if self.padding_mode == PADDING_MANUAL {
            return settings.border_texels;
        }

        self.automatic(width, height).1
    }
}

// The occupancy grid a pass rasterises and places on. A pack searches on a coarse grid and settles the result on the
// texel grid, so the padding and the border are kept with the grid they belong to, and not read from the settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub width: u32,
    pub height: u32,
    pub padding: u32,
    pub border: u32,
}

impl PackSettings {
    pub fn texel_grid(&self) -> Grid {
        Grid {
            width: self.resolution_x,
            height: self.resolution_y,
            padding: self.padding_texels,
            border: self.border_texels,
        }
    }
}
