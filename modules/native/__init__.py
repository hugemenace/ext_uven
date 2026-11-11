#
#     ▗ ▐▖  ▂▏  ▃▅ ▄▇▛▀▔
#    ▕█▁█▏▟▘▓▌▗▓▀▁ █▙▅▏
#    ▟█▜▓▕█▕█▘▓▘▝▒▏█▒▃▄▖ ▂           ▁  ▂▂▃▅▆▇▛
#    ▟▌▟▌▕█▓▀ ▜▅▆▛ ▀▀▔▔ ▟▓▏  ▅▅   ▄▇█▓▀▐██▛▀▀▔
#    ▔▏▓▘▕▃   ▁▂▂▄▄ ▃  ▗█▛  ▟█▓ ▕██▀▔  ▓█▂▃▖
#   ▗▆▖  ▓█▏▗▇█▒▛▀▔▐█▙ ▟▓▏ ▟█▜█▂▟█▏    ██▀▀▔
#   ███▏▟██▏▟█▒▂▂  ▓██▌█▛▗▆███▒▛▜█▄▂▂▃▃█▙▄▄▄▄▏
#  ▗██▒▓███▏██▓▛▘ ▕█████▌▐█▀▔▐█▙ ▀▜▓▛▀▔▀▀▀▀▔▔
#  ▟█▘██▛▓█▏█▙▂▂▃▃▕██░██▏▝▘  ▕██
#  █▌ ▝▘ ██▏▜▛▛▀▀▔ ▔▔ ▐█▏
#  ▝▏    ▜█▖
#        ▝█▏
#
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


from pathlib import Path
from typing import TYPE_CHECKING

from ...common.native import load_into, binary_path


# `register()` adds the native module's exports to this module's globals.
# These declarations give them types and have no runtime definition.
if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any, Optional

    ROTATION_NONE: int
    ROTATION_AXIS_ALIGNED: int
    ROTATION_STEPS: int
    SCALE_TO_FIT: int
    SCALE_PRESERVE: int
    DENSITY_TARGET: int
    DENSITY_MEAN: int
    DENSITY_LARGEST: int
    STACK_OFFSET_NONE: int
    STACK_OFFSET_X: int
    STACK_OFFSET_Y: int
    LOCK_NONE: int
    LOCK_PINNED: int
    LOCK_SELECTED: int
    PADDING_MANUAL: int
    PADDING_AUTOMATIC: int

    HIT_CLOSEST: int
    HIT_FRONT_FACING: int
    HIT_BEST_ALIGNED: int
    HIT_MATCH_ID: int
    MAXIMUM_RESOLUTION: int
    MAXIMUM_SHADE_SSAA: int
    AXIS_Z_UP: int
    AXIS_Y_UP: int
    SPACE_WORLD: int
    SPACE_OBJECT: int
    ID_SOURCE_SLOT: int
    ID_SOURCE_VIEWPORT: int
    EXPOSURE_CONTACT: int
    EXPOSURE_DISTANCE: int
    SOURCE_NONE: int
    SOURCE_CONSTANT: int
    SOURCE_BUFFER: int
    SWIZZLE_RED: int
    SWIZZLE_GREEN: int
    SWIZZLE_BLUE: int
    SWIZZLE_ALPHA: int
    SWIZZLE_LUMINANCE: int
    DITHER_OFF: int
    DITHER_STANDARD: int
    DITHER_NORMAL_MAP: int

    BAKE_STAGE_PREPARING: int
    BAKE_STAGE_TRACING: int
    BAKE_STAGE_CURVATURE: int
    BAKE_STAGE_WRITING: int

    MAP_NORMAL: int
    MAP_NORMAL_OBJECT: int
    MAP_POSITION: int
    MAP_HEIGHT: int
    MAP_MATERIAL_ID: int
    MAP_WIREFRAME: int
    MAP_AMBIENT_OCCLUSION: int
    MAP_THICKNESS: int
    MAP_BENT_NORMAL: int
    MAP_CURVATURE: int
    MAP_CONVEXITY: int
    MAP_CONCAVITY: int
    MAP_DERIVATIVE: int
    MAP_TRANSFER: int
    MAP_OBJECT_ID: int
    MAP_EXPOSURE: int

    def version() -> str: ...

    class PackMesh:
        corner_count: int
        triangle_count: int

        def __init__(
            self,
            triangle_loops: Any,
            triangle_vertices: Any,
            triangle_polygons: Any,
            corner_uvs: Any,
            vertex_positions: Any,
            polygon_selection: Any,
            corner_pinned: Any,
            corner_selected: Any,
            polygon_stack_group: Any,
        ) -> None: ...

    class PackSettings:
        def __init__(
            self,
            resolution_x: int,
            resolution_y: int,
            search_seconds: float = 10.0,
            stall_seconds: float = 3.0,
            round_limit: int = 0,
            seed: int = 0,
            padding_texels: int = 16,
            border_texels: int = 16,
            grid_factor: float = 0.0,
            rotation_mode: int = 0,
            rotation_steps: int = 4,
            allow_mirror: bool = False,
            scale_mode: int = 0,
            normalize_density: bool = False,
            density_mode: int = 0,
            density_target: float = 2048.0,
            stack_enabled: bool = False,
            stack_offset: int = 0,
            lock_mode: int = 0,
            selected_faces_only: bool = False,
            thread_count: int = 0,
        ) -> None: ...

    class SolveSettings:
        def __init__(
            self,
            padding_mode: int = 1,
            smallest_useful_size: int = 128,
            safety_gutter: int = 2,
            allow_non_pot: bool = False,
            minimum_size: int = 128,
            maximum_size: int = 8192,
            search_seconds: float = 15.0,
            tolerance: float = 0.0,
        ) -> None: ...

    # One layout that the search found. The operator writes each one to the
    # mesh as it arrives, so Esc stops the search and does not cancel it.
    class PackImprovement:
        island_count: int
        stacked_count: int
        locked_count: int
        scale: float
        fill: float
        mesh_count: int
        density_minimum: float
        density_maximum: float
        density_mean: float
        density_target: float
        settle_failure: Optional[str]

        def mesh_uvs(self, index: int) -> Any: ...

    # How the search ended. It holds no UVs, because they were written to the mesh as the search found them.
    class PackResult:
        error: Optional[str]
        error_island: Optional[int]
        error_detail: Optional[str]
        island_count: int
        stacked_count: int
        locked_count: int
        packs_tried: int
        time_to_best_ms: float
        rejected_layouts: int
        duration_ms: float

    class IslandSelection:
        mesh_count: int
        island_count: int
        selected: list[bool]
        stack_groups: list[int]

        def mesh_polygons(self, index: int) -> Any: ...

    def island_selection(meshes: Sequence[PackMesh], settings: PackSettings) -> IslandSelection: ...

    def automatic_padding(
        width: int,
        height: int,
        smallest_useful_size: int,
        safety_gutter: int,
    ) -> tuple[int, int]: ...

    class PackJob:
        def __init__(self, meshes: Sequence[PackMesh], settings: PackSettings) -> None: ...
        def start(self) -> None: ...
        # Packs tried, elapsed milliseconds, the best layout's fill and scale,
        # milliseconds to the best layout, and the number of improvements.
        def stats(self) -> tuple[int, int, float, float, int, int]: ...
        def take_improvement(self) -> Optional[PackImprovement]: ...
        def stop(self) -> None: ...
        def is_finished(self) -> bool: ...
        def take_result(self) -> PackResult: ...

    class SolveCandidate:
        resolution_x: int
        resolution_y: int
        padding_px: int
        border_px: int
        status: str
        fill: float
        density: float

    class SolveResult:
        error: Optional[str]
        message: Optional[str]
        winner: Optional[int]
        packs_run: int
        duration_ms: float
        candidates: list[SolveCandidate]

    class SolveJob:
        def __init__(
            self,
            meshes: Sequence[PackMesh],
            settings: PackSettings,
            solve_settings: SolveSettings,
        ) -> None: ...

        def start(self) -> None: ...
        def progress(self) -> tuple[int, int]: ...
        def cancel(self) -> None: ...
        def is_finished(self) -> bool: ...
        def take_result(self) -> SolveResult: ...

    class BakeMesh:
        triangle_count: int
        corner_count: int
        vertex_count: int

        def __init__(
            self,
            triangle_loops: Any,
            triangle_vertices: Any,
            triangle_polygons: Any,
            vertex_positions: Any,
            corner_normals: Any,
            corner_uvs: Optional[Any] = None,
            corner_tangents: Optional[Any] = None,
            bitangent_signs: Optional[Any] = None,
            polygon_materials: Optional[Any] = None,
            attribute: Optional[Any] = None,
            attribute_corners: bool = False,
        ) -> None: ...

    class BakeGroup:
        def __init__(
            self,
            low: BakeMesh,
            highs: Sequence[BakeMesh],
            cage_minimum: float = 0.0,
            cage_maximum: float = 0.1,
            cage_inward: float = 0.1,
            bevel_radius: float = 0.0,
            bevel_samples: int = 4,
            bevel_convex_only: bool = False,
            isolate: bool = False,
        ) -> None: ...

    class BakeSettings:
        def __init__(
            self,
            resolution_x: int,
            resolution_y: int,
            maps: Sequence[int],
            map_paths: Sequence[str],
            ssaa: int = 1,
            cage_map: Optional[Any] = None,
            cage_map_size: tuple[int, int] = (0, 0),
            occluders: Sequence[Any] = (),
            average_sources: bool = False,
            skew_map: Optional[Any] = None,
            skew_map_size: tuple[int, int] = (0, 0),
            hit_policy: int = 1,
            max_hit_angle: Optional[float] = None,
            cull_backfaces: bool = False,
            max_ray_distance: float = 0.0,
            flip_x: bool = False,
            flip_y: bool = False,
            flip_z: bool = False,
            axis: int = 0,
            normal_space: int = 1,
            position_space: int = 1,
            height_extent: Optional[float] = None,
            wireframe_thickness: float = 0.01,
            curvature_scale: Optional[float] = None,
            position_scale: Optional[float] = None,
            derivative_scale: float = 1.0,
            id_source: int = 0,
            material_colours: Optional[Any] = None,
            object_from_world: Optional[Any] = None,
            object_normals_from_world: Optional[Any] = None,
            bent_tangent_space: bool = True,
            bent_hemisphere: bool = True,
            occlusion_rays: int = 64,
            occlusion_distance: float = 0.0,
            occlusion_cone: Optional[float] = None,
            occlusion_bias: float = 0.001,
            occlusion_cull_backfaces: bool = False,
            thickness_distance: float = 0.0,
            exposure_mode: int = 0,
            exposure_falloff: float = 0.0,
            exposure_spread: Optional[float] = None,
            seam_dilation: bool = True,
            smooth_dilation: bool = False,
            bit_depth: int = 8,
            thread_count: int = 0,
        ) -> None: ...

    class ShadeSettings:
        def __init__(
            self,
            resolution_x: int,
            resolution_y: int,
            ssaa: int = 1,
            flip_x: bool = False,
            flip_y: bool = False,
            flip_z: bool = False,
            seam_dilation: bool = True,
            smooth_dilation: bool = False,
            thread_count: int = 0,
        ) -> None: ...

    class OutputChannel:
        def __init__(
            self,
            source: int = 0,
            key: Optional[str] = None,
            swizzle: int = 0,
            invert: bool = False,
            constant: float = 0.0,
        ) -> None: ...

    class OutputBake:
        valid_texels: int
        misses: int
        overlaps: int
        skipped_triangles: int

        def __init__(self, low: BakeMesh, settings: ShadeSettings) -> None: ...
        def add_socket(self, key: str, shaded: Any) -> None: ...
        def add_constant(self, key: str, value: tuple[float, float, float]) -> None: ...
        def add_sheet(self, key: str, pixels: Any, width: int, height: int) -> None: ...
        def has_source(self, key: str) -> bool: ...

        def write(
            self,
            output_path: str,
            channels: Sequence[OutputChannel],
            bit_depth: int = 8,
            srgb: bool = False,
            normal_key: Optional[str] = None,
            dither: int = 0,
        ) -> "BakeResult": ...

    class BakeResult:
        error: Optional[str]
        output_path: str
        output_paths: list[str]
        height_extent: float
        curvature_scale: float
        position_scale: float
        resolution_x: int
        resolution_y: int
        duration_ms: float
        valid_texels: int
        hits: int
        recovered: int
        nearest: int
        misses: int
        dilated_texels: int
        overlaps: int
        shared_texels: int
        triangles_outside: int
        triangles_degenerate: int
        # `(label, milliseconds, calls)`, one entry per phase.
        timings: list[tuple[str, float, int]]
        counters: list[tuple[str, int]]

    class BakeJob:
        def __init__(self, groups: Sequence[BakeGroup], settings: BakeSettings) -> None: ...
        def start(self) -> None: ...
        def progress(self) -> tuple[int, int]: ...
        # `(stage, step)`: the stage is one of the `BAKE_STAGE_` constants. While tracing,
        # the step is the index of the group, and while writing, the index of the map.
        def stage(self) -> tuple[int, int]: ...
        def cancel(self) -> None: ...
        def is_finished(self) -> bool: ...
        def take_result(self) -> BakeResult: ...

    def averaged_normals(vertex_positions: Any, triangle_vertices: Any) -> Any: ...

    # Each output vertex, triangle and corner as the index of the input element it came from,
    # the triangles as output vertex indices, and each corner's normal. Every array is flat.
    class PlanarDecimation:
        vertex_sources: Any
        triangle_vertices: Any
        triangle_sources: Any
        corner_sources: Any
        corner_normals: Any

    def planar_decimate(
        vertex_positions: Any,
        triangle_vertices: Any,
        triangle_loops: Any,
        corner_normals: Any,
        triangle_groups: Any,
        sharp_edges: Any,
        max_angle: float,
        margin: int,
    ) -> PlanarDecimation: ...

    def clear_bvh_cache() -> int: ...

    def bvh_cache_size() -> int: ...

    # The structures held and their bytes on the card, or `None` while a bake holds the cache.
    def bvh_cache_usage() -> Optional[tuple[int, int]]: ...

    def hue_colour(slot: int) -> list[float]: ...

    # Why this machine cannot bake, or `None` if it can. The survey runs once and is
    # cached, because `ctx_gpu_can_bake` calls this at redraw rate. It creates no device.
    def gpu_problem() -> Optional[str]: ...

    def gpu_compute_problem() -> Optional[str]: ...

    # The survey on a thread of its own, started at registration, and waited for at unregistration, which Blender
    # runs as it quits. The driver must not be unloaded while the survey is inside it, or the exit deadlocks.
    def start_gpu_survey() -> None: ...

    def finish_gpu_survey() -> None: ...

ORDER = -90

NATIVE_AVAILABLE: bool = False


def native_path() -> Path:
    return binary_path(Path(__file__).parent)


def register() -> None:
    global NATIVE_AVAILABLE

    # Other groups import `NATIVE_AVAILABLE` by name, so it keeps a constant's name although registration sets it.
    NATIVE_AVAILABLE = load_into(globals())  # pyright: ignore[reportConstantRedefinition]

    if NATIVE_AVAILABLE:
        start_gpu_survey()


# Blender disables every add-on as it quits, and a survey still running then deadlocks the exit (`finish_gpu_survey`).
def unregister() -> None:
    if NATIVE_AVAILABLE:
        finish_gpu_survey()
