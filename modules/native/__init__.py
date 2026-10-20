# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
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

    # Why this machine cannot bake, or `None` if it can. The survey runs once and
    # is cached, so a poll can call this at redraw rate. It creates no device.
    def gpu_problem() -> Optional[str]: ...

    def gpu_compute_problem() -> Optional[str]: ...

ORDER = -90

NATIVE_AVAILABLE: bool = False


def native_path() -> Path:
    return binary_path(Path(__file__).parent)


def register() -> None:
    global NATIVE_AVAILABLE

    # Other groups import `NATIVE_AVAILABLE` by name, so it keeps a constant's name although registration sets it.
    NATIVE_AVAILABLE = load_into(globals())  # pyright: ignore[reportConstantRedefinition]
