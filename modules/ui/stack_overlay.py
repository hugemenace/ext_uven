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
# UVen: Ray-traced map and texture baker with fast GPU UV packing
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


import bpy
import blf
import gpu
import numpy as np

from gpu.types import GPUBatch
from colorsys import hsv_to_rgb
from numpy.typing import NDArray
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any, NamedTuple, cast
from gpu_extras.batch import batch_for_shader
from bpy.types import Mesh, Scene, Object, Region, Depsgraph, SpaceImageEditor

from . import shared
from .. import native
from ...common import app_handlers
from ..native import NATIVE_AVAILABLE
from ...common.mesh_arrays import corner_uvs
from ..properties.pack_settings import UvenPackSettings
from ..lib.mesh_data import marshal_mesh, read_stack_groups
from ...common.meshes import resolve_uv_layer, temporary_mesh


# With Tile Offset at None, every member of a stack is placed exactly on the first member's footprint, so a stack
# cannot be seen. The fill shows which islands share a group, and the number is drawn on each island in a group.
FILL_ALPHA = 0.25
LABEL_SIZE = 32

# The number is drawn in black at these offsets before it is drawn in the group's colour,
# so it can be read against any island theme and any texture in the editor. The offsets
# include the corners and the edges, so that a diagonal stroke does not show through.
OUTLINE_PIXELS = 2
OUTLINE_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1), (0, -1), (1, -1),
    (-1, 0), (1, 0),
    (-1, 1), (0, 1), (1, 1),
)

# The members of a stack are on top of each other, so their numbers would be too.
# The numbers are merged by screen cell at the current zoom, so zooming in separates
# islands that are only close, and never islands that are on top of each other.
CLUSTER_CELLS = 1.2

# Users make groups with consecutive numbers, so the hue steps by the golden
# ratio, which puts neighbouring groups on opposite sides of the colour wheel.
HUE_STEP = 0.6180339887

FILL_SATURATION = 0.8
LABEL_SATURATION = 0.45


# One mesh's stacked triangle corners, in UV space, with each corner's stack
# group, each triangle's source face, and the mesh as the native module reads it.
class _MeshRead(NamedTuple):
    corners: NDArray[np.float32]
    corner_groups: NDArray[np.int32]
    polygons: NDArray[np.int32]
    native_mesh: "native.PackMesh"


class _Label(NamedTuple):
    u: float
    v: float
    group: int


class _State(NamedTuple):
    fill: GPUBatch
    labels: list[_Label]


# The names of the meshes in Edit Mode, and the UV map.
_StateKey = tuple[tuple[str, ...], str]


@dataclass
class _StackOverlay:
    fill_handle: object | None = None
    label_handle: object | None = None
    state: _State | None = None
    state_key: _StateKey | None = None


_overlay = _StackOverlay()


def set_enabled(enabled: bool) -> None:
    if enabled and _overlay.fill_handle is None:
        _overlay.fill_handle = SpaceImageEditor.draw_handler_add(_draw_fill, (), "WINDOW", "POST_VIEW")
        _overlay.label_handle = SpaceImageEditor.draw_handler_add(_draw_labels, (), "WINDOW", "POST_PIXEL")
    elif not enabled and _overlay.fill_handle is not None:
        SpaceImageEditor.draw_handler_remove(_overlay.fill_handle, "WINDOW")
        SpaceImageEditor.draw_handler_remove(_overlay.label_handle, "WINDOW")
        _overlay.fill_handle = None
        _overlay.label_handle = None

    invalidate()


def invalidate() -> None:
    _overlay.state = None
    _overlay.state_key = None

    refresh()


def refresh() -> None:
    shared.redraw_areas("IMAGE_EDITOR")


def _settings() -> UvenPackSettings | None:
    uven = getattr(bpy.context.scene, "uven", None)

    return None if uven is None else cast(UvenPackSettings, uven.pack)


# The handler runs for every Image Editor, so the UV Editor is picked
# out here. Stacks are marked on faces, which only exist in Edit Mode.
def _is_drawable() -> bool:
    settings = _settings()

    if settings is None or not settings.show_stacks or not NATIVE_AVAILABLE:
        return False

    area = bpy.context.area

    return area is not None and area.ui_type == "UV" and bpy.context.mode == "EDIT_MESH"


def _draw_fill() -> None:
    if not _is_drawable():
        return

    state = _resolve_state()

    if state is None:
        return

    gpu.state.blend_set("ALPHA")
    state.fill.draw(gpu.shader.from_builtin("SMOOTH_COLOR"))
    gpu.state.blend_set("NONE")


def _draw_labels() -> None:
    if not _is_drawable():
        return

    state = _resolve_state()

    if state is None:
        return

    region = bpy.context.region

    if region is None:
        return

    preferences = bpy.context.preferences
    assert preferences is not None

    font_id = 0
    size = LABEL_SIZE * preferences.system.ui_scale
    blf.size(font_id, size)

    for x, y, group in _cluster(state.labels, region, size * CLUSTER_CELLS):
        text = str(group)
        width, height = blf.dimensions(font_id, text)

        _draw_text(font_id, x - width / 2.0, y - height / 2.0, text, _label_colour(group))


# One cache for both passes. In Edit Mode, the mesh datablock's UV layer is empty, because the UVs are in the
# bmesh. So the evaluated mesh is the only place a vectorised read can get the UVs on screen, and it also carries
# `uven_stack`. The key holds what the depsgraph handler cannot detect: which meshes are in Edit Mode and which
# UV map the packer uses. Every other change arrives as a depsgraph update, which invalidates the cache.
def _resolve_state() -> _State | None:
    settings = _settings()

    if settings is None:
        return None

    objects = [obj for obj in (bpy.context.objects_in_mode or ()) if obj.type == "MESH"]

    if not objects:
        return None

    key = (tuple(obj.name for obj in objects), settings.uv_map)

    if _overlay.state is not None and _overlay.state_key == key:
        return _overlay.state

    _overlay.state = _build_state(objects, settings)
    _overlay.state_key = key

    return _overlay.state


def _build_state(objects: Sequence[Object], settings: UvenPackSettings) -> _State | None:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    reads: list[_MeshRead] = []

    for obj in objects:
        with temporary_mesh(obj, depsgraph) as mesh:
            read = _read_mesh(mesh, obj, settings)

            if read is not None:
                reads.append(read)

    if not reads:
        return None

    corners = np.concatenate([read.corners for read in reads])
    corner_groups = np.concatenate([read.corner_groups for read in reads])

    return _State(_build_batch(corners, corner_groups), _build_labels(reads, settings))


# Triangle corners and not faces, because a batch draws corners and the marshalled mesh is indexed
# by them. Faces outside a group are dropped here, so everything after this is stacked geometry
# only. The source faces are kept, because they place the island analysis back on screen.
def _read_mesh(mesh: Mesh, obj: Object, settings: UvenPackSettings) -> _MeshRead | None:
    uv_layer = resolve_uv_layer(mesh, settings.uv_map)

    if uv_layer is None or len(mesh.polygons) == 0:
        return None

    face_groups = read_stack_groups(mesh)

    if not face_groups.any():
        return None

    mesh.calc_loop_triangles()

    triangle_loops = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    triangle_polygons = np.empty(len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("loops", triangle_loops)
    mesh.loop_triangles.foreach_get("polygon_index", triangle_polygons)

    triangle_groups = face_groups[triangle_polygons]
    stacked = triangle_groups > 0

    if not stacked.any():
        return None

    # The UVs are read before `marshal_mesh` reads the pin and selection flags, because
    # creating those flags reallocates the array the layer points into. See `PackTarget`.
    uvs = corner_uvs(uv_layer).reshape(-1, 2)
    loops = triangle_loops.reshape(-1, 3)[stacked].ravel()

    return _MeshRead(
        uvs[loops],
        np.repeat(triangle_groups[stacked], 3),
        triangle_polygons[stacked],
        marshal_mesh(mesh, uv_layer, obj.matrix_world),
    )


def _build_batch(corners: NDArray[np.float32], corner_groups: NDArray[np.int32]) -> GPUBatch:
    positions = np.zeros((corners.shape[0], 3), dtype=np.float32)
    positions[:, :2] = corners
    colours = np.empty((corners.shape[0], 4), dtype=np.float32)
    colours[:, 3] = FILL_ALPHA

    for group in np.unique(corner_groups):
        colours[corner_groups == group, :3] = _fill_colour(int(group))

    return batch_for_shader(
        gpu.shader.from_builtin("SMOOTH_COLOR"),
        "TRIS",
        cast(Any, {"pos": positions, "color": colours}),
    )


# One label per island, at the island's own centre, so a stack that was offset by a tile is numbered where it
# is. The native module decides which faces make an island, so these are the same islands a pack would see.
# The labels are in UV space, because only UV space can be cached: the position on screen depends on the zoom.
def _build_labels(reads: Sequence[_MeshRead], settings: UvenPackSettings) -> list[_Label]:
    selection = native.island_selection(
        [read.native_mesh for read in reads],
        native.PackSettings(
            resolution_x=settings.resolution_x,
            resolution_y=settings.resolution_y,
            selected_faces_only=False,
        ),
    )

    groups = np.asarray(selection.stack_groups, dtype=np.int32)
    sums = np.zeros((groups.size, 2), dtype=np.float64)
    counts = np.zeros(groups.size, dtype=np.float64)

    for index, read in enumerate(reads):
        # One island index per corner, and then only the corners in an island, since a degenerate face belongs to none.
        islands = np.repeat(selection.mesh_polygons(index)[read.polygons], 3)
        found = islands >= 0
        islands = islands[found]

        for axis in (0, 1):
            sums[:, axis] += np.bincount(islands, weights=read.corners[found, axis], minlength=groups.size)

        counts += np.bincount(islands, minlength=groups.size)

    labelled = (groups > 0) & (counts > 0)
    centres = sums[labelled] / counts[labelled].reshape(-1, 1)

    return [_Label(float(u), float(v), int(group)) for (u, v), group in zip(centres, groups[labelled], strict=True)]


# Two versions of the same hue: the eye groups islands by the fill, and the number must stay readable on top of it.
def _fill_colour(group: int) -> tuple[float, float, float]:
    return hsv_to_rgb((group * HUE_STEP) % 1.0, FILL_SATURATION, 1.0)


def _label_colour(group: int) -> tuple[float, float, float]:
    return hsv_to_rgb((group * HUE_STEP) % 1.0, LABEL_SATURATION, 1.0)


# Screen cells at the size the numbers are drawn. Each cell gets one
# number per group, placed at the mean of the labels it replaces.
def _cluster(labels: Sequence[_Label], region: Region, radius: float) -> list[tuple[float, float, int]]:
    cells: dict[tuple[int, int, int], list[float]] = {}

    for u, v, group in labels:
        x, y = region.view2d.view_to_region(u, v, clip=False)
        cell = cells.setdefault((group, int(x // radius), int(y // radius)), [0.0, 0.0, 0.0])
        cell[0] += x
        cell[1] += y
        cell[2] += 1.0

    return [(x_sum / count, y_sum / count, group) for (group, _, _), (x_sum, y_sum, count) in cells.items()]


def _draw_text(font_id: int, x: float, y: float, text: str, colour: tuple[float, float, float]) -> None:
    blf.color(font_id, 0.0, 0.0, 0.0, 1.0)

    for offset_x, offset_y in OUTLINE_OFFSETS:
        blf.position(font_id, x + offset_x * OUTLINE_PIXELS, y + offset_y * OUTLINE_PIXELS, 0.0)
        blf.draw(font_id, text)

    red, green, blue = colour
    blf.color(font_id, red, green, blue, 1.0)
    blf.position(font_id, x, y, 0.0)
    blf.draw(font_id, text)


# The rebuild waits for the next draw, so an invalidation while
# the overlay is off or its editor is closed costs nothing.
@bpy.app.handlers.persistent
def _depsgraph_handler(scene: Scene, depsgraph: Depsgraph) -> None:
    if _overlay.fill_handle is not None and shared.objects_changed(depsgraph, transforms=False):
        invalidate()


# Draw handlers do not survive a file load, so the overlay is turned on again if the opened scene has it on.
@bpy.app.handlers.persistent
def _load_handler(path: str) -> None:
    settings = _settings()

    set_enabled(settings is not None and settings.show_stacks)


def register() -> None:
    app_handlers.add(bpy.app.handlers.depsgraph_update_post, _depsgraph_handler)
    app_handlers.add(bpy.app.handlers.load_post, _load_handler)


def unregister() -> None:
    set_enabled(False)

    app_handlers.remove(bpy.app.handlers.depsgraph_update_post, _depsgraph_handler)
    app_handlers.remove(bpy.app.handlers.load_post, _load_handler)
