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
import gpu
import hashlib
import numpy as np

from gpu.types import GPUBatch
from numpy.typing import NDArray
from dataclasses import dataclass
from typing import Any, NamedTuple, cast
from gpu_extras.batch import batch_for_shader
from bpy.types import Mesh, Image, Scene, Object, Depsgraph, SpaceView3D, MeshUVLoopLayer

from . import shared
from .. import native
from ...common import images
from ...common import app_handlers
from ..properties.bake_set import UvenBakeSet
from ..properties.bake_group import UvenBakeGroup
from ...common.meshes import resolve_uv_layer, temporary_mesh
from ...common.mesh_arrays import corner_uvs, world_positions


SHELL_COLOUR = (0.35, 0.65, 1.0, 0.25)

# How often the cage map is read again while a brush is out. See `_poll_paint`.
PAINT_POLL_SECONDS = 0.25


class _Geometry(NamedTuple):
    positions: NDArray[np.float32]
    triangles: NDArray[np.int32]
    normals: NDArray[np.float32]
    vertex_uvs: NDArray[np.float32]


# The low-poly's name and the UV map.
_GeometryKey = tuple[str, str]

# The geometry key, the cage map's name and the paint token.
_WeightsKey = tuple[_GeometryKey | None, str, bytes | None]

# The weights key and the group's two cage distances.
_BatchKey = tuple[_WeightsKey | None, float, float]


@dataclass
class _Shell:
    handle: object | None = None
    geometry: _Geometry | None = None
    geometry_key: _GeometryKey | None = None
    weights: NDArray[np.float32] | None = None
    weights_key: _WeightsKey | None = None
    batch: GPUBatch | None = None
    key: _BatchKey | None = None
    # The cage map's pixels as `_poll_paint` last read them. It is part of the
    # weights key, so a stroke rebuilds the shell the same way as any other change.
    paint_token: bytes | None = None


_shell = _Shell()


def set_enabled(enabled: bool) -> None:
    if enabled and _shell.handle is None:
        _shell.handle = SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")

        if not bpy.app.timers.is_registered(_poll_paint):
            bpy.app.timers.register(_poll_paint, persistent=True)
    elif not enabled and _shell.handle is not None:
        SpaceView3D.draw_handler_remove(_shell.handle, "WINDOW")
        _shell.handle = None

        if bpy.app.timers.is_registered(_poll_paint):
            bpy.app.timers.unregister(_poll_paint)

    invalidate()


# This clears what the keys cannot detect: the evaluated mesh, which a modifier or a transform
# changes under the same object name, and the map sample, which a paint stroke changes under
# the same image name. The shell built from them is cleared too, because its key holds the same
# values after the rebuild. Every other change rebuilds through the keys in `_resolve_batch`.
def invalidate() -> None:
    _shell.geometry = None
    _shell.geometry_key = None
    _shell.weights = None
    _shell.weights_key = None
    _shell.batch = None
    _shell.key = None

    refresh()


def refresh() -> None:
    shared.redraw_areas("VIEW_3D")


def _settings() -> UvenBakeSet | None:
    uven = getattr(bpy.context.scene, "uven", None)

    return None if uven is None else cast(UvenBakeSet, uven.bake_set)


def _draw() -> None:
    settings = _settings()

    if settings is None or not settings.show_cage:
        return

    # The active group is resolved once here and passed down, so only this function handles a missing shell.
    group = settings.active_group()

    if group is None or group.low is None:
        return

    batch = _resolve_batch(settings, group, group.low)

    if batch is None:
        return

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")

    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.face_culling_set("NONE")

    shader.uniform_float("color", SHELL_COLOUR)
    batch.draw(shader)

    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


# There are three caches, because the shell's inputs change at three different rates. Each cache's key contains the
# key of the one above it, so a change higher up also rebuilds the caches below it, with nothing cleared by hand.
#
#   geometry  the evaluated mesh, its averaged normals and its per-vertex UVs. A modifier or a
#             transform changes it, and the depsgraph handler catches that.
#   weights   one cage map sample per vertex. A brush stroke changes it, which nothing catches, so
#             `_poll_paint` puts a token in the key.
#   batch     the shell itself. The group's two distances change it, while a slider is dragged.
#
# So a slider drag costs one multiply-add over the vertices and an upload, with no mesh evaluation and no image read.
def _resolve_batch(settings: UvenBakeSet, group: UvenBakeGroup, low: Object) -> GPUBatch | None:
    geometry = _resolve_geometry(settings, low)

    if geometry is None:
        return None

    weights = _resolve_weights(settings, geometry)

    if weights is None and settings.cage_map is not None:
        return None

    key = (_shell.weights_key, group.cage_minimum, group.cage_maximum)

    if _shell.batch is not None and _shell.key == key:
        return _shell.batch

    _shell.batch = _build_batch(geometry, weights, group)
    _shell.key = key

    return _shell.batch


# The active group's low-poly is in the key, so switching groups rebuilds the shell without a handler of its own.
def _resolve_geometry(settings: UvenBakeSet, low: Object) -> _Geometry | None:
    key = (low.name, settings.uv_map)

    if _shell.geometry is not None and _shell.geometry_key == key:
        return _shell.geometry

    _shell.geometry = _build_geometry(settings, low)
    _shell.geometry_key = key

    return _shell.geometry


def _resolve_weights(settings: UvenBakeSet, geometry: _Geometry) -> NDArray[np.float32] | None:
    key = (_shell.geometry_key, getattr(settings.cage_map, "name", ""), _shell.paint_token)

    if _shell.weights is not None and _shell.weights_key == key:
        return _shell.weights

    _shell.weights = None if settings.cage_map is None else _sample_map(settings.cage_map, geometry.vertex_uvs)
    _shell.weights_key = key

    return _shell.weights


# Everything the shell is built from that a brush stroke or a cage distance does not change.
def _build_geometry(settings: UvenBakeSet, low: Object) -> _Geometry | None:
    depsgraph = bpy.context.evaluated_depsgraph_get()

    with temporary_mesh(low, depsgraph) as mesh:
        if len(mesh.polygons) == 0:
            return None

        uv_layer = resolve_uv_layer(mesh, settings.uv_map)

        if uv_layer is None:
            return None

        mesh.calc_loop_triangles()

        triangles = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", triangles)

        positions = world_positions(mesh, low.matrix_world).reshape(-1, 3)

        # The shell follows the averaged normals, because the rays are cast along them. Blender's own vertex
        # normals would draw a shell that splits at every hard edge, which the averaging exists to prevent.
        normals = native.averaged_normals(
            np.ascontiguousarray(positions.ravel(), dtype=np.float32),
            triangles,
        ).reshape(-1, 3)

        return _Geometry(positions, triangles, normals, _vertex_uvs(mesh, uv_layer, positions.shape[0]))


def _build_batch(geometry: _Geometry, weights: NDArray[np.float32] | None, group: UvenBakeGroup) -> GPUBatch:
    positions, triangles, normals, _ = geometry
    shell = positions + normals * _offsets(group, weights, positions.shape[0]).reshape(-1, 1)

    return batch_for_shader(
        gpu.shader.from_builtin("UNIFORM_COLOR"),
        "TRIS",
        cast(Any, {"pos": shell.astype(np.float32)}),
        indices=triangles.reshape(-1, 3),
    )


# One distance per vertex, resolved the same way as the bake: the set's painted map between the group's two
# offsets. With no map assigned, that is the maximum everywhere, which is also what a missing map means to
# the bake. An unpainted map is mid-grey and reads as the middle of the range (`paint_maps.CREATED_AT`).
def _offsets(group: UvenBakeGroup, weights: NDArray[np.float32] | None, vertex_count: int) -> NDArray[np.float32]:
    if weights is None:
        return np.full(vertex_count, group.cage_maximum, dtype=np.float32)

    return group.cage_minimum + (group.cage_maximum - group.cage_minimum) * weights


# One UV per vertex and not per corner, because this is a viewport shell and not the bake's
# sample. The UVs are kept with the geometry, so a brush stroke only reads the image again.
def _vertex_uvs(mesh: Mesh, uv_layer: MeshUVLoopLayer, vertex_count: int) -> NDArray[np.float32]:
    corner_verts = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)

    uvs = corner_uvs(uv_layer).reshape(-1, 2)
    vertex_uvs = np.zeros((vertex_count, 2), dtype=np.float32)
    vertex_uvs[corner_verts] = uvs

    return vertex_uvs


# The shell is only drawn in the viewport, so it samples the nearest texel and not bilinearly as the bake does.
def _sample_map(image: Image, vertex_uvs: NDArray[np.float32]) -> NDArray[np.float32] | None:
    width, height = images.image_size(image)
    values = images.read_data_values(image)

    if values.size != width * height:
        return None

    x = np.clip((vertex_uvs[:, 0] * width).astype(np.int32), 0, width - 1)
    y = np.clip((vertex_uvs[:, 1] * height).astype(np.int32), 0, height - 1)

    return values[y * width + x]


# Blender has no notification for a changed image, and the depsgraph does not report pixel edits: a write to
# `image.pixels` runs `depsgraph_update_post` with an empty update list, so there is nothing to filter on. A stroke
# can only be detected by reading the pixels, so they are polled. The poll only runs while a brush is out, and it
# compares a hash and not a copy. The read takes longer for a larger map, so a very large map slows the viewport down.
def _poll_paint() -> float | None:
    if _shell.handle is None:
        return None

    settings = _settings()

    if settings is None or not settings.show_cage or settings.cage_map is None or not _is_painting():
        return PAINT_POLL_SECONDS

    token = hashlib.blake2b(images.read_data_values(settings.cage_map).tobytes(), digest_size=8).digest()

    if token != _shell.paint_token:
        _shell.paint_token = token
        refresh()

    return PAINT_POLL_SECONDS


# Texture Paint in the viewport, or an Image Editor with a brush out. The second needs its
# own check, because painting a map in the Image Editor leaves the object in Object Mode.
def _is_painting() -> bool:
    if bpy.context.mode == "PAINT_TEXTURE":
        return True

    window_manager = bpy.context.window_manager

    if window_manager is None:
        return False

    for window in window_manager.windows:
        for area in window.screen.areas:
            if area.type == "IMAGE_EDITOR" and getattr(area.spaces.active, "mode", "") == "PAINT":
                return True

    return False


# The batch is only rebuilt on the next draw, and only if the overlay is on, so this handler is cheap.
@bpy.app.handlers.persistent
def _depsgraph_handler(scene: Scene, depsgraph: Depsgraph) -> None:
    if _shell.handle is not None and shared.objects_changed(depsgraph, transforms=True):
        invalidate()


# Draw handlers do not survive a file load, so the overlay is turned on again if the opened scene has it on.
@bpy.app.handlers.persistent
def _load_handler(path: str) -> None:
    settings = _settings()

    set_enabled(settings is not None and settings.show_cage)


def register() -> None:
    app_handlers.add(bpy.app.handlers.depsgraph_update_post, _depsgraph_handler)
    app_handlers.add(bpy.app.handlers.load_post, _load_handler)


def unregister() -> None:
    set_enabled(False)

    # The timer is unregistered here and not only through `set_enabled`, because
    # `set_enabled(False)` only reaches it while the draw handler exists. A timer registered
    # with this module object must be removed before a reload replaces the module.
    if bpy.app.timers.is_registered(_poll_paint):
        bpy.app.timers.unregister(_poll_paint)

    app_handlers.remove(bpy.app.handlers.depsgraph_update_post, _depsgraph_handler)
    app_handlers.remove(bpy.app.handlers.load_post, _load_handler)
