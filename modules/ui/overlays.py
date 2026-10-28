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


import bpy
import gpu
import hashlib
import numpy as np

from typing import Any, Optional, cast
from gpu_extras.batch import batch_for_shader
from bpy.types import Depsgraph, Object, Scene, SpaceView3D

from .. import native
from ...common import images
from ..properties.bake_set import UvenBakeSet
from ..properties.bake_group import UvenBakeGroup
from ...common.meshes import resolve_uv_layer, temporary_mesh
from ...common.mesh_arrays import corner_uvs, world_positions


SHELL_COLOUR = (0.35, 0.65, 1.0, 0.25)

# How often the cage map is read again while a brush is out. See `_poll_paint`.
PAINT_POLL_SECONDS = 0.25

_handle: Any = None
_geometry: Any = None
_geometry_key: Any = None
_weights: Any = None
_weights_key: Any = None
_batch: Any = None
_key: Any = None
# The cage map's pixels as `_poll_paint` last read them. It is part of the
# weights key, so a stroke rebuilds the shell the same way as any other change.
_paint_token: Any = None


def set_enabled(enabled: bool) -> None:
    global _handle

    if enabled and _handle is None:
        _handle = SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")

        if not bpy.app.timers.is_registered(_poll_paint):
            bpy.app.timers.register(_poll_paint, persistent=True)
    elif not enabled and _handle is not None:
        SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None

        if bpy.app.timers.is_registered(_poll_paint):
            bpy.app.timers.unregister(_poll_paint)

    invalidate()


# This clears what the keys cannot detect: the evaluated mesh, which a modifier or a transform
# changes under the same object name, and the map sample, which a paint stroke changes under
# the same image name. Every other change rebuilds through the keys in `_resolve_batch`.
def invalidate() -> None:
    global _geometry, _geometry_key, _weights, _weights_key

    _geometry = None
    _geometry_key = None
    _weights = None
    _weights_key = None

    refresh()


# The panels are in the sidebar, so changing a property there redraws the sidebar and not the
# viewport. Without this redraw, the overlay keeps its old shell, however correct the keys are.
def refresh() -> None:
    _redraw()


def _redraw() -> None:
    window_manager = bpy.context.window_manager

    if window_manager is None:
        return

    for window in window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _settings() -> Optional[UvenBakeSet]:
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
def _resolve_batch(settings: UvenBakeSet, group: UvenBakeGroup, low: Object) -> Any:
    global _batch, _key

    geometry = _resolve_geometry(settings, low)

    if geometry is None:
        return None

    weights = _resolve_weights(settings, geometry)

    if weights is None and settings.cage_map is not None:
        return None

    key = (_weights_key, group.cage_minimum, group.cage_maximum)

    if _batch is not None and _key == key:
        return _batch

    _batch = _build_batch(geometry, weights, group)
    _key = key

    return _batch


# The active group's low-poly is in the key, so switching groups rebuilds the shell without a handler of its own.
def _resolve_geometry(settings: UvenBakeSet, low: Object) -> Any:
    global _geometry, _geometry_key

    key = (low.name, settings.uv_map)

    if _geometry is not None and _geometry_key == key:
        return _geometry

    _geometry = _build_geometry(settings, low)
    _geometry_key = key

    return _geometry


def _resolve_weights(settings: UvenBakeSet, geometry: tuple[Any, Any, Any, Any]) -> Any:
    global _weights, _weights_key

    _, _, _, vertex_uvs = geometry
    key = (_geometry_key, getattr(settings.cage_map, "name", ""), _paint_token)

    if _weights is not None and _weights_key == key:
        return _weights

    _weights = None if settings.cage_map is None else _sample_map(settings.cage_map, vertex_uvs)
    _weights_key = key

    return _weights


# Everything the shell is built from that a brush stroke or a cage distance does not change.
def _build_geometry(settings: UvenBakeSet, low: Object) -> Optional[tuple[Any, Any, Any, Any]]:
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

        return positions, triangles, normals, _vertex_uvs(mesh, uv_layer, positions.shape[0])


def _build_batch(geometry: tuple[Any, Any, Any, Any], weights: Any, group: UvenBakeGroup) -> Any:
    positions, triangles, normals, _ = geometry
    shell = positions + normals * _offsets(group, weights, positions.shape[0]).reshape(-1, 1)

    return batch_for_shader(
        gpu.shader.from_builtin("UNIFORM_COLOR"),
        "TRIS",
        {"pos": shell.astype(np.float32)},
        indices=triangles.reshape(-1, 3),
    )


# One distance per vertex, resolved the same way as the bake: the set's painted map between the group's two
# offsets. With no map assigned, that is the maximum everywhere, which is also what a missing map means to
# the bake. An unpainted map is mid-grey and reads as the middle of the range (`paint_maps.CREATED_AT`).
def _offsets(group: UvenBakeGroup, weights: Optional[Any], vertex_count: int) -> Any:
    if weights is None:
        return np.full(vertex_count, group.cage_maximum, dtype=np.float32)

    return group.cage_minimum + (group.cage_maximum - group.cage_minimum) * weights


# One UV per vertex and not per corner, because this is a viewport shell and not the bake's
# sample. The UVs are kept with the geometry, so a brush stroke only reads the image again.
def _vertex_uvs(mesh: Any, uv_layer: Any, vertex_count: int) -> Any:
    corner_verts = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)

    uvs = corner_uvs(uv_layer).reshape(-1, 2)
    vertex_uvs = np.zeros((vertex_count, 2), dtype=np.float32)
    vertex_uvs[corner_verts] = uvs

    return vertex_uvs


# The shell is only drawn in the viewport, so it samples the nearest texel and not bilinearly as the bake does.
def _sample_map(image: Any, vertex_uvs: Any) -> Optional[Any]:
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
def _poll_paint() -> Optional[float]:
    global _paint_token

    if _handle is None:
        return None

    settings = _settings()

    if settings is None or not settings.show_cage or settings.cage_map is None or not _is_painting():
        return PAINT_POLL_SECONDS

    token = hashlib.blake2b(images.read_data_values(settings.cage_map).tobytes(), digest_size=8).digest()

    if token != _paint_token:
        _paint_token = token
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
    if _handle is None:
        return

    for update in depsgraph.updates:
        if isinstance(update.id, Object) and (update.is_updated_geometry or update.is_updated_transform):
            invalidate()

            return


# Draw handlers do not survive a file load, so the overlay is turned on again if the opened scene has it on.
@bpy.app.handlers.persistent
def _load_handler(path: str) -> None:
    settings = _settings()

    set_enabled(settings is not None and settings.show_cage)


def register() -> None:
    if _depsgraph_handler not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_depsgraph_handler)

    if _load_handler not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_load_handler)


def unregister() -> None:
    set_enabled(False)

    # The timer is unregistered here and not only through `set_enabled`, because
    # `set_enabled(False)` only reaches it while the draw handler exists. A timer registered
    # with this module object must be removed before a reload replaces the module.
    if bpy.app.timers.is_registered(_poll_paint):
        bpy.app.timers.unregister(_poll_paint)

    if _depsgraph_handler in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_depsgraph_handler)

    if _load_handler in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_load_handler)
