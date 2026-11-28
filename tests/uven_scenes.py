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
import bmesh
import numpy as np
import blender_scenes as scenes

from typing import Any, cast
from bpy.types import Object
from collections.abc import Sequence


UV_MAP = "UVMap"
PIN_ATTRIBUTE_PREFIX = ".pn."
CORNERS_PER_QUAD = 4


# CI runners have no GPU, so a test of a poll's other checks gives the GPU checks fixed answers. The polls read
# `gpu_problem` and `gpu_compute_problem` from the native module on every call, so replacing them there is enough.
def fake_gpu(bake_problem: str | None = None, pack_problem: str | None = None) -> None:
    native: Any = scenes.addon("modules.native")
    native.gpu_problem = lambda: bake_problem
    native.gpu_compute_problem = lambda: pack_problem


# Separate square quads, one UV island each, laid out like the native pack tests'
# `quad_grid`. Each quad is one square metre in 3D, so its texel density is a round number.
def quad_grid(name: str, columns: int, rows: int, size: float) -> Object:
    positions: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    uvs: list[float] = []

    for row in range(rows):
        for column in range(columns):
            base = len(positions)
            x, y = column * 4.0, row * 4.0
            positions += [(x, y, 0.0), (x + 1.0, y, 0.0), (x + 1.0, y + 1.0, 0.0), (x, y + 1.0, 0.0)]
            faces.append((base, base + 1, base + 2, base + 3))
            u, v = column * size * 2.0, row * size * 2.0
            uvs += [u, v, u + size, v, u + size, v + size, u, v + size]

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(positions, [], faces)
    layer = mesh.uv_layers.new(name=UV_MAP)
    layer.uv.foreach_set("vector", uvs)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    scenes.CONTEXT.scene.collection.objects.link(obj)

    return obj


# Faces and UV corners are selected through bmesh in Edit Mode, since Blender recomputes face selection from
# the vertices when Edit Mode starts. UV Sync Selection is turned off, so the UV selection is kept separately.
def select_quads(obj: Object, quads: Sequence[int], uv: bool = True) -> None:
    chosen = set(quads)
    scenes.CONTEXT.scene.tool_settings.use_uv_select_sync = False
    scenes.edit([obj])
    mesh = bmesh.from_edit_mesh(scenes.mesh_of(obj))
    layer = cast(Any, mesh.loops.layers.uv)[UV_MAP]

    for face in mesh.faces:
        selected = face.index in chosen
        face.select_set(selected)

        for loop in face.loops:
            _select_uv_corner(loop, layer, selected and uv)

    mesh.select_flush_mode()
    bmesh.update_edit_mesh(scenes.mesh_of(obj))
    scenes.leave_edit()


def pin_quads(obj: Object, quads: Sequence[int]) -> None:
    mesh = scenes.mesh_of(obj)
    pins = np.zeros(len(mesh.loops), dtype=bool)

    for quad in quads:
        pins[quad * CORNERS_PER_QUAD : (quad + 1) * CORNERS_PER_QUAD] = True

    layer = mesh.uv_layers[UV_MAP]

    # Blender creates the pin layer the first time a corner is pinned, and the collection is empty until then.
    if len(layer.pin) == 0:
        mesh.attributes.new(f"{PIN_ATTRIBUTE_PREFIX}{UV_MAP}", "BOOLEAN", "CORNER")

    mesh.uv_layers[UV_MAP].pin.foreach_set("value", pins)
    mesh.update()


def read_uvs(obj: Object) -> list[float]:
    mesh = scenes.mesh_of(obj)
    uvs = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    mesh.uv_layers[UV_MAP].uv.foreach_get("vector", uvs)

    return uvs.tolist()


def read_face_attribute(obj: Object, name: str) -> list[int] | None:
    attribute = scenes.mesh_of(obj).attributes.get(name)

    if attribute is None:
        return None

    values = np.empty(len(scenes.mesh_of(obj).polygons), dtype=np.int32)
    attribute.data.foreach_get("value", values)

    return values.tolist()


def pack_settings() -> Any:
    return scenes.CONTEXT.scene.uven.pack


def bake_settings() -> Any:
    return scenes.CONTEXT.scene.uven.bake_set


# Blender 5.0 selects UV corners on the loop. Blender 4.5 selects them on the loop's UV data.
def _select_uv_corner(loop: Any, layer: Any, selected: bool) -> None:
    if hasattr(loop, "uv_select_vert_set"):
        loop.uv_select_vert_set(selected)
        loop.uv_select_edge_set(selected)
    else:
        loop[layer].select = selected
        loop[layer].select_edge = selected
