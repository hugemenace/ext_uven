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
import numpy as np

from mathutils import Matrix
from typing import NamedTuple
from bpy.types import Depsgraph, Mesh, Object

from .. import native
from .bake_groups import PROXY_SUFFIX
from .mesh_data import polygon_materials
from ...common.meshes import temporary_mesh
from ...common.mesh_arrays import (
    copy_attributes, loop_triangles, world_normals, write_triangles, world_positions, sharp_edge_vertices,
)


# The custom normals are written from the decimation, so the original's are not copied.
REWRITTEN_ATTRIBUTES = frozenset({"custom_normal"})


class Decimation(NamedTuple):
    obj: Object
    triangles_before: int
    triangles_after: int


# The copy keeps the original's transform, so the mesh is read and written in object space.
def decimated_mesh(
    source: Mesh,
    name: str,
    max_angle: float,
    margin: int,
    delimit_material: bool,
    delimit_sharp: bool,
) -> Mesh:
    loops, vertices, polygons = loop_triangles(source)
    positions = world_positions(source, Matrix.Identity(4))
    groups = polygon_materials(source)[polygons] if delimit_material else np.zeros(len(polygons), dtype=np.int32)
    sharp = sharp_edge_vertices(source) if delimit_sharp else np.empty(0, dtype=np.int32)

    result = native.planar_decimate(
        positions,
        vertices,
        loops,
        world_normals(source, Matrix.Identity(4)),
        groups,
        sharp,
        max_angle,
        margin,
    )

    mesh = bpy.data.meshes.new(name)
    write_triangles(mesh, positions.reshape(-1, 3)[result.vertex_sources].ravel(), result.triangle_vertices)
    copy_attributes(
        source,
        mesh,
        result.vertex_sources,
        result.corner_sources,
        polygons[result.triangle_sources],
        REWRITTEN_ATTRIBUTES,
    )

    for material in source.materials:
        mesh.materials.append(material)

    active_uv = source.uv_layers.active

    if active_uv is not None and active_uv.name in mesh.uv_layers:
        mesh.uv_layers.active = mesh.uv_layers[active_uv.name]

    mesh.normals_split_custom_set(result.corner_normals.reshape(-1, 3))

    return mesh


# The evaluated mesh is decimated, so the copy has the original's modifiers applied, and keeps none of them.
# Its vertex groups would be empty, since the decimated mesh has no weights, so they are removed too.
# Everything else on the object, such as its parent, material slots and custom properties, is copied with it.
def decimate_object(
    obj: Object,
    depsgraph: Depsgraph,
    max_angle: float,
    margin: int,
    delimit_material: bool,
    delimit_sharp: bool,
) -> Decimation:
    name = obj.name + PROXY_SUFFIX

    with temporary_mesh(obj, depsgraph) as source:
        mesh = decimated_mesh(source, name, max_angle, margin, delimit_material, delimit_sharp)
        triangles_before = len(source.loop_triangles)

    copy = obj.copy()
    copy.data = mesh
    copy.name = name
    copy.modifiers.clear()
    copy.vertex_groups.clear()

    for collection in obj.users_collection:
        collection.objects.link(copy)

    return Decimation(copy, triangles_before, len(mesh.polygons))
