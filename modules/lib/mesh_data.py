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


import numpy as np

from mathutils import Matrix
from numpy.typing import NDArray
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast
from bpy.types import Mesh, MeshUVLoopLayer, Object

from .. import native
from ...common.meshes import resolve_uv_layer
from ...common.objects import has_non_uniform_scale
from ...common.mesh_arrays import (
    corner_pins, corner_uvs, loop_triangles, world_normals, world_tangents, world_positions, corner_selection,
    reversed_winding, read_attribute_rgba,
)

if TYPE_CHECKING:
    from ..native import PackMesh


# Which islands share a footprint is the user's choice and cannot be detected from the UVs, so it is marked on each
# face. 0 is unstacked. Group numbers are shared across the whole scope, so one stack can span several objects.
STACK_ATTRIBUTE = "uven_stack"

# Blender's own attribute for each face's material slot. A mesh only has it once a face uses a slot other than 0.
MATERIAL_INDEX_ATTRIBUTE = "material_index"


# The layer's name is stored, not the layer. Reading a UV map's pin or selection flags creates a corner attribute on
# a mesh that has never had one, and that reallocates the array the `MeshUVLoopLayer` points into. The old reference
# still works for `len(layer.uv)`, but `foreach_set` through it writes into freed memory and the UVs do not move.
#
# `non_uniform_scale` is kept because a non-uniform scale changes the texel density differently along each axis.
class PackTarget:
    __slots__ = ("mesh", "uv_map_name", "native", "object_name", "non_uniform_scale")

    def __init__(
        self,
        mesh: Mesh,
        uv_map_name: str,
        native_mesh: "PackMesh",
        object_name: str,
        non_uniform_scale: bool,
    ) -> None:
        self.mesh = mesh
        self.uv_map_name = uv_map_name
        self.native = native_mesh
        self.object_name = object_name
        self.non_uniform_scale = non_uniform_scale

    # The layer is looked up by name each time, which costs nothing over a few UV maps.
    @property
    def uv_layer(self) -> MeshUVLoopLayer:
        return self.mesh.uv_layers[self.uv_map_name]


# Marshalling goes through loop triangles, so Blender does the triangulation. Every
# buffer is a preallocated flat array, to avoid per-element Python loops on the hot path.
def marshal_mesh(mesh: Mesh, uv_layer: MeshUVLoopLayer, matrix_world: Matrix) -> "PackMesh":
    triangle_loops, triangle_vertices, triangle_polygons = loop_triangles(mesh)

    polygon_selection = np.empty(len(mesh.polygons), dtype=bool)
    mesh.polygons.foreach_get("select", polygon_selection)

    return native.PackMesh(
        triangle_loops,
        triangle_vertices,
        triangle_polygons,
        corner_uvs(uv_layer),
        world_positions(mesh, matrix_world),
        polygon_selection,
        corner_pins(mesh, uv_layer),
        corner_selection(mesh, uv_layer),
        read_stack_groups(mesh),
    )


def read_stack_groups(mesh: Mesh) -> NDArray[np.int32]:
    groups = np.zeros(len(mesh.polygons), dtype=np.int32)
    attribute = mesh.attributes.get(STACK_ATTRIBUTE)

    if attribute is not None and attribute.domain == "FACE" and attribute.data_type == "INT":
        attribute.data.foreach_get("value", groups)

    return groups


def write_stack_groups(mesh: Mesh, groups: NDArray[np.int32]) -> None:
    attribute = mesh.attributes.get(STACK_ATTRIBUTE)

    if attribute is not None and (attribute.domain != "FACE" or attribute.data_type != "INT"):
        mesh.attributes.remove(attribute)
        attribute = None

    # The attribute is removed if no face is stacked, so that a mesh the user packed is not left with a layer of zeroes.
    if not groups.any():
        if attribute is not None:
            mesh.attributes.remove(attribute)

        return

    if attribute is None:
        attribute = mesh.attributes.new(STACK_ATTRIBUTE, "INT", "FACE")

    cast(Any, attribute).data.foreach_set("value", groups)
    mesh.update()


# Objects that share one mesh become a single target, because packing the same UVs twice would conflict.
def collect_pack_targets(objects: Sequence[Object], uv_map_name: str) -> list[PackTarget]:
    targets: list[PackTarget] = []
    seen: set[str] = set()

    for obj in objects:
        if obj.type != "MESH":
            continue

        mesh = obj.data
        if not isinstance(mesh, Mesh) or mesh.name in seen:
            continue

        uv_layer = resolve_uv_layer(mesh, uv_map_name)
        if uv_layer is None or len(mesh.polygons) == 0:
            continue

        seen.add(mesh.name)
        targets.append(
            PackTarget(
                mesh,
                uv_layer.name,
                marshal_mesh(mesh, uv_layer, obj.matrix_world),
                obj.name,
                has_non_uniform_scale(obj),
            )
        )

    return targets


def write_uvs(target: PackTarget, uvs: Any) -> None:
    target.uv_layer.uv.foreach_set("vector", uvs)
    target.mesh.update()


# `uv_layer` is the low-poly's. A high-poly is traced and not rasterised, so it has no UVs
# and no tangents, and Rust reads those as empty arrays. `polygons.foreach_get` reads one
# polygon at a time through RNA, which takes seconds on a dense mesh, and the attribute holds
# the same values in one copy. A mesh without the attribute has every polygon in slot 0.
def polygon_materials(mesh: Mesh) -> Any:
    materials = np.zeros(len(mesh.polygons), dtype=np.int32)
    attribute = mesh.attributes.get(MATERIAL_INDEX_ATTRIBUTE)

    if attribute is not None:
        attribute.data.foreach_get("value", materials)

    return materials


def marshal_bake_mesh(
    mesh: Mesh,
    matrix_world: Matrix,
    uv_layer: MeshUVLoopLayer | None = None,
    attribute: str = "",
    material_remap: Any | None = None,
) -> Any:
    triangle_loops, triangle_vertices, triangle_polygons = loop_triangles(mesh)

    material_indices = polygon_materials(mesh)

    # Slot indices are per object, so two objects in one bake set that both use slot 0 would
    # get the same ID colour. `material_remap` maps them onto the set's own material table.
    if material_remap is not None and len(material_indices):
        material_indices = material_remap[np.clip(material_indices, 0, len(material_remap) - 1)]

    # A mirrored object reverses the winding of every triangle in world space. Then the geometric
    # normal that the tracer derives would point against the shading normal, which the skew blend
    # and front-facing hit selection read. Swapping two corners makes the two normals agree again.
    if matrix_world.is_negative:
        triangle_loops = reversed_winding(triangle_loops)
        triangle_vertices = reversed_winding(triangle_vertices)

    uvs = None
    corner_tangents = None
    bitangent_signs = None

    if uv_layer is not None:
        uvs = corner_uvs(uv_layer)
        corner_tangents, bitangent_signs = world_tangents(mesh, matrix_world, uv_layer.name)

    values, corners = read_attribute_rgba(mesh, attribute)

    return native.BakeMesh(
        triangle_loops,
        triangle_vertices,
        triangle_polygons,
        world_positions(mesh, matrix_world),
        world_normals(mesh, matrix_world),
        corner_uvs=uvs,
        corner_tangents=corner_tangents,
        bitangent_signs=bitangent_signs,
        polygon_materials=material_indices,
        attribute=values,
        attribute_corners=corners,
    )
