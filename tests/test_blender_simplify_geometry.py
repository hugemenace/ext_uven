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


from pathlib import Path
from tooling.lib.blender_session import Session, run


# A bevelled box through the remesh stack, so its flats are dense and nearly flat
# and its rounded edges are curved. The box has two material slots and a UV map.
SCENE = """
import bpy
import numpy as np

scenes.clear_scene()
bpy.ops.mesh.primitive_cube_add(size=2.0)
box = bpy.context.active_object
box.name = "Box"
for name in ("Base", "Top"):
    box.data.materials.append(bpy.data.materials.new(name))
bevel = box.modifiers.new("Bevel", "BEVEL")
bevel.width = 0.2
bevel.segments = 3
box.modifiers.new("Subdivision", "SUBSURF").levels = 2
remesh = box.modifiers.new("Remesh", "REMESH")
remesh.mode = "VOXEL"
remesh.voxel_size = 0.03
remesh.use_smooth_shade = True
bpy.context.view_layer.update()

def triangle_count(obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh = obj.evaluated_get(depsgraph).to_mesh()
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    obj.evaluated_get(depsgraph).to_mesh_clear()
    return count
"""

# A flat plane of 16 by 16 quads, with the faces of its left half in a second material slot.
PLANE = """
import bpy

scenes.clear_scene()
bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16, size=2.0)
plane = bpy.context.active_object
plane.name = "Plane"
for name in ("Right", "Left"):
    plane.data.materials.append(bpy.data.materials.new(name))
for polygon in plane.data.polygons:
    polygon.material_index = int(polygon.center.x < 0.0)
"""


def test_simplifying_needs_a_selected_mesh_in_object_mode(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
idname = "object.uven_simplify_geometry"
cls = scenes.operator_classes()[idname]
scenes.record("selected", scenes.polls(idname))
box.select_set(False)
scenes.record("nothing selected", scenes.poll_message(cls))
bpy.ops.object.empty_add()
scenes.record("only an empty", scenes.poll_message(cls))
scenes.make_active([box])
bpy.ops.object.mode_set(mode="EDIT")
scenes.record("edit mode", scenes.poll_message(cls))
"""
    results = run(blender, script, tmp_path).results

    assert results == {
        "selected": True,
        "nothing selected": "Select at least one mesh",
        "only an empty": "Select at least one mesh",
        "edit mode": "Only available in object mode",
    }


def test_simplifying_copies_the_box_and_hides_the_original(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
before = triangle_count(box)
mesh_name = box.data.name
scenes.record("result", scenes.call("object.uven_simplify_geometry"))
copy = bpy.data.objects["Box_proxy"]
unchanged = box.data.name == mesh_name and triangle_count(box) == before
scenes.record("original", [unchanged, [mod.type for mod in box.modifiers]])
scenes.record("copy", [copy.data.name, list(copy.modifiers), copy.matrix_world == box.matrix_world])
scenes.record("collections", [collection.name for collection in copy.users_collection])
scenes.record("fewer", len(copy.data.polygons) < before)
scenes.record("selection", [[obj.name for obj in bpy.context.selected_objects], bpy.context.active_object.name])
scenes.record("hidden", [box.hide_get(), copy.hide_get()])
scenes.record("materials", [material.name for material in copy.data.materials])
scenes.record("custom normals", copy.data.has_custom_normals)
"""
    results = run(blender, script, tmp_path).results

    assert results["result"] == ["FINISHED"]
    assert results["original"] == [True, ["BEVEL", "SUBSURF", "REMESH"]]
    assert results["copy"] == ["Box_proxy", [], True]
    assert results["collections"] == ["Collection"]
    assert results["fewer"] is True
    assert results["selection"] == [["Box_proxy"], "Box_proxy"]
    assert results["hidden"] == [True, False]
    assert results["materials"] == ["Base", "Top"]
    assert results["custom normals"] is True


# The decimated shading is compared with the original's at each vertex the copy kept, which is where both
# meshes have a corner, by the angle between the original's normal and the copy's at the same position.
def test_the_copy_keeps_the_original_shading_and_surface(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
from mathutils import Vector
from mathutils.bvhtree import BVHTree

depsgraph = bpy.context.evaluated_depsgraph_get()
original = box.evaluated_get(depsgraph).to_mesh()
original_normals = {}
for corner in original.loops:
    original_normals.setdefault(tuple(np.round(original.vertices[corner.vertex_index].co, 5)), []).append(
        Vector(original.corner_normals[corner.index].vector)
    )
original_tree = BVHTree.FromObject(box, depsgraph)

scenes.call("object.uven_simplify_geometry")
copy = bpy.data.objects["Box_proxy"].data
worst_normal = 0.0
for corner in copy.loops:
    key = tuple(np.round(copy.vertices[corner.vertex_index].co, 5))
    normal = Vector(copy.corner_normals[corner.index].vector)
    worst_normal = max(worst_normal, min(normal.angle(other) for other in original_normals[key]))
worst_distance = max(original_tree.find_nearest(vertex.co)[3] for vertex in copy.vertices)
scenes.record("kept vertices", all(tuple(np.round(v.co, 5)) in original_normals for v in copy.vertices))
scenes.record("worst normal", round(np.degrees(worst_normal), 2))
scenes.record("worst distance", worst_distance)
"""
    results = run(blender, script, tmp_path).results

    assert results["kept vertices"] is True
    # Three times the default angle of 1 degree.
    assert results["worst normal"] <= 3.0
    assert results["worst distance"] < 1e-5


def test_faces_of_two_materials_are_kept_apart(blender: Session, tmp_path: Path) -> None:
    script = PLANE + """
# Whether each face is on its own material's side of the middle.
def sides(obj):
    mesh = obj.data
    xs = [[mesh.vertices[vertex].co.x for vertex in polygon.vertices] for polygon in mesh.polygons]
    return sorted({
        (polygon.material_index, all(x <= 1e-6 if polygon.material_index else x >= -1e-6 for x in face))
        for polygon, face in zip(mesh.polygons, xs)
    })

scenes.call("object.uven_simplify_geometry")
copy = bpy.data.objects["Plane_proxy"]
scenes.record("delimited", [len(copy.data.polygons), sides(copy)])
scenes.record("uv", [layer.name for layer in copy.data.uv_layers])
plane.hide_set(False)
scenes.make_active([plane])
scenes.call("object.uven_simplify_geometry", delimit_material=False)
scenes.record("merged", len(bpy.data.objects["Plane_proxy.001"].data.polygons))
"""
    results = run(blender, script, tmp_path).results

    # Each half keeps its corners and the two ends of the line between them, so it is two triangles.
    assert results["delimited"] == [4, [[0, True], [1, True]]]
    assert results["merged"] == 2
    assert results["uv"] == ["UVMap"]


def test_only_the_selected_meshes_are_copied(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
bpy.ops.mesh.primitive_uv_sphere_add()
sphere = bpy.context.active_object
bpy.ops.object.empty_add()
empty = bpy.context.active_object
scenes.make_active([box, empty])
scenes.call("object.uven_simplify_geometry", angle_limit=0.05, delimit_material=False)
scenes.record("objects", sorted(obj.name for obj in bpy.data.objects))
"""
    results = run(blender, script, tmp_path).results

    assert results["objects"] == ["Box", "Box_proxy", "Empty", "Sphere"]


# Background Blender has no window to open a dialog in, so `invoke` is called with a replacement window manager.
def test_invoking_asks_for_the_options_before_simplifying(blender: Session, tmp_path: Path) -> None:
    script = SCENE + """
from types import SimpleNamespace
calls = []
def invoke_props_dialog(operator, **options):
    calls.append(options)
    return {"RUNNING_MODAL"}
window_manager = SimpleNamespace(invoke_props_dialog=invoke_props_dialog)
cls = scenes.addon("modules.bake.simplify_geometry").OBJECT_OT_uven_simplify_geometry
result = cls.invoke(SimpleNamespace(), SimpleNamespace(window_manager=window_manager), None)
scenes.record("result", sorted(result))
scenes.record("calls", calls)
scenes.record("objects", sorted(obj.name for obj in bpy.data.objects))
"""
    results = run(blender, script, tmp_path).results

    assert results["result"] == ["RUNNING_MODAL"]
    assert results["calls"] == [{"confirm_text": "Simplify"}]
    assert results["objects"] == ["Box"]
