# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


import os
import json

from pathlib import Path
from tests.test_blender_registration import UPDATE_VARIABLE
from tests.blender_session import NEEDS_BLENDER, Session, run


pytestmark = NEEDS_BLENDER

SNAPSHOT = Path(__file__).resolve().parent / "snapshots" / "polls.json"

# Each state records every operator's poll message. States that use Blender's own context are also polled through
# `bpy.ops`, to check that the plain copies `poll_message` calls pass and fail as the registered operators do.
SCRIPT = """
import sys
import bpy
import contextlib
from types import SimpleNamespace

states = {}
disagreements = []

def capture(name, context=None):
    states[name] = scenes.poll_messages(context or scenes.CONTEXT)
    if context is None:
        for idname, message in states[name].items():
            if (message is None) != scenes.polls(idname):
                disagreements.append([name, idname])

def capture_in_edit_mode(name, objects):
    scenes.in_edit_mode(objects, lambda: capture(name))

@contextlib.contextmanager
def patched(attribute, value):
    module = scenes.addon().__name__
    modules = [loaded for name, loaded in sys.modules.items() if name.startswith(module) and hasattr(loaded, attribute)]
    originals = [getattr(loaded, attribute) for loaded in modules]
    for loaded in modules:
        setattr(loaded, attribute, value)
    try:
        yield
    finally:
        for loaded, original in zip(modules, originals):
            setattr(loaded, attribute, original)

scenes.clear_scene()
capture("nothing selected")

grid = scenes.quad_grid("Grid", 2, 2, 0.05)
scenes.make_active([grid])
capture("mesh selected")
capture_in_edit_mode("edit mode", [grid])

pack = scenes.pack_settings()
pack.texel_density_mode = "SET"
capture_in_edit_mode("edit mode, set density", [grid])
density = pack.density_px_per_meter
pack.density_px_per_meter = 0.0
capture_in_edit_mode("edit mode, zero density", [grid])
pack.density_px_per_meter = density

pack.link_resolution = False
pack.resolution_y = pack.resolution_x // 2
capture("oblong resolution")

bpy.ops.mesh.primitive_plane_add()
low = bpy.context.object
low.name = "panel_low"
bpy.ops.mesh.primitive_plane_add()
high = bpy.context.object
high.name = "panel_high"
scenes.make_active([low, high])
scenes.call("object.uven_create_bake_set")
capture("bake set")
capture_in_edit_mode("bake set, edit mode", [low])

shader = bpy.context.scene.uven.shader_bake
shader.target_object = low
capture("shader target")
scenes.call("node.uven_add_output", preset="albedo")
scenes.call("node.uven_add_output", preset="normal")
capture("shader outputs")
for output in shader.outputs:
    output.enabled = False
capture("shader outputs disabled")
for output in shader.outputs:
    output.enabled = True

with patched("NATIVE_AVAILABLE", False):
    capture("no native module")

native = scenes.addon("modules.native")
gpu_problem, gpu_compute_problem = native.gpu_problem, native.gpu_compute_problem
native.gpu_problem = lambda: "No GPU can bake"
native.gpu_compute_problem = lambda: "No GPU can pack"
capture("no GPU")
capture_in_edit_mode("no GPU, edit mode", [grid])
native.gpu_problem, native.gpu_compute_problem = gpu_problem, gpu_compute_problem

material = bpy.data.materials.new("Panel")
material.use_nodes = True
tree = material.node_tree
image_node = tree.nodes.new("ShaderNodeTexImage")
image_node.image = bpy.data.images.new("bake_id.png", 4, 4)
tree.nodes.active = image_node
class NodeContext:
    space_data = SimpleNamespace(type="NODE_EDITOR", tree_type="ShaderNodeTree", edit_tree=tree)
    def __getattr__(self, name):
        return getattr(bpy.context, name)
capture("node editor, no ID colours", NodeContext())
scenes.addon("modules.lib.id_masks").store(image_node.image, [("Red", (1.0, 0.0, 0.0))])
capture("node editor, ID colours", NodeContext())

scenes.record("states", states)
scenes.record("disagreements", disagreements)
"""


# A poll message is what users read when a button is greyed out, so each one is pinned for every operator in
# every state. A change to a poll that changes any message, or whether any poll passes, appears in the diff.
def test_every_poll_message_matches_the_snapshot(blender: Session, tmp_path: Path) -> None:
    results = run(blender, SCRIPT, tmp_path).results
    states = results["states"]

    if os.environ.get(UPDATE_VARIABLE):
        SNAPSHOT.write_text(json.dumps(states, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    assert results["disagreements"] == []
    assert states == json.loads(SNAPSHOT.read_text(encoding="utf-8"))
