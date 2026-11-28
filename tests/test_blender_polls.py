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
from tooling.lib.blender_session import Session, run, snapshot


SNAPSHOT = Path(__file__).resolve().parent / "snapshots" / "polls.json"

# Each state records every operator's poll message. States that use Blender's own context are also polled through
# `bpy.ops`, to check that the plain copies `poll_message` calls pass and fail as the registered operators do.
SCRIPT = """
import os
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

uven_scenes.fake_gpu()
scenes.clear_scene()
capture("nothing selected")

grid = uven_scenes.quad_grid("Grid", 2, 2, 0.05)
scenes.make_active([grid])
capture("mesh selected")
capture_in_edit_mode("edit mode", [grid])

pack = uven_scenes.pack_settings()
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
bake_set = bpy.context.scene.uven.bake_set
bake_set.output_directory = os.path.abspath(os.sep)
capture("bake set, absolute output folder")
bake_set.baked_maps = {"NORMAL"}
capture("bake set, baked maps")
bake_set.baked_maps = set()
bake_set.output_directory = "//textures/"
capture_in_edit_mode("bake set, edit mode", [low])

shader = bpy.context.scene.uven.shader_bake
shader.target_object = low
capture("shader target")
scenes.call("node.uven_add_output", preset="albedo")
scenes.call("node.uven_add_output", preset="normal")
capture("shader outputs")
shader.output_directory = os.path.abspath(os.sep)
capture("shader outputs, absolute output folder")
shader.output_directory = "//textures/"
for output in shader.outputs:
    output.enabled = False
capture("shader outputs disabled")
for output in shader.outputs:
    output.enabled = True

with patched("NATIVE_AVAILABLE", False):
    capture("no native module")

uven_scenes.fake_gpu("No GPU can bake", "No GPU can pack")
capture("no GPU")
capture_in_edit_mode("no GPU, edit mode", [grid])
uven_scenes.fake_gpu()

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

    assert results["disagreements"] == []
    assert states == snapshot(SNAPSHOT, states)


# Each operator, run from a script in each scene where its poll passes, finishes or reports a message.
def test_no_operator_lets_an_exception_escape_when_run_from_a_script(blender: Session, tmp_path: Path) -> None:
    assert run(blender, 'scenes.record("escaped", scenes.sweep_operators())\n', tmp_path).results["escaped"] == []
