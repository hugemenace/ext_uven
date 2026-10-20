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
from tests.blender_session import NEEDS_BLENDER, Session, run


pytestmark = NEEDS_BLENDER

SNAPSHOT = Path(__file__).resolve().parent / "snapshots" / "registration.json"

# Set to rewrite the snapshot from this run, after a change to what the add-on registers was made on purpose.
UPDATE_VARIABLE = "UVEN_UPDATE_SNAPSHOT"


# Property identifiers are saved in .blend files, and idnames are what keymaps, scripts and menus call. If either
# changes by accident, users lose settings or bindings, so every change has to appear in the snapshot's diff.
def test_what_the_add_on_registers_matches_the_snapshot(blender: Session, tmp_path: Path) -> None:
    results = run(blender, 'scenes.record("snapshot", scenes.registration_snapshot())\n', tmp_path).results
    snapshot = results["snapshot"]

    if os.environ.get(UPDATE_VARIABLE):
        SNAPSHOT.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    assert snapshot == json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def test_disabling_the_add_on_removes_its_handlers_and_scene_settings(blender: Session, tmp_path: Path) -> None:
    script = """
import os
import bpy
import addon_utils
module = os.environ["UVEN_TEST_MODULE"]
def ours(kind):
    return [handler for handler in getattr(bpy.app.handlers, kind) if handler.__module__.startswith(module)]
def state():
    return [len(ours("depsgraph_update_post")), len(ours("load_post")), hasattr(bpy.types.Scene, "uven")]
scenes.record("enabled", state())
addon_utils.disable(module, default_set=True)
scenes.record("disabled", state())
"""
    results = run(blender, script, tmp_path).results

    assert results == {"enabled": [3, 3, True], "disabled": [0, 0, False]}
