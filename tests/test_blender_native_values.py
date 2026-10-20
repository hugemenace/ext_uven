# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


from pathlib import Path
from tests.blender_session import NEEDS_BLENDER, Session, run


pytestmark = NEEDS_BLENDER

# Each Python table of values that are passed to the native module, and the native constant each value stands for.
NATIVE_TABLES = {
    "properties.pack_settings.ROTATION_MODE_VALUES": {
        "NONE": "ROTATION_NONE",
        "AXIS_ALIGNED": "ROTATION_AXIS_ALIGNED",
        "STEPS": "ROTATION_STEPS",
    },
    "properties.pack_settings.PACK_SCALE_MODE_VALUES": {"MAXIMIZE": "SCALE_TO_FIT", "KEEP": "SCALE_PRESERVE"},
    "properties.pack_settings.STACK_OFFSET_VALUES": {
        "NONE": "STACK_OFFSET_NONE",
        "X": "STACK_OFFSET_X",
        "Y": "STACK_OFFSET_Y",
    },
    "properties.pack_settings.LOCK_MODE_VALUES": {"NONE": "LOCK_NONE", "PINNED": "LOCK_PINNED"},
    "properties.pack_settings.PADDING_MODE_VALUES": {"MANUAL": "PADDING_MANUAL", "AUTOMATIC": "PADDING_AUTOMATIC"},
    # Keep turns density normalising off, so its mode is never read.
    "properties.pack_settings.DENSITY_MODE_VALUES": {
        "KEEP": "DENSITY_TARGET",
        "SET": "DENSITY_TARGET",
        "EQUALIZE": "DENSITY_MEAN",
    },
}


def test_every_value_table_matches_the_native_constants(blender: Session, tmp_path: Path) -> None:
    script = f"""
import importlib
native = scenes.addon("modules.native")
tables = {NATIVE_TABLES!r}
mismatches = []
for path, expected in tables.items():
    module, name = path.rsplit(".", 1)
    table = getattr(scenes.addon("modules." + module), name)
    if set(table) != set(expected):
        mismatches.append([path, sorted(table), sorted(expected)])
    for key, constant in expected.items():
        if table.get(key) != getattr(native, constant):
            mismatches.append([path, key, table.get(key), constant])
scenes.record("mismatches", mismatches)
"""
    results = run(blender, script, tmp_path).results

    assert results["mismatches"] == []
