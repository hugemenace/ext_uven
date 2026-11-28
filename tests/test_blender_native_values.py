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


# Each Python table of values that are passed to the native module, and the native constant each value stands for.
NATIVE_TABLES = {
    "lib.bake_maps.AXIS_VALUES": {"Z_UP": "AXIS_Z_UP", "Y_UP": "AXIS_Y_UP"},
    "lib.bake_maps.SPACE_VALUES": {"WORLD": "SPACE_WORLD", "OBJECT": "SPACE_OBJECT"},
    "lib.bake_maps.ID_SOURCE_VALUES": {"SLOT": "ID_SOURCE_SLOT", "VIEWPORT": "ID_SOURCE_VIEWPORT"},
    "lib.bake_maps.EXPOSURE_MODE_VALUES": {"CONTACT": "EXPOSURE_CONTACT", "DISTANCE": "EXPOSURE_DISTANCE"},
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
    "properties.bake_set.HIT_POLICY_VALUES": {
        "CLOSEST": "HIT_CLOSEST",
        "FRONT_FACING": "HIT_FRONT_FACING",
        "BEST_ALIGNED": "HIT_BEST_ALIGNED",
        "MATCH_ID": "HIT_MATCH_ID",
    },
    "lib.output_textures.SOURCE_VALUES": {
        "NONE": "SOURCE_NONE",
        "CONSTANT": "SOURCE_CONSTANT",
        "SOCKET": "SOURCE_BUFFER",
        "MAP": "SOURCE_BUFFER",
        "IMAGE": "SOURCE_BUFFER",
    },
    "lib.output_textures.SWIZZLE_VALUES": {
        "R": "SWIZZLE_RED",
        "G": "SWIZZLE_GREEN",
        "B": "SWIZZLE_BLUE",
        "A": "SWIZZLE_ALPHA",
        "LUMINANCE": "SWIZZLE_LUMINANCE",
    },
    "lib.output_textures.DITHER_VALUES": {
        "NONE": "DITHER_OFF",
        "STANDARD": "DITHER_STANDARD",
        "NORMAL_MAP": "DITHER_NORMAL_MAP",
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
maps = scenes.addon("modules.lib.bake_maps")
for entry in maps.ALL_MAPS:
    if entry.native_id != getattr(native, "MAP_" + entry.identifier):
        mismatches.append(["ALL_MAPS", entry.identifier, entry.native_id])
scenes.record("mismatches", mismatches)
scenes.record("maps", sorted(entry.identifier for entry in maps.ALL_MAPS))
scenes.record("native maps", sorted(name[4:] for name in dir(native) if name.startswith("MAP_")))
"""
    results = run(blender, script, tmp_path).results

    assert results["mismatches"] == []
    assert results["maps"] == results["native maps"]


# Each property passed to the native module stops at the value the native module refuses past.
NATIVE_LIMITS = {
    "MAXIMUM_RESOLUTION": [
        ("properties.pack_settings.UvenPackSettings", "resolution_x"),
        ("properties.pack_settings.UvenPackSettings", "resolution_y"),
        ("properties.pack_settings.UvenPackSettings", "padding_px"),
        ("properties.pack_settings.UvenPackSettings", "border_px"),
        ("properties.pack_settings.UvenPackSettings", "solve_minimum_size"),
        ("properties.pack_settings.UvenPackSettings", "solve_maximum_size"),
        ("properties.bake_set.UvenBakeSet", "resolution_x"),
        ("properties.bake_set.UvenBakeSet", "resolution_y"),
        ("properties.bake_set.UvenBakeSet", "paint_map_resolution_x"),
        ("properties.bake_set.UvenBakeSet", "paint_map_resolution_y"),
        ("properties.shader_bake_settings.UvenShaderBakeSettings", "resolution_x"),
        ("properties.shader_bake_settings.UvenShaderBakeSettings", "resolution_y"),
    ],
    "MAXIMUM_OCCLUSION_RAYS": [("properties.bake_set.UvenBakeSet", "occlusion_rays")],
    "MAXIMUM_BEVEL_SAMPLES": [("properties.bake_group.UvenBakeGroup", "bevel_samples")],
}


def test_every_limited_property_stops_at_the_native_limit(blender: Session, tmp_path: Path) -> None:
    script = f"""
native = scenes.addon("modules.native")
mismatches = []
for constant, properties in {NATIVE_LIMITS!r}.items():
    for owner, name in properties:
        module, cls = owner.rsplit(".", 1)
        hard_max = getattr(scenes.addon("modules." + module), cls).bl_rna.properties[name].hard_max
        if hard_max != getattr(native, constant):
            mismatches.append([owner, name, hard_max, constant])
scenes.record("mismatches", mismatches)
"""

    assert run(blender, script, tmp_path).results["mismatches"] == []
