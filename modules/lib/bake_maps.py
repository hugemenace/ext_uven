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


import os
import bpy
import numpy as np

from bpy.types import Image, Object
from typing import Any, NamedTuple, cast


# Two transforms count as the same if every element differs by less than this.
TRANSFORM_TOLERANCE = 1e-5


# The maps' behaviour is in Rust, so `identifier` and `native_id` are the only values that Python
# and Rust must agree on. `suffix` is the map's part of the output file name. `srgb` is part of the
# map's definition, not a setting, and every map here is data, so it is `False` for all of them.
class BakeMap(NamedTuple):
    identifier: str
    native_id: int
    label: str
    description: str
    suffix: str
    srgb: bool


AXIS_ITEMS: list[tuple[str, str, str]] = [
    ("Z_UP", "Z-up", "Blender and Unreal"),
    ("Y_UP", "Y-up", "Godot and Unity"),
]

SPACE_ITEMS: list[tuple[str, str, str]] = [
    ("OBJECT", "Object", "Relative to the low-poly. Rotating the object does not change the map"),
    ("WORLD", "World", "Relative to the scene. Rotating the object changes the map"),
]

ID_SOURCE_ITEMS: list[tuple[str, str, str]] = [
    ("SLOT", "Generated", "A distinct color per material slot"),
    ("VIEWPORT", "Viewport Color", "Each material's viewport display color"),
]

HEIGHT_RANGE_ITEMS: list[tuple[str, str, str]] = [
    ("AUTO", "Auto Fit", "Fit the range to the baked heights"),
    ("MANUAL", "Locked", "Use a fixed range, so bakes stay consistent"),
]

CURVATURE_SCALE_ITEMS: list[tuple[str, str, str]] = [
    ("AUTO", "Auto Fit", "Fit the scale to the baked curvature"),
    ("MANUAL", "Locked", "Use a fixed scale, so bakes stay consistent"),
]

POSITION_SCALE_ITEMS: list[tuple[str, str, str]] = [
    ("AUTO", "Auto Fit", "Fit to the high-poly's bounds"),
    ("MANUAL", "Locked", "Use a fixed scale, so bakes stay consistent"),
]

EXPOSURE_MODE_ITEMS: list[tuple[str, str, str]] = [
    (
        "CONTACT",
        "Contact",
        "How often the surface would touch the ground as the object is set down or tipped. Brightest on outer corners",
    ),
    ("DISTANCE", "Distance", "How far the surface is inside the high-poly's convex hull. White is on the hull"),
]

BENT_SPACE_ITEMS: list[tuple[str, str, str]] = [
    ("TANGENT", "Tangent", "Same space as the Normal map"),
    ("OBJECT", "Object / World", "Same space as the Normal (Object) map"),
]

# The maps that cast a second set of rays from each hit, so they use the Occlusion settings.
HEMISPHERE_MAPS: set[str] = {"AMBIENT_OCCLUSION", "THICKNESS", "BENT_NORMAL"}

# Three encodings of the same measured curvature.
CURVATURE_MAPS: set[str] = {"CURVATURE", "CONVEXITY", "CONCAVITY"}

# These match the constants that the native module exports. The enum strings are the
# UI's values and the integers are the values passed to Rust, as in `HIT_POLICY_VALUES`.
AXIS_VALUES: dict[str, int] = {"Z_UP": 0, "Y_UP": 1}
SPACE_VALUES: dict[str, int] = {"WORLD": 0, "OBJECT": 1}
ID_SOURCE_VALUES: dict[str, int] = {"SLOT": 0, "VIEWPORT": 1}
EXPOSURE_MODE_VALUES: dict[str, int] = {"CONTACT": 0, "DISTANCE": 1}

# `native_id` matches the native module's `MAP_*` constants.
MAPS: tuple[BakeMap, ...] = (
    BakeMap(
        "NORMAL",
        0,
        "Normal",
        "Tangent space normal map, using the low-poly's MikkTSpace tangents",
        "normal",
        srgb=False,
    ),
    BakeMap(
        "NORMAL_OBJECT",
        1,
        "Normal (Object)",
        "Normal map in object or world space",
        "normal_object",
        srgb=False,
    ),
    BakeMap(
        "POSITION",
        2,
        "Position",
        "High-poly surface position, normalized to its bounds",
        "position",
        srgb=False,
    ),
    BakeMap(
        "HEIGHT",
        3,
        "Height",
        "Distance from the low-poly to the high-poly. Mid-gray is level with the low-poly",
        "height",
        srgb=False,
    ),
    BakeMap(
        "MATERIAL_ID",
        4,
        "Material ID",
        "A flat color per material",
        "id",
        srgb=False,
    ),
    BakeMap(
        "OBJECT_ID",
        14,
        "Object ID",
        "A flat color per high-poly object",
        "object_id",
        srgb=False,
    ),
    BakeMap(
        "WIREFRAME",
        5,
        "Wireframe",
        "The low-poly's edges, drawn at a fixed width",
        "wireframe",
        srgb=False,
    ),
    BakeMap(
        "AMBIENT_OCCLUSION",
        6,
        "Ambient Occlusion",
        "How much ambient light reaches each pixel. White is open, black is occluded",
        "ao",
        srgb=False,
    ),
    BakeMap(
        "THICKNESS",
        7,
        "Thickness",
        "How thick the high-poly is under each pixel. Black is thick, white is thin",
        "thickness",
        srgb=False,
    ),
    BakeMap(
        "BENT_NORMAL",
        8,
        "Bent Normal",
        "The average direction ambient light reaches each pixel from",
        "bent_normal",
        srgb=False,
    ),
    BakeMap(
        "CURVATURE",
        9,
        "Curvature",
        "How curved the surface is. Mid-gray is flat, lighter is convex, darker is concave",
        "curvature",
        srgb=False,
    ),
    BakeMap(
        "CONVEXITY",
        10,
        "Convexity",
        "Convex curvature only, for edge wear masks",
        "convexity",
        srgb=False,
    ),
    BakeMap(
        "CONCAVITY",
        11,
        "Concavity",
        "Concave curvature only, for dirt and cavity masks",
        "concavity",
        srgb=False,
    ),
    BakeMap(
        "EXPOSURE",
        15,
        "Exposure",
        "How exposed the high-poly is to knocks, based on its convex hull",
        "exposure",
        srgb=False,
    ),
    BakeMap(
        "DERIVATIVE",
        12,
        "Derivative",
        "Surface slope in red and green. Blends by adding, unlike normal maps",
        "derivative",
        srgb=False,
    ),
    BakeMap(
        "TRANSFER",
        13,
        "Attribute Transfer",
        "A high-poly attribute, such as a color, UV map or mask, baked onto the low-poly",
        "transfer",
        srgb=False,
    ),
)

# The ray outcome map is for checking the cage and not for use in a game. It is not in `MAPS`, so the
# map list and Create Material, which read `MAPS`, leave it out, and the Info panel turns it on instead.
RAY_OUTCOME = BakeMap(
    "RAY_OUTCOME",
    16,
    "Ray Outcomes",
    (
        "A color-coded map detailing how each pixel's rays found the high-poly, indicating where the cage needs "
        "adjustment. Green hit, yellow needed a fallback, orange took the closest surface, magenta missed"
    ),
    "ray_outcomes",
    srgb=False,
)

# Every map a bake can write, so every map the Results panel can preview.
ALL_MAPS: tuple[BakeMap, ...] = (*MAPS, RAY_OUTCOME)

BY_IDENTIFIER: dict[str, BakeMap] = {entry.identifier: entry for entry in ALL_MAPS}

# An `ENUM_FLAG` property needs a power of two for each item. The bit comes from
# `native_id` and not from the position in `MAPS`, so that adding a map does not
# change the other maps' bits, and with them the maps a saved scene has selected.
MAP_ITEMS: list[tuple[str, str, str, str, int]] = [
    (entry.identifier, entry.label, entry.description, "", 1 << entry.native_id)
    for entry in MAPS
]

# The same bits for every map a bake can write, for the record of the maps that have been baked.
ALL_MAP_ITEMS: list[tuple[str, str, str, str, int]] = [
    (entry.identifier, entry.label, entry.description, "", 1 << entry.native_id)
    for entry in ALL_MAPS
]

# The same maps as a single-select enum, for an output texture's channel, which reads one map.
SINGLE_MAP_ITEMS: list[tuple[str, str, str]] = [
    (entry.identifier, entry.label, entry.description) for entry in MAPS
]

# Every map a bake can write as a single-select enum, for the map the preview shows.
PREVIEW_MAP_ITEMS: list[tuple[str, str, str]] = [
    (entry.identifier, entry.label, entry.description) for entry in ALL_MAPS
]

DEFAULT_MAPS: set[str] = {"NORMAL"}


def maps_in_order(selected: set[str], table: tuple[BakeMap, ...] = MAPS) -> list[BakeMap]:
    return [entry for entry in table if entry.identifier in selected]


# This only looks for an image that is already loaded, because a draw
# handler calls it, and a draw handler cannot add an image to the file.
def find_map_image(settings: Any, entry: BakeMap) -> Image | None:
    path = os.path.normpath(settings.resolve_output_path(entry.suffix))

    for image in bpy.data.images:
        if image.source == "FILE" and os.path.normpath(bpy.path.abspath(image.filepath, library=image.library)) == path:
            return image

    return None


# With `check_existing` and `reload`, an image that is already loaded is updated in place, so an open Image Editor and
# any material using it show the new bake. Painting the skew map depends on this: bake, inspect, paint, then bake again.
def load_map_image(path: str, entry: BakeMap) -> Image:
    image = bpy.data.images.load(path, check_existing=True)
    image.reload()

    # Blender does not save an image with no users, so the fake user keeps a map that nothing uses yet.
    image.use_fake_user = True

    cast(Any, image.colorspace_settings).name = "sRGB" if entry.srgb else "Non-Color"

    return image


# Each map has its own space setting, so the transforms only need to match if a map in the set is
# written in object space. The bent normal uses `normal_space`, unless it is written in tangent space.
def writes_object_space(settings: Any, selected: set[str]) -> bool:
    if "NORMAL_OBJECT" in selected and settings.normal_space == "OBJECT":
        return True

    if "POSITION" in selected and settings.position_space == "OBJECT":
        return True

    return "BENT_NORMAL" in selected and settings.bent_space == "OBJECT" and settings.normal_space == "OBJECT"


# A bake set writes one texture set, so object space must be the same for every island, and
# `object_transforms` takes it from the first group's low-poly. Only the low-polys are checked,
# because a high-poly's transform is already applied to its world-space positions and normals.
#
# If the low-polys have different transforms, no one object space fits them all. So every low-poly whose
# transform is not the identity is named, because applying the transforms on all of them makes them match.
def conflicting_transforms(low_objects: list[Object]) -> list[str]:
    if len(low_objects) < 2:
        return []

    matrices = [np.array(obj.matrix_world, dtype=np.float32) for obj in low_objects]

    if all(np.allclose(matrix, matrices[0], atol=TRANSFORM_TOLERANCE) for matrix in matrices[1:]):
        return []

    identity = np.identity(4, dtype=np.float32)

    return [
        obj.name
        for obj, matrix in zip(low_objects, matrices, strict=True)
        if not np.allclose(matrix, identity, atol=TRANSFORM_TOLERANCE)
    ]


# The two transforms that the object-space maps need. Points go through the inverse of `matrix_world`. Directions go
# through the transpose of its linear part, which is the inverse of the inverse transpose that took them to world space.
def object_transforms(obj: Object) -> tuple[Any, Any]:
    matrix = np.array(obj.matrix_world, dtype=np.float32)
    inverse = np.array(obj.matrix_world.inverted_safe(), dtype=np.float32)

    points = np.ascontiguousarray(inverse[:3, :4].ravel(), dtype=np.float32)

    directions = np.zeros((3, 4), dtype=np.float32)
    directions[:3, :3] = matrix[:3, :3].T

    return points, np.ascontiguousarray(directions.ravel(), dtype=np.float32)


# One material table for the whole bake set, with a remap from each object's slots to it. Slot
# indices are per object, so without the table, two objects that both use slot 0 would share
# one ID colour for two materials, and one material on two objects would get two colours.
#
# This returns the flat colour array the bake reads, a remap array for each object
# keyed by its name, and each entry's name. The colours are the materials' viewport
# display colours, so a viewport ID map matches Solid mode. An empty slot is black.
def material_table(objects: list[Object]) -> tuple[Any, dict[str, Any], list[str]]:
    order: dict[str, int] = {}
    colours: list[tuple[float, float, float]] = []
    remaps: dict[str, Any] = {}

    for obj in objects:
        remap = np.zeros(max(len(obj.material_slots), 1), dtype=np.int32)

        for index, slot in enumerate(obj.material_slots):
            material = slot.material
            # An empty slot is a separate entry for each object, because
            # empty slots on two objects are two different regions.
            key = material.name if material is not None else f"{obj.name}/{index}"

            if key not in order:
                order[key] = len(colours)
                colour = tuple(cast(Any, material.diffuse_color))[:3] if material is not None else (0.0, 0.0, 0.0)
                colours.append(colour)

            remap[index] = order[key]

        remaps[obj.name] = remap

    flat = np.array(colours or [(0.0, 0.0, 0.0)], dtype=np.float32)

    return np.ascontiguousarray(flat.ravel(), dtype=np.float32), remaps, list(order)
