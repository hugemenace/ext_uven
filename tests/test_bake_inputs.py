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


import math
import pytest
import numpy as np

from typing import Any
from collections.abc import Callable
from tests.native_module import native
from tests.bake_scenes import RGBA, low_plane, plane


# `BakeSettings` refuses supersampling above 8. The binary does not export that limit.
BAKE_SSAA_MAXIMUM = 8

# A triangle that uses corners 0 to 2 and vertices 0 to 2.
ONE_TRIANGLE = {
    "triangle_loops": [0, 1, 2],
    "triangle_vertices": [0, 1, 2],
    "triangle_polygons": [0],
    "vertex_positions": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    "corner_normals": [0.0, 0.0, 1.0] * 3,
}

INTEGER_ARRAYS = {"triangle_loops", "triangle_vertices", "triangle_polygons", "polygon_materials"}


def mesh(**changes: Any) -> native.BakeMesh:
    arrays = {**ONE_TRIANGLE, **changes}
    options: dict[str, Any] = {
        name: np.array(value, dtype=np.int32 if name in INTEGER_ARRAYS else np.float32)
        for name, value in arrays.items()
        if name != "attribute_corners"
    }

    return native.BakeMesh(**options, attribute_corners=bool(changes.get("attribute_corners", False)))


def settings(**changes: Any) -> native.BakeSettings:
    options: dict[str, Any] = {"resolution_x": 16, "resolution_y": 16, "maps": [native.MAP_NORMAL]}
    options["map_paths"] = ["normal.png"]
    options.update(changes)

    return native.BakeSettings(**options)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"triangle_loops": [0, 1]}, "triangle_loops must be a flat array of triples"),
        ({"triangle_vertices": [0, -1, 2]}, "triangle_vertices contains a negative index"),
        ({"vertex_positions": [0.0, 0.0]}, "vertex_positions must be a flat array of triples"),
        ({"corner_normals": [0.0, 0.0]}, "corner_normals must be a flat array of triples"),
        ({"triangle_polygons": [0, 0]}, "triangle arrays must all describe the same triangle count"),
        ({"triangle_loops": [0, 1, 3]}, "triangle_loops references a corner outside corner_normals"),
        ({"triangle_vertices": [0, 1, 3]}, "triangle_vertices references a vertex outside vertex_positions"),
        ({"corner_uvs": [0.0, 0.0]}, "corner_uvs must be one pair per corner"),
        ({"corner_tangents": [1.0, 0.0, 0.0]}, "corner_tangents must be one triple per corner"),
        ({"bitangent_signs": [1.0]}, "bitangent_signs must be one entry per corner"),
        ({"attribute": [1.0] * RGBA}, "attribute must hold RGBA for every element of its domain"),
        (
            {"attribute": [1.0] * RGBA * 3 + [1.0], "attribute_corners": True},
            "attribute must hold RGBA for every element of its domain",
        ),
        ({"triangle_polygons": [-1]}, "triangle_polygons references a face outside polygon_materials"),
        ({"polygon_materials": []}, None),
        ({"triangle_polygons": [1], "polygon_materials": [0]}, "references a face outside polygon_materials"),
    ],
)
def test_a_bake_mesh_refuses_arrays_that_do_not_agree(changes: dict[str, Any], message: str | None) -> None:
    if message is None:
        mesh(**changes)

        return

    with pytest.raises(ValueError, match=message):
        mesh(**changes)


def test_a_bake_mesh_counts_its_triangles_corners_and_vertices() -> None:
    low = plane(2)

    assert (low.triangle_count, low.corner_count, low.vertex_count) == (8, 24, 9)


def test_an_attribute_can_be_on_corners_or_on_vertices() -> None:
    mesh(attribute=[1.0] * RGBA * 3)
    mesh(attribute=[1.0] * RGBA * 3, attribute_corners=True)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"highs": []}, "a bake group needs at least one high-poly mesh"),
        ({"cage_minimum": -0.1}, "cage distances must be finite and not negative"),
        ({"cage_maximum": math.inf}, "cage distances must be finite and not negative"),
        ({"cage_inward": math.nan}, "cage distances must be finite and not negative"),
        ({"bevel_radius": -0.1}, "the bevel radius must be finite and not negative"),
        ({"bevel_radius": math.nan}, "the bevel radius must be finite and not negative"),
        ({"bevel_samples": native.MAXIMUM_BEVEL_SAMPLES + 1}, "bevel_samples must be at most 256"),
    ],
)
def test_a_bake_group_refuses_unusable_distances(changes: dict[str, Any], message: str) -> None:
    options: dict[str, Any] = {"low": low_plane(), "highs": [plane(2, uvs=False)], **changes}

    with pytest.raises(ValueError, match=message):
        native.BakeGroup(**options)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"resolution_x": 0}, "resolution must be at least 1 on both axes"),
        ({"resolution_y": native.MAXIMUM_RESOLUTION + 1}, "resolution is beyond any usable texture size"),
        ({"ssaa": 0}, "ssaa must be between 1 and 8"),
        ({"ssaa": BAKE_SSAA_MAXIMUM + 1}, "ssaa must be between 1 and 8"),
        ({"occlusion_rays": native.MAXIMUM_OCCLUSION_RAYS + 1}, "occlusion_rays must be at most 4096"),
        ({"hit_policy": native.HIT_MATCH_ID + 1}, "unknown hit_policy"),
        ({"bit_depth": 12}, "bit_depth must be 8 or 16"),
        ({"maps": [], "map_paths": []}, "maps must name at least one map to bake"),
        ({"map_paths": []}, "maps and map_paths must run in step"),
        ({"map_paths": [""]}, "every map must name a file to write"),
        ({"maps": [native.MAP_RAY_OUTCOME + 1]}, "unknown map"),
        ({"height_extent": 0.0}, "a locked height extent must be finite and above zero"),
        ({"height_extent": math.nan}, "a locked height extent must be finite and above zero"),
        ({"curvature_scale": -1.0}, "a locked curvature scale must be finite and above zero"),
        ({"position_scale": 0.0}, "a locked position scale must be finite and above zero"),
        ({"material_colours": np.zeros(4, dtype=np.float32)}, "material_colours must be a flat array of triples"),
        (
            {"cage_map": np.zeros(3, dtype=np.float32), "cage_map_size": (2, 2)},
            r"cage_map does not hold one value per texel of \(2, 2\)",
        ),
        (
            {"skew_map": np.zeros(4, dtype=np.float32), "skew_map_size": (4, 4)},
            r"skew_map does not hold one value per texel of \(4, 4\)",
        ),
        ({"object_from_world": np.zeros(9, dtype=np.float32)}, "object_from_world must hold twelve values"),
        (
            {"object_normals_from_world": np.full(12, np.nan, dtype=np.float32)},
            "object_normals_from_world is not a usable transform",
        ),
    ],
)
def test_bake_settings_refuse_values_the_bake_cannot_use(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        settings(**changes)


def test_bake_settings_accept_the_largest_resolution_and_supersampling() -> None:
    settings(
        resolution_x=native.MAXIMUM_RESOLUTION,
        resolution_y=native.MAXIMUM_RESOLUTION,
        ssaa=BAKE_SSAA_MAXIMUM,
        occlusion_rays=native.MAXIMUM_OCCLUSION_RAYS,
    )


def test_a_bake_group_accepts_the_most_bevel_samples() -> None:
    native.BakeGroup(low_plane(), [plane(2, uvs=False)], bevel_samples=native.MAXIMUM_BEVEL_SAMPLES)


def test_bake_settings_accept_painted_maps_of_their_own_size() -> None:
    settings(
        cage_map=np.zeros(8, dtype=np.float32),
        cage_map_size=(4, 2),
        skew_map=np.ones(4, dtype=np.float32),
        skew_map_size=(2, 2),
        object_from_world=np.eye(3, 4, dtype=np.float32).ravel(),
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"resolution_y": 0}, "resolution must be at least 1 on both axes"),
        ({"resolution_x": native.MAXIMUM_RESOLUTION + 1}, "resolution is beyond any usable texture size"),
        ({"ssaa": 0}, "ssaa must be between 1 and 4 for a shader bake"),
        ({"ssaa": native.MAXIMUM_SHADE_SSAA + 1}, "ssaa must be between 1 and 4 for a shader bake"),
    ],
)
def test_shade_settings_refuse_values_the_shader_bake_cannot_use(changes: dict[str, Any], message: str) -> None:
    options: dict[str, Any] = {"resolution_x": 16, "resolution_y": 16, **changes}

    with pytest.raises(ValueError, match=message):
        native.ShadeSettings(**options)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: native.OutputChannel(source=native.SOURCE_BUFFER + 1), "unknown channel source"),
        (lambda: native.OutputChannel(swizzle=native.SWIZZLE_LUMINANCE + 1), "unknown channel swizzle"),
        (lambda: native.OutputChannel(source=native.SOURCE_BUFFER), "a buffer channel must name the source it reads"),
    ],
)
def test_an_output_channel_refuses_a_source_it_cannot_read(make: Callable[[], object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make()


# Two triangles that meet at a right angle along the X axis, one facing +Z and one facing +Y. Their
# shared vertices average the two face normals, and each other vertex keeps the normal of its own face.
def test_averaged_normals_average_the_faces_around_each_vertex() -> None:
    positions = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1], dtype=np.float32)
    triangles = np.array([0, 1, 2, 1, 0, 3], dtype=np.int32)
    normals = native.averaged_normals(positions, triangles).reshape(-1, 3)
    diagonal = 1.0 / math.sqrt(2.0)

    assert np.allclose(normals[0], [0.0, diagonal, diagonal], atol=1e-6)
    assert np.allclose(normals[1], [0.0, diagonal, diagonal], atol=1e-6)
    assert np.allclose(normals[2], [0.0, 0.0, 1.0], atol=1e-6)
    assert np.allclose(normals[3], [0.0, 1.0, 0.0], atol=1e-6)


def test_averaged_normals_refuse_a_triangle_outside_the_vertices() -> None:
    with pytest.raises(ValueError, match="triangle_vertices references a vertex outside vertex_positions"):
        native.averaged_normals(np.zeros(6, dtype=np.float32), np.array([0, 1, 2], dtype=np.int32))


def test_each_slot_has_its_own_hue() -> None:
    colours = {tuple(native.hue_colour(slot)) for slot in range(8)}

    assert len(colours) == 8
