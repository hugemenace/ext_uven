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
from tests.native_module import native


# One triangle with three corners, three vertices and one face.
ONE_TRIANGLE: dict[str, Any] = {
    "triangle_loops": ([0, 1, 2], np.int32),
    "triangle_vertices": ([0, 1, 2], np.int32),
    "triangle_polygons": ([0], np.int32),
    "corner_uvs": ([0.0, 0.0, 1.0, 0.0, 0.0, 1.0], np.float32),
    "vertex_positions": ([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], np.float32),
    "polygon_selection": ([True], np.bool_),
    "corner_pinned": ([False] * 3, np.bool_),
    "corner_selected": ([False] * 3, np.bool_),
    "polygon_stack_group": ([0], np.int32),
}


def mesh(**changes: list[Any]) -> native.PackMesh:
    arrays = {
        name: np.array(changes.get(name, values), dtype=dtype) for name, (values, dtype) in ONE_TRIANGLE.items()
    }

    return native.PackMesh(**arrays)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"triangle_loops": [0, 1]}, "triangle_loops must be a flat array of triples"),
        ({"triangle_vertices": [0, -1, 2]}, "triangle_vertices contains a negative index"),
        ({"corner_uvs": [0.0, 0.0, 1.0]}, "corner_uvs must be a flat array of pairs"),
        ({"vertex_positions": [0.0, 0.0]}, "vertex_positions must be a flat array of triples"),
        ({"triangle_polygons": [0, 0]}, "triangle arrays must all describe the same triangle count"),
        ({"corner_pinned": [False]}, "corner_pinned and corner_selected must be one entry per corner"),
        ({"corner_selected": [False] * 4}, "corner_pinned and corner_selected must be one entry per corner"),
        ({"polygon_stack_group": [0, 0]}, "polygon_stack_group must be one entry per face"),
        ({"triangle_loops": [0, 1, 3]}, "triangle_loops references a corner outside corner_uvs"),
        ({"triangle_vertices": [0, 1, 3]}, "triangle_vertices references a vertex outside vertex_positions"),
        ({"triangle_polygons": [1]}, "triangle_polygons references a face outside polygon_selection"),
        ({"triangle_polygons": [-1]}, "triangle_polygons references a face outside polygon_selection"),
    ],
)
def test_a_pack_mesh_refuses_arrays_that_do_not_agree(changes: dict[str, list[Any]], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        mesh(**changes)


def test_a_pack_mesh_counts_its_triangles_and_corners() -> None:
    triangle = mesh()

    assert (triangle.triangle_count, triangle.corner_count) == (1, 3)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"resolution_x": 0}, "resolution must be at least 1 on both axes"),
        ({"resolution_y": native.MAXIMUM_RESOLUTION + 1}, "resolution is beyond any usable texture size"),
        ({"padding_texels": native.MAXIMUM_RESOLUTION + 1}, "the padding or border is beyond any usable texture size"),
        ({"border_texels": 2_000_000_000}, "the padding or border is beyond any usable texture size"),
        ({"search_seconds": -1.0}, "the time budget must be a non-negative number of seconds"),
        ({"stall_seconds": math.inf}, "the time budget must be a non-negative number of seconds"),
        ({"grid_factor": 1.5}, r"grid_factor must be between 0 \(automatic\) and 1 cell per texel"),
        ({"grid_factor": math.nan}, r"grid_factor must be between 0 \(automatic\) and 1 cell per texel"),
        ({"rotation_mode": native.ROTATION_STEPS + 1}, "unknown rotation_mode"),
        ({"scale_mode": native.SCALE_PRESERVE + 1}, "unknown scale_mode"),
        ({"density_mode": native.DENSITY_LARGEST + 1}, "unknown density_mode"),
        ({"density_target": -1.0}, "density_target must be a non-negative texels-per-meter value"),
        ({"stack_offset": native.STACK_OFFSET_Y + 1}, "unknown stack_offset"),
        ({"lock_mode": native.LOCK_SELECTED + 1}, "unknown lock_mode"),
    ],
)
def test_pack_settings_refuse_values_the_pack_cannot_use(changes: dict[str, Any], message: str) -> None:
    options: dict[str, Any] = {"resolution_x": 64, "resolution_y": 64, **changes}

    with pytest.raises(ValueError, match=message):
        native.PackSettings(**options)


def test_pack_settings_accept_the_last_value_of_each_mode() -> None:
    native.PackSettings(
        64,
        64,
        grid_factor=1.0,
        rotation_mode=native.ROTATION_STEPS,
        scale_mode=native.SCALE_PRESERVE,
        density_mode=native.DENSITY_LARGEST,
        stack_offset=native.STACK_OFFSET_Y,
        lock_mode=native.LOCK_SELECTED,
    )


def test_pack_settings_accept_the_largest_resolution_padding_and_border() -> None:
    largest = native.MAXIMUM_RESOLUTION

    native.PackSettings(largest, largest, padding_texels=largest, border_texels=largest)


# The size solver is given settings at the packer's resolution and tries other sizes,
# so only the pack itself refuses a padding or border wider than its own texture.
@pytest.mark.parametrize("gutter", ["padding_texels", "border_texels"])
def test_a_pack_refuses_a_padding_or_border_wider_than_its_texture(gutter: str) -> None:
    options: dict[str, Any] = {"resolution_x": 64, "resolution_y": 32, gutter: 65}
    settings = native.PackSettings(**options)

    with pytest.raises(ValueError, match="the padding and border cannot be wider than the texture"):
        native.PackJob([mesh()], settings)


def test_a_pack_accepts_a_padding_as_wide_as_the_longer_side() -> None:
    native.PackJob([mesh()], native.PackSettings(64, 32, padding_texels=64, border_texels=64))
