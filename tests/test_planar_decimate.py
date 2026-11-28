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


ONE_DEGREE = math.radians(1.0)


# A unit square of `cells` by `cells` quads, two triangles each, flat and facing up, with one corner per
# triangle corner. The arrays are the keyword arguments `planar_decimate` takes, without the angle and margin.
def grid(cells: int) -> dict[str, Any]:
    side = cells + 1
    columns, rows = np.meshgrid(np.arange(side), np.arange(side))
    positions = np.stack([columns.ravel() / cells, rows.ravel() / cells, np.zeros(side * side)], axis=1)

    corners = (rows[:-1, :-1] * side + columns[:-1, :-1]).ravel()
    lower = np.stack([corners, corners + 1, corners + side + 1], axis=1)
    upper = np.stack([corners, corners + side + 1, corners + side], axis=1)
    triangles = np.stack([lower, upper], axis=1).reshape(-1, 3)

    return {
        "vertex_positions": positions.astype(np.float32).ravel(),
        "triangle_vertices": triangles.astype(np.int32).ravel(),
        "triangle_loops": np.arange(triangles.size, dtype=np.int32),
        "corner_normals": np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), triangles.size),
        "triangle_groups": np.zeros(len(triangles), dtype=np.int32),
        "sharp_edges": np.empty(0, dtype=np.int32),
    }


def test_a_flat_grid_is_decimated_to_its_corners() -> None:
    result = native.planar_decimate(**grid(6), max_angle=ONE_DEGREE, margin=0)

    assert result.vertex_sources.tolist() == [0, 6, 42, 48]
    assert len(result.triangle_vertices) == 6
    assert len(result.triangle_sources) == 2
    assert len(result.corner_sources) == 6
    assert np.allclose(result.corner_normals.reshape(-1, 3), [0.0, 0.0, 1.0])


# The output must be writable through `foreach_set` and usable as numpy indices, so each array has a fixed type.
def test_every_array_has_the_type_blender_and_numpy_need() -> None:
    result = native.planar_decimate(**grid(4), max_angle=ONE_DEGREE, margin=0)

    for array in (result.vertex_sources, result.triangle_vertices, result.triangle_sources, result.corner_sources):
        assert array.dtype == np.uint32

    assert result.corner_normals.dtype == np.float32


def test_each_corner_names_a_loop_of_the_same_vertex() -> None:
    arrays = grid(5)
    arrays["vertex_positions"][3 * 6 * 3 + 3 * 3 + 2] = 0.3
    result = native.planar_decimate(**arrays, max_angle=ONE_DEGREE, margin=0)

    corner_vertices = arrays["triangle_vertices"][result.corner_sources]
    output_vertices = result.vertex_sources[result.triangle_vertices]

    assert np.array_equal(corner_vertices, output_vertices)


# The corners at the bottom row's vertices lean by 2 degrees, so the triangles
# there are kept. Each ring of margin keeps the next row of quads too.
def test_a_wider_margin_keeps_more_triangles_beside_a_lean() -> None:
    arrays = grid(8)
    lean = np.array([0.0, -math.sin(math.radians(2.0)), math.cos(math.radians(2.0))], dtype=np.float32)
    normals = arrays["corner_normals"].reshape(-1, 3)
    normals[arrays["triangle_vertices"] < 9] = lean

    counts = [
        len(native.planar_decimate(**arrays, max_angle=ONE_DEGREE, margin=margin).triangle_sources)
        for margin in range(3)
    ]

    assert counts[0] < counts[1] < counts[2]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"triangle_groups": np.zeros(1, dtype=np.int32)}, "one entry per triangle"),
        ({"triangle_loops": np.zeros(3, dtype=np.int32)}, "one entry per triangle"),
        ({"triangle_vertices": np.full(150, 99, dtype=np.int32)}, "outside vertex_positions"),
        ({"corner_normals": np.zeros(3, dtype=np.float32)}, "outside corner_normals"),
        ({"sharp_edges": np.array([0, 1, 2], dtype=np.int32)}, "vertex pairs"),
        ({"sharp_edges": np.array([0, -1], dtype=np.int32)}, "vertex pairs"),
        ({"triangle_vertices": np.zeros(4, dtype=np.int32)}, "flat array of triples"),
    ],
)
def test_planar_decimate_refuses_inconsistent_arrays(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        native.planar_decimate(**{**grid(5), **changes}, max_angle=ONE_DEGREE, margin=0)


@pytest.mark.parametrize("angle", [-0.1, math.pi])
def test_planar_decimate_refuses_an_angle_outside_a_quarter_turn(angle: float) -> None:
    with pytest.raises(ValueError, match="quarter turn"):
        native.planar_decimate(**grid(2), max_angle=angle, margin=0)
