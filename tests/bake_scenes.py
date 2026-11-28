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


import numpy as np

from typing import Any
from pathlib import Path
from numpy.typing import NDArray
from tests.png_files import read_png
from tests.native_module import native
from collections.abc import Callable, Sequence


CORNERS_PER_TRIANGLE = 3
RGBA = 4

EIGHT_BIT_MAXIMUM = 255
SIXTEEN_BIT_MAXIMUM = 65535

# A cage this deep reaches every high-poly surface the tests build, which stays within 0.25 of the low-poly.
CAGE_DEPTH = 0.3

# Texels this close to the edge of the sheet are left out of value checks. Their
# rays start at the edge of the low-poly, where the high-poly's own edge is.
EDGE_TEXELS = 4

SHEET_SIZE = 32


def flat(x: float, y: float) -> float:
    return 0.0


# A unit square in X and Y, split into `cells` by `cells` quads, with each vertex at `height(x, y)`, then
# scaled by `size`. Its UVs are its unscaled X and Y, so the square covers the whole sheet, or are scaled by
# `uv_scale` toward the sheet's corner. `rotation` turns the whole square, with its tangents, about the origin.
# The corner normals are the averaged vertex normals, so a high-poly built this way is shaded by its own shape.
def plane(
    cells: int,
    height: Callable[[float, float], float] = flat,
    uvs: bool = True,
    tangents: bool = True,
    materials: Callable[[int, int], int] | None = None,
    attribute: Sequence[float] | None = None,
    attribute_corners: bool = False,
    size: float = 1.0,
    uv_scale: float = 1.0,
    rotation: NDArray[np.float32] | None = None,
) -> native.BakeMesh:
    steps = np.linspace(0.0, 1.0, cells + 1)
    unscaled = np.array([[x, y, height(x, y)] for y in steps for x in steps], dtype=np.float32)
    turn = np.identity(3, dtype=np.float32) if rotation is None else rotation
    positions = np.asarray((unscaled * size) @ turn.T, dtype=np.float32)
    triangles: list[tuple[int, int, int]] = []
    polygons: list[int] = []

    for row in range(cells):
        for column in range(cells):
            corner = row * (cells + 1) + column
            above = corner + cells + 1
            triangles += [(corner, corner + 1, above + 1), (corner, above + 1, above)]
            polygons += [row * cells + column] * 2

    triangle_vertices = np.array(triangles, dtype=np.int32).ravel()
    corner_count = len(triangle_vertices)
    vertex_normals = native.averaged_normals(positions.ravel(), triangle_vertices).reshape(-1, 3)
    options: dict[str, Any] = {}

    if uvs:
        options["corner_uvs"] = np.ascontiguousarray(unscaled[triangle_vertices][:, :2].ravel() * uv_scale)

    if uvs and tangents:
        options["corner_tangents"] = np.tile(turn[:, 0].astype(np.float32), corner_count)
        options["bitangent_signs"] = np.ones(corner_count, dtype=np.float32)

    if materials is not None:
        slots = [materials(polygon % cells, polygon // cells) for polygon in range(cells * cells)]
        options["polygon_materials"] = np.array(slots, dtype=np.int32)

    if attribute is not None:
        elements = corner_count if attribute_corners else len(positions)
        options["attribute"] = np.tile(np.array(attribute, dtype=np.float32), elements)
        options["attribute_corners"] = attribute_corners

    return native.BakeMesh(
        np.arange(corner_count, dtype=np.int32),
        triangle_vertices,
        np.array(polygons, dtype=np.int32),
        positions.ravel(),
        np.ascontiguousarray(vertex_normals[triangle_vertices].ravel(), dtype=np.float32),
        **options,
    )


def low_plane() -> native.BakeMesh:
    return plane(1)


def group(high: native.BakeMesh, **options: Any) -> native.BakeGroup:
    options.setdefault("cage_maximum", CAGE_DEPTH)
    options.setdefault("cage_inward", CAGE_DEPTH)

    return native.BakeGroup(low_plane(), [high], **options)


def run_bake(
    folder: Path, maps: Sequence[int], groups: Sequence[native.BakeGroup], **settings: Any
) -> tuple[native.BakeResult, list[NDArray[np.uint16]]]:
    paths = [str(folder / f"map_{index}.png") for index in range(len(maps))]
    size = settings.pop("size", SHEET_SIZE)
    job = native.BakeJob(groups, native.BakeSettings(size, size, list(maps), paths, **settings))
    job.start()
    result = job.take_result()

    if result.error is not None:
        return result, []

    return result, [read_png(Path(path)) for path in result.output_paths]


def interior(image: NDArray[np.uint16]) -> NDArray[np.uint16]:
    return image[EDGE_TEXELS:-EDGE_TEXELS, EDGE_TEXELS:-EDGE_TEXELS]


# The distinct texel values in an image, one row each.
def texel_values(image: NDArray[np.uint16]) -> NDArray[np.uint16]:
    return np.unique(image.reshape(-1, image.shape[-1]), axis=0)


# A unit vector component is stored as `value * 0.5 + 0.5`, then scaled to the bit depth.
def encoded_component(value: float, maximum: int = EIGHT_BIT_MAXIMUM) -> int:
    return round((value * 0.5 + 0.5) * maximum)


def encoded_unit(value: float, maximum: int = EIGHT_BIT_MAXIMUM) -> int:
    return round(value * maximum)
