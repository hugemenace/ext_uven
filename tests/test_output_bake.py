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


import pytest
import numpy as np

from typing import Any
from pathlib import Path
from tests.png_files import read_png
from tests.native_module import native
from tests.bake_scenes import (
    RGBA, SHEET_SIZE, SIXTEEN_BIT_MAXIMUM, EIGHT_BIT_MAXIMUM, texel_values, low_plane, plane, encoded_unit,
)


RGB = 3
COLOUR = (0.2, 0.4, 0.6)

# 0.5 in linear light is 0.7354 after the sRGB transfer function.
HALF_IN_SRGB = 188


def output(low: native.BakeMesh | None = None, **settings: Any) -> native.OutputBake:
    return native.OutputBake(low or low_plane(), native.ShadeSettings(SHEET_SIZE, SHEET_SIZE, **settings))


def buffer(key: str) -> native.OutputChannel:
    return native.OutputChannel(source=native.SOURCE_BUFFER, key=key)


def channel(key: str, swizzle: int, invert: bool = False) -> native.OutputChannel:
    return native.OutputChannel(source=native.SOURCE_BUFFER, key=key, swizzle=swizzle, invert=invert)


def constant(value: float) -> native.OutputChannel:
    return native.OutputChannel(source=native.SOURCE_CONSTANT, constant=value)


def unassigned() -> native.OutputChannel:
    return native.OutputChannel()


def colour_channels(key: str) -> list[native.OutputChannel]:
    return [
        channel(key, native.SWIZZLE_RED),
        channel(key, native.SWIZZLE_GREEN),
        channel(key, native.SWIZZLE_BLUE),
        unassigned(),
    ]


def shaded_sheet(colour: tuple[float, float, float], ssaa: int = 1) -> np.ndarray[Any, np.dtype[np.float32]]:
    texels = (SHEET_SIZE * ssaa) ** 2

    return np.tile(np.array([*colour, 1.0], dtype=np.float32), texels)


def test_an_output_without_alpha_is_written_as_rgb(tmp_path: Path) -> None:
    bake = output()
    bake.add_constant("colour", COLOUR)
    result = bake.write(str(tmp_path / "colour.png"), colour_channels("colour"))
    image = read_png(tmp_path / "colour.png")

    assert result.error is None
    assert result.output_path == str(tmp_path / "colour.png")
    assert image.shape == (SHEET_SIZE, SHEET_SIZE, RGB)
    assert texel_values(image).tolist() == [[encoded_unit(value) for value in COLOUR]]


def test_each_channel_takes_its_own_source(tmp_path: Path) -> None:
    bake = output()
    bake.add_constant("colour", COLOUR)
    channels = [
        channel("colour", native.SWIZZLE_BLUE),
        channel("colour", native.SWIZZLE_RED, invert=True),
        constant(0.5),
        channel("colour", native.SWIZZLE_LUMINANCE),
    ]
    bake.write(str(tmp_path / "packed.png"), channels)
    image = read_png(tmp_path / "packed.png")
    (red, green, blue, alpha), = texel_values(image).tolist()

    assert image.shape == (SHEET_SIZE, SHEET_SIZE, RGBA)
    assert red == encoded_unit(COLOUR[2])
    assert green == encoded_unit(1.0 - COLOUR[0])
    assert blue == encoded_unit(0.5)
    assert encoded_unit(COLOUR[0]) < alpha < encoded_unit(COLOUR[2])


def test_srgb_applies_the_transfer_function_to_colour_only(tmp_path: Path) -> None:
    bake = output()
    bake.add_constant("half", (0.5, 0.5, 0.5))
    bake.write(str(tmp_path / "srgb.png"), [*colour_channels("half")[:3], constant(0.5)], srgb=True)

    assert texel_values(read_png(tmp_path / "srgb.png")).tolist() == [[HALF_IN_SRGB] * RGB + [encoded_unit(0.5)]]


def test_sixteen_bits_keep_the_full_precision(tmp_path: Path) -> None:
    bake = output()
    bake.add_constant("colour", COLOUR)
    bake.write(str(tmp_path / "deep.png"), colour_channels("colour"), bit_depth=16)
    expected = [encoded_unit(value, SIXTEEN_BIT_MAXIMUM) for value in COLOUR]

    assert texel_values(read_png(tmp_path / "deep.png")).tolist() == [expected]


@pytest.mark.parametrize("ssaa", [1, native.MAXIMUM_SHADE_SSAA])
def test_a_shaded_socket_is_resolved_onto_the_low_poly(tmp_path: Path, ssaa: int) -> None:
    bake = output(ssaa=ssaa)
    bake.add_socket("base", shaded_sheet(COLOUR, ssaa))
    bake.write(str(tmp_path / "base.png"), colour_channels("base"))

    assert bake.has_source("base")
    assert bake.valid_texels == SHEET_SIZE * SHEET_SIZE
    assert bake.skipped_triangles == 0
    assert texel_values(read_png(tmp_path / "base.png")).tolist() == [[encoded_unit(value) for value in COLOUR]]


def test_a_sheet_of_another_size_is_resampled(tmp_path: Path) -> None:
    half = SHEET_SIZE // 2
    bake = output()
    bake.add_sheet("loaded", np.tile(np.array([*COLOUR, 1.0], dtype=np.float32), half * half), half, half)
    bake.write(str(tmp_path / "loaded.png"), colour_channels("loaded"))

    assert texel_values(read_png(tmp_path / "loaded.png")).tolist() == [[encoded_unit(value) for value in COLOUR]]


def test_a_missing_source_is_a_result(tmp_path: Path) -> None:
    result = output().write(str(tmp_path / "missing.png"), colour_channels("absent"))

    assert result.error == "missing_source"


def test_a_low_poly_without_uvs_is_a_result(tmp_path: Path) -> None:
    bake = output(plane(1, uvs=False))
    bake.add_constant("colour", COLOUR)

    assert bake.write(str(tmp_path / "flat.png"), colour_channels("colour")).error == "no_uvs"


def test_an_unwritable_path_is_a_result(tmp_path: Path) -> None:
    bake = output()
    bake.add_constant("colour", COLOUR)

    assert bake.write(str(tmp_path / "missing" / "folder.png"), colour_channels("colour")).error == "write_failed"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"channels": "three"}, "an output texture needs one channel each for R, G, B and A"),
        ({"bit_depth": 12}, "bit_depth must be 8 or 16"),
        ({"dither": native.DITHER_NORMAL_MAP + 1}, r"dither must be 0 \(off\), 1 \(standard\) or 2 \(normal map\)"),
        ({"output_path": ""}, "output_path must name a file to write"),
    ],
)
def test_write_refuses_arguments_it_cannot_use(tmp_path: Path, changes: dict[str, Any], message: str) -> None:
    bake = output()
    bake.add_constant("colour", COLOUR)
    options: dict[str, Any] = {"output_path": str(tmp_path / "out.png"), "channels": colour_channels("colour")}
    options.update(changes)

    if options["channels"] == "three":
        options["channels"] = colour_channels("colour")[:3]

    with pytest.raises(ValueError, match=message):
        bake.write(**options)


def test_a_shaded_socket_must_cover_every_subtexel() -> None:
    with pytest.raises(ValueError, match="shaded must hold RGBA for 64 × 64 subtexels"):
        output(ssaa=2).add_socket("base", shaded_sheet(COLOUR))


def test_a_sheet_must_cover_every_texel_of_its_size() -> None:
    with pytest.raises(ValueError, match="loaded must hold RGBA for every texel of 4 × 4"):
        output().add_sheet("loaded", np.zeros(RGBA, dtype=np.float32), 4, 4)


def test_an_eight_bit_alpha_from_a_constant_is_written_as_is(tmp_path: Path) -> None:
    bake = output()
    bake.add_constant("colour", COLOUR)
    bake.write(str(tmp_path / "alpha.png"), [*colour_channels("colour")[:3], constant(1.0)])

    assert texel_values(read_png(tmp_path / "alpha.png"))[:, 3].tolist() == [EIGHT_BIT_MAXIMUM]
