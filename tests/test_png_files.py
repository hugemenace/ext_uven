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


import zlib
import pytest
import struct
import numpy as np

from pathlib import Path
from numpy.typing import NDArray
from tests.bake_scenes import RGBA
from tests.png_files import (
    FILTER_UP, FILTER_SUB, SIGNATURE, FILTER_NONE, FILTER_PAETH, FILTER_AVERAGE, BITS_PER_BYTE, BYTE_VALUES, read_png,
    predicted,
)


COLOUR_TYPE_RGBA = 6
COLOUR_TYPE_GREY_ALPHA = 4


def chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


# Each row is filtered with the given filter, which `read_png` must undo.
def write_png(path: Path, pixels: NDArray[np.uint16], depth: int, filters: list[int]) -> None:
    height, width, channels = pixels.shape
    colour_type = COLOUR_TYPE_RGBA if channels == RGBA else COLOUR_TYPE_GREY_ALPHA
    pixel_bytes = channels * depth // BITS_PER_BYTE
    rows = pixels.astype(">u2" if depth == 16 else "u1")
    stream = bytearray()
    previous = bytes(width * pixel_bytes)

    for row, kind in zip(range(height), filters, strict=True):
        current = rows[row].tobytes()
        stream.append(kind)

        for index, value in enumerate(current):
            left = current[index - pixel_bytes] if index >= pixel_bytes else 0
            corner = previous[index - pixel_bytes] if index >= pixel_bytes else 0
            stream.append((value - predicted(kind, left, previous[index], corner)) % BYTE_VALUES)

        previous = current

    header = struct.pack(">IIBBBBB", width, height, depth, colour_type, 0, 0, 0)
    chunks = chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(stream))) + chunk(b"IEND", b"")
    path.write_bytes(SIGNATURE + chunks)


@pytest.mark.parametrize("depth", [8, 16])
def test_every_filter_is_undone(tmp_path: Path, depth: int) -> None:
    filters = [FILTER_NONE, FILTER_SUB, FILTER_UP, FILTER_AVERAGE, FILTER_PAETH]
    maximum = 2**depth - 1
    generator = np.random.default_rng(0)
    pixels = generator.integers(0, maximum, size=(len(filters), 3, 4), endpoint=True).astype(np.uint16)
    write_png(tmp_path / "filters.png", pixels, depth, filters)

    assert np.array_equal(read_png(tmp_path / "filters.png"), pixels)


# 1000 and 1001 differ only in the low byte, which an 8-bit reader loses.
def test_sixteen_bit_values_keep_their_low_byte(tmp_path: Path) -> None:
    pixels = np.array([[[1000, 65535], [1001, 65535]]], dtype=np.uint16)
    write_png(tmp_path / "deep.png", pixels, 16, [FILTER_NONE])

    assert read_png(tmp_path / "deep.png")[0, :, 0].tolist() == [1000, 1001]


def test_a_file_that_is_not_a_png_is_refused(tmp_path: Path) -> None:
    (tmp_path / "text.png").write_bytes(b"not an image")

    with pytest.raises(ValueError, match="is not a PNG file"):
        read_png(tmp_path / "text.png")
