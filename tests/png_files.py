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
import struct
import numpy as np

from pathlib import Path
from numpy.typing import NDArray


SIGNATURE = b"\x89PNG\r\n\x1a\n"

# Each colour type's number of channels. The bake writes no palette images.
CHANNELS = {0: 1, 2: 3, 4: 2, 6: 4}

FILTER_NONE = 0
FILTER_SUB = 1
FILTER_UP = 2
FILTER_AVERAGE = 3
FILTER_PAETH = 4

BITS_PER_BYTE = 8
BYTE_VALUES = 256

# Each chunk is its length, its type, its data and a checksum.
LENGTH_BYTES = 4
TYPE_BYTES = 4
CHECKSUM_BYTES = 4


# Pillow reads a 16-bit RGB or RGBA image as 8-bit, so the tests decode the bake's
# images themselves. Only non-interlaced 8-bit and 16-bit images are read, since the
# bake writes no other kind. Rows are returned in file order, which is top to bottom.
def read_png(path: Path) -> NDArray[np.uint16]:
    data = path.read_bytes()

    if not data.startswith(SIGNATURE):
        raise ValueError(f"{path} is not a PNG file")

    header, compressed = _chunks(data[len(SIGNATURE) :])
    width, height, depth, colour_type, _, _, interlace = struct.unpack(">IIBBBBB", header)

    if colour_type not in CHANNELS or depth not in (8, 16) or interlace:
        raise ValueError(f"{path} is a kind of PNG the bake does not write")

    channels = CHANNELS[colour_type]
    pixel_bytes = channels * depth // BITS_PER_BYTE
    rows = _unfiltered(zlib.decompress(compressed), height, width * pixel_bytes, pixel_bytes)
    dtype = ">u2" if depth == 16 else "u1"

    return np.frombuffer(rows, dtype=dtype).reshape(height, width, channels).astype(np.uint16)


def _chunks(data: bytes) -> tuple[bytes, bytes]:
    header = b""
    compressed = bytearray()
    offset = 0

    while offset < len(data):
        (length,) = struct.unpack(">I", data[offset : offset + LENGTH_BYTES])
        body_start = offset + LENGTH_BYTES + TYPE_BYTES
        kind = data[offset + LENGTH_BYTES : body_start]
        body = data[body_start : body_start + length]
        offset = body_start + length + CHECKSUM_BYTES

        if kind == b"IHDR":
            header = body
        elif kind == b"IDAT":
            compressed += body

    return header, bytes(compressed)


def _unfiltered(stream: bytes, height: int, row_bytes: int, pixel_bytes: int) -> bytes:
    output = bytearray()
    previous = bytearray(row_bytes)

    for row in range(height):
        start = row * (row_bytes + 1)
        kind = stream[start]
        current = bytearray(stream[start + 1 : start + 1 + row_bytes])

        for index in range(row_bytes):
            left = current[index - pixel_bytes] if index >= pixel_bytes else 0
            above = previous[index]
            corner = previous[index - pixel_bytes] if index >= pixel_bytes else 0
            current[index] = (current[index] + predicted(kind, left, above, corner)) % BYTE_VALUES

        output += current
        previous = current

    return bytes(output)


def predicted(kind: int, left: int, above: int, corner: int) -> int:
    if kind == FILTER_NONE:
        return 0

    if kind == FILTER_SUB:
        return left

    if kind == FILTER_UP:
        return above

    if kind == FILTER_AVERAGE:
        return (left + above) // 2

    if kind == FILTER_PAETH:
        estimate = left + above - corner
        distances = (abs(estimate - left), abs(estimate - above), abs(estimate - corner))

        if distances[0] <= distances[1] and distances[0] <= distances[2]:
            return left

        return above if distances[1] <= distances[2] else corner

    raise ValueError(f"Unknown PNG filter {kind}")
