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
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


import hashlib
import numpy as np

from bpy.types import Image
from typing import Any, Optional

from ...common.images import create_data_image


SKEW = "SKEW"
CAGE = "CAGE"

# Which property on the bake settings holds each map.
MAP_PROPERTIES: dict[str, str] = {
    SKEW: "skew_map",
    CAGE: "cage_map",
}

# The value a new map is filled with. If a map is missing, the bake uses white for both instead,
# as `paint::NEUTRAL` in Rust, because a missing map reaches Rust as `None` and not as a buffer.
#
# The skew map starts at its neutral white, so an unpainted skew map has no effect. The cage map starts at
# mid-grey, so that it can be painted both up and down. At white, every texel would start at the group's
# maximum and could only be painted down. The cost is that a new set traces at the middle of the cage range,
# not at its top. The buffer has eight bits a channel, so 0.5 reads back a fifth of a percent above the middle.
CREATED_AT: dict[str, float] = {
    SKEW: 1.0,
    CAGE: 0.5,
}

MAP_SUFFIXES: dict[str, str] = {
    SKEW: "skew",
    CAGE: "cage",
}

# The UV layout is stamped on the image when it is painted, and compared when baking. The
# pixels do not record the layout they were painted on, and packing with UVen changes the
# layout. Without the stamp, a repack would make the paint wrong with no warning.
UV_STATE_KEY = "uven_uv_state"


def map_name(prefix: str, kind: str) -> str:
    return f"{prefix or 'bake'}_{MAP_SUFFIXES[kind]}"


def resolve_map(settings: Any, kind: str) -> Optional[Image]:
    return getattr(settings, MAP_PROPERTIES[kind])


# The map the bake reads. If there is none yet, it is created at the bake set's paint resolution.
def ensure_map(settings: Any, kind: str) -> Image:
    image = resolve_map(settings, kind)

    if image is not None:
        return image

    image = create_data_image(
        map_name(settings.prefix, kind),
        settings.paint_map_resolution_x,
        settings.paint_map_resolution_y,
        CREATED_AT[kind],
    )
    setattr(settings, MAP_PROPERTIES[kind], image)

    return image


def uv_state(uvs: Any) -> str:
    return hashlib.blake2b(np.ascontiguousarray(uvs, dtype=np.float32).tobytes(), digest_size=8).hexdigest()


def stamp_uv_state(image: Image, uvs: Any) -> None:
    image[UV_STATE_KEY] = uv_state(uvs)


# A different layout is a warning and not an error, because a small UV edit far from the painted
# area does no harm, and only the user can judge that. A map with no stamp is never reported.
def uv_state_differs(image: Optional[Image], uvs: Any) -> bool:
    if image is None:
        return False

    stamped = image.get(UV_STATE_KEY)

    return stamped is not None and stamped != uv_state(uvs)
