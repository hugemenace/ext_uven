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


import re
import math

from typing import NamedTuple
from collections.abc import Sequence


DEFAULT_LOW_SUFFIX = "_low"
DEFAULT_HIGH_SUFFIX = "_high"

# The share of the diagonal of a low-poly's bounding box that a new group's cage reaches, outward and inward.
CAGE_SHARE = 0.01

PROXY_SUFFIX = "_proxy"

# Blender names a duplicate of `lid_high` as `lid_high.001`, and Simplify Geometry names its copy `lid_high_proxy`. Both
# suffixes are removed first, so a duplicate or a proxy of a high-poly belongs to the same group as its original. A
# proxy of a duplicate is named `lid_high.001_proxy`, and a second proxy of one high-poly is named `lid_high_proxy.001`.
COPY_SUFFIXES = re.compile(rf"(\.\d{{3}})?({re.escape(PROXY_SUFFIX)})?(\.\d{{3}})?$")

LOW = "LOW"
HIGH = "HIGH"


# A group has one low-poly and any number of high-polys, so separate high-poly parts
# can share one low-poly. `low` is `None` if the group's low-poly is missing, which
# is usually a typo in the suffix, and the group is kept so that it can be reported.
class BakeGroup(NamedTuple):
    name: str
    low: str | None
    highs: list[str]
    extra_lows: list[str]


# `unmatched` holds the selected names that end in neither suffix. They are reported,
# so that a mesh is not left out of the texture set without the user knowing.
class Resolution(NamedTuple):
    groups: list[BakeGroup]
    unmatched: list[str]


# This returns the group key and which side of the pair the name is on. The longer suffix is
# tried first, so a low suffix that is the end of the high suffix does not match a high-poly.
def resolve_name(name: str, low_suffix: str, high_suffix: str) -> tuple[str, str] | None:
    base = COPY_SUFFIXES.sub("", name)
    candidates = [(low_suffix, LOW), (high_suffix, HIGH)]
    candidates.sort(key=lambda entry: len(entry[0]), reverse=True)

    for suffix, role in candidates:
        if suffix and base.endswith(suffix):
            key = base[: -len(suffix)]

            if key:
                return key, role

    return None


# Groups are sorted by name, not by selection order. Blender does not keep the
# selection order stable, so the same selection could give a different set each time.
def resolve_groups(
    names: list[str],
    low_suffix: str = DEFAULT_LOW_SUFFIX,
    high_suffix: str = DEFAULT_HIGH_SUFFIX,
) -> Resolution:
    lows: dict[str, list[str]] = {}
    highs: dict[str, list[str]] = {}
    unmatched: list[str] = []

    for name in names:
        resolved = resolve_name(name, low_suffix, high_suffix)

        if resolved is None:
            unmatched.append(name)
            continue

        key, role = resolved
        bucket = lows if role == LOW else highs
        bucket.setdefault(key, []).append(name)

    groups = []

    for key in sorted(set(lows) | set(highs)):
        # Two low-polys in one group are a naming collision, so the first by name is kept and the others are reported.
        members = sorted(lows.get(key, []))

        groups.append(
            BakeGroup(
                name=key,
                low=members[0] if members else None,
                highs=sorted(highs.get(key, [])),
                extra_lows=members[1:],
            )
        )

    return Resolution(groups=groups, unmatched=sorted(unmatched))


# One fixed distance is too wide on a small part and too tight on a large one, so a new group's cage is sized
# from its low-poly. The bake measures the cage in world space, so `dimensions` includes the object's scale.
def cage_distance(dimensions: Sequence[float]) -> float:
    return math.hypot(*dimensions) * CAGE_SHARE
