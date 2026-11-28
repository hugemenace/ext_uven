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
import json
import time

from typing import Any

from ...common.profiling import Profile, peak_memory_megabytes


RULE_WIDTH = 74

VALUE_WIDTH = 12

BYTE_COUNTERS = (
    "bytes.images",
    "bytes.guides",
    "bytes.tiles",
    "bytes.dilate",
    "bytes.structures",
    "bytes.high_meshes",
    "bytes.bvhs",
    "bytes.occlusion_bvh",
)


def _megabytes(value: int) -> str:
    return f"{value / (1024.0 * 1024.0):,.1f} MB"


def _table(rows: list[tuple[str, str, str]]) -> list[str]:
    if not rows:
        return []

    width = max(len(label) for label, _, _ in rows)

    return [f"  {label.ljust(width)}  {value.rjust(VALUE_WIDTH)}  {note}" for label, value, note in rows]


def _share(milliseconds: float, total_ms: float) -> str:
    if total_ms <= 0.0:
        return ""

    return f"{milliseconds / total_ms:6.1%}"


def format_profile(profile: Profile, result: Any, wall_ms: float) -> str:
    lines = ["", "=" * RULE_WIDTH, f"  UVen bake profile — {wall_ms:,.0f} ms wall", "=" * RULE_WIDTH, "", "  Python:"]
    python_rows: list[tuple[str, str, str]] = []

    for label, (milliseconds, calls) in profile.phases.items():
        python_rows.append((label, f"{milliseconds:,.1f} ms", f"{_share(milliseconds, wall_ms)}  ×{calls}"))

    lines += _table(python_rows)
    lines += ["", "  Native (wall):"]

    native_rows = [
        (label, f"{milliseconds:,.1f} ms", f"{_share(milliseconds, wall_ms)}  ×{calls}")
        for label, milliseconds, calls in getattr(result, "timings", [])
    ]
    lines += _table(native_rows)

    counters = list(getattr(result, "counters", []))

    if counters:
        lines += ["", "  Counters:"]
        rows = [
            (label, _megabytes(value) if label in BYTE_COUNTERS else f"{value:,}", "")
            for label, value in counters
            if value
        ]
        lines += _table(rows)

    peak = peak_memory_megabytes()

    if peak is not None:
        lines += ["", f"  Peak RSS: {peak:,.1f} MB"]

    lines += ["", "=" * RULE_WIDTH, ""]

    return "\n".join(lines)


# The profile is written to a file beside the maps, so that one bake can be compared with
# the next. The file is named by the time, so a series of bakes writes a series of files.
def write_profile(directory: str, profile: Profile, result: Any, wall_ms: float, context: dict[str, Any]) -> str:
    payload = {
        "wall_ms": wall_ms,
        "peak_rss_mb": peak_memory_megabytes(),
        "context": context,
        "python": {label: {"ms": entry[0], "calls": entry[1]} for label, entry in profile.phases.items()},
        "native": [
            {"phase": label, "ms": milliseconds, "calls": calls}
            for label, milliseconds, calls in getattr(result, "timings", [])
        ],
        "counters": {label: value for label, value in getattr(result, "counters", [])},
    }

    path = os.path.join(directory, f"uven-profile-{time.strftime('%Y%m%d-%H%M%S')}.json")

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return path
