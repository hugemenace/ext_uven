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
import importlib.util

from pathlib import Path
from types import ModuleType


# The extension's package imports `bpy`, so this module, which imports nothing from Blender, is loaded from its file.
def _load() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "modules" / "lib" / "bake_groups.py"
    spec = importlib.util.spec_from_file_location("bake_groups", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


bake_groups = _load()


def test_a_low_and_its_highs_form_one_group() -> None:
    resolution = bake_groups.resolve_groups(["door_low", "door_high", "door_high.001"])

    assert resolution.unmatched == []
    assert resolution.groups == [bake_groups.BakeGroup("door", "door_low", ["door_high", "door_high.001"], [])]


def test_proxies_and_their_duplicates_join_their_original_group() -> None:
    names = ["lid_low", "lid_high_proxy", "lid_high_proxy.001", "lid_high.001_proxy", "lid_proxy"]
    resolution = bake_groups.resolve_groups(names)

    assert resolution.unmatched == ["lid_proxy"]
    assert resolution.groups == [
        bake_groups.BakeGroup("lid", "lid_low", ["lid_high.001_proxy", "lid_high_proxy", "lid_high_proxy.001"], []),
    ]


def test_groups_are_sorted_by_name_whatever_the_selection_order() -> None:
    first = bake_groups.resolve_groups(["b_low", "a_high", "a_low", "b_high"])
    second = bake_groups.resolve_groups(["a_low", "b_high", "b_low", "a_high"])

    assert first == second
    assert [group.name for group in first.groups] == ["a", "b"]


def test_a_group_without_a_low_or_without_highs_is_kept() -> None:
    resolution = bake_groups.resolve_groups(["lid_high", "base_low"])

    assert resolution.groups == [
        bake_groups.BakeGroup("base", "base_low", [], []),
        bake_groups.BakeGroup("lid", None, ["lid_high"], []),
    ]


def test_a_second_low_in_a_group_is_reported_and_not_used() -> None:
    resolution = bake_groups.resolve_groups(["pipe_low.001", "pipe_low", "pipe_high"])

    assert resolution.groups == [bake_groups.BakeGroup("pipe", "pipe_low", ["pipe_high"], ["pipe_low.001"])]


def test_names_with_neither_suffix_are_returned_as_unmatched() -> None:
    resolution = bake_groups.resolve_groups(["Cube", "bolt_high", "_low", "Plane.002"])

    assert [group.name for group in resolution.groups] == ["bolt"]
    assert resolution.unmatched == ["Cube", "Plane.002", "_low"]


# The longer suffix is tried first, so a low suffix that is the end of the high suffix does not match a high-poly.
def test_the_longer_suffix_is_matched_first() -> None:
    resolution = bake_groups.resolve_groups(["gear_lo", "gear_hilo"], low_suffix="lo", high_suffix="hilo")

    assert resolution.groups == [bake_groups.BakeGroup("gear_", "gear_lo", ["gear_hilo"], [])]


def test_custom_suffixes_replace_the_defaults() -> None:
    resolution = bake_groups.resolve_groups(["crate.LP", "crate.HP", "crate_low"], low_suffix=".LP", high_suffix=".HP")

    assert resolution.groups == [bake_groups.BakeGroup("crate", "crate.LP", ["crate.HP"], [])]
    assert resolution.unmatched == ["crate_low"]


def test_an_empty_suffix_matches_nothing() -> None:
    resolution = bake_groups.resolve_groups(["crate_low", "crate_high"], low_suffix="", high_suffix="_high")

    assert resolution.groups == [bake_groups.BakeGroup("crate", None, ["crate_high"], [])]
    assert resolution.unmatched == ["crate_low"]


# The cage is a share of the bounding box's diagonal, so a part ten times the size gets a cage ten times as deep.
def test_the_cage_follows_the_size_of_the_low_poly() -> None:
    small = bake_groups.cage_distance((0.3, 0.4, 0.0))
    large = bake_groups.cage_distance((3.0, 4.0, 0.0))

    assert small == pytest.approx(0.5 * bake_groups.CAGE_SHARE)
    assert large == pytest.approx(10.0 * small)
    assert bake_groups.cage_distance((0.0, 0.0, 0.0)) == 0.0
