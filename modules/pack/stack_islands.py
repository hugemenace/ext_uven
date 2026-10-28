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


import bpy
import numpy as np

from typing import Any
from collections import Counter
from collections.abc import Sequence
from bpy.types import Context, Object, Operator

from ... import HOST
from .. import native
from ..lib.polling import STACK
from ...common.errors import report_error
from ...common.operators import OperatorResult
from ...common.polling import poll_with_message
from ..core.operator_base import UvenOperatorBase
from ...common.polling import ctx_is_edit_mesh_mode
from ..properties.accessors import get_pack_settings
from ..properties.pack_settings import UvenPackSettings
from .pack_islands import NO_TARGETS_MESSAGE, target_objects
from ..lib.mesh_data import PackTarget, collect_pack_targets, read_stack_groups, write_stack_groups


# The arrays are read from the mesh datablock and not from bmesh, so Edit Mode is flushed the same way a pack
# flushes it. The mode switch also makes the new attribute visible to the bmesh when the user returns to Edit
# Mode. The caller resolves the objects before the switch, because `objects_in_mode` is empty in Object Mode.
def collect_selection(
    objects: Sequence[Object],
    settings: UvenPackSettings,
    selected_faces_only: bool = True,
) -> tuple[list[PackTarget], Any]:
    targets = collect_pack_targets(objects, settings.uv_map)

    if not targets:
        return targets, None

    selection = native.island_selection(
        [target.native for target in targets],
        native.PackSettings(
            resolution_x=settings.resolution_x,
            resolution_y=settings.resolution_y,
            selected_faces_only=selected_faces_only,
        ),
    )

    return targets, selection


def selected_islands(selection: Any) -> list[int]:
    return [index for index, selected in enumerate(selection.selected) if selected]


def assign_group(targets: list[PackTarget], selection: Any, islands: list[int], group: int) -> None:
    for index, target in enumerate(targets):
        groups = read_stack_groups(target.mesh)
        groups[np.isin(selection.mesh_polygons(index), islands)] = group
        write_stack_groups(target.mesh, groups)


# A stack of one is not a stack: the island packs as if it were unmarked, and its group number
# would remain with nothing to join it. The meshes are scanned again here, and not the
# operator's selection, because the island left in the old group is one the user did not select.
def clear_orphan_groups(objects: Sequence[Object], settings: UvenPackSettings) -> list[int]:
    targets = collect_pack_targets(objects, settings.uv_map)

    if not targets:
        return []

    selection = native.island_selection(
        [target.native for target in targets],
        native.PackSettings(
            resolution_x=settings.resolution_x,
            resolution_y=settings.resolution_y,
            selected_faces_only=False,
        ),
    )

    counts = Counter(group for group in selection.stack_groups if group > 0)
    orphans = [index for index, group in enumerate(selection.stack_groups) if 0 < group and counts[group] < 2]

    if not orphans:
        return []

    assign_group(targets, selection, orphans, 0)

    return sorted({int(selection.stack_groups[index]) for index in orphans})


def dropped_message(dropped: list[int]) -> str:
    if not dropped:
        return ""

    label = "stack group" if len(dropped) == 1 else "stack groups"

    return f", cleared {label} {', '.join(str(group) for group in dropped)} with one island left"


class UV_OT_uven_stack_islands(UvenOperatorBase):
    bl_idname = "uv.uven_stack_islands"
    bl_label = "Stack Selected"
    bl_description = "Stack the selected islands, so they pack on top of each other, or spread across U/V space"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *STACK)

    def execute(self, context: Context) -> OperatorResult:
        was_edit_mode = ctx_is_edit_mesh_mode(context)

        try:
            settings = get_pack_settings(context.scene)
            objects = target_objects(context)

            if was_edit_mode:
                bpy.ops.object.mode_set(mode="OBJECT")

            targets, selection = collect_selection(objects, settings)

            if selection is None:
                self.report({"ERROR"}, NO_TARGETS_MESSAGE)

                return {"CANCELLED"}

            islands = selected_islands(selection)

            if len(islands) < 2:
                self.report({"ERROR"}, "Select at least two whole UV islands")

                return {"CANCELLED"}

            group = self._next_group(targets)
            assign_group(targets, selection, islands, group)
            dropped = clear_orphan_groups(objects, settings)
            self.report({"INFO"}, f"Stacked {len(islands)} UV islands in stack group {group}{dropped_message(dropped)}")

            return {"FINISHED"}
        except Exception as error:
            report_error(context, HOST, error)

            return {"CANCELLED"}
        finally:
            if was_edit_mode:
                bpy.ops.object.mode_set(mode="EDIT")

    # The next number is taken over every face on the mesh, not only the islands the
    # packer would see, so a group hidden by the face selection is not given out twice.
    def _next_group(self, targets: list[PackTarget]) -> int:
        highest = 0

        for target in targets:
            groups = read_stack_groups(target.mesh)

            if groups.size:
                highest = max(highest, int(groups.max()))

        return highest + 1


CLASSES: tuple[type[Operator], ...] = (
    UV_OT_uven_stack_islands,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
