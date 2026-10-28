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
from bpy.props import BoolProperty
from bpy.types import Context, Operator

from ... import HOST
from ..lib.polling import STACK
from ...common.errors import report_error
from ..lib.mesh_data import write_stack_groups
from ...common.operators import OperatorResult
from ...common.polling import poll_with_message
from ..core.operator_base import UvenOperatorBase
from ...common.polling import ctx_is_edit_mesh_mode
from ..properties.accessors import get_pack_settings
from .pack_islands import NO_TARGETS_MESSAGE, target_objects
from .stack_islands import assign_group, clear_orphan_groups, collect_selection, dropped_message, selected_islands


# Clearing a mark does not move any UVs. The islands keep their stacked shape, and the next pack places them separately.
class UV_OT_uven_unstack_islands(UvenOperatorBase):
    bl_idname = "uv.uven_unstack_islands"
    bl_label = "Unstack Selected"
    bl_description = "Remove the selected islands from their stack group"
    bl_options = {"REGISTER", "UNDO"}

    all_groups: BoolProperty(
        name="All Stacks",
        description="Clear every stack group, not only the selected islands",
        default=False,
        options={"HIDDEN"},
    )

    @classmethod
    def description(cls, context: Context, properties: Any) -> str:
        if properties.all_groups:
            return "Remove every island from its stack group"

        return cls.bl_description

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

            targets, selection = collect_selection(objects, settings, selected_faces_only=not self.all_groups)

            if selection is None:
                self.report({"ERROR"}, NO_TARGETS_MESSAGE)

                return {"CANCELLED"}

            islands: list[int] = []
            stacks: set[int] = set()

            if self.all_groups:
                stacks = {int(group) for group in selection.stack_groups if group > 0}
                cleared = sum(1 for group in selection.stack_groups if group > 0)
            else:
                islands = selected_islands(selection)
                cleared = sum(1 for index in islands if selection.stack_groups[index] > 0)

            # The cleared islands are counted before anything is written, so if nothing is cleared,
            # the operator cancels without changing a mesh, including the sweep for orphan groups.
            if not cleared:
                message = "No UV islands are stacked" if self.all_groups else "No stacked UV islands are selected"
                self.report({"ERROR"}, message)

                return {"CANCELLED"}

            if self.all_groups:
                for target in targets:
                    write_stack_groups(target.mesh, np.zeros(len(target.mesh.polygons), dtype=np.int32))

                stack_label = "stack" if len(stacks) == 1 else "stacks"
                island_label = "UV island" if cleared == 1 else "UV islands"
                self.report({"INFO"}, f"Reset {len(stacks)} {stack_label} ({cleared} {island_label})")
            else:
                assign_group(targets, selection, islands, 0)
                dropped = clear_orphan_groups(objects, settings)
                self.report({"INFO"}, f"Unstacked {cleared} UV islands{dropped_message(dropped)}")

            return {"FINISHED"}
        except Exception as error:
            report_error(context, HOST, error)

            return {"CANCELLED"}
        finally:
            if was_edit_mode:
                bpy.ops.object.mode_set(mode="EDIT")


CLASSES: tuple[type[Operator], ...] = (
    UV_OT_uven_unstack_islands,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
