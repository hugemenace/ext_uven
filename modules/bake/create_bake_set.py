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

from bpy.types import Context, Event, Operator

from ... import HOST
from ..lib import paint_maps
from ...common.errors import report_error
from ...common.operators import OperatorResult
from ..properties.accessors import get_bake_set
from ...common.polling import poll_with_message
from ..core.operator_base import UvenOperatorBase
from ..lib.polling import CLEAR_BAKE_SET, CREATE_BAKE_SET
from ..lib.bake_groups import Resolution, cage_distance, resolve_groups


# `overlays` is imported inside the function because the `ui` group reloads after the `bake` group. A module-level
# import would keep the old module, and the overlay's caches and draw handler are state in that module.
def _refresh_overlay() -> None:
    from ..ui import overlays

    overlays.refresh()


# The groups come from the names of the selected meshes, so the set is never
# edited by hand. To change it, the user clears it and creates it again.
class OBJECT_OT_uven_create_bake_set(UvenOperatorBase):
    bl_idname = "object.uven_create_bake_set"
    bl_label = "Create Bake Set"
    bl_description = (
        "Build the bake set from the selected meshes, grouped by name"
    )

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *CREATE_BAKE_SET)

    def execute(self, context: Context) -> OperatorResult:
        try:
            settings = get_bake_set(context.scene)
            selected = {obj.name: obj for obj in context.selected_objects or () if obj.type == "MESH"}

            resolution = resolve_groups(
                list(selected),
                settings.low_suffix,
                settings.high_suffix,
            )

            if not resolution.groups:
                self.report(
                    {"WARNING"},
                    f"No selected meshes end in '{settings.low_suffix}' or '{settings.high_suffix}'",
                )

                return {"CANCELLED"}

            settings.groups.clear()
            depsgraph = context.evaluated_depsgraph_get()

            for entry in resolution.groups:
                group = settings.groups.add()
                group.name = entry.name
                group.low = selected.get(entry.low) if entry.low else None

                # The evaluated object is read, because the original's `dimensions` leaves out a modifier added
                # since the last depsgraph update. A group with no low-poly, or an empty one, keeps the defaults.
                if group.low is not None:
                    dimensions = group.low.evaluated_get(depsgraph).dimensions
                    distance = cage_distance((dimensions.x, dimensions.y, dimensions.z))

                    if distance > 0.0:
                        group.cage_maximum = distance
                        group.cage_inward = distance

                for name in entry.highs:
                    group.highs.add().object = selected[name]

            settings.active_group_index = 0
            _refresh_overlay()

            # Both paint maps are created with the set, ready to paint on. `ensure_map`
            # keeps a map that already exists, so creating the set again keeps the paint.
            for kind in (paint_maps.CAGE, paint_maps.SKEW):
                paint_maps.ensure_map(settings, kind)

            self._report_gaps(resolution)

            groups = len(resolution.groups)
            highs = sum(len(entry.highs) for entry in resolution.groups)

            self.report({"INFO"}, f"Created a bake set with {groups} groups and {highs} high-poly meshes")

            return {"FINISHED"}
        except Exception as error:
            report_error(context, HOST, error)

            return {"CANCELLED"}

    # Each of these gaps still leaves a set that bakes, so they are warnings and not errors. Only
    # the user knows whether a high-poly with no low-poly is a mistake or a mesh to pair later.
    def _report_gaps(self, resolution: Resolution) -> None:
        for entry in resolution.groups:
            if entry.low is None:
                self.report({"WARNING"}, f"'{entry.name}' has no selected low-poly")

            if not entry.highs:
                self.report({"INFO"}, f"'{entry.name}' has no high-poly and will bake against itself")

            if entry.extra_lows:
                extras = ", ".join(entry.extra_lows)
                self.report({"WARNING"}, f"'{entry.name}' has more than one low-poly. Ignored {extras}")

        if resolution.unmatched:
            names = ", ".join(resolution.unmatched)
            self.report({"WARNING"}, f"{names} match neither suffix and were left out")


# The paint maps are kept, because they hold the user's paint.
# If the set is created again, `ensure_map` uses them again.
class OBJECT_OT_uven_clear_bake_set(UvenOperatorBase):
    bl_idname = "object.uven_clear_bake_set"
    bl_label = "Clear Bake Set"
    bl_description = "Remove all groups from the bake set. Keeps the cage and skew maps"

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *CLEAR_BAKE_SET)

    def invoke(self, context: Context, event: Event) -> OperatorResult:
        window_manager = context.window_manager
        assert window_manager is not None

        return window_manager.invoke_confirm(
            self,
            event,
            title="Clear Bake Set",
            message="Remove every group and its settings from the bake set?",
            confirm_text="Clear",
            icon="WARNING",
        )

    def execute(self, context: Context) -> OperatorResult:
        settings = get_bake_set(context.scene)
        settings.groups.clear()
        settings.active_group_index = 0
        settings.baked_maps = set()
        _refresh_overlay()

        return {"FINISHED"}


CLASSES: tuple[type[Operator], ...] = (
    OBJECT_OT_uven_create_bake_set,
    OBJECT_OT_uven_clear_bake_set,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
