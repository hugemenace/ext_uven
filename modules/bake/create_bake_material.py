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


import bpy

from bpy.props import BoolProperty
from bpy.types import Context, Event, Material, Object, Operator

from ..lib import bake_material
from ...common.operators import OperatorResult
from ..lib.polling import CREATE_BAKE_MATERIAL
from ...common.polling import poll_with_message
from ..properties.accessors import get_bake_set
from ..core.operator_base import UvenOperatorBase
from ...common.materials import assign_object_material


# Every low-poly shares one UV layout and one set of maps, so one material is assigned to all of them, or to none.
class OBJECT_OT_uven_create_bake_material(UvenOperatorBase):
    bl_idname = "object.uven_create_bake_material"
    bl_label = "Create Material"
    bl_description = (
        "Create a material from the baked maps, and assign it to every low-poly in the bake set. "
        "Asks first if a low-poly already has a material"
    )

    replace: BoolProperty(
        name="Replace Materials",
        description="Replace the materials of the low-polys that already have one. The replaced materials are kept",
        default=False,
        options={"HIDDEN", "SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *CREATE_BAKE_MATERIAL)

    def invoke(self, context: Context, event: Event) -> OperatorResult:
        textured = [low for low in _low_polys(context) if _has_material(low)]

        if self.replace or not textured:
            return super().invoke(context, event)

        window_manager = context.window_manager
        assert window_manager is not None

        # The dialog only runs `execute` if the user confirms, so the option is set first.
        self.replace = True

        return window_manager.invoke_confirm(
            self,
            event,
            title="Create Material",
            message=f"Existing materials detected ({len(textured)}). Replace the materials of every low-poly?",
            confirm_text="Replace",
            icon="WARNING",
        )

    def execute(self, context: Context) -> OperatorResult:
        settings = get_bake_set(context.scene)
        lows = _low_polys(context)
        textured = [low for low in lows if _has_material(low)]

        if textured and not self.replace:
            names = ", ".join(low.name for low in textured)
            self.report({"ERROR"}, f"{names} already {'has' if len(textured) == 1 else 'have'} a material")

            return {"CANCELLED"}

        images = bake_material.baked_images(settings)

        if not images:
            self.report({"ERROR"}, "None of the baked maps are in the output folder. Bake them again")

            return {"CANCELLED"}

        material = bake_material.create_material(f"{settings.prefix or 'bake'}_material", settings, images)
        replaced = list(
            dict.fromkeys(slot.material for low in textured for slot in low.material_slots if slot.material),
        )

        for low in lows:
            assign_object_material(low, material)

        _keep_unused(replaced)

        maps = len(images)
        count = len(lows)
        self.report(
            {"INFO"},
            f"Created {material.name} with {maps} map{'' if maps == 1 else 's'} "
            f"on {count} low-poly{'' if count == 1 else 's'}",
        )

        return {"FINISHED"}


def _low_polys(context: Context) -> list[Object]:
    pairs, _ = get_bake_set(context.scene).resolve_pairs()

    return list(dict.fromkeys(low for _, low, _ in pairs))


# Blender does not save a material with no users, so a replaced material that nothing else uses
# gets a fake user. Otherwise, the material would be lost when the file is saved and opened again.
def _keep_unused(materials: list[Material]) -> None:
    for material in materials:
        if material.users == 0:
            material.use_fake_user = True


# An empty slot shows no material, so a low-poly with only empty slots counts as having none.
def _has_material(obj: Object) -> bool:
    return any(slot.material is not None for slot in obj.material_slots)


CLASSES: tuple[type[Operator], ...] = (
    OBJECT_OT_uven_create_bake_material,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
