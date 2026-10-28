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

from bpy.types import Context, Image, Object, Operator

from ... import HOST
from ..lib import paint_maps
from ..lib.polling import PAINT_MAP
from ...common.errors import report_error
from ...common.mesh_arrays import corner_uvs
from ..properties.bake_set import UvenBakeSet
from ...common.operators import OperatorResult
from ..properties.accessors import get_bake_set
from ...common.polling import poll_with_message
from ..core.operator_base import UvenOperatorBase
from ...common.meshes import resolve_uv_layer, temporary_mesh


# Single Image paint mode takes the canvas image directly, so the map is painted through the
# active UV map without a material, a paint slot or a change to the user's shader graph.
#
# Texture paint works on one mesh at a time, so this paints on the
# active group's low-poly. The map covers the UV layout of every group.
def start_painting(context: Context, low: Object, image: Image) -> None:
    for obj in context.selected_objects or ():
        obj.select_set(False)

    assert context.scene is not None and context.view_layer is not None

    low.select_set(True)
    context.view_layer.objects.active = low

    paint = context.scene.tool_settings.image_paint
    assert paint is not None

    paint.mode = "IMAGE"
    paint.canvas = image

    if context.mode != "PAINT_TEXTURE":
        bpy.ops.object.mode_set(mode="TEXTURE_PAINT")

    show_canvas(context)


# The bake checks the paint maps against the first group's UV layout, so the stamp uses that layout and not the
# active group's. The layout is stamped each time painting starts, so painting after a repack stamps the new layout.
def stamp_layout(context: Context, settings: UvenBakeSet, image: Image) -> None:
    pairs, _ = settings.resolve_pairs()

    if not pairs:
        return

    _, low, _ = pairs[0]

    with temporary_mesh(low, context.evaluated_depsgraph_get()) as mesh:
        uv_layer = resolve_uv_layer(mesh, settings.uv_map)

        if uv_layer is not None:
            paint_maps.stamp_uv_state(image, corner_uvs(uv_layer))


# If the solid shading colour is Texture, the viewport draws the paint canvas on the
# mesh. Otherwise it draws the object's own material, which does not use these maps.
def show_canvas(context: Context) -> None:
    assert context.screen is not None

    for area in context.screen.areas:
        if area.type != "VIEW_3D":
            continue

        for space in area.spaces:
            shading = getattr(space, "shading", None)

            if shading is not None and shading.type == "SOLID":
                shading.color_type = "TEXTURE"


class OBJECT_OT_uven_paint_skew(UvenOperatorBase):
    bl_idname = "object.uven_paint_skew"
    bl_label = "Paint Skew"
    bl_description = (
        "Paint the skew map on the active group's low-poly"
    )

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *PAINT_MAP)

    def execute(self, context: Context) -> OperatorResult:
        try:
            settings = get_bake_set(context.scene)
            low = settings.active_low()

            if low is None:
                self.report({"ERROR"}, "The active group has no low-poly to paint on")

                return {"CANCELLED"}

            image = paint_maps.ensure_map(settings, paint_maps.SKEW)

            stamp_layout(context, settings, image)
            start_painting(context, low, image)
            self.report({"INFO"}, f"Painting {image.name}. Black adds skew correction")

            return {"FINISHED"}
        except Exception as error:
            report_error(context, HOST, error)

            return {"CANCELLED"}


CLASSES: tuple[type[Operator], ...] = (
    OBJECT_OT_uven_paint_skew,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
