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
import math

from bpy.types import Event, Context, Operator
from bpy.props import IntProperty, BoolProperty, FloatProperty

from ...common.objects import select_only
from ..lib.polling import SIMPLIFY_GEOMETRY
from ..lib.decimation import decimate_object
from ...common.operators import OperatorResult
from ..core.operator_base import UvenOperatorBase
from ...common.polling import ctx_selected_objects, poll_with_message


class OBJECT_OT_uven_simplify_geometry(UvenOperatorBase):
    bl_idname = "object.uven_simplify_geometry"
    bl_label = "Simplify Geometry"
    bl_description = (
        "Copy each selected mesh as <name>_proxy, with its flat areas merged and its shading kept, "
        "and hide the original"
    )
    # The options are chosen in the dialog before it runs, so there is no redo panel.
    bl_options = {"UNDO"}

    angle_limit: FloatProperty(
        name="Angle Limit",
        description=(
            "How far the faces of one flat area may turn from each other. "
            "A higher angle merges more, and moves the surface and its shading further"
        ),
        subtype="ANGLE",
        default=math.radians(1.0),
        min=0.0,
        max=math.radians(45.0),
        soft_max=math.radians(10.0),
    )

    margin: IntProperty(
        name="Margin",
        description=(
            "How many rings of faces around each curved area are kept as they are, "
            "so that its shading fades out over the original faces. "
            "Raise it if streaks still run from the edges of curved areas"
        ),
        default=5,
        min=0,
        soft_max=10,
    )

    delimit_material: BoolProperty(
        name="Delimit Materials",
        description="Keep faces with different materials apart",
        default=True,
    )

    delimit_sharp: BoolProperty(
        name="Delimit Sharp Edges",
        description="Keep the faces on either side of a sharp edge apart",
        default=True,
    )

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *SIMPLIFY_GEOMETRY)

    # A dense mesh can take seconds to simplify, so the options are chosen before it runs, not after in the redo panel.
    def invoke(self, context: Context, event: Event) -> OperatorResult:
        window_manager = context.window_manager
        assert window_manager is not None

        return window_manager.invoke_props_dialog(self, confirm_text="Simplify")

    def execute(self, context: Context) -> OperatorResult:
        depsgraph = context.evaluated_depsgraph_get()
        meshes = [obj for obj in ctx_selected_objects(context) if obj.type == "MESH"]
        decimations = [
            decimate_object(obj, depsgraph, self.angle_limit, self.margin, self.delimit_material, self.delimit_sharp)
            for obj in meshes
        ]

        select_only(context, [decimation.obj for decimation in decimations])

        # The copy is made to be drawn in place of the original, which would otherwise overlap it.
        for obj in meshes:
            obj.hide_set(True)

        before = sum(decimation.triangles_before for decimation in decimations)
        after = sum(decimation.triangles_after for decimation in decimations)
        self.report({"INFO"}, f"Decimated {len(decimations)} mesh(es) from {before:,} to {after:,} triangles")

        return {"FINISHED"}


CLASSES: tuple[type[Operator], ...] = (
    OBJECT_OT_uven_simplify_geometry,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
