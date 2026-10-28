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

from typing import Optional, cast
from bpy.props import BoolProperty, CollectionProperty, FloatVectorProperty
from bpy.types import (
    Context, Event, NodeSocketColor, Operator, PropertyGroup, ShaderNodeGroup, SpaceNodeEditor, UILayout,
)

from ... import HOST
from ..lib import id_masks
from ..lib.polling import ADD_ID_MASK
from ...common.errors import report_error
from ...common.operators import OperatorResult
from ...common.polling import poll_with_message
from ..core.operator_base import UvenOperatorBase


# The mask nodes go in a row to the right of the image node. `NODE_GAP` is the space after
# the image node, and `NODE_SPACING` is the distance from one mask node to the next.
NODE_GAP = 80.0

NODE_SPACING = 200.0


# `color` is copied from the ID map's legend, so the dialog can show a swatch beside each ID.
class UvenIdMaskTarget(PropertyGroup):
    selected: BoolProperty(name="Selected", default=False)

    color: FloatVectorProperty(name="Color", subtype="COLOR", size=3, min=0.0, max=1.0)


class NODE_OT_uven_add_id_mask(UvenOperatorBase):
    bl_idname = "node.uven_add_id_mask"
    bl_label = "ID Mask"
    bl_description = "Add a black and white mask for the chosen IDs of the active ID map"

    targets: CollectionProperty(type=UvenIdMaskTarget)

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *ADD_ID_MASK)

    def invoke(self, context: Context, event: Event) -> OperatorResult:
        try:
            image_node = id_masks.active_image_node(context)
            window_manager = context.window_manager
            assert image_node is not None and window_manager is not None

            self.targets.clear()

            for name, colour in id_masks.read(image_node.image):
                target = self.targets.add()
                target.name = name
                target.color = colour

            return window_manager.invoke_props_dialog(self)
        except Exception as error:
            report_error(context, HOST, error)

            return {"CANCELLED"}

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)

        for target in self.targets:
            row = layout.split(factor=0.8)
            row.prop(target, "selected", text=target.name)
            row.prop(target, "color", text="")

    # Each chosen ID gets a group node that adds its ID to the previous
    # node's mask, so the last node outputs the mask of every chosen ID.
    def execute(self, context: Context) -> OperatorResult:
        chosen = [target for target in self.targets if target.selected]

        if not chosen:
            self.report({"ERROR"}, "No IDs selected")

            return {"CANCELLED"}

        image_node = id_masks.active_image_node(context)
        assert image_node is not None and image_node.outputs is not None

        tree = cast(SpaceNodeEditor, context.space_data).edit_tree
        assert tree is not None

        group = id_masks.node_group()
        previous: Optional[ShaderNodeGroup] = None

        for node in tree.nodes:
            node.select = False

        for index, target in enumerate(chosen):
            node = cast(ShaderNodeGroup, tree.nodes.new("ShaderNodeGroup"))
            node.node_tree = group
            node.label = target.name
            node.parent = image_node.parent
            node.location = (
                image_node.location.x + image_node.width + NODE_GAP + index * NODE_SPACING,
                image_node.location.y,
            )
            cast(NodeSocketColor, node.inputs["Target"]).default_value = (*target.color, 1.0)
            tree.links.new(image_node.outputs["Color"], node.inputs["ID"])

            if previous is not None:
                tree.links.new(previous.outputs["Mask"], node.inputs["Mask"])

            previous = node

        assert previous is not None

        previous.select = True
        tree.nodes.active = previous

        # If the image is not sampled with Closest interpolation, two IDs blend into
        # a colour that matches neither, so the mask has a gap along every boundary.
        if image_node.interpolation != "Closest":
            self.report({"WARNING"}, "Set the image's Interpolation to Closest to avoid gaps at mask edges")

        return {"FINISHED"}


CLASSES: tuple[type[Operator], ...] = (
    NODE_OT_uven_add_id_mask,
)


def register() -> None:
    bpy.utils.register_class(UvenIdMaskTarget)

    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)

    bpy.utils.unregister_class(UvenIdMaskTarget)
