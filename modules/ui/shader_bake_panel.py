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

from typing import Any, Optional, cast
from bpy.types import Context, Panel, UILayout, UIList

from ... import HOST
from ..lib import output_textures
from ...common.ui import sidebar_tab
from ..native import NATIVE_AVAILABLE
from ...common.files import is_relative_to_unsaved_file
from ..properties.shader_bake_settings import UvenShaderBakeSettings
from ..properties.accessors import get_bake_set, get_pack_settings, get_shader_bake_settings
from ..config.panels import LABEL_SPLIT, RESOLUTION_PRESETS, ACTION_BUTTON_SCALE, UNSAVED_OUTPUT_NOTICE


def _active_output(settings: UvenShaderBakeSettings) -> Optional[Any]:
    if not 0 <= settings.active_output_index < len(settings.outputs):
        return None

    return settings.outputs[settings.active_output_index]


# The name can be edited in the list, because an output's name is part of its file name.
class NODE_UL_uven_outputs(UIList):
    def draw_item(
        self,
        context: Context,
        layout: UILayout,
        data: Any,
        item: Any,
        icon: Optional[int],
        active_data: Any,
        active_property: Optional[str],
        index: Optional[int] = 0,
        flt_flag: Optional[int] = 0,
    ) -> None:
        row = layout.row(align=True)
        row.prop(item, "name", text="", emboss=False, icon="IMAGE_RGB_ALPHA")
        row.label(text=f"{item.bit_depth}-bit")
        row.prop(item, "enabled", text="", icon="CHECKBOX_HLT" if item.enabled else "CHECKBOX_DEHLT")


# The shader bake reads the material graph, so it is in the Shader Editor and not beside the bake set
# in the 3D Viewport, and so are the output textures. Only this panel polls, because the Node Editor is
# also the compositor and the geometry nodes editor, and a sub-panel is not drawn if its parent is not.
class NODE_PT_uven_bake(Panel):
    bl_idname = "NODE_PT_uven_bake"
    bl_label = "Texture Baker"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)

    @classmethod
    def poll(cls, context: Context) -> bool:
        space = cast(Any, context.space_data)

        return space is not None and getattr(space, "tree_type", "") == "ShaderNodeTree"

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)

        if not NATIVE_AVAILABLE:
            self._draw_native_warning(layout)

            return

        settings = get_shader_bake_settings(context.scene)

        row = layout.row()
        row.scale_y = ACTION_BUTTON_SCALE
        row.operator("object.uven_bake_shader", icon="RENDER_STILL")

        layout.separator(factor=0.5)

        col = layout.column(align=True)
        col.prop(settings, "target_object")

        target = settings.target_object

        if target is not None and target.type == "MESH":
            col.prop_search(settings, "uv_map", target.data, "uv_layers", text="UV Map")
        else:
            row = col.row(align=True)
            row.enabled = False
            row.prop(settings, "uv_map")

        layout.separator(factor=0.5)

        col = layout.box().column(align=True)
        col.prop(settings, "follow_baker_resolution")

        # While the shader bake follows the bake set, the bake set's own fields are drawn read-only, or the
        # packer's if the bake set follows the packer. So the number shown is the number the bake uses.
        bake_set = get_bake_set(context.scene)
        source = cast(Any, settings)

        if settings.follow_baker_resolution:
            source = get_pack_settings(context.scene) if bake_set.follow_pack_resolution else bake_set

        block = col.column(align=True)
        block.enabled = not settings.follow_baker_resolution

        row = block.row(align=True)
        row.prop(source, "resolution_x", text="Resolution X")
        row.prop(source, "link_resolution", text="", icon="LINKED" if source.link_resolution else "UNLINKED")
        sub = block.row(align=True)
        sub.enabled = not source.link_resolution
        sub.prop(source, "resolution_y", text="Y")

        row = block.row(align=True)

        for value, label in RESOLUTION_PRESETS:
            cast(Any, row.operator("node.uven_set_resolution", text=label)).value = value

        col = layout.box().column(align=True)
        unsaved = is_relative_to_unsaved_file(settings.output_directory or "//")
        row = col.row(align=True)
        row.alert = unsaved
        row.prop(settings, "output_directory")

        if unsaved:
            col.label(text=UNSAVED_OUTPUT_NOTICE, icon="ERROR")

        col.prop(settings, "prefix")

        # Only an output that reads the shader normal has a handedness to rebuild, so these
        # settings are greyed out until an output does. Every other socket is a colour or a mask.
        col.separator(factor=0.5)
        block = col.column(align=True)
        block.enabled = any(output_textures.rebases_seams(output) for output in settings.outputs)
        block.prop(settings, "normal_preset")

        sub = block.row(align=True)
        sub.enabled = settings.normal_preset == "CUSTOM"
        sub.prop(settings, "flip_x", toggle=True)
        sub.prop(settings, "flip_y", toggle=True)
        sub.prop(settings, "flip_z", toggle=True)

    def _draw_native_warning(self, layout: UILayout) -> None:
        col = layout.column(align=True)
        col.alert = True
        col.label(text="Native module not loaded", icon="ERROR")
        col.label(text="Restart Blender, then check UVen's preferences")


class NODE_PT_uven_bake_dilation(Panel):
    bl_idname = "NODE_PT_uven_bake_dilation"
    bl_label = "Dilation"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)
    bl_parent_id = "NODE_PT_uven_bake"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)
        settings = get_shader_bake_settings(context.scene)

        col = layout.column(align=True)
        col.prop(settings, "seam_dilation")
        col.prop(settings, "smooth_dilation")


# This list decides which sockets Cycles shades (`output_textures.required_sockets`). It
# is laid out like the bake set: the list, then the selected output's settings below it.
class NODE_PT_uven_bake_outputs(Panel):
    bl_idname = "NODE_PT_uven_bake_outputs"
    bl_label = "Output Textures"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)
    bl_parent_id = "NODE_PT_uven_bake"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)
        settings = get_shader_bake_settings(context.scene)

        row = layout.row()
        row.template_list("NODE_UL_uven_outputs", "", settings, "outputs", settings, "active_output_index", rows=3)

        side = row.column(align=True)
        side.operator_menu_enum("node.uven_add_output", "preset", text="", icon="ADD")
        side.operator("node.uven_remove_output", text="", icon="REMOVE")
        side.separator()
        cast(Any, side.operator("node.uven_move_output", text="", icon="TRIA_UP")).offset = -1
        cast(Any, side.operator("node.uven_move_output", text="", icon="TRIA_DOWN")).offset = 1

        output = _active_output(settings)

        if output is not None:
            layout.separator(factor=0.5)
            self._draw_output(layout, settings, output)

    def _draw_output(self, layout: UILayout, settings: UvenShaderBakeSettings, output: Any) -> None:
        box = layout.box()
        box.enabled = output.enabled
        box.label(text=f"{output.name} Settings")

        col = box.box().column(align=True)
        col.label(text=f"Saves {settings.prefix or 'texture'}_{output.name or 'output'}.png")
        col.prop(output, "bit_depth")

        # Dithering has no effect at sixteen bits, so it is greyed out and
        # not hidden, to show what an output changed to eight bits would do.
        sub = col.row()
        sub.enabled = output.bit_depth == "8"
        sub.prop(output, "dither")

        # The colour space comes from the channels' sources and is not a setting. An output that
        # mixes an sRGB colour with a linear mask has no correct colour space, so the panel says so.
        srgb, mixed = output_textures.output_space(output)
        col.separator(factor=0.5)

        if mixed:
            row = col.row()
            row.alert = True
            row.label(text="Mixes sRGB and Non-Color sources", icon="ERROR")
        else:
            col.label(text=f"Saved as {'sRGB' if srgb else 'Non-Color'}", icon="INFO")

        for name in output_textures.CHANNEL_NAMES:
            self._draw_channel(box, name.upper(), getattr(output, name))

    # A row divides itself evenly between its children, so a split lines up the channel labels with the packer's.
    def _draw_channel(self, layout: UILayout, label: str, channel: Any) -> None:
        col = layout.box().column(align=True)

        split = col.split(factor=LABEL_SPLIT, align=True)
        split.label(text=label)
        split.prop(channel, "source", text="")

        if channel.source == "NONE":
            return

        if channel.source == "CONSTANT":
            col.prop(channel, "constant")

            return

        if channel.source == "SOCKET":
            col.prop(channel, "socket", text="")
        elif channel.source == "MAP":
            col.prop(channel, "map", text="")
        else:
            col.template_ID(channel, "image", open="image.open")

        row = col.row(align=True)
        row.prop(channel, "swizzle", text="")
        row.prop(channel, "invert", text="", icon="ARROW_LEFTRIGHT")


class NODE_PT_uven_bake_info(Panel):
    bl_idname = "NODE_PT_uven_bake_info"
    bl_label = "Info"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)
    bl_parent_id = "NODE_PT_uven_bake"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)
        settings = get_shader_bake_settings(context.scene)

        if not settings.last_outputs:
            layout.label(text="Nothing baked yet")

            return

        box = layout.box()
        col = box.column(align=True)
        col.label(text=f"{settings.last_outputs} textures from {settings.last_sockets} shader sockets")
        col.label(text=f"{settings.last_valid_texels} pixels covered in {settings.last_duration_ms / 1000.0:.1f} s")

        if settings.last_dilated:
            col.label(text=f"{settings.last_dilated} pixels dilated")

        # Cycles only shades a texel whose centre is inside a triangle, so a border texel inside the coverage
        # can come back unshaded. Dilation fills those texels, so this is information and not an error.
        if settings.last_unshaded:
            col.label(text=f"{settings.last_unshaded} border pixels dilated", icon="INFO")

        if settings.last_overlaps:
            col.label(text=f"{settings.last_overlaps} overlapping pixels", icon="ERROR")

        if settings.last_skipped:
            col.label(text=f"{settings.last_skipped} triangles skipped", icon="ERROR")


# Panels are drawn in the order they register, so this tuple sets the layout of the sidebar. The
# UIList is not a panel. It comes first because the panel that draws the list must find it registered.
CLASSES: tuple[type[Panel] | type[UIList], ...] = (
    NODE_UL_uven_outputs,
    NODE_PT_uven_bake,
    NODE_PT_uven_bake_outputs,
    NODE_PT_uven_bake_dilation,
    NODE_PT_uven_bake_info,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
