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

from typing import Any, cast
from bpy.types import Context, Panel, UILayout, UIList

from . import shared
from ... import HOST
from ...common.ui import sidebar_tab
from ..native import NATIVE_AVAILABLE
from ..lib import bake_cache, bake_maps
from ..properties.bake_set import UvenBakeSet
from ...common.preferences import get_preferences
from ..preferences.preferences import UvenPreferences
from ...common.files import is_relative_to_unsaved_file
from ..properties.accessors import get_bake_set, get_pack_settings
from ..config.panels import RESOLUTION_PRESETS, ACTION_BUTTON_SCALE, UNSAVED_OUTPUT_NOTICE


# A group's box lists its low-poly and its high-polys under headings,
# so the object rows are indented further than the headings.
HEADING_INDENT = 1.0

OBJECT_INDENT = 2.5

BYTES_PER_MEGABYTE = 1 << 20

BYTES_PER_GIGABYTE = 1 << 30


def _selected(settings: UvenBakeSet) -> set[str]:
    return set(settings.maps)


# The group's name comes from the naming convention, so it is a label and not a
# field. To rename a group, the user renames the meshes and creates the set again.
class VIEW3D_UL_uven_bake_groups(UIList):
    def draw_item(
        self,
        context: Context,
        layout: UILayout,
        data: Any,
        item: Any,
        icon: int | None,
        active_data: Any,
        active_property: str | None,
        index: int | None = 0,
        flt_flag: int | None = 0,
    ) -> None:
        count = sum(1 for source in item.highs if source.object is not None) + (item.low is not None)

        # The bake skips a group with no low-poly, so the row shows it before it is selected.
        row = layout.row(align=True)
        row.alert = item.low is None
        row.label(text=item.name, icon="ERROR" if item.low is None else "OUTLINER_OB_GROUP_INSTANCE")
        row.label(text=f"{count} object{'' if count == 1 else 's'}")
        row.prop(item, "enabled", text="", icon="CHECKBOX_HLT" if item.enabled else "CHECKBOX_DEHLT")


class VIEW3D_PT_uven_bake(Panel):
    bl_idname = "VIEW3D_PT_uven_bake"
    bl_label = "Map Baker"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)

        if not NATIVE_AVAILABLE:
            shared.draw_native_warning(layout)

            return

        settings = get_bake_set(context.scene)

        row = layout.row()
        row.scale_y = ACTION_BUTTON_SCALE
        row.operator("object.uven_bake", icon="RENDER_STILL")

        layout.separator(factor=0.5)

        # The UV map is searched for on the active group's low-poly. Every group's
        # islands share one layout, so the name is the same on all of them.
        col = layout.column(align=True)
        low = settings.active_low()

        if low is not None and low.type == "MESH":
            col.prop_search(settings, "uv_map", low.data, "uv_layers", text="UV Map")
        else:
            col.prop(settings, "uv_map")

        layout.separator(factor=0.5)

        # One trace bakes every selected map, so the maps are a set and not a queue.
        # Each map is drawn on its own, so that a map a bake has written can be marked.
        col = layout.box().column(align=True)
        col.label(text="Maps")
        grid = col.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        baked = set(settings.baked_maps)

        for entry in bake_maps.MAPS:
            icon = "CHECKBOX_HLT" if entry.identifier in baked else "CHECKBOX_DEHLT"
            grid.prop_enum(settings, "maps", entry.identifier, icon=icon)

        col = layout.box().column(align=True)
        col.prop(settings, "follow_pack_resolution")

        # While the bake set follows the packer, the packer's own fields are
        # drawn read-only, so the number shown is the number the bake uses.
        source = cast(Any, get_pack_settings(context.scene) if settings.follow_pack_resolution else settings)
        block = col.column(align=True)
        block.enabled = not settings.follow_pack_resolution

        row = block.row(align=True)
        row.prop(source, "resolution_x", text="Resolution X")
        row.prop(source, "link_resolution", text="", icon="LINKED" if source.link_resolution else "UNLINKED")
        sub = block.row(align=True)
        sub.enabled = not source.link_resolution
        sub.prop(source, "resolution_y", text="Y")

        row = block.row(align=True)

        for value, label in RESOLUTION_PRESETS:
            cast(Any, row.operator("object.uven_set_resolution", text=label)).value = value

        col.separator(factor=0.5)
        col.prop(settings, "ssaa")

        col = layout.box().column(align=True)
        unsaved = is_relative_to_unsaved_file(settings.output_directory or "//")
        row = col.row(align=True)
        row.alert = unsaved
        row.prop(settings, "output_directory")

        if unsaved:
            col.label(text=UNSAVED_OUTPUT_NOTICE, icon="ERROR")

        col.prop(settings, "prefix")

        col.separator(factor=0.5)
        col.prop(settings, "bit_depth")

        col.separator(factor=0.5)
        col.prop(settings, "normal_preset")

        sub = col.row(align=True)
        sub.enabled = settings.normal_preset == "CUSTOM"
        sub.prop(settings, "flip_x", toggle=True)
        sub.prop(settings, "flip_y", toggle=True)
        sub.prop(settings, "flip_z", toggle=True)


# The set comes from the naming convention, so this panel draws the groups it found, and the only
# change it offers is to leave a group out. To change the set, the user clears it and creates it again.
class VIEW3D_PT_uven_bake_set(Panel):
    bl_idname = "VIEW3D_PT_uven_bake_set"
    bl_label = "Bake Set"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)
    bl_parent_id = "VIEW3D_PT_uven_bake"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)
        settings = get_bake_set(context.scene)

        if not settings.groups:
            col = layout.column(align=True)
            row = col.row(align=True)
            row.prop(settings, "low_suffix", text="Low")
            row.prop(settings, "high_suffix", text="High")

            col.separator(factor=0.5)
            col.operator("object.uven_create_bake_set", icon="OUTLINER_OB_GROUP_INSTANCE")
            col.separator(factor=0.5)
            col.label(text="Select the meshes, then create the bake set")

            return

        conflicting = self._conflicting_transforms(settings)

        if conflicting:
            col = layout.column(align=True)
            col.alert = True
            col.label(text="Object space maps require matching transforms", icon="ERROR")
            col.label(text=f"Apply all transforms to {len(conflicting)} low-polys")

        # The bake covers every included group. Painting and the overlay
        # work on one mesh at a time, so they use the selected group.
        layout.template_list(
            "VIEW3D_UL_uven_bake_groups", "", settings, "groups", settings, "active_group_index", rows=3
        )
        layout.operator("object.uven_clear_bake_set", icon="TRASH")

        group = settings.active_group()

        if group is not None:
            layout.separator(factor=0.5)
            self._draw_group(layout, group)

    def _conflicting_transforms(self, settings: UvenBakeSet) -> list[str]:
        if not bake_maps.writes_object_space(settings, _selected(settings)):
            return []

        lows = [group.low for group in settings.groups if group.enabled and group.low is not None]

        return bake_maps.conflicting_transforms(lows)

    def _draw_group(self, layout: UILayout, group: Any) -> None:
        box = layout.box()
        box.enabled = group.enabled
        box.label(text=f"{group.name} Settings")

        col = box.box().column(align=True)
        self._draw_row(col, "High", HEADING_INDENT)

        if group.highs:
            for source in group.highs:
                self._draw_object(col, source.object)
        else:
            self._draw_row(col, "None, bakes against itself", OBJECT_INDENT, icon="INFO")

        self._draw_row(col, "Low", HEADING_INDENT)
        self._draw_object(col, group.low)

        # The cage distances are set per group, because the islands of every group share
        # one map, so white on the cage map can mean a different distance in each group.
        col = box.box().column(align=True)
        col.label(text="Cage")
        col.prop(group, "cage_minimum")
        col.prop(group, "cage_maximum")
        col.prop(group, "cage_inward")

        # The sample count and the convex restriction only matter if the radius is above zero.
        col = box.box().column(align=True)
        col.prop(group, "bevel_radius")

        bevelled = col.column(align=True)
        bevelled.enabled = group.bevel_radius > 0.0
        bevelled.prop(group, "bevel_samples")
        bevelled.prop(group, "bevel_convex_only")

        box.box().prop(group, "isolate")

    # A pointer reads `None` once its object is deleted, so a missing mesh is shown as Missing.
    def _draw_object(self, layout: UILayout, obj: Any) -> None:
        if obj is None:
            self._draw_row(layout, "Missing", OBJECT_INDENT, icon="ERROR", alert=True)
        else:
            self._draw_row(layout, obj.name, OBJECT_INDENT, icon="MESH_DATA")

    # Blender's UI has no tree widget, so rows are indented with a leading separator.
    def _draw_row(self, layout: UILayout, text: str, indent: float, icon: str = "NONE", alert: bool = False) -> None:
        row = layout.row(align=True)
        row.separator(factor=indent)
        row.alert = alert
        row.label(text=text, icon=cast(Any, icon))


# Only the options that the selected maps read are drawn, so that the
# user is not asked for a height range for a bake with no height map.
class VIEW3D_PT_uven_bake_maps(Panel):
    bl_idname = "VIEW3D_PT_uven_bake_maps"
    bl_label = "Map Options"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)
    bl_parent_id = "VIEW3D_PT_uven_bake"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)
        settings = get_bake_set(context.scene)
        selected = _selected(settings)
        drawn = False

        if selected & {"NORMAL_OBJECT", "POSITION"}:
            col = layout.box().column(align=True)
            col.label(text="Space")
            col.prop(settings, "axis")

            if "NORMAL_OBJECT" in selected:
                col.prop(settings, "normal_space")

            if "POSITION" in selected:
                col.prop(settings, "position_space")

            drawn = True

        if "POSITION" in selected:
            col = layout.box().column(align=True)
            col.label(text="Position")
            col.prop(settings, "position_scale_mode")

            if settings.position_scale_mode == "MANUAL":
                col.prop(settings, "position_scale")

        if "HEIGHT" in selected:
            col = layout.box().column(align=True)
            col.label(text="Height")
            col.prop(settings, "height_range_mode")

            if settings.height_range_mode == "MANUAL":
                col.prop(settings, "height_extent")

            drawn = True

        # Object ID always uses generated hues, because objects have no
        # viewport colour to read. So the source only applies to Material ID.
        if "MATERIAL_ID" in selected:
            col = layout.box().column(align=True)
            col.label(text="Material ID")
            col.prop(settings, "id_source")
            drawn = True

        # The three hemisphere maps share one box, because they share one set of settings.
        if selected & bake_maps.HEMISPHERE_MAPS:
            col = layout.box().column(align=True)
            col.label(text="Occlusion")
            col.prop(settings, "occlusion_rays")
            col.prop(settings, "occlusion_bias")
            col.prop(settings, "occlusion_cone")

            # Thickness never culls, because the far side of a solid is a backface from inside it.
            if selected & {"AMBIENT_OCCLUSION", "BENT_NORMAL"}:
                col.prop(settings, "occlusion_cull_backfaces")
                col.prop(settings, "occlusion_distance")

            if "THICKNESS" in selected:
                col.prop(settings, "thickness_distance")

            # Only the gathers read the occluders, so they are drawn with the gather settings and not with the set.
            col.separator(factor=0.5)
            col.prop(settings, "occluders", text="Occluders")

            if settings.occluders is not None:
                meshes = sum(1 for obj in settings.occluders.all_objects if obj.type == "MESH")
                col.label(text=f"{meshes} mesh{'' if meshes == 1 else 'es'} shadowing the set", icon="INFO")

            drawn = True

        if "BENT_NORMAL" in selected:
            col = layout.box().column(align=True)
            col.label(text="Bent Normal")
            col.prop(settings, "bent_space")
            col.prop(settings, "bent_hemisphere")

        if "EXPOSURE" in selected:
            col = layout.box().column(align=True)
            col.label(text="Exposure")
            col.prop(settings, "exposure_mode")
            col.prop(settings, "exposure_falloff")

            if settings.exposure_mode == "CONTACT":
                col.prop(settings, "exposure_spread")

            drawn = True

        # The three curvature maps share one scale, because they are three encodings of the same curvature.
        if selected & bake_maps.CURVATURE_MAPS:
            col = layout.box().column(align=True)
            col.label(text="Curvature")
            col.prop(settings, "curvature_scale_mode")

            if settings.curvature_scale_mode == "MANUAL":
                col.prop(settings, "curvature_scale")

            drawn = True

        if selected & {"WIREFRAME", "DERIVATIVE", "TRANSFER"}:
            col = layout.box().column(align=True)
            col.label(text="Other")
            self._draw_other(col, settings, selected)
            drawn = True

        if not drawn:
            layout.label(text="The selected maps have no options")

    def _draw_other(self, layout: UILayout, settings: UvenBakeSet, selected: set[str]) -> None:
        if "WIREFRAME" in selected:
            layout.prop(settings, "wireframe_thickness")

        if "DERIVATIVE" in selected:
            layout.prop(settings, "derivative_scale")

        if "TRANSFER" not in selected:
            return

        # The attribute is searched for on the active group's first high-poly. The attribute
        # is set for the whole set, so every group's high-polys are expected to have it.
        group = settings.active_group()
        high = group.highs[0].object if group is not None and len(group.highs) else None

        if high is not None and high.type == "MESH":
            layout.prop_search(settings, "transfer_attribute", high.data, "attributes", text="Attribute")
        else:
            layout.prop(settings, "transfer_attribute")


class VIEW3D_PT_uven_bake_rays(Panel):
    bl_idname = "VIEW3D_PT_uven_bake_rays"
    bl_label = "Rays"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)
    bl_parent_id = "VIEW3D_PT_uven_bake"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)
        settings = get_bake_set(context.scene)

        col = layout.box().column(align=True)
        col.prop(settings, "average_sources")

        col.separator(factor=0.5)
        col.prop(settings, "hit_policy")
        col.prop(settings, "max_hit_angle")
        col.prop(settings, "cull_backfaces")
        col.prop(settings, "max_ray_distance")

        col.separator(factor=0.5)

        # The paint map size is shared by both paint maps, and is drawn apart from the bake resolution because it does
        # not depend on it. It sets the size of a map the bake set creates, and an existing map keeps its own size.
        col.label(text="Paint Map Size")
        row = col.row(align=True)
        row.prop(settings, "paint_map_resolution_x", text="X")
        row.prop(settings, "paint_map_resolution_y", text="Y")

        # The set has one cage map and no cage mode. A new map is mid-grey, so black and
        # white each reach one end. The distances are set per group in the bake set panel,
        # because a set with parts at very different scales needs a range for each.
        col = layout.box().column(align=True)
        col.label(text="Cage")
        col.template_ID(settings, "cage_map", open="image.open")

        col.separator(factor=0.5)
        col.operator("object.uven_paint_cage", icon="BRUSH_DATA")

        col.separator(factor=0.5)
        col.label(text="Set offsets per group in Bake Set")
        col.separator(factor=0.5)
        col.prop(settings, "show_cage", toggle=True, icon="MOD_MESHDEFORM")

        # The painted map is the only way to set the skew correction. A painted map replaces
        # a uniform weight instead of scaling it, and the map is created with the bake set.
        col = layout.box().column(align=True)
        col.label(text="Skew")
        col.template_ID(settings, "skew_map", open="image.open")

        col.separator(factor=0.5)
        col.operator("object.uven_paint_skew", icon="BRUSH_DATA")


class VIEW3D_PT_uven_bake_dilation(Panel):
    bl_idname = "VIEW3D_PT_uven_bake_dilation"
    bl_label = "Dilation"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)
    bl_parent_id = "VIEW3D_PT_uven_bake"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)
        settings = get_bake_set(context.scene)

        col = layout.column(align=True)
        col.prop(settings, "seam_dilation")
        col.prop(settings, "smooth_dilation")


class VIEW3D_PT_uven_bake_results(Panel):
    bl_idname = "VIEW3D_PT_uven_bake_results"
    bl_label = "Results"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)
    bl_parent_id = "VIEW3D_PT_uven_bake"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)
        settings = get_bake_set(context.scene)
        baked = bake_maps.maps_in_order(set(settings.baked_maps), bake_maps.ALL_MAPS)

        if not baked:
            layout.label(text="Nothing baked yet")

            return

        # Only the maps a bake has written can be shown, so only those get a button.
        col = layout.box().column(align=True)
        col.prop(settings, "show_map_preview", toggle=True, icon="HIDE_OFF")
        col.separator(factor=0.5)
        grid = col.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
        grid.active = settings.show_map_preview

        for entry in baked:
            grid.prop_enum(settings, "preview_map", entry.identifier)

        layout.operator("object.uven_create_bake_material", icon="MATERIAL")


class VIEW3D_PT_uven_bake_info(Panel):
    bl_idname = "VIEW3D_PT_uven_bake_info"
    bl_label = "Info"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)
    bl_parent_id = "VIEW3D_PT_uven_bake"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)
        settings = get_bake_set(context.scene)

        # The ray outcome map is turned on here, beside the ray counts it locates, and
        # not in the map list, because it is for checking the cage and not for use in
        # a game. It is set before the bake, so it is drawn before the first bake too.
        if not settings.last_path:
            layout.label(text="Nothing baked yet")
            layout.prop(settings, "ray_outcome_map")
            self._draw_memory(layout)

            return

        box = layout.box()
        col = box.column(align=True)

        if settings.last_maps > 1:
            col.label(text=f"{settings.last_maps} maps, including {bpy.path.basename(settings.last_path)}")
        else:
            col.label(text=bpy.path.basename(settings.last_path))

        col.label(text=f"{settings.last_valid_texels} pixels covered in {settings.last_duration_ms / 1000.0:.1f} s")

        # A later bake must use this extent to match this one, so it is shown.
        if settings.last_height_extent:
            col.label(text=f"Fitted Extent to {settings.last_height_extent:.4f}")

        if settings.last_dilated:
            col.label(text=f"{settings.last_dilated} pixels dilated")

        # A recovered ray found the high-poly through one of the fallbacks, so
        # the map is correct, but the cage does not fit the way it was set up.
        if settings.last_recovered:
            col.label(text=f"{settings.last_recovered} rays needed a fallback", icon="INFO")

        # The last fallback takes the nearest surface within the cage radius,
        # so the sample is real but its position on the high-poly is a guess.
        if settings.last_nearest:
            col.label(text=f"{settings.last_nearest} rays fell back to the closest surface", icon="INFO")

        # Misses mean the cage needs fixing, so they are shown here as well
        # as in the operator's warning, which does not stay on screen.
        if settings.last_misses:
            row = col.row()
            row.alert = True
            row.label(text=f"{settings.last_misses} rays missed", icon="ERROR")

        # Texels shared by two low-polys are stacked islands, which are deliberate, so they are
        # reported as information and not as a warning. The first group to reach a texel keeps it.
        if settings.last_shared:
            col.label(text=f"{settings.last_shared} pixels shared between groups", icon="INFO")

        if settings.last_overlaps:
            col.label(text=f"{settings.last_overlaps} overlapping pixels", icon="ERROR")

        if settings.last_skipped:
            col.label(text=f"{settings.last_skipped} triangles skipped", icon="ERROR")

        col.separator(factor=0.5)
        col.prop(settings, "ray_outcome_map")

        self._draw_memory(layout)

    # The structures stay on the GPU between bakes, so a bake of an unchanged scene skips their builds. With Free
    # GPU Memory After Baking on, nothing is kept once a bake ends, so there is nothing to show and nothing to free.
    def _draw_memory(self, layout: UILayout) -> None:
        if get_preferences(UvenPreferences).free_bake_memory:
            return

        usage = bake_cache.usage()
        col = layout.box().column(align=True)

        if usage is None:
            col.label(text="A bake is using the GPU", icon="MEMORY")
        else:
            count, byte_count = usage
            col.label(
                text=f"{count} high-poly{'' if count == 1 else 's'} kept on the GPU, {_size(byte_count)}",
                icon="MEMORY",
            )

        col.operator("object.uven_free_gpu_memory", icon="TRASH")


def _size(byte_count: int) -> str:
    if byte_count >= BYTES_PER_GIGABYTE:
        return f"{byte_count / BYTES_PER_GIGABYTE:.1f} GB"

    return f"{byte_count / BYTES_PER_MEGABYTE:.0f} MB"


# Panels are drawn in the order they register, so this tuple sets the layout of the sidebar. The
# UIList is not a panel. It comes first because the panel that draws the list must find it registered.
CLASSES: tuple[type[Panel] | type[UIList], ...] = (
    VIEW3D_UL_uven_bake_groups,
    VIEW3D_PT_uven_bake,
    VIEW3D_PT_uven_bake_set,
    VIEW3D_PT_uven_bake_maps,
    VIEW3D_PT_uven_bake_rays,
    VIEW3D_PT_uven_bake_dilation,
    VIEW3D_PT_uven_bake_results,
    VIEW3D_PT_uven_bake_info,
)


def register() -> None:
    shared.register_classes(CLASSES)


def unregister() -> None:
    shared.unregister_classes(CLASSES)
