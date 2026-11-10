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

from typing import Any, cast
from bpy.types import Context, Panel, UILayout

from ... import HOST
from ...common.ui import sidebar_tab
from ..native import NATIVE_AVAILABLE
from ...common.polling import ctx_is_uv_editor
from ..properties.accessors import get_pack_settings
from ..config.panels import LABEL_SPLIT, RESOLUTION_PRESETS, ACTION_BUTTON_SCALE
from ..properties.pack_settings import DENSITY_PRESETS, DENSITY_UNIT_LABEL, UvenPackSettings


# If the image's aspect ratio and the pack resolution's differ by more than this, the panel shows a warning.
ASPECT_TOLERANCE = 1e-4


class IMAGE_PT_uven_pack(Panel):
    bl_idname = "IMAGE_PT_uven_pack"
    bl_label = "UV Packer"
    bl_space_type = "IMAGE_EDITOR"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)

    @classmethod
    def poll(cls, context: Context) -> bool:
        return ctx_is_uv_editor(context)

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)

        if not NATIVE_AVAILABLE:
            self._draw_native_warning(layout)

            return

        settings = get_pack_settings(context.scene)

        row = layout.row(align=True)
        row.scale_y = ACTION_BUTTON_SCALE
        row.operator("uv.uven_pack_islands", icon="UV_ISLANDSEL")
        row.operator("uv.uven_reset_pack_settings", text="", icon="TRASH")

        layout.separator(factor=0.5)

        col = layout.column(align=True)
        active = context.active_object

        if active is not None and active.type == "MESH":
            col.prop_search(settings, "uv_map", active.data, "uv_layers")
        else:
            col.prop(settings, "uv_map")

        layout.separator(factor=0.5)

        col = layout.box().column(align=True)
        row = col.row(align=True)
        row.prop(settings, "resolution_x")
        row.prop(settings, "link_resolution", text="", icon="LINKED" if settings.link_resolution else "UNLINKED")
        row.operator("uv.uven_swap_resolution", text="", icon="FILE_REFRESH")
        sub = col.row(align=True)
        sub.enabled = not settings.link_resolution
        sub.prop(settings, "resolution_y", text="Y")

        row = col.row(align=True)

        for value, label in RESOLUTION_PRESETS:
            cast(Any, row.operator("uv.uven_set_resolution", text=label)).value = value

        self._draw_aspect_warning(col, context, settings)

        # A row divides itself evenly between its children, so the number of buttons in an expanded
        # enum would set where its label ends. A split at a fixed point lines up every label.
        col = layout.box().column(align=True)
        split = col.split(factor=LABEL_SPLIT, align=True)
        split.label(text="Texel Density")
        split.row(align=True).prop(settings, "texel_density_mode", expand=True)

        col.separator(factor=0.5)

        sub = col.column(align=True)
        sub.enabled = settings.texel_density_mode == "SET"
        sub.prop(settings, "density_target")

        row = sub.row(align=True)

        for preset in DENSITY_PRESETS:
            cast(Any, row.operator("uv.uven_set_density", text=f"{preset:.2f}")).value = preset

        col.separator(factor=1.5)

        # An entered density sets the scale, so there is nothing left to maximize.
        row = col.row(align=True)
        row.enabled = settings.texel_density_mode != "SET"
        row.prop(settings, "maximize_coverage")

        col = layout.box().column(align=True)
        split = col.split(factor=LABEL_SPLIT, align=True)
        split.label(text="Rotation")
        split.row(align=True).prop(settings, "rotation_mode", expand=True)

        split = col.split(factor=LABEL_SPLIT, align=True)
        split.enabled = settings.rotation_mode == "STEPS"
        split.label(text="Steps")
        split.row(align=True).prop(settings, "rotation_steps", expand=True)

        box = layout.box()

        # The operator's own poll decides whether the fields are enabled, so the
        # fields and the button always agree on whether a solve is possible.
        col = box.column(align=True)
        col.enabled = cast(Any, bpy.ops).uv.uven_solve_texture_size.poll()
        col.prop(settings, "solve_minimum_size")
        col.prop(settings, "solve_maximum_size")
        col.prop(settings, "solve_tolerance")
        col.prop(settings, "solve_seconds")

        box.operator("uv.uven_solve_texture_size", icon="SHADERFX")

        if settings.solve_candidates or settings.solve_message:
            self._draw_solve_report(box, settings)
            box.operator("uv.uven_clear_solve", icon="X")

    # If the pack and the image in the editor have different aspect ratios, the pack looks broken.
    # So the warning says which one differs, before the user looks for a bug in the packer.
    def _draw_aspect_warning(self, layout: UILayout, context: Context, settings: UvenPackSettings) -> None:
        image = getattr(context.space_data, "image", None)

        if image is None:
            return

        width, height = image.size

        if width == 0 or height == 0:
            return

        if abs(settings.resolution_x / settings.resolution_y - width / height) < ASPECT_TOLERANCE:
            return

        layout.separator(factor=0.5)
        row = layout.row()
        row.alert = True
        row.label(text="Image aspect ratio differs from the resolution", icon="ERROR")

    # Fill and padding are reported separately for each candidate, so the user can
    # see why a size is wasteful. The padding grows with the number of islands and
    # their perimeter and not with their area, so merging islands reduces it.
    def _draw_solve_report(self, layout: UILayout, settings: UvenPackSettings) -> None:
        col = layout.box().column(align=True)

        for index, candidate in enumerate(settings.solve_candidates):
            size = f"{candidate.resolution_x} × {candidate.resolution_y}"
            detail = f"{size}  ~{candidate.fill:.0%} fill, {candidate.padding_px}px"

            if candidate.status == "fits":
                icon = "RADIOBUT_ON" if index == settings.solve_winner else "CHECKMARK"
            else:
                detail += f" ({candidate.density_change:.1%})"
                icon = "RADIOBUT_ON" if index == settings.solve_winner else "INFO"

            row = col.row(align=True)
            row.label(text=detail, icon=icon)
            cast(Any, row.operator("uv.uven_load_texture_size", text="", icon="PLUGIN")).index = index

        if settings.solve_message:
            row = col.row()
            row.alert = True
            row.label(text=settings.solve_message, icon="ERROR")

        if settings.last_solve_packs:
            col.label(text=f"{settings.last_solve_packs} trial packs in {settings.last_solve_duration_ms:.0f} ms")

    def _draw_native_warning(self, layout: UILayout) -> None:
        col = layout.column(align=True)
        col.alert = True
        col.label(text="Native module not loaded", icon="ERROR")
        col.label(text="Restart Blender, then check UVen's preferences")


class IMAGE_PT_uven_pack_padding(Panel):
    bl_idname = "IMAGE_PT_uven_pack_padding"
    bl_label = "Padding"
    bl_space_type = "IMAGE_EDITOR"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)
    bl_parent_id = "IMAGE_PT_uven_pack"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)
        settings = get_pack_settings(context.scene)

        col = layout.column(align=True)
        col.prop(settings, "padding_mode", text="Mode")

        col.separator(factor=0.5)

        if settings.padding_mode == "MANUAL":
            col.prop(settings, "padding_px")
            col.prop(settings, "border_px")
        else:
            col.prop(settings, "smallest_useful_size")
            col.prop(settings, "safety_gutter")

        # Manual padding is already shown in texels in the fields above. Automatic padding
        # is resolved by the native module, so without the module there is nothing to show.
        if NATIVE_AVAILABLE and settings.padding_mode != "MANUAL":
            col.separator(factor=0.5)
            padding, border = settings.resolve_padding(), settings.resolve_border()
            col.label(text=f"Padding {padding} px, border {border} px", icon="INFO")


class IMAGE_PT_uven_pack_stacking(Panel):
    bl_idname = "IMAGE_PT_uven_pack_stacking"
    bl_label = "Stacking & Locking"
    bl_space_type = "IMAGE_EDITOR"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)
    bl_parent_id = "IMAGE_PT_uven_pack"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)
        settings = get_pack_settings(context.scene)

        col = layout.column(align=True)
        col.prop(settings, "stack_enabled")

        sub = col.column(align=True)
        sub.enabled = settings.stack_enabled
        sub.prop(settings, "stack_offset")

        row = layout.row(align=True)
        row.operator("uv.uven_stack_islands", text="Stack")
        row.operator("uv.uven_unstack_islands", text="Unstack")
        cast(Any, row.operator("uv.uven_unstack_islands", text="Reset")).all_groups = True

        layout.prop(settings, "show_stacks", icon="HIDE_OFF" if settings.show_stacks else "HIDE_ON")

        layout.separator(factor=0.5)
        layout.column(align=True).prop(settings, "lock_mode")


class IMAGE_PT_uven_pack_quality(Panel):
    bl_idname = "IMAGE_PT_uven_pack_quality"
    bl_label = "Quality"
    bl_space_type = "IMAGE_EDITOR"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)
    bl_parent_id = "IMAGE_PT_uven_pack"
    bl_options = {"DEFAULT_CLOSED"}

    # The packer runs a series of candidate packs on the GPU and keeps the best, so the result depends
    # mostly on how long it runs. The grid sets how good any one pack can be, and the two trade against
    # each other, so the grid is the only other setting shown. The search chooses the rest itself.
    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)
        settings = get_pack_settings(context.scene)

        col = layout.column(align=True)
        col.prop(settings, "search_seconds")
        col.prop(settings, "stall_seconds")

        layout.separator(factor=0.5)

        col = layout.column(align=True)
        col.prop(settings, "grid_mode", text="Grid")

        if settings.grid_mode == "MANUAL":
            col.prop(settings, "grid_factor")

        cells, texels = settings.resolve_grid_cells()
        col.label(text=f"Grid {cells} cells, {texels:.3g} px per cell", icon="INFO")


class IMAGE_PT_uven_pack_info(Panel):
    bl_idname = "IMAGE_PT_uven_pack_info"
    bl_label = "Last Pack"
    bl_space_type = "IMAGE_EDITOR"
    bl_region_type = "UI"
    bl_category = sidebar_tab(HOST)
    bl_parent_id = "IMAGE_PT_uven_pack"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: Context) -> None:
        layout = cast(UILayout, self.layout)
        settings = get_pack_settings(context.scene)

        if not self._draw_pack_report(layout, settings):
            layout.label(text="Nothing packed yet")

    def _draw_pack_report(self, layout: UILayout, settings: UvenPackSettings) -> bool:
        if settings.last_island_count == 0:
            return False

        col = layout.box().column(align=True)

        for line in pack_report_lines(settings):
            col.label(text=line)

        return True


# Each stat is followed by its change since the pack before, if there was one. If the pack before
# did not measure a stat, such as the density or the packs tried, that stat has no change shown.
def pack_report_lines(settings: UvenPackSettings) -> list[str]:
    compared = settings.prior_island_count > 0
    islands = _changed(compared, settings.last_island_count, settings.prior_island_count, "")
    fill = _changed(compared, settings.last_fill, settings.prior_fill, ".1%")
    padding = _changed(compared, settings.last_padding_px, settings.prior_padding_px, "", " px")
    scale = _changed(compared, settings.last_scale, settings.prior_scale, ".3f")
    lines = [
        f"{settings.last_island_count} UV islands{islands}, {settings.last_fill:.1%} fill{fill}",
        f"Padding {settings.last_padding_px} px{padding}, scale ×{settings.last_scale:.3f}{scale}",
    ]

    if settings.last_stacked_count or settings.last_locked_count:
        stacked = _changed(compared, settings.last_stacked_count, settings.prior_stacked_count, "")
        locked = _changed(compared, settings.last_locked_count, settings.prior_locked_count, "")
        lines.append(f"{settings.last_stacked_count} stacked{stacked}, {settings.last_locked_count} locked{locked}")

    # The achieved density is the value the user is aiming for, so
    # it is shown and not left to be worked out from the scale.
    if settings.last_density_mean > 0.0:
        density_compared = compared and settings.prior_density_mean > 0.0
        minimum = settings.in_density_unit(settings.last_density_minimum)
        maximum = settings.in_density_unit(settings.last_density_maximum)
        mean = settings.in_density_unit(settings.last_density_mean)
        minimum_change = _changed(density_compared, minimum, settings.in_density_unit(settings.prior_density_minimum))
        maximum_change = _changed(density_compared, maximum, settings.in_density_unit(settings.prior_density_maximum))
        mean_change = _changed(density_compared, mean, settings.in_density_unit(settings.prior_density_mean))
        lines.append(f"Texel density {mean:.2f}{mean_change} {DENSITY_UNIT_LABEL} (mean)")
        lines.append(f"Range {minimum:.2f}{minimum_change} to {maximum:.2f}{maximum_change} {DENSITY_UNIT_LABEL}")

    seconds = settings.last_duration_ms / 1000.0
    prior_seconds = settings.prior_duration_ms / 1000.0
    lines.append(f"Packed in {seconds:.1f} s{_changed(compared, seconds, prior_seconds, '.1f', ' s')}")

    # If the best pack was found at the very end of the time limit, the search was still improving when it stopped.
    # If it was found almost at once, the rest of the time gained nothing, and Stall Time is set too high.
    if settings.last_packs_tried:
        packs_compared = compared and settings.prior_packs_tried > 0
        packs = _changed(packs_compared, settings.last_packs_tried, settings.prior_packs_tried, ",")
        best = settings.last_time_to_best_ms / 1000.0
        prior_best = settings.prior_time_to_best_ms / 1000.0
        lines.append(f"{settings.last_packs_tried:,} packs tried{packs}")
        lines.append(f"Best found at {best:.1f} s{_changed(packs_compared, best, prior_best, '.1f', ' s')}")

    return lines


# A change that rounds to zero at the stat's precision is left out, to avoid showing "+0.0%".
def _changed(compared: bool, current: float, prior: float, spec: str = ".2f", unit: str = "") -> str:
    change = current - prior

    if not compared or format(abs(change), spec) == format(0, spec):
        return ""

    return f" ({change:+{spec}}{unit})"


# Panels are drawn in the order they register, so this tuple sets the layout of the sidebar.
CLASSES: tuple[type[Panel], ...] = (
    IMAGE_PT_uven_pack,
    IMAGE_PT_uven_pack_stacking,
    IMAGE_PT_uven_pack_padding,
    IMAGE_PT_uven_pack_quality,
    IMAGE_PT_uven_pack_info,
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
