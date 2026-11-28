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

from bpy.types import Context, PropertyGroup
from bpy.props import BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from .. import native
from ..config.limits import MAXIMUM_RESOLUTION


PADDING_MODE_ITEMS: list[tuple[str, str, str]] = [
    ("AUTOMATIC", "Automatic", "Size the padding so islands stay separated down to the smallest useful mip level"),
    ("MANUAL", "Manual", "Set the padding and border size in pixels"),
]

# These match the constants in Rust's `pack/grid.rs`, so the panel can show what the search will do without calling it.
GRID_AUTOMATIC_TEXELS: float = 4.0
GRID_LONG_AXIS_MINIMUM: int = 512
GRID_LONG_AXIS_AUTOMATIC: int = 2048
GRID_LONG_AXIS_MAXIMUM: int = 8192

GRID_MODE_ITEMS: list[tuple[str, str, str]] = [
    ("AUTOMATIC", "Automatic", "Derive the placement grid from the texture resolution"),
    ("MANUAL", "Manual", "Set the placement grid in cells per pixel"),
]

ROTATION_MODE_ITEMS: list[tuple[str, str, str]] = [
    ("STEPS", "Stepped", "Try evenly spaced rotations and keep the best fit"),
    ("AXIS_ALIGNED", "Axis Aligned", "Rotate each island to its smallest bounding box"),
]

# The stored value is set explicitly and not taken from the item's index, so the list
# can be reordered or shortened without changing the step count in a saved file. Zero
# steps means no rotation, which is how the UI offers it, instead of as a separate mode.
ROTATION_STEP_ITEMS: list[tuple[str, str, str, str, int]] = [
    ("0", "0", "Keep each island's current rotation", "", 0),
    ("4", "4", "90° steps", "", 4),
    ("8", "8", "45° steps", "", 8),
]

TEXEL_DENSITY_MODE_ITEMS: list[tuple[str, str, str]] = [
    ("KEEP", "Keep", "Keep each island's current texel density"),
    ("EQUALIZE", "Equalize", "Set every island to the same texel density, based on the current average"),
    ("SET", "Set", "Set every island to a target texel density"),
]

# Texel density is stored in px/m and converted for display: 2048 px/m is 20.48 px/cm.
DENSITY_UNIT_SCALE: float = 0.01
DENSITY_UNIT_LABEL: str = "px/cm"

DENSITY_PRESETS: tuple[float, ...] = (2.56, 5.12, 10.24, 20.48, 40.96)

FALLBACK_ROTATION_STEPS = 8

STACK_OFFSET_ITEMS: list[tuple[str, str, str]] = [
    ("NONE", "None", "Place stacked islands exactly on top of each other"),
    ("X", "+X", "Move each extra stacked island one tile along U"),
    ("Y", "+Y", "Move each extra stacked island one tile along V"),
]

LOCK_MODE_ITEMS: list[tuple[str, str, str]] = [
    ("NONE", "None", "Pack every island, ignoring pins"),
    ("PINNED", "Pinned", "Keep islands with pinned UVs in place and pack around them"),
]

# These match the constants that the native module exports. The enum strings
# are the UI's values and the integers are the values passed to Rust.
ROTATION_MODE_VALUES: dict[str, int] = {"NONE": 0, "AXIS_ALIGNED": 1, "STEPS": 2}
PACK_SCALE_MODE_VALUES: dict[str, int] = {"MAXIMIZE": 0, "KEEP": 1}
STACK_OFFSET_VALUES: dict[str, int] = {"NONE": 0, "X": 1, "Y": 2}
LOCK_MODE_VALUES: dict[str, int] = {"NONE": 0, "PINNED": 1}
PADDING_MODE_VALUES: dict[str, int] = {"MANUAL": 0, "AUTOMATIC": 1}

# Keep is never sent to Rust. It turns normalisation off, and then the mode is not read.
DENSITY_MODE_VALUES: dict[str, int] = {"KEEP": 0, "SET": 0, "EQUALIZE": 1}

# Each stat of a pack is stored twice, as `last_<name>` and `prior_<name>`.
PACK_REPORT_STATS: tuple[str, ...] = (
    "island_count",
    "stacked_count",
    "locked_count",
    "fill",
    "scale",
    "duration_ms",
    "padding_px",
    "packs_tried",
    "time_to_best_ms",
    "density_minimum",
    "density_maximum",
    "density_mean",
)


def _update_resolution_x(self: "UvenPackSettings", context: Context) -> None:
    if self.link_resolution and self.resolution_y != self.resolution_x:
        self.resolution_y = self.resolution_x


def _update_resolution_y(self: "UvenPackSettings", context: Context) -> None:
    if self.link_resolution and self.resolution_x != self.resolution_y:
        self.resolution_x = self.resolution_y


def _update_link_resolution(self: "UvenPackSettings", context: Context) -> None:
    if self.link_resolution:
        self.resolution_y = self.resolution_x


# Set fixes the scale itself, so there is nothing left to maximize. The toggle is
# cleared and not only greyed out, so that the panel shows what the pack will do.
def _update_texel_density_mode(self: "UvenPackSettings", context: Context) -> None:
    if self.texel_density_mode == "SET" and self.maximize_coverage:
        self.maximize_coverage = False


def _update_show_stacks(self: "UvenPackSettings", context: Context) -> None:
    from ..ui import stack_overlay

    stack_overlay.set_enabled(self.show_stacks)


# The UV map is chosen in the sidebar, so changing it redraws the sidebar and not the
# editor. So the stack overlay is invalidated here, as in `bake_group._update_cage`.
def _update_uv_map(self: "UvenPackSettings", context: Context) -> None:
    from ..ui import stack_overlay

    stack_overlay.invalidate()


# The stored value is in px/m, and the displayed value is in px/cm.
def _get_density_target(self: "UvenPackSettings") -> float:
    return self.density_px_per_meter * DENSITY_UNIT_SCALE


def _set_density_target(self: "UvenPackSettings", value: float) -> None:
    self.density_px_per_meter = max(0.0, value / DENSITY_UNIT_SCALE)


# One row of the size solver's report, which only lists sizes that work. `density_change` is how
# far below the target density a trial pack fitted the size, or zero for a size that fits as it is.
class UvenSolveCandidate(PropertyGroup):
    resolution_x: IntProperty(name="Resolution X", default=0)
    resolution_y: IntProperty(name="Resolution Y", default=0)
    padding_px: IntProperty(name="Padding", default=0)
    border_px: IntProperty(name="Border", default=0)
    status: StringProperty(name="Status", default="")
    fill: FloatProperty(name="Fill", default=0.0)
    density_change: FloatProperty(name="Density Change", default=0.0)


class UvenPackSettings(PropertyGroup):
    uv_map: StringProperty(
        name="UV Map",
        description="The UV map to pack. Leave empty to use each object's active UV map",
        default="",
        update=_update_uv_map,
    )

    resolution_x: IntProperty(
        name="Resolution X",
        description="Texture width in pixels, used for padding and texel density",
        default=4096,
        min=1,
        max=MAXIMUM_RESOLUTION,
        soft_max=8192,
        update=_update_resolution_x,
    )

    resolution_y: IntProperty(
        name="Resolution Y",
        description="Texture height in pixels, used for padding and texel density",
        default=4096,
        min=1,
        max=MAXIMUM_RESOLUTION,
        soft_max=8192,
        update=_update_resolution_y,
    )

    link_resolution: BoolProperty(
        name="Link Resolution",
        description="Keep the width and height equal",
        default=True,
        update=_update_link_resolution,
    )

    padding_mode: EnumProperty(
        name="Padding Mode",
        description="How the padding and border are set",
        items=PADDING_MODE_ITEMS,
        default="AUTOMATIC",
    )

    padding_px: IntProperty(
        name="Padding",
        description="Space between islands, in pixels",
        default=16,
        min=0,
        max=MAXIMUM_RESOLUTION,
        soft_max=128,
    )

    border_px: IntProperty(
        name="Border",
        description="Space between the islands and the texture edge, in pixels",
        default=16,
        min=0,
        max=MAXIMUM_RESOLUTION,
        soft_max=128,
    )

    smallest_useful_size: IntProperty(
        name="Min Useful Size",
        description="Smallest useful mip size (on the longest axis), in pixels",
        default=128,
        min=1,
        soft_max=8192,
    )

    safety_gutter: IntProperty(
        name="Safety Gutter",
        description="Space kept between islands at the smallest useful mip, in pixels",
        default=1,
        min=0,
        soft_max=16,
    )

    rotation_mode: EnumProperty(
        name="Rotation",
        description="How islands are rotated for a better fit",
        items=ROTATION_MODE_ITEMS,
        default="AXIS_ALIGNED",
    )

    rotation_steps: EnumProperty(
        name="Steps",
        description="Number of evenly spaced rotations to try",
        items=ROTATION_STEP_ITEMS,
        default="0",
    )

    texel_density_mode: EnumProperty(
        name="Texel Density",
        description="How islands are scaled relative to each other before packing",
        items=TEXEL_DENSITY_MODE_ITEMS,
        default="EQUALIZE",
        update=_update_texel_density_mode,
    )

    maximize_coverage: BoolProperty(
        name="Maximize UV Fill",
        description=(
            "Scale all islands together to fill the tile. When off, islands keep their pre-pack scale and packing "
            "fails if they do not fit"
        ),
        default=True,
    )

    density_px_per_meter: FloatProperty(
        name="Density",
        description="Target texel density, in pixels per meter",
        default=2048.0,
        min=0.0,
        options={"HIDDEN"},
    )

    density_target: FloatProperty(
        name=f"Target ({DENSITY_UNIT_LABEL})",
        description="Target texel density, in pixels per centimeter",
        get=_get_density_target,
        set=_set_density_target,
    )

    stack_enabled: BoolProperty(
        name="Stack Marked Islands",
        description="Overlap the islands in each stack group so they take up the space of one",
        default=False,
    )

    show_stacks: BoolProperty(
        name="Show Stacks",
        description="Color and number each stack group's islands in the UV editor",
        default=False,
        update=_update_show_stacks,
    )

    stack_offset: EnumProperty(
        name="Tile Offset",
        description="Where additional stacked islands are placed in UV space",
        items=STACK_OFFSET_ITEMS,
        default="NONE",
    )

    lock_mode: EnumProperty(
        name="Lock",
        description="Which islands stay in place while packing",
        items=LOCK_MODE_ITEMS,
        default="NONE",
    )

    # The two time limits set how much work the search does. The search
    # tries all four sort orders and as many attempts as fit in its time.
    search_seconds: FloatProperty(
        name="Search Time",
        description=(
            "How long to search for a better pack. The best pack at any time is always applied. 0 means no limit"
        ),
        default=10.0,
        unit="TIME_ABSOLUTE",
        min=0.0,
        soft_max=120.0,
    )

    stall_seconds: FloatProperty(
        name="Stall Time",
        description="Stop after this long without an improvement. 0 means no limit",
        default=0.0,
        unit="TIME_ABSOLUTE",
        min=0.0,
        soft_max=60.0,
    )

    # Islands are rasterised onto the placement grid and placed on its cells, so a cell is the finest
    # step a pack can resolve, and every outline is rounded outward to whole cells. So on a coarse
    # grid, a rotated island takes up the staircase its edges make. A finer grid packs better but
    # tries fewer packs: halving the cell size quarters the number of candidates a round can try.
    grid_mode: EnumProperty(
        name="Grid Mode",
        description="How the placement grid is set",
        items=GRID_MODE_ITEMS,
        default="AUTOMATIC",
    )

    grid_factor: FloatProperty(
        name="Cells per Pixel",
        description=(
            "Placement grid cells per pixel. Higher values create tighter packs, but slow the search. Raise it "
            "when rotating islands"
        ),
        default=0.5,
        min=0.1,
        max=1.0,
    )

    solve_seconds: FloatProperty(
        name="Solve Time",
        description="How long the solver may spend. 0 means no limit",
        default=15.0,
        unit="TIME_ABSOLUTE",
        min=0.0,
        soft_max=300.0,
    )

    solve_minimum_size: IntProperty(
        name="Minimum Size",
        description="Smallest texture size to try, in pixels",
        default=128,
        min=1,
        max=MAXIMUM_RESOLUTION,
        soft_max=8192,
    )

    solve_maximum_size: IntProperty(
        name="Maximum Size",
        description="Largest texture size to try, in pixels",
        default=8192,
        min=1,
        max=MAXIMUM_RESOLUTION,
        soft_max=8192,
    )

    solve_tolerance: FloatProperty(
        name="Tolerance",
        description="Show results that allow the islands to fit, when adjusting their scale by this amount",
        subtype="PERCENTAGE",
        default=0.0,
        min=0.0,
        max=25.0,
    )

    solve_candidates: CollectionProperty(type=UvenSolveCandidate, options={"HIDDEN"})
    solve_winner: IntProperty(name="Winner", default=-1, options={"HIDDEN"})
    solve_message: StringProperty(name="Message", default="", options={"HIDDEN"})
    last_solve_packs: IntProperty(name="Trial Packs", default=0, options={"HIDDEN"})
    last_solve_duration_ms: FloatProperty(name="Duration", default=0.0, options={"HIDDEN"})

    last_island_count: IntProperty(name="Islands", default=0, options={"HIDDEN"})
    last_stacked_count: IntProperty(name="Stacked", default=0, options={"HIDDEN"})
    last_locked_count: IntProperty(name="Locked", default=0, options={"HIDDEN"})
    last_fill: FloatProperty(name="Fill", default=0.0, options={"HIDDEN"})
    last_scale: FloatProperty(name="Scale", default=0.0, options={"HIDDEN"})
    last_duration_ms: FloatProperty(name="Duration", default=0.0, options={"HIDDEN"})
    last_padding_px: IntProperty(name="Padding", default=0, options={"HIDDEN"})
    # How many candidate packs the search tried, and how long it took to find the best one. If the
    # best was found near the end of the time limit, the search was still improving when it stopped.
    last_packs_tried: IntProperty(name="Packs Tried", default=0, options={"HIDDEN"})
    last_time_to_best_ms: FloatProperty(name="Time to Best", default=0.0, options={"HIDDEN"})
    last_density_minimum: FloatProperty(name="Minimum Density", default=0.0, options={"HIDDEN"})
    last_density_maximum: FloatProperty(name="Maximum Density", default=0.0, options={"HIDDEN"})
    last_density_mean: FloatProperty(name="Mean Density", default=0.0, options={"HIDDEN"})

    # The stats of the pack before the last one, for the Last Pack panel to show how much each stat changed.
    prior_island_count: IntProperty(name="Prior Islands", default=0, options={"HIDDEN"})
    prior_stacked_count: IntProperty(name="Prior Stacked", default=0, options={"HIDDEN"})
    prior_locked_count: IntProperty(name="Prior Locked", default=0, options={"HIDDEN"})
    prior_fill: FloatProperty(name="Prior Fill", default=0.0, options={"HIDDEN"})
    prior_scale: FloatProperty(name="Prior Scale", default=0.0, options={"HIDDEN"})
    prior_duration_ms: FloatProperty(name="Prior Duration", default=0.0, options={"HIDDEN"})
    prior_padding_px: IntProperty(name="Prior Padding", default=0, options={"HIDDEN"})
    prior_packs_tried: IntProperty(name="Prior Packs Tried", default=0, options={"HIDDEN"})
    prior_time_to_best_ms: FloatProperty(name="Prior Time to Best", default=0.0, options={"HIDDEN"})
    prior_density_minimum: FloatProperty(name="Prior Minimum Density", default=0.0, options={"HIDDEN"})
    prior_density_maximum: FloatProperty(name="Prior Maximum Density", default=0.0, options={"HIDDEN"})
    prior_density_mean: FloatProperty(name="Prior Mean Density", default=0.0, options={"HIDDEN"})

    def _resolve_automatic(self) -> tuple[int, int]:
        return native.automatic_padding(
            self.resolution_x,
            self.resolution_y,
            self.smallest_useful_size,
            self.safety_gutter,
        )

    def resolve_padding(self) -> int:
        if self.padding_mode == "MANUAL":
            return self.padding_px

        return self._resolve_automatic()[0]

    def resolve_border(self) -> int:
        if self.padding_mode == "MANUAL":
            return self.border_px

        return self._resolve_automatic()[1]

    # Zero steps means no rotation, which Rust takes as its own mode and not as a step count.
    def resolve_rotation_mode(self) -> str:
        if self.rotation_mode == "STEPS" and self.rotation_steps == "0":
            return "NONE"

        return self.rotation_mode

    # If the stored value matches none of the items, Blender 4.5 reads the enum
    # as an empty string, so the fallback is used. Blender 5.2 reads it as `'0'`.
    def resolve_rotation_steps(self) -> int:
        return int(self.rotation_steps or FALLBACK_ROTATION_STEPS)

    # A density the user enters is meant as an absolute value, and the search for
    # a global scale would cancel it. Choosing Set clears Maximize UV Fill, but a
    # script that sets the two in the other order can still reach here with it on.
    def resolve_pack_scale_mode(self) -> str:
        if self.texel_density_mode == "SET" or not self.maximize_coverage:
            return "KEEP"

        return "MAXIMIZE"

    # Zero lets Rust choose the grid from the resolution.
    def resolve_grid_factor(self) -> float:
        if self.grid_mode == "MANUAL":
            return self.grid_factor

        return 0.0

    # What the search will use, as (cells on the long axis, texels per cell), so
    # the panel can show what a setting costs. This matches `PackGrid::choose`.
    def resolve_grid_cells(self) -> tuple[int, float]:
        long_axis = max(self.resolution_x, self.resolution_y)

        if self.grid_mode == "MANUAL":
            cells = min(round(long_axis * self.grid_factor), GRID_LONG_AXIS_MAXIMUM)
        else:
            cells = min(max(round(long_axis / GRID_AUTOMATIC_TEXELS), GRID_LONG_AXIS_MINIMUM), GRID_LONG_AXIS_AUTOMATIC)

        cells = min(cells, long_axis)

        return cells, long_axis / cells

    def in_density_unit(self, px_per_meter: float) -> float:
        return px_per_meter * DENSITY_UNIT_SCALE


CLASSES: tuple[type[PropertyGroup], ...] = (
    UvenSolveCandidate,
    UvenPackSettings,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
