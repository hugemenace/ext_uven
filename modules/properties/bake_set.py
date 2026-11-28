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


import os
import bpy

from math import radians
from bpy.types import Collection, Context, Image, Object, PropertyGroup
from bpy.props import (
    BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty,
)

from .bake_group import UvenBakeGroup
from .accessors import get_pack_settings
from ..config.paint_maps import PAINT_MAP_RESOLUTION
from ..lib.bake_groups import DEFAULT_HIGH_SUFFIX, DEFAULT_LOW_SUFFIX
from ..config.limits import MAXIMUM_RESOLUTION, MAXIMUM_OCCLUSION_RAYS
from ..lib.bake_maps import (
    ALL_MAP_ITEMS, AXIS_ITEMS, BENT_SPACE_ITEMS, CURVATURE_SCALE_ITEMS, DEFAULT_MAPS, EXPOSURE_MODE_ITEMS,
    HEIGHT_RANGE_ITEMS, ID_SOURCE_ITEMS, MAP_ITEMS, POSITION_SCALE_ITEMS, PREVIEW_MAP_ITEMS, SPACE_ITEMS,
)


HIT_POLICY_ITEMS: list[tuple[str, str, str]] = [
    ("CLOSEST", "Closest", "Use the nearest hit"),
    ("FRONT_FACING", "Front Facing", "Use the nearest hit facing the ray"),
    ("BEST_ALIGNED", "Best Aligned", "Use the hit facing the ray most directly"),
    ("MATCH_ID", "Match Material", "Prefer hits with the low-poly's material, then Front Facing"),
]

NORMAL_PRESET_ITEMS: list[tuple[str, str, str]] = [
    ("OPEN_GL", "OpenGL (+Y)", "Blender, Godot and Unity"),
    ("DIRECT_X", "DirectX (−Y)", "Unreal and 3ds Max. Flips the green channel"),
    ("CUSTOM", "Custom", "Choose which channels to flip"),
]

SSAA_ITEMS: list[tuple[str, str, str]] = [
    ("1", "1×", "1 ray per pixel"),
    ("2", "2×", "4 rays per pixel"),
    ("4", "4×", "16 rays per pixel"),
    ("8", "8×", "64 rays per pixel"),
]

BIT_DEPTH_ITEMS: list[tuple[str, str, str]] = [
    ("8", "8-bit", "Smaller files. Enough for most maps"),
    ("16", "16-bit", "Avoids banding on smooth gradients. Best for normal maps"),
]

# These match the constants that the native module exports. The enum strings
# are the UI's values and the integers are the values passed to Rust.
HIT_POLICY_VALUES: dict[str, int] = {"CLOSEST": 0, "FRONT_FACING": 1, "BEST_ALIGNED": 2, "MATCH_ID": 3}

NORMAL_PRESET_FLIPS: dict[str, tuple[bool, bool, bool]] = {
    "OPEN_GL": (False, False, False),
    "DIRECT_X": (False, True, False),
}


def _update_resolution_x(self: "UvenBakeSet", context: Context) -> None:
    if self.link_resolution and self.resolution_y != self.resolution_x:
        self.resolution_y = self.resolution_x


def _update_resolution_y(self: "UvenBakeSet", context: Context) -> None:
    if self.link_resolution and self.resolution_x != self.resolution_y:
        self.resolution_x = self.resolution_y


def _update_link_resolution(self: "UvenBakeSet", context: Context) -> None:
    if self.link_resolution:
        self.resolution_y = self.resolution_x


# If the user stops following the packer, the packer's size is copied
# into these fields, so the user starts from the size that was shown.
def _update_follow_pack_resolution(self: "UvenBakeSet", context: Context) -> None:
    if self.follow_pack_resolution:
        return

    pack = get_pack_settings(self.id_data)
    self.link_resolution = pack.link_resolution
    self.resolution_x = pack.resolution_x
    self.resolution_y = pack.resolution_y


# `overlays` imports this module, so it is imported inside the function to avoid a circular import.
def _update_show_cage(self: "UvenBakeSet", context: Context) -> None:
    from ..ui import overlays

    overlays.set_enabled(self.show_cage)


def _update_show_map_preview(self: "UvenBakeSet", context: Context) -> None:
    from ..ui import map_preview

    map_preview.set_enabled(self.show_map_preview)


# The map is chosen in the sidebar, so the viewport is redrawn here to show the new map.
def _update_preview_map(self: "UvenBakeSet", context: Context) -> None:
    from ..ui import map_preview

    map_preview.refresh()


# A different map gives a different cage shell, and the map is chosen in the
# sidebar, so the viewport is redrawn here, as in `bake_group._update_cage`.
def _update_cage_map(self: "UvenBakeSet", context: Context) -> None:
    from ..ui import overlays

    overlays.refresh()


# The cage overlay draws the active group's shell, and the list that sets
# the active group is in the sidebar, so the viewport is redrawn here.
def _update_active_group(self: "UvenBakeSet", context: Context) -> None:
    from ..ui import overlays

    overlays.refresh()


# The map selection and the bake settings belong to the set, because one texture set has one
# layout, one resolution and one list of maps. Settings per group would make a second texture set.
class UvenBakeSet(PropertyGroup):
    groups: CollectionProperty(type=UvenBakeGroup)

    active_group_index: IntProperty(
        name="Active Group",
        description="The group used by the paint tools and cage overlay. Baking includes every group",
        default=0,
        min=0,
        update=_update_active_group,
    )

    # A collection and not a list of objects, because users already group
    # scenery in collections, and an occluder has nothing to configure.
    occluders: PointerProperty(
        name="Occluders",
        description="Extra objects that shadow the set without being baked. Isolated groups ignore them",
        type=Collection,
    )

    low_suffix: StringProperty(
        name="Low Suffix",
        description="Name suffix that marks a low-poly mesh. Duplicate suffixes like .001 are ignored",
        default=DEFAULT_LOW_SUFFIX,
    )

    high_suffix: StringProperty(
        name="High Suffix",
        description="Name suffix that marks a high-poly mesh. A group can have several",
        default=DEFAULT_HIGH_SUFFIX,
    )

    uv_map: StringProperty(
        name="UV Map",
        description="The UV map to bake into. Leave empty to use each low-poly's active UV map",
        default="",
    )

    # Every selected map comes from the same trace, so each extra map only
    # adds a resolve and an encode, and not another pass over the high-poly.
    maps: EnumProperty(
        name="Maps",
        description="The maps to bake",
        items=MAP_ITEMS,
        options={"ENUM_FLAG"},
        default=DEFAULT_MAPS,
    )

    # Every map that a bake has written since the set was created,
    # so that the panel can mark them. It is cleared with the set.
    baked_maps: EnumProperty(
        name="Baked Maps",
        items=ALL_MAP_ITEMS,
        options={"ENUM_FLAG", "HIDDEN"},
        default=set(),
    )

    ray_outcome_map: BoolProperty(
        name="Ray Outcome Map",
        description=(
            "Also bake a color-coded map detailing how each pixel's rays found "
            "the high-poly, indicating where the cage needs adjustment. Green hit, "
            "yellow needed a fallback, orange took the closest surface, magenta missed"
        ),
        default=False,
    )

    resolution_x: IntProperty(
        name="Resolution X",
        description="Width of the baked images, in pixels",
        default=1024,
        min=1,
        max=MAXIMUM_RESOLUTION,
        soft_max=8192,
        update=_update_resolution_x,
    )

    resolution_y: IntProperty(
        name="Resolution Y",
        description="Height of the baked images, in pixels",
        default=1024,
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

    follow_pack_resolution: BoolProperty(
        name="Follow UV Packer Resolution",
        description="Use the UV packer's resolution. Turn off to set it here",
        default=True,
        update=_update_follow_pack_resolution,
    )

    ssaa: EnumProperty(
        name="SSAA",
        description="Supersampling. Higher values smooth edges, but bake slower",
        items=SSAA_ITEMS,
        default="2",
    )

    # The set has one cage map, and each group sets the range the map spans (`bake_group.py`). There is
    # no cage mode: every offset comes from this map between the group's two distances, and the map is
    # created with the bake set, so it always exists. A new map is mid-grey (`paint_maps.CREATED_AT`).
    cage_map: PointerProperty(
        name="Cage Map",
        description="Painted cage offset. Black is each group's Minimum, white its Maximum",
        type=Image,
        update=_update_cage_map,
    )

    average_sources: BoolProperty(
        name="Average Across Sources",
        description=(
            "Smooth the cage normals across separate low-poly objects. Use it when one surface is split into "
            "several objects"
        ),
        default=False,
    )

    # There is no weight setting beside the skew map. A painted map replaces a weight instead
    # of scaling it, and the map is created with the bake set, so a weight would never be used.
    skew_map: PointerProperty(
        name="Skew Map",
        description="Painted skew correction. Paint black where bevels, chamfers, or the smoothed cage skew details",
        type=Image,
    )

    paint_map_resolution_x: IntProperty(
        name="Paint Resolution X",
        description="Width of new cage and skew maps, in pixels. Existing maps keep their size",
        default=PAINT_MAP_RESOLUTION,
        min=1,
        max=MAXIMUM_RESOLUTION,
        soft_max=4096,
    )

    paint_map_resolution_y: IntProperty(
        name="Paint Resolution Y",
        description="Height of new cage and skew maps, in pixels",
        default=PAINT_MAP_RESOLUTION,
        min=1,
        max=MAXIMUM_RESOLUTION,
        soft_max=4096,
    )

    show_cage: BoolProperty(
        name="Show Cage",
        description="Show the active group's cage in the viewport",
        default=False,
        update=_update_show_cage,
    )

    show_map_preview: BoolProperty(
        name="Preview",
        description="Show a baked map on the bake set's low-polys in the viewport",
        default=False,
        update=_update_show_map_preview,
    )

    preview_map: EnumProperty(
        name="Preview Map",
        description="The baked map to show on the low-polys",
        items=PREVIEW_MAP_ITEMS,
        default="NORMAL",
        update=_update_preview_map,
    )

    hit_policy: EnumProperty(
        name="Hit",
        description="Which high-poly hit each ray uses",
        items=HIT_POLICY_ITEMS,
        default="FRONT_FACING",
    )

    max_hit_angle: FloatProperty(
        name="Max Angle",
        description="Ignore hits on surfaces angled further than this from the ray. 180° accepts all hits",
        default=radians(180.0),
        min=0.0,
        max=radians(180.0),
        subtype="ANGLE",
    )

    cull_backfaces: BoolProperty(
        name="Ignore Backfaces",
        description="Ignore hits on the back of high-poly faces",
        default=False,
    )

    # This is separate from the cage on purpose. The cage must be large enough to enclose the surface. This limit
    # is how far a ray may travel before it reaches another part of the mesh, which a perforated mesh needs.
    max_ray_distance: FloatProperty(
        name="Max Ray Distance",
        description="Maximum ray length. Use it on perforated meshes like chainmail. 0 means no limit",
        default=0.0,
        min=0.0,
        soft_max=10.0,
        unit="LENGTH",
    )

    normal_preset: EnumProperty(
        name="Convention",
        description="Normal map convention of the target engine",
        items=NORMAL_PRESET_ITEMS,
        default="OPEN_GL",
    )

    flip_x: BoolProperty(name="Flip X", description="Flip the red channel", default=False)
    flip_y: BoolProperty(name="Flip Y", description="Flip the green channel", default=False)
    flip_z: BoolProperty(name="Flip Z", description="Flip the blue channel", default=False)

    axis: EnumProperty(
        name="Axes",
        description="Up axis for object and world space maps",
        items=AXIS_ITEMS,
        default="Z_UP",
    )

    normal_space: EnumProperty(
        name="Normal Space",
        description="Space for the Normal (Object) map",
        items=SPACE_ITEMS,
        default="OBJECT",
    )

    position_space: EnumProperty(
        name="Position Space",
        description="Space for the Position map",
        items=SPACE_ITEMS,
        default="OBJECT",
    )

    position_scale_mode: EnumProperty(
        name="Scale",
        description="How the Position map is scaled",
        items=POSITION_SCALE_ITEMS,
        default="AUTO",
    )

    position_scale: FloatProperty(
        name="Position Scale",
        description="Distance the Position map covers on each axis",
        default=1.0,
        min=0.0,
        soft_max=100.0,
        unit="LENGTH",
    )

    height_range_mode: EnumProperty(
        name="Range",
        description="How the Height map range is set",
        items=HEIGHT_RANGE_ITEMS,
        default="AUTO",
    )

    # One distance and not two ends, because the range is symmetric around
    # the low-poly surface, so 0.5 always means level with the low-poly.
    height_extent: FloatProperty(
        name="Extent",
        description="Distance above and below the low-poly surface the range covers",
        default=0.05,
        min=0.0,
        soft_max=1.0,
        unit="LENGTH",
    )

    id_source: EnumProperty(
        name="Colors",
        description="Where the Material ID colors come from",
        items=ID_SOURCE_ITEMS,
        default="SLOT",
    )

    wireframe_thickness: FloatProperty(
        name="Line Width",
        description="Width of the wireframe lines",
        default=0.005,
        min=0.0,
        soft_max=0.1,
        unit="LENGTH",
    )

    curvature_scale_mode: EnumProperty(
        name="Scale",
        description="How the curvature maps are scaled",
        items=CURVATURE_SCALE_ITEMS,
        default="AUTO",
    )

    curvature_scale: FloatProperty(
        name="Curvature Scale",
        description="Curvature contrast. Higher values make the map stronger",
        default=1.0,
        min=0.0,
        soft_max=100.0,
    )

    derivative_scale: FloatProperty(
        name="Derivative Scale",
        description="Slope contrast. Higher values make the map stronger",
        default=1.0,
        min=0.0,
        soft_max=10.0,
    )

    transfer_attribute: StringProperty(
        name="Attribute",
        description="High-poly attribute to bake, such as a color, UV map or mask",
        default="",
    )

    # Ambient occlusion, thickness and the bent normal all cast a hemisphere of rays
    # from the hit, and share these settings. Ambient occlusion and the bent normal
    # share one gather, so baking all three casts two sets of rays and not three.
    occlusion_rays: IntProperty(
        name="Rays",
        description="Rays per pixel. Higher values reduce noise, but bake slower",
        default=64,
        min=1,
        max=MAXIMUM_OCCLUSION_RAYS,
        soft_max=512,
    )

    occlusion_distance: FloatProperty(
        name="Distance",
        description="How far rays look for occluders. 0 uses the high-poly's size",
        default=0.0,
        min=0.0,
        soft_max=10.0,
        unit="LENGTH",
    )

    occlusion_cone: FloatProperty(
        name="Spread",
        description="Cone angle rays are cast into. 90° covers the full hemisphere",
        default=radians(90.0),
        min=radians(1.0),
        max=radians(90.0),
        subtype="ANGLE",
    )

    occlusion_bias: FloatProperty(
        name="Bias",
        description="How far rays start from the surface. Raise it to remove speckles",
        default=0.001,
        min=0.0,
        soft_max=0.1,
        unit="LENGTH",
    )

    occlusion_cull_backfaces: BoolProperty(
        name="Ignore Backfaces",
        description="Let rays pass through the back of faces. Use it for single-sided geometry",
        default=False,
    )

    thickness_distance: FloatProperty(
        name="Thickness Distance",
        description="Thickness shown as full black. 0 uses the high-poly's size",
        default=0.0,
        min=0.0,
        soft_max=10.0,
        unit="LENGTH",
    )

    exposure_mode: EnumProperty(
        name="Mode",
        description="What the Exposure map measures",
        items=EXPOSURE_MODE_ITEMS,
        default="CONTACT",
    )

    exposure_falloff: FloatProperty(
        name="Falloff",
        description="Depth inside the convex hull that fades to black. 0 uses 1% of the high-poly's size",
        default=0.0,
        min=0.0,
        soft_max=0.1,
        unit="LENGTH",
    )

    exposure_spread: FloatProperty(
        name="Spread",
        description="How far the object can tip as it is handled. Higher values brighten edges and faces",
        default=radians(15.0),
        min=radians(1.0),
        max=radians(90.0),
        subtype="ANGLE",
    )

    bent_space: EnumProperty(
        name="Bent Space",
        description="Space for the Bent Normal map. Most engines expect Tangent",
        items=BENT_SPACE_ITEMS,
        default="TANGENT",
    )

    bent_hemisphere: BoolProperty(
        name="Full Hemisphere",
        description="Use the full hemisphere, ignoring Spread. Engines expect this",
        default=True,
    )

    seam_dilation: BoolProperty(
        name="Seam Aware",
        description="Fill pixels outside UV seams from the island across the seam",
        default=True,
    )

    smooth_dilation: BoolProperty(
        name="Smooth Fill",
        description="Blend the fill into a smooth gradient. Helps at low mip levels",
        default=False,
    )

    output_directory: StringProperty(
        name="Directory",
        description="Folder to save the baked images to",
        default="//textures/",
        subtype="DIR_PATH",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )

    prefix: StringProperty(
        name="Prefix",
        description='Filename prefix. "crate" saves crate_normal.png',
        default="bake",
    )

    bit_depth: EnumProperty(
        name="Depth",
        description="Bits per color channel in the saved PNG",
        items=BIT_DEPTH_ITEMS,
        default="16",
    )

    last_path: StringProperty(name="Path", default="", options={"HIDDEN"})
    last_maps: IntProperty(name="Maps Baked", default=0, options={"HIDDEN"})
    last_duration_ms: FloatProperty(name="Duration", default=0.0, options={"HIDDEN"})
    last_valid_texels: IntProperty(name="Valid Texels", default=0, options={"HIDDEN"})
    last_recovered: IntProperty(name="Recovered", default=0, options={"HIDDEN"})
    last_nearest: IntProperty(name="Nearest", default=0, options={"HIDDEN"})
    last_misses: IntProperty(name="Misses", default=0, options={"HIDDEN"})
    last_dilated: IntProperty(name="Dilated Texels", default=0, options={"HIDDEN"})
    last_overlaps: IntProperty(name="Overlaps", default=0, options={"HIDDEN"})
    last_shared: IntProperty(name="Shared Texels", default=0, options={"HIDDEN"})
    last_skipped: IntProperty(name="Skipped Triangles", default=0, options={"HIDDEN"})

    # The extent that an auto-fitted height map was normalised to, so
    # that the panel shows a value the user can enter as a manual extent.
    last_height_extent: FloatProperty(name="Height Extent", default=0.0, options={"HIDDEN"})

    # The bake covers every group, but painting and the cage overlay work on one mesh at a time, so
    # they use the active group. This returns `None` if the set is empty or the index is past its end.
    def active_group(self) -> UvenBakeGroup | None:
        if self.active_group_index >= len(self.groups):
            return None

        return self.groups[self.active_group_index]

    def active_low(self) -> Object | None:
        group = self.active_group()

        return None if group is None else group.low

    # A group whose low-poly is missing is skipped, so that it does not bake a hole into the
    # texture. A property group has no operator to report through, so the warnings are returned.
    def resolve_pairs(self) -> tuple[list[tuple[UvenBakeGroup, Object, list[Object]]], list[str]]:
        pairs: list[tuple[UvenBakeGroup, Object, list[Object]]] = []
        warnings: list[str] = []

        for group in self.groups:
            if not group.enabled:
                continue

            if group.low is None:
                warnings.append(f"'{group.name}' has no low-poly and was skipped")
                continue

            highs = [source.object for source in group.highs if source.object is not None]

            # A low-poly with no high-poly bakes against itself. Ambient occlusion, curvature and
            # thickness still mean something then, and a self-traced map is better than an empty one.
            pairs.append((group, group.low, highs or [group.low]))

        if not pairs:
            warnings.append("No included bake group has a low-poly")

        return pairs, warnings

    # UVs are packed before baking, so the packer's resolution is the one
    # both steps share, and a bake that follows it always matches the layout.
    def resolve_resolution(self) -> tuple[int, int]:
        if not self.follow_pack_resolution:
            return (self.resolution_x, self.resolution_y)

        pack = get_pack_settings(self.id_data)

        return (pack.resolution_x, pack.resolution_y)

    # Every named preset is a set of channel flips on the encoded result. So Custom
    # is the same three flags set by hand, and Rust does not need the engine names.
    def resolve_flips(self) -> tuple[bool, bool, bool]:
        return NORMAL_PRESET_FLIPS.get(self.normal_preset, (self.flip_x, self.flip_y, self.flip_z))

    # Both maps are used whenever they are assigned, with no mode to turn them off.
    def resolve_cage_map(self) -> Image | None:
        return self.cage_map

    def resolve_skew_map(self) -> Image | None:
        return self.skew_map

    # `None` fits the extent to what the bake reaches. A manual extent makes two bakes of the same asset comparable.
    def resolve_height_extent(self) -> float | None:
        if self.height_range_mode != "MANUAL":
            return None

        return self.height_extent

    # `None` fits the cube to the high-poly's own bounds. A manual scale makes two bakes of the same asset comparable.
    def resolve_position_scale(self) -> float | None:
        if self.position_scale_mode != "MANUAL":
            return None

        return self.position_scale

    # `None` fits the scale to what this bake reaches. Curvature is
    # measured in inverse scene units, so the user could not guess a value.
    def resolve_curvature_scale(self) -> float | None:
        if self.curvature_scale_mode != "MANUAL":
            return None

        return self.curvature_scale

    def resolve_output_path(self, map_name: str) -> str:
        directory = bpy.path.abspath(self.output_directory or "//")

        return os.path.join(directory, f"{self.prefix or 'bake'}_{map_name}.png")


CLASSES: tuple[type[PropertyGroup], ...] = (
    UvenBakeSet,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
