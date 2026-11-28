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

from bpy.types import Context, Object, PropertyGroup
from bpy.props import BoolProperty, CollectionProperty, FloatProperty, IntProperty, PointerProperty

from ..config.limits import MAXIMUM_BEVEL_SAMPLES


# `overlays` imports this module, so it is imported inside the function to avoid a circular import.
# The overlay draws the cage shell from these two values, and the panel that sets them is in the
# sidebar, so without this refresh the viewport is not redrawn and the shell keeps its old shape.
def _update_cage(self: "UvenBakeGroup", context: Context) -> None:
    from ..ui import overlays

    overlays.refresh()


class UvenBakeSource(PropertyGroup):
    object: PointerProperty(
        name="Object",
        description="A high-poly mesh in this group",
        type=Object,
    )


# A group has one low-poly and any number of high-polys. `lid_high.001` and `lid_high.002` join `lid_high`,
# because Blender's duplicate suffix is removed before the group key is read. The meshes are object pointers
# and not names, so deleting a mesh clears the reference, and the panel never shows a name with no mesh.
class UvenBakeGroup(PropertyGroup):
    low: PointerProperty(
        name="Low",
        description="The low-poly mesh the maps are baked onto",
        type=Object,
    )

    highs: CollectionProperty(type=UvenBakeSource)

    enabled: BoolProperty(
        name="Include",
        description="Include this group in the bake. Excluded groups leave their islands empty",
        default=True,
    )

    # A texture set has one UV layout and so one painted cage map, which is on the set. Each group has its own
    # region of that map, so white can mean a different distance in each group. A set with parts at very different
    # scales needs this, because with one maximum for all of them, the smallest part would have no usable range.
    cage_minimum: FloatProperty(
        name="Minimum",
        description="Cage offset where the cage map is black",
        default=0.0,
        min=0.0,
        soft_max=1.0,
        unit="LENGTH",
        update=_update_cage,
    )

    cage_maximum: FloatProperty(
        name="Maximum",
        description="Cage offset where the cage map is white",
        default=0.1,
        min=0.0,
        soft_max=1.0,
        unit="LENGTH",
        update=_update_cage,
    )

    cage_inward: FloatProperty(
        name="Inward",
        description="How far rays continue past the low-poly surface",
        default=0.1,
        min=0.0,
        soft_max=1.0,
        unit="LENGTH",
    )

    # The bevel is a property of the high-poly, not a bake mode. The hit's normal is averaged over
    # a ball of this radius, so a boolean model with a hard edge at every cut bakes a chamfer that
    # was never modelled. It is set per group like the cage, and a group whose high-poly is already
    # bevelled leaves it at zero, which costs nothing. It is in scene units and not texels, like
    # `wireframe_thickness`, so one value means the same on a large part and on a small one.
    bevel_radius: FloatProperty(
        name="Bevel Radius",
        description=(
            "Round the high-poly's hard edges by this radius. Height and Position are unaffected. 0 means no rounding"
        ),
        default=0.0,
        min=0.0,
        soft_max=0.05,
        unit="LENGTH",
    )

    bevel_samples: IntProperty(
        name="Bevel Samples",
        description="Rays per bevel sample. Raise it if rounded edges look grainy",
        default=4,
        min=1,
        max=MAXIMUM_BEVEL_SAMPLES,
        soft_max=16,
    )

    bevel_convex_only: BoolProperty(
        name="Convex Only",
        description="Round outside edges only. Inside corners stay sharp",
        default=False,
    )

    # Ambient Occlusion, Thickness and the Bent Normal are gathered against the whole set. So a part that
    # moves at run time casts a shadow onto its neighbours and receives theirs, and both shadows are wrong
    # once it moves. Isolating the group removes it from the gathers in both directions. Exposure is
    # measured against the set's hull for the same reason, and an isolated group has a hull of its own.
    isolate: BoolProperty(
        name="Isolate Group",
        description=(
            "Bake Ambient Occlusion, Thickness, Bent Normal and Exposure "
            "as if this group were alone. Use it for parts that move"
        ),
        default=False,
    )


CLASSES: tuple[type[PropertyGroup], ...] = (
    UvenBakeSource,
    UvenBakeGroup,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
