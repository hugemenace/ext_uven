# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


import bpy

from bpy.types import PropertyGroup
from bpy.props import PointerProperty

from .bake_set import UvenBakeSet
from .pack_settings import UvenPackSettings


# Everything UVen stores in the scene is in this group, as `scene.uven`.
class UvenSceneProperties(PropertyGroup):
    bake_set: PointerProperty(type=UvenBakeSet)
    pack: PointerProperty(type=UvenPackSettings)


CLASSES: tuple[type[PropertyGroup], ...] = (
    UvenSceneProperties,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Scene.uven = PointerProperty(type=UvenSceneProperties)  # pyright: ignore[reportAttributeAccessIssue]


def unregister() -> None:
    del bpy.types.Scene.uven  # pyright: ignore[reportAttributeAccessIssue]

    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
