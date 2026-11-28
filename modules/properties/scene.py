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

from bpy.types import PropertyGroup
from bpy.props import PointerProperty

from .bake_set import UvenBakeSet
from .pack_settings import UvenPackSettings
from .shader_bake_settings import UvenShaderBakeSettings


# Everything UVen stores in the scene is in this group, as `scene.uven`. `bake_set`
# and `shader_bake` belong to two panels: the 3D Viewport has the bake set and the
# raytraced maps, and the Shader Editor has the socket bake and the output textures.
class UvenSceneProperties(PropertyGroup):
    bake_set: PointerProperty(type=UvenBakeSet)
    shader_bake: PointerProperty(type=UvenShaderBakeSettings)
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
