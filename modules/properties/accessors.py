# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


from bpy.types import ID
from typing import TYPE_CHECKING, Any, Optional, cast

if TYPE_CHECKING:
    from .pack_settings import UvenPackSettings


# UVen registers `scene.uven` at runtime, so the stubs do not include it. Every read goes through these functions to
# give it a type. The property groups import this module, so this module imports their classes only for type checking.
def get_pack_settings(scene: Optional[ID]) -> "UvenPackSettings":
    return _uven(scene).pack


def _uven(scene: Optional[ID]) -> Any:
    assert scene is not None

    return cast(Any, scene).uven
