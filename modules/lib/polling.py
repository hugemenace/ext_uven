# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


from bpy.types import Context

from .. import native
from ..native import NATIVE_AVAILABLE
from ...common.polling import EDIT_MESHES, Check
from ..properties.accessors import get_pack_settings


NO_DENSITY_TARGET_MESSAGE = "Solving requires an explicit texel density (option: Set)"


def ctx_native_is_loaded(context: Context) -> bool:
    return NATIVE_AVAILABLE


# Packing needs only Vulkan 1.3 compute, not hardware ray tracing, so a card that cannot bake can still pack.
def ctx_gpu_can_pack(context: Context) -> bool:
    return not native.gpu_compute_problem()


def gpu_pack_problem(context: Context) -> str:
    return native.gpu_compute_problem() or ""


# If the texel density mode is not Set, the islands scale with the texture, so
# every texture size gives the same fill and there is no size to solve for.
def ctx_has_density_target(context: Context) -> bool:
    return get_pack_settings(context.scene).texel_density_mode == "SET"


def ctx_has_positive_density(context: Context) -> bool:
    return get_pack_settings(context.scene).density_px_per_meter > 0.0


def ctx_pack_resolution_is_oblong(context: Context) -> bool:
    settings = get_pack_settings(context.scene)

    return settings.resolution_x != settings.resolution_y


# UVen has no Python fallback for its native module, so every bundle that does any work starts with this one.
NATIVE: tuple[Check, ...] = ((ctx_native_is_loaded, "UVen's native module is not loaded. Restart Blender"),)

GPU_PACK: tuple[Check, ...] = (*NATIVE, (ctx_gpu_can_pack, gpu_pack_problem))

PACK: tuple[Check, ...] = (*GPU_PACK, *EDIT_MESHES)

SOLVE: tuple[Check, ...] = (
    *PACK,
    (ctx_has_density_target, NO_DENSITY_TARGET_MESSAGE),
    (ctx_has_positive_density, "Solving needs a target texel density above 0"),
)

STACK: tuple[Check, ...] = (*NATIVE, *EDIT_MESHES)

SWAP_RESOLUTION: tuple[Check, ...] = (
    *NATIVE,
    (ctx_pack_resolution_is_oblong, "The width and height are already the same"),
)
