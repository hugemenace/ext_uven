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


from bpy.types import Context

from .. import native
from ..native import NATIVE_AVAILABLE
from . import bake_cache, id_masks, output_textures
from ...common.files import is_relative_to_unsaved_file
from ...common.polling import ANY_SELECTED_MESH, EDIT_MESHES, IN_OBJECT_MODE, Check
from ..properties.accessors import get_bake_set, get_pack_settings, get_shader_bake_settings


NO_DENSITY_TARGET_MESSAGE = "Solving requires an explicit texel density (option: Set)"
UNSAVED_OUTPUT_MESSAGE = "Save the .blend file, or choose an absolute output folder"


def ctx_native_is_loaded(context: Context) -> bool:
    return NATIVE_AVAILABLE


# `native.gpu_problem()` checks the driver, so an out-of-date driver gets a message that says what to update, and
# not a crash or a wrong bake. Rust caches the survey and creates no device, so polling at redraw rate is cheap.
def ctx_gpu_can_bake(context: Context) -> bool:
    return not native.gpu_problem()


def gpu_bake_problem(context: Context) -> str:
    return native.gpu_problem() or ""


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


def ctx_has_bake_groups(context: Context) -> bool:
    return bool(get_bake_set(context.scene).groups)


def ctx_bake_output_can_resolve(context: Context) -> bool:
    return not is_relative_to_unsaved_file(get_bake_set(context.scene).output_directory or "//")


def ctx_has_baked_maps(context: Context) -> bool:
    return bool(get_bake_set(context.scene).baked_maps)


def ctx_has_active_low_poly(context: Context) -> bool:
    return get_bake_set(context.scene).active_low() is not None


def ctx_has_shader_bake_target(context: Context) -> bool:
    return get_shader_bake_settings(context.scene).target_object is not None


def ctx_shader_bake_output_can_resolve(context: Context) -> bool:
    return not is_relative_to_unsaved_file(get_shader_bake_settings(context.scene).output_directory or "//")


def ctx_has_enabled_outputs(context: Context) -> bool:
    return bool(output_textures.enabled_outputs(get_shader_bake_settings(context.scene).outputs))


def ctx_has_outputs(context: Context) -> bool:
    return len(get_shader_bake_settings(context.scene).outputs) > 0


def ctx_has_several_outputs(context: Context) -> bool:
    return len(get_shader_bake_settings(context.scene).outputs) > 1


# A bake holds the cache until it ends, so freeing it during one would wait for the bake.
def ctx_bake_cache_is_idle(context: Context) -> bool:
    return bake_cache.usage() is not None


def ctx_bake_cache_holds_structures(context: Context) -> bool:
    usage = bake_cache.usage()

    return usage is not None and usage[0] > 0


def ctx_has_active_image_node(context: Context) -> bool:
    return id_masks.active_image_node(context) is not None


def ctx_active_image_has_id_colours(context: Context) -> bool:
    node = id_masks.active_image_node(context)

    return node is not None and bool(id_masks.read(node.image))


# UVen has no Python fallback for its native module, so every bundle that does any work starts with this one.
NATIVE: tuple[Check, ...] = ((ctx_native_is_loaded, "UVen's native module is not loaded. Restart Blender"),)

GPU_BAKE: tuple[Check, ...] = (*NATIVE, (ctx_gpu_can_bake, gpu_bake_problem))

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

CREATE_BAKE_SET: tuple[Check, ...] = (*NATIVE, *ANY_SELECTED_MESH)

SIMPLIFY_GEOMETRY: tuple[Check, ...] = (*NATIVE, *ANY_SELECTED_MESH)

CLEAR_BAKE_SET: tuple[Check, ...] = (*NATIVE, (ctx_has_bake_groups, "The bake set is already empty"))

BAKE: tuple[Check, ...] = (
    *GPU_BAKE,
    *IN_OBJECT_MODE,
    (ctx_has_bake_groups, "Create a bake set first"),
    (ctx_bake_output_can_resolve, UNSAVED_OUTPUT_MESSAGE),
)

CREATE_BAKE_MATERIAL: tuple[Check, ...] = (
    *IN_OBJECT_MODE,
    (ctx_has_bake_groups, "Create a bake set first"),
    (ctx_has_baked_maps, "Bake at least one map first"),
)

FREE_GPU_MEMORY: tuple[Check, ...] = (
    *NATIVE,
    (ctx_bake_cache_is_idle, "A bake is using the GPU"),
    (ctx_bake_cache_holds_structures, "UVen is keeping nothing on the GPU"),
)

PAINT_MAP: tuple[Check, ...] = (*NATIVE, (ctx_has_active_low_poly, "Select a bake group with a low-poly"))

SHADER_BAKE: tuple[Check, ...] = (
    *NATIVE,
    *IN_OBJECT_MODE,
    (ctx_has_shader_bake_target, "Choose an object to bake"),
    (ctx_has_enabled_outputs, "Enable at least one output texture"),
    (ctx_shader_bake_output_can_resolve, UNSAVED_OUTPUT_MESSAGE),
)

REMOVE_OUTPUT: tuple[Check, ...] = ((ctx_has_outputs, "Add an output texture first"),)

MOVE_OUTPUT: tuple[Check, ...] = ((ctx_has_several_outputs, "Add another output texture first"),)

ADD_ID_MASK: tuple[Check, ...] = (
    *NATIVE,
    (ctx_has_active_image_node, "Select an Image Texture node with a baked ID map"),
    (ctx_active_image_has_id_colours, "This image has no ID colors. Bake the ID map again"),
)
