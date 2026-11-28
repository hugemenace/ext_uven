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
import gpu
import numpy as np

from functools import cache
from typing import Any, cast
from gpu.types import GPUShader
from dataclasses import dataclass, field
from gpu_extras.batch import batch_for_shader
from bpy.types import Depsgraph, Object, Scene, SpaceView3D

from . import shared
from ..lib import bake_maps
from ...common import app_handlers
from ..properties.bake_set import UvenBakeSet
from ...common.meshes import resolve_uv_layer, temporary_mesh
from ...common.mesh_arrays import corner_uvs, world_positions


# The preview is drawn at the low-poly's own depth, so a small bias toward the view keeps
# the low-poly's surface from showing through it, as a fraction of the clip-space depth.
DEPTH_BIAS = 5e-5

_VERTEX_SOURCE = """
void main()
{
    fragment_uv = uv;
    gl_Position = ModelViewProjectionMatrix * vec4(pos, 1.0);
    gl_Position.z -= depth_bias * gl_Position.w;
}
"""

# Blender encodes a custom shader's output to sRGB for display, on 4.5 and on 5.x. The map's values
# are decoded first, so the viewport shows the values the file stores, as an image viewer does.
_FRAGMENT_SOURCE = """
vec3 srgb_to_linear(vec3 color)
{
    vec3 low = color / 12.92;
    vec3 high = pow((color + 0.055) / 1.055, vec3(2.4));

    return mix(low, high, step(vec3(0.04045), color));
}

void main()
{
    frag_color = vec4(srgb_to_linear(texture(image, fragment_uv).rgb), 1.0);
}
"""


@dataclass
class _MapPreview:
    handle: Any = None
    batches: list[Any] = field(default_factory=list[Any])
    key: Any = None


_preview = _MapPreview()


def set_enabled(enabled: bool) -> None:
    if enabled and _preview.handle is None:
        _preview.handle = SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")
    elif not enabled and _preview.handle is not None:
        SpaceView3D.draw_handler_remove(_preview.handle, "WINDOW")
        _preview.handle = None

    invalidate()


# The key holds object names, so this clears what it cannot detect: an evaluated mesh that a
# modifier or a transform changed under the same name. Every other change rebuilds through the key.
def invalidate() -> None:
    _preview.batches.clear()
    _preview.key = None

    refresh()


def refresh() -> None:
    shared.redraw_areas("VIEW_3D")


def _settings() -> UvenBakeSet | None:
    uven = getattr(bpy.context.scene, "uven", None)

    return None if uven is None else cast(UvenBakeSet, uven.bake_set)


# Every map is data, and the texture is drawn as stored, as the Image Editor shows a Non-Color image.
def _draw() -> None:
    settings = _settings()

    if settings is None or not settings.show_map_preview:
        return

    image = bake_maps.find_map_image(settings, bake_maps.BY_IDENTIFIER[settings.preview_map])

    if image is None:
        return

    batches = _resolve_batches(settings)

    if not batches:
        return

    shader = _shader()
    shader.uniform_float("depth_bias", DEPTH_BIAS)
    shader.uniform_sampler("image", gpu.texture.from_image(image))

    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.face_culling_set("NONE")

    for batch in batches:
        batch.draw(shader)

    gpu.state.depth_test_set("NONE")


# `create_from_info` needs an active GPU context, so the shader is built on its first draw
# instead of at import. It holds no state, so one cached instance is used for every draw.
@cache
def _shader() -> GPUShader:
    # The stubs declare no arguments, but Blender requires the interface's name.
    interface = gpu.types.GPUStageInterfaceInfo("map_preview_interface")  # pyright: ignore[reportCallIssue]
    interface.smooth("VEC2", "fragment_uv")

    info = gpu.types.GPUShaderCreateInfo()
    info.push_constant("MAT4", "ModelViewProjectionMatrix")
    info.push_constant("FLOAT", "depth_bias")
    info.sampler(0, "FLOAT_2D", "image")
    info.vertex_in(0, "VEC3", "pos")
    info.vertex_in(1, "VEC2", "uv")
    info.vertex_out(interface)
    info.fragment_out(0, "VEC4", "frag_color")
    info.vertex_source(_VERTEX_SOURCE)
    info.fragment_source(_FRAGMENT_SOURCE)

    return gpu.shader.create_from_info(info)


def _resolve_batches(settings: UvenBakeSet) -> list[Any]:
    lows = preview_objects(settings)
    key = (settings.uv_map, tuple(low.name for low in lows))

    if _preview.key == key:
        return _preview.batches

    _preview.batches.clear()

    for low in lows:
        geometry = build_geometry(settings, low)

        if geometry is not None:
            positions, uvs = geometry
            _preview.batches.append(
                batch_for_shader(_shader(), "TRIS", {"pos": positions, "uv": uvs}),
            )

    _preview.key = key

    return _preview.batches


# The preview shows what the bake writes, so it covers the low-polys of the groups a bake would
# include. A hidden low-poly is left out, so that hiding one in the viewport also hides its preview.
def preview_objects(settings: UvenBakeSet) -> list[Object]:
    lows = [group.low for group in settings.groups if group.enabled and group.low is not None]

    return [low for low in dict.fromkeys(lows) if low.visible_get()]


# One position and one UV for each triangle corner, because a vertex on a UV seam has a different UV on each side.
def build_geometry(settings: UvenBakeSet, low: Object) -> tuple[Any, Any] | None:
    depsgraph = bpy.context.evaluated_depsgraph_get()

    with temporary_mesh(low, depsgraph) as mesh:
        uv_layer = resolve_uv_layer(mesh, settings.uv_map)

        if uv_layer is None or len(mesh.polygons) == 0:
            return None

        mesh.calc_loop_triangles()

        corners = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("loops", corners)

        vertices = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", vertices)

        positions = world_positions(mesh, low.matrix_world).reshape(-1, 3)
        uvs = corner_uvs(uv_layer).reshape(-1, 2)

        return positions[vertices[corners]].astype(np.float32), uvs[corners].astype(np.float32)


# The batches are only rebuilt on the next draw, and only if the preview is on, so this handler is cheap.
@bpy.app.handlers.persistent
def _depsgraph_handler(scene: Scene, depsgraph: Depsgraph) -> None:
    if _preview.handle is not None and shared.objects_changed(depsgraph, transforms=True):
        invalidate()


# Draw handlers do not survive a file load, so the preview is turned on again if the opened scene has it on.
@bpy.app.handlers.persistent
def _load_handler(path: str) -> None:
    settings = _settings()

    set_enabled(settings is not None and settings.show_map_preview)


def register() -> None:
    app_handlers.add(bpy.app.handlers.depsgraph_update_post, _depsgraph_handler)
    app_handlers.add(bpy.app.handlers.load_post, _load_handler)


def unregister() -> None:
    set_enabled(False)

    app_handlers.remove(bpy.app.handlers.load_post, _load_handler)
    app_handlers.remove(bpy.app.handlers.depsgraph_update_post, _depsgraph_handler)
