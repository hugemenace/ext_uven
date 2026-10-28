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

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, NamedTuple, Optional, cast
from bpy.types import Context, Image, Material, Object, ShaderNode, ShaderNodeTree


# Rust cannot evaluate a material graph, so Cycles shades each PBR channel, and UVen's own coverage, resolve,
# dilation and encoding run on the result. `socket` is the Principled input the channel reads. Its link is moved
# to an Emission shader and baked as EMIT, which ignores lighting, so one sample with no bounces is enough.
#
# The shader normal is the exception. It must combine the material's normal and bump nodes
# with the geometry, which EMIT cannot do, so it uses Blender's NORMAL pass and has no socket.
class Channel(NamedTuple):
    identifier: str
    label: str
    description: str
    socket: str
    pass_type: str
    # `srgb` is part of the channel's definition, not a setting. Base colour is the only sRGB channel.
    # The output decides what a file is written as, so this is only one of the inputs to that choice.
    srgb: bool


CHANNELS: tuple[Channel, ...] = (
    Channel(
        "BASE_COLOR",
        "Base Color",
        "Surface color, without lighting",
        "Base Color",
        "EMIT",
        srgb=True,
    ),
    Channel(
        "METALLIC",
        "Metallic",
        "Metalness mask",
        "Metallic",
        "EMIT",
        srgb=False,
    ),
    Channel(
        "ROUGHNESS",
        "Roughness",
        "Roughness mask",
        "Roughness",
        "EMIT",
        srgb=False,
    ),
    Channel(
        "EMISSION",
        "Emission",
        "Emission Strength as a mask. Black where the material does not emit",
        "Emission Strength",
        "EMIT",
        srgb=False,
    ),
    Channel(
        "NORMAL",
        "Normal",
        "Tangent space normal, including the material's normal and bump nodes",
        "",
        "NORMAL",
        srgb=False,
    ),
)

BY_IDENTIFIER: dict[str, Channel] = {channel.identifier: channel for channel in CHANNELS}

# If the bake runs through a display transform, the transform is
# baked into the texture, and the texture comes out washed out.
VIEW_TRANSFORM = "Standard"


class ChannelError(Exception):
    pass


# If a graph has exactly one Principled BSDF, that node is used however it
# is wired. Several are ambiguous, so they are an error and not a guess.
def principled_node(material: Material) -> Any:
    tree = cast(ShaderNodeTree, material.node_tree)
    output = _output_node(tree)

    if output is None:
        raise ChannelError(f"{material.name} has no Material Output")

    surface = output.inputs.get("Surface")

    if surface is None or not surface.is_linked:
        raise ChannelError(f"{material.name} has nothing connected to its Material Output")

    found = [node for node in tree.nodes if node.type == "BSDF_PRINCIPLED"]

    if not found:
        raise ChannelError(f"{material.name} has no Principled BSDF to read from")

    if len(found) > 1:
        raise ChannelError(f"{material.name} has {len(found)} Principled BSDFs. Use only one")

    return found[0]


# Blender renamed many Principled sockets during 4.x. Baking the wrong socket without a
# warning is worse than not baking, so a missing socket is an error that names the channel.
def channel_socket(material: Material, channel: Channel) -> Any:
    node = principled_node(material)
    socket = node.inputs.get(channel.socket)

    if socket is None:
        raise ChannelError(f"{material.name} has no '{channel.socket}' input for the {channel.label} channel")

    return socket


# The value a socket has when nothing is plugged into it, copied to red, green and
# blue. A float socket gives one value, so the scalar channels come back grey.
def socket_constant(socket: Any) -> tuple[float, float, float]:
    value = socket.default_value

    try:
        return (float(value[0]), float(value[1]), float(value[2]))
    except TypeError:
        scalar = float(value)

        return (scalar, scalar, scalar)


# The constant that every material on the object agrees on, or `None` if they differ and Cycles
# has to run. This only saves time, since the Cycles path also handles constants correctly.
def uniform_constant(obj: Object, channel: Channel) -> Optional[tuple[float, float, float]]:
    if channel.pass_type != "EMIT":
        return None

    constants = set()

    for material in bakeable_materials(obj):
        socket = channel_socket(material, channel)

        if socket.is_linked:
            return None

        constants.add(socket_constant(socket))

    if len(constants) != 1:
        return None

    return constants.pop()


def bakeable_materials(obj: Object) -> list[Material]:
    materials = []

    for slot in obj.material_slots:
        material = slot.material

        if material is not None and material.use_nodes and material not in materials:
            materials.append(material)

    return materials


# Every material on the object bakes into the same image, and each one is changed
# in the same way. The changes are made to copies, so the user's graph is never
# edited, and a cancel or a crash during the bake cannot leave a broken material.
@contextmanager
def prepared_materials(obj: Object, channel: Channel, image: Image) -> Generator[int, None, None]:
    slots = [slot.material for slot in obj.material_slots]
    copies: list[Material] = []

    try:
        for index, material in enumerate(slots):
            if material is None or not material.use_nodes:
                continue

            copy = material.copy()
            copies.append(copy)
            obj.material_slots[index].material = copy

            _target_node(copy, image)

            if channel.pass_type == "EMIT":
                _route_to_emission(copy, channel)

        yield len(copies)
    finally:
        for index, material in enumerate(slots):
            obj.material_slots[index].material = material

        for copy in copies:
            bpy.data.materials.remove(copy)


# Cycles bakes into each material's active image texture node, so this node decides where
# the result goes. Nothing else in the copy uses the node, so it is added unconnected.
def _target_node(material: Material, image: Image) -> None:
    tree = cast(ShaderNodeTree, material.node_tree)
    node = tree.nodes.new("ShaderNodeTexImage")

    cast(Any, node).image = image
    tree.nodes.active = node
    node.select = True


# The link into the socket is moved to an Emission shader and baked as EMIT, so the value reaches the image unlit. This
# works for anything behind the link, such as a node group, a texture or a mask network, because only the link is moved.
def _route_to_emission(material: Material, channel: Channel) -> None:
    tree = cast(ShaderNodeTree, material.node_tree)
    output = _output_node(tree)
    socket = channel_socket(material, channel)

    emission = tree.nodes.new("ShaderNodeEmission")
    cast(Any, emission.inputs["Strength"]).default_value = 1.0

    if socket.is_linked:
        # A float output is converted to grey when linked to a colour input, so the scalar channels come back grey.
        tree.links.new(socket.links[0].from_socket, emission.inputs["Color"])
    else:
        red, green, blue = socket_constant(socket)
        cast(Any, emission.inputs["Color"]).default_value = (red, green, blue, 1.0)

    assert output is not None

    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])


# Every Cycles setting the bake changes is restored afterwards, so a cancelled bake does not leave the
# scene changed. Only baking reads these settings, so changing them does not affect how the user renders.
@contextmanager
def bake_scene(context: Context, samples: int) -> Generator[None, None, None]:
    scene = context.scene
    assert scene is not None

    bake = scene.render.bake
    view = scene.view_settings
    assert view is not None

    cycles = cast(Any, getattr(scene, "cycles", None))

    saved: dict[str, Any] = {
        "engine": scene.render.engine,
        "view_transform": view.view_transform,
        "look": view.look,
        "margin": bake.margin,
        "use_clear": bake.use_clear,
        "target": bake.target,
        "use_selected_to_active": bake.use_selected_to_active,
        "normal_space": bake.normal_space,
        "normal_r": bake.normal_r,
        "normal_g": bake.normal_g,
        "normal_b": bake.normal_b,
        "samples": None if cycles is None else cycles.samples,
    }

    try:
        # The stubs type each of these as one literal. Their values come from
        # the registered render engines and from the colour management config.
        scene.render.engine = "CYCLES"  # pyright: ignore[reportAttributeAccessIssue]
        view.view_transform = VIEW_TRANSFORM  # pyright: ignore[reportAttributeAccessIssue]
        view.look = "None"  # pyright: ignore[reportAttributeAccessIssue]

        # UVen dilates the result itself, and Blender's margin would
        # write over the border texels that UVen's dilation reads.
        bake.margin = 0
        bake.use_clear = False
        bake.target = "IMAGE_TEXTURES"
        bake.use_selected_to_active = False

        # The NORMAL pass must come out of Cycles in a known convention. UVen applies
        # its own convention when it encodes the result, not through these swizzles.
        bake.normal_space = "TANGENT"
        bake.normal_r = "POS_X"
        bake.normal_g = "POS_Y"
        bake.normal_b = "POS_Z"

        if cycles is not None:
            cycles.samples = samples

        yield
    finally:
        scene.render.engine = saved["engine"]
        view.view_transform = saved["view_transform"]
        view.look = saved["look"]
        bake.margin = saved["margin"]
        bake.use_clear = saved["use_clear"]
        bake.target = saved["target"]
        bake.use_selected_to_active = saved["use_selected_to_active"]
        bake.normal_space = saved["normal_space"]
        bake.normal_r = saved["normal_r"]
        bake.normal_g = saved["normal_g"]
        bake.normal_b = saved["normal_b"]

        if cycles is not None and saved["samples"] is not None:
            cycles.samples = saved["samples"]


# A float buffer, because a shaded value is linear and unbounded, and
# quantising it to bytes here would lose its range before the resolve reads it.
def target_image(width: int, height: int) -> Image:
    image = bpy.data.images.new(
        "UVen Shade Target",
        width,
        height,
        alpha=True,
        float_buffer=True,
        is_data=True,
    )

    return image


# The stubs leave out `None`, which `get_output_node` returns if the tree has no Material Output.
def _output_node(tree: ShaderNodeTree) -> Optional[ShaderNode]:
    return tree.get_output_node("CYCLES")
