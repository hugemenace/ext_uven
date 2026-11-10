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


import os
import bpy

from typing import Any, Optional
from bpy.types import Image, Material, Node, NodeSocket, NodeTree

from . import bake_maps


# The Base Color that the ambient occlusion map darkens. It is a separate
# input, so it can be changed without unlinking the ambient occlusion.
BASE_GREY = (0.5, 0.5, 0.5, 1.0)

# The height map stores `height / extent * 0.5 + 0.5`, so zero height is mid-grey.
HEIGHT_MIDLEVEL = 0.5

# Where each column of nodes goes, from the image nodes on the left to the output on the right.
IMAGE_X = -1200.0
CONVERT_X = -800.0
NORMAL_X = -500.0
SHADER_X = -200.0
OUTPUT_X = 200.0
ROW_HEIGHT = 300.0


# Every baked map whose file exists is loaded, in the map table's order. A map that was baked
# but whose file has since been moved or deleted has no image to load, so it is left out.
def baked_images(settings: Any) -> dict[str, Image]:
    found: dict[str, Image] = {}

    for entry in bake_maps.maps_in_order(set(settings.baked_maps)):
        path = settings.resolve_output_path(entry.suffix)

        if os.path.isfile(path):
            found[entry.identifier] = bake_maps.load_map_image(path, entry)

    return found


# A new material is built from an empty tree, because Blender 4.5 creates a material
# without nodes and Blender 5.0 creates one with a Principled BSDF already linked.
def create_material(name: str, settings: Any, images: dict[str, Image]) -> Material:
    material = bpy.data.materials.new(name)

    if not material.use_nodes:
        material.use_nodes = True

    tree = material.node_tree
    assert tree is not None

    tree.nodes.clear()

    shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
    shader.location = (SHADER_X, 0.0)
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    output.location = (OUTPUT_X, 0.0)
    tree.links.new(shader.outputs["BSDF"], output.inputs["Surface"])

    uv_output = _uv_output(tree, settings.uv_map, len(images))
    nodes: dict[str, Node] = {}

    for row, (identifier, image) in enumerate(images.items()):
        node = tree.nodes.new("ShaderNodeTexImage")
        node.location = (IMAGE_X, -row * ROW_HEIGHT)
        node.label = bake_maps.BY_IDENTIFIER[identifier].label
        setattr(node, "image", image)

        if uv_output is not None:
            tree.links.new(uv_output, node.inputs["Vector"])

        nodes[identifier] = node

    if "AMBIENT_OCCLUSION" in nodes:
        _link_occlusion(tree, nodes["AMBIENT_OCCLUSION"], shader)

    normal = _normal_output(tree, nodes, settings)

    if normal is not None:
        tree.links.new(normal, shader.inputs["Normal"])

    if "HEIGHT" in nodes:
        _link_height(tree, nodes["HEIGHT"], output, settings.last_height_extent)

    return material


# Every image node reads the bake's UV map. If the bake set leaves it empty, each low-poly bakes into its active
# UV map, which is also what an Image Texture node reads with nothing linked, so no UV Map node is needed.
def _uv_output(tree: NodeTree, uv_map: str, image_count: int) -> Optional[NodeSocket]:
    if not uv_map or image_count == 0:
        return None

    node = tree.nodes.new("ShaderNodeUVMap")
    node.location = (IMAGE_X - 300.0, 0.0)
    setattr(node, "uv_map", uv_map)

    return node.outputs["UV"]


def _link_occlusion(tree: NodeTree, image: Node, shader: Node) -> None:
    mix = tree.nodes.new("ShaderNodeMix")
    mix.location = (CONVERT_X, image.location.y)
    setattr(mix, "data_type", "RGBA")
    setattr(mix, "blend_type", "MULTIPLY")
    mix.label = "Ambient Occlusion"

    _input(mix, "Factor", "VALUE").default_value = 1.0
    _input(mix, "A", "RGBA").default_value = BASE_GREY
    tree.links.new(image.outputs["Color"], _input(mix, "B", "RGBA"))
    tree.links.new(_socket(mix.outputs, "Result", "RGBA"), shader.inputs["Base Color"])


# The tangent space map is used if it was baked, because it follows the surface when the
# low-poly is deformed. The object space map is used otherwise, in the space it was baked in.
def _normal_output(tree: NodeTree, nodes: dict[str, Node], settings: Any) -> Optional[NodeSocket]:
    if not {"NORMAL", "NORMAL_OBJECT"} & nodes.keys():
        return None

    normal_map = tree.nodes.new("ShaderNodeNormalMap")

    if "NORMAL" in nodes:
        image = nodes["NORMAL"]
        setattr(normal_map, "space", "TANGENT")
        setattr(normal_map, "uv_map", settings.uv_map)
        colour = _opengl_colour(tree, image, settings.resolve_flips())
    else:
        image = nodes["NORMAL_OBJECT"]
        setattr(normal_map, "space", "OBJECT" if settings.normal_space == "OBJECT" else "WORLD")
        colour = image.outputs["Color"]

    # The bake measures normals against the low-poly before any displacement. Blender 5.1 added `base`,
    # which defaults to the displaced surface, so it is set to the original surface to match the bake.
    if hasattr(normal_map, "base"):
        setattr(normal_map, "base", "ORIGINAL")

    normal_map.location = (NORMAL_X, image.location.y)
    tree.links.new(colour, normal_map.inputs["Color"])

    return normal_map.outputs["Normal"]


# Blender reads tangent space normal maps in the OpenGL convention. A flipped channel was written as one minus its
# OpenGL value, so it is inverted again here. A map baked for OpenGL is linked straight to the Normal Map node.
def _opengl_colour(tree: NodeTree, image: Node, flips: tuple[bool, bool, bool]) -> NodeSocket:
    if not any(flips):
        return image.outputs["Color"]

    separate = tree.nodes.new("ShaderNodeSeparateColor")
    separate.location = (CONVERT_X, image.location.y)
    combine = tree.nodes.new("ShaderNodeCombineColor")
    combine.location = (CONVERT_X + 150.0, image.location.y)
    tree.links.new(image.outputs["Color"], separate.inputs["Color"])

    for index, flipped in enumerate(flips):
        channel = separate.outputs[index]

        if flipped:
            invert = tree.nodes.new("ShaderNodeMath")
            invert.location = (CONVERT_X + 75.0, image.location.y - 150.0 - index * 40.0)
            invert.hide = True
            setattr(invert, "operation", "SUBTRACT")
            setattr(invert.inputs[0], "default_value", 1.0)
            tree.links.new(channel, invert.inputs[1])
            channel = invert.outputs["Value"]

        tree.links.new(channel, combine.inputs[index])

    return combine.outputs["Color"]


# The Displacement node computes `(height - midlevel) * scale`, so a scale of twice the extent gives back the
# distance the bake measured. The extent is the last bake's, because a fitted range is only recorded there.
def _link_height(tree: NodeTree, image: Node, output: Node, extent: float) -> None:
    displacement = tree.nodes.new("ShaderNodeDisplacement")
    displacement.location = (CONVERT_X, image.location.y)

    setattr(displacement.inputs["Midlevel"], "default_value", HEIGHT_MIDLEVEL)
    setattr(displacement.inputs["Scale"], "default_value", 2.0 * extent)
    tree.links.new(image.outputs["Color"], displacement.inputs["Height"])
    tree.links.new(displacement.outputs["Displacement"], output.inputs["Displacement"])


# The Mix node has an A and a B input for each data type, under the same names, so the socket is found by its type.
def _input(node: Node, name: str, kind: str) -> Any:
    return _socket(node.inputs, name, kind)


def _socket(sockets: Any, name: str, kind: str) -> Any:
    return next(socket for socket in sockets if socket.name == name and socket.type == kind)
