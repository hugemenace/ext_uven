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


from typing import Any, NamedTuple

from .bake_maps import BY_IDENTIFIER as MAPS_BY_IDENTIFIER
from .shader_bake import CHANNELS, BY_IDENTIFIER as SOCKETS_BY_IDENTIFIER


SOURCE_ITEMS: list[tuple[str, str, str]] = [
    ("NONE", "None", "Leave this channel empty. With no alpha, the PNG has no alpha channel"),
    ("SOCKET", "Shader Socket", "An input of the material's Principled BSDF"),
    ("MAP", "Baked Map", "A map from the Map Baker's last bake"),
    ("IMAGE", "Image", "An image, such as a map baked in another file"),
    ("CONSTANT", "Constant", "One value across the whole channel"),
]

SWIZZLE_ITEMS: list[tuple[str, str, str]] = [
    ("R", "Red", "Read the source's red channel"),
    ("G", "Green", "Read the source's green channel"),
    ("B", "Blue", "Read the source's blue channel"),
    ("A", "Alpha", "Read the source's alpha channel"),
    ("LUMINANCE", "Luminance", "Convert the source's color to grayscale"),
]

# At eight bits, a smooth gradient bands, so the encoder dithers its rounding against
# a blue noise mask. Sixteen bits do not band, so the setting has no effect there.
#
# A normal map has its own mode because a normal is not a colour. Its blue channel is
# rebuilt from the other two, so it is not dithered. Its red and green feed a specular
# highlight that magnifies any noise, so they are dithered at half the amplitude.
DITHER_ITEMS: list[tuple[str, str, str]] = [
    ("NONE", "Off", "No dithering. Smooth gradients may band"),
    ("STANDARD", "On", "Dither the red, green and blue channels"),
    ("NORMAL_MAP", "Normal Map", "Dither red and green at half strength. Best for normal maps"),
]

# A single-select enum, because one channel reads one socket.
# `bake_maps.SINGLE_MAP_ITEMS` is the matching enum for maps.
SOCKET_ITEMS: list[tuple[str, str, str]] = [
    (channel.identifier, channel.label, channel.description) for channel in CHANNELS
]

# These match the constants that the native module exports. The enum strings
# are the UI's values and the integers are the values passed to Rust.
SOURCE_VALUES: dict[str, int] = {"NONE": 0, "CONSTANT": 1, "SOCKET": 2, "MAP": 2, "IMAGE": 2}
SWIZZLE_VALUES: dict[str, int] = {"R": 0, "G": 1, "B": 2, "A": 3, "LUMINANCE": 4}
DITHER_VALUES: dict[str, int] = {"NONE": 0, "STANDARD": 1, "NORMAL_MAP": 2}

CHANNEL_NAMES: tuple[str, ...] = ("r", "g", "b", "a")


class ChannelPreset(NamedTuple):
    source: str
    socket: str = "BASE_COLOR"
    map: str = "AMBIENT_OCCLUSION"
    swizzle: str = "R"


class OutputPreset(NamedTuple):
    name: str
    bit_depth: str
    channels: tuple[ChannelPreset, ChannelPreset, ChannelPreset, ChannelPreset]
    dither: str = "STANDARD"


def _socket(identifier: str, swizzle: str) -> ChannelPreset:
    return ChannelPreset("SOCKET", socket=identifier, swizzle=swizzle)


# `mixmap` is Godot's ORM layout, which matches glTF 2.0's `metallicRoughnessTexture`: red
# is ambient occlusion, green is roughness and blue is metallic. Its red is a raytraced
# map and its green and blue are shader sockets, so a channel's source can be either kind.
#
# Only the normal is 16-bit, because 8-bit banding shows on soft curvature, and the other outputs do not
# have the range to show it. The normal's dither mode is set anyway, for an output changed to eight bits.
DEFAULT_OUTPUTS: tuple[OutputPreset, ...] = (
    OutputPreset(
        "albedo",
        "8",
        (
            _socket("BASE_COLOR", "R"),
            _socket("BASE_COLOR", "G"),
            _socket("BASE_COLOR", "B"),
            ChannelPreset("NONE"),
        ),
    ),
    OutputPreset(
        "normal",
        "16",
        (
            _socket("NORMAL", "R"),
            _socket("NORMAL", "G"),
            _socket("NORMAL", "B"),
            ChannelPreset("NONE"),
        ),
        dither="NORMAL_MAP",
    ),
    OutputPreset(
        "mixmap",
        "8",
        (
            ChannelPreset("MAP", map="AMBIENT_OCCLUSION", swizzle="LUMINANCE"),
            _socket("ROUGHNESS", "LUMINANCE"),
            _socket("METALLIC", "LUMINANCE"),
            ChannelPreset("NONE"),
        ),
    ),
)

DEFAULT_BY_NAME: dict[str, OutputPreset] = {preset.name: preset for preset in DEFAULT_OUTPUTS}


def channels_of(output: Any) -> list[Any]:
    return [getattr(output, name) for name in CHANNEL_NAMES]


def enabled_outputs(outputs: Any) -> list[Any]:
    return [output for output in outputs if output.enabled]


def socket_key(identifier: str) -> str:
    return f"socket:{identifier}"


# The three buffer sources share one dictionary in Rust, so the prefix keeps
# a socket called `NORMAL` apart from a raytraced map called `NORMAL`.
def source_key(channel: Any) -> str:
    if channel.source == "SOCKET":
        return socket_key(channel.socket)

    if channel.source == "MAP":
        return f"map:{channel.map}"

    if channel.source == "IMAGE":
        return f"image:{channel.image.name}" if channel.image is not None else ""

    return ""


# Cycles bakes only the sockets that an enabled output uses. So there is no separate
# list of channels to keep in step, and a socket cannot be baked without being packed.
def required_sockets(outputs: Any) -> list[Any]:
    wanted = {
        channel.socket
        for output in enabled_outputs(outputs)
        for channel in channels_of(output)
        if channel.source == "SOCKET"
    }

    return [channel for channel in CHANNELS if channel.identifier in wanted]


def required_sheets(outputs: Any) -> list[Any]:
    seen: dict[str, Any] = {}

    for output in enabled_outputs(outputs):
        for channel in channels_of(output):
            if channel.source not in ("MAP", "IMAGE"):
                continue

            key = source_key(channel)

            if key and key not in seen:
                seen[key] = channel

    return list(seen.values())


# An output's colour space comes from its sources: every channel of `mixmap` is Non-Color, and every
# channel of `albedo` is sRGB. This returns whether the output is sRGB, and whether its sources disagree.
def output_space(output: Any) -> tuple[bool, bool]:
    spaces = (_channel_space(channel) for channel in channels_of(output))
    opinions = {space for space in spaces if space is not None}

    return (True in opinions, len(opinions) > 1)


def _channel_space(channel: Any) -> bool | None:
    if channel.source == "SOCKET":
        entry = SOCKETS_BY_IDENTIFIER.get(channel.socket)

        return None if entry is None else entry.srgb

    if channel.source == "MAP":
        entry = MAPS_BY_IDENTIFIER.get(channel.map)

        return None if entry is None else entry.srgb

    if channel.source == "IMAGE" and channel.image is not None:
        return channel.image.colorspace_settings.name == "sRGB"

    return None


# The only source that holds vectors in tangent space and not colours. So it is the only one whose seam fill
# transforms the values instead of copying them, and the only one the normal convention flips apply to.
NORMAL_KEY: str = socket_key("NORMAL")


def rebases_seams(output: Any) -> bool:
    return any(source_key(channel) == NORMAL_KEY for channel in channels_of(output))


def apply_preset(output: Any, preset: OutputPreset) -> None:
    output.name = preset.name
    output.bit_depth = preset.bit_depth
    output.dither = preset.dither

    for name, channel_preset in zip(CHANNEL_NAMES, preset.channels, strict=True):
        channel = getattr(output, name)
        channel.source = channel_preset.source
        channel.socket = channel_preset.socket
        channel.map = channel_preset.map
        channel.swizzle = channel_preset.swizzle
