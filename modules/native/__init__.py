# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


from pathlib import Path
from typing import TYPE_CHECKING

from ...common.native import load_into, binary_path


# `register()` adds the native module's exports to this module's globals.
# These declarations give them types and have no runtime definition.
if TYPE_CHECKING:
    from typing import Optional

    def version() -> str: ...

    # Why this machine cannot bake, or `None` if it can. The survey runs once and
    # is cached, so a poll can call this at redraw rate. It creates no device.
    def gpu_problem() -> Optional[str]: ...

    def gpu_compute_problem() -> Optional[str]: ...

ORDER = -90

NATIVE_AVAILABLE: bool = False


def native_path() -> Path:
    return binary_path(Path(__file__).parent)


def register() -> None:
    global NATIVE_AVAILABLE

    # Other groups import `NATIVE_AVAILABLE` by name, so it keeps a constant's name although registration sets it.
    NATIVE_AVAILABLE = load_into(globals())  # pyright: ignore[reportConstantRedefinition]
