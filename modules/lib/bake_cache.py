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

from bpy.types import Depsgraph, Object, Scene

from .. import native
from ...common import app_handlers


def clear() -> int:
    if not native.NATIVE_AVAILABLE:
        return 0

    return native.clear_bvh_cache()


# The structures held and their bytes on the GPU, or `None` while a bake holds the cache.
def usage() -> tuple[int, int] | None:
    if not native.NATIVE_AVAILABLE:
        return 0, 0

    return native.bvh_cache_usage()


# If a mesh changes, its structure gets a new key, and the old structure stays in the cache. So the
# cache is cleared if an object's geometry or transform changes, to free the structures that no longer
# match a mesh. The whole cache is cleared, because finding the structures for one object would mean
# reading the bake sets on every depsgraph update. The next bake rebuilds the structures of the meshes
# that did not change. A shading change does not clear it, because it changes no structure, and loading
# a bake's maps back sends one to every object whose material uses them, which would clear every bake.
@bpy.app.handlers.persistent
def _depsgraph_handler(scene: Scene, depsgraph: Depsgraph) -> None:
    for update in depsgraph.updates:
        if isinstance(update.id, Object) and (update.is_updated_geometry or update.is_updated_transform):
            clear()

            return


# The structures in the cache are for the meshes of the file that was open before.
@bpy.app.handlers.persistent
def _load_handler(path: str) -> None:
    clear()


def register() -> None:
    app_handlers.add(bpy.app.handlers.depsgraph_update_post, _depsgraph_handler)
    app_handlers.add(bpy.app.handlers.load_post, _load_handler)


def unregister() -> None:
    clear()

    app_handlers.remove(bpy.app.handlers.depsgraph_update_post, _depsgraph_handler)
    app_handlers.remove(bpy.app.handlers.load_post, _load_handler)
