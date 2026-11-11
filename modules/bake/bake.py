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

from typing import Any, Optional, cast
from bpy.types import Context, Event, Image, Operator

from ... import HOST
from .. import native
from ..lib import bake_cache
from ...common.host import log
from ..lib.polling import BAKE
from ..lib.id_masks import Legend
from ...common import images, profiling
from ...common.errors import report_error
from ...common.files import prepare_directory
from ..lib.mesh_data import marshal_bake_mesh
from ...common.polling import poll_with_message
from ..properties.accessors import get_bake_set
from ...common.preferences import get_preferences
from ..core.operator_base import UvenOperatorBase
from ..preferences.preferences import UvenPreferences
from ...common.operators import ModalProgress, OperatorResult
from ..lib import bake_maps, bake_profile, id_masks, paint_maps
from ..properties.bake_set import HIT_POLICY_VALUES, UvenBakeSet
from ...common.mesh_arrays import attribute_is_readable, corner_uvs
from ...common.meshes import resolve_uv_layer, temporary_mesh, untriangulated_names
from ..lib.bake_maps import AXIS_VALUES, ID_SOURCE_VALUES, SPACE_VALUES, EXPOSURE_MODE_VALUES, BakeMap


ERROR_MESSAGES: dict[str, str] = {
    "cancelled": "Bake cancelled",
    "no_triangles": "A low-poly or high-poly has no faces",
    "no_uvs": "A low-poly has no UV map to bake into",
    "no_tangents": "Could not read the low-poly's tangents. Check its UV map",
    "no_maps": "No maps are selected",
    "write_failed": "Could not save the images to the output folder",
    "out_of_memory": (
        "The GPU ran out of memory. Lower the anti-aliasing, isolate groups that bake occlusion or thickness, "
        "or close other programs using the GPU. The console names what did not fit"
    ),
}

LISTED_NAMES = 4


# The count is padded with zeros to the width of the total, so the status text keeps its length as the count rises.
def _count(done: int, total: int) -> str:
    return f"{done:0{len(str(total))}} of {total}"


class OBJECT_OT_uven_bake(ModalProgress, UvenOperatorBase):
    bl_idname = "object.uven_bake"
    bl_label = "Bake Maps"
    bl_description = "Bake the selected maps from each group's high-poly onto its low-poly"

    _job: Any = None
    _maps: list[BakeMap] = []
    _group_names: list[str] = []
    _legends: dict[str, Legend] = {}
    _profile: Any = None

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *BAKE)

    def invoke(self, context: Context, event: Event) -> OperatorResult:
        try:
            if not self._prepare(context):
                self._cleanup(context)

                return {"CANCELLED"}

            self._job.start()

            self.begin_progress(context)

            return {"RUNNING_MODAL"}
        except Exception as error:
            self._cleanup(context)
            report_error(context, HOST, error)

            return {"CANCELLED"}

    def modal(self, context: Context, event: Event) -> OperatorResult:
        if event.type == "ESC" and event.value == "PRESS":
            self._job.cancel()

            return {"RUNNING_MODAL"}

        if event.type != "TIMER":
            return {"RUNNING_MODAL"}

        self._report_progress(context)

        if not self._job.is_finished():
            return {"RUNNING_MODAL"}

        try:
            return self._apply(context, self._job.take_result())
        except Exception as error:
            report_error(context, HOST, error)

            return {"CANCELLED"}
        finally:
            self._finish(context)

    # Scripts and the redo panel call `execute`, so the bake runs synchronously.
    # `take_result` releases the GIL while it waits for the bake thread.
    def execute(self, context: Context) -> OperatorResult:
        try:
            if not self._prepare(context):
                return {"CANCELLED"}

            self._job.start()

            return self._apply(context, self._job.take_result())
        except Exception as error:
            report_error(context, HOST, error)

            return {"CANCELLED"}
        finally:
            self._finish(context)

    def _prepare(self, context: Context) -> bool:
        settings = get_bake_set(context.scene)
        depsgraph = context.evaluated_depsgraph_get()

        # The profile starts before anything is resolved, so the report's
        # wall time covers the whole operator and not only the trace.
        self._profile = profiling.Profile()

        preferences = get_preferences(UvenPreferences)

        pairs, warnings = settings.resolve_pairs()

        for warning in warnings:
            self.report({"WARNING"}, warning)

        if not pairs:
            return False

        self._maps = bake_maps.maps_in_order(set(settings.maps))

        if not self._maps:
            self.report({"ERROR"}, ERROR_MESSAGES["no_maps"])

            return False

        problem = prepare_directory(settings.output_directory or "//")

        if problem is not None:
            self.report({"ERROR"}, problem)

            return False

        missing = untriangulated_names([low for _, low, _ in pairs], depsgraph)

        if missing:
            self.report({"ERROR"}, f"{_list_names(missing)} must be triangulated. Add a Triangulate modifier to fix it")

            return False

        # Every low-poly in the set must share one object space, so their transforms
        # must match. This is only checked if a map is written in object space.
        if bake_maps.writes_object_space(settings, {entry.identifier for entry in self._maps}):
            conflicting = bake_maps.conflicting_transforms([low for _, low, _ in pairs])

            if conflicting:
                names = _list_names(conflicting)
                self.report(
                    {"ERROR"},
                    f"Object space maps require matching transforms on {names}. Apply all transforms to fix it",
                )

                return False

        # The transfer map reads the attribute from the high-poly at each
        # hit. The attribute is only marshalled if the transfer map is baked.
        transfer = settings.transfer_attribute if any(entry.identifier == "TRANSFER" for entry in self._maps) else ""
        # The low-polys are in the material table too, although only a high-poly's
        # material colours a texel. The `MATCH_ID` hit policy compares the low-poly's
        # material with the high-poly's, so both are numbered from one table.
        with self._profile.phase("material_table"):
            colours, remaps, names = bake_maps.material_table([obj for _, low, highs in pairs for obj in (low, *highs)])

        set_highs = [high for _, _, highs in pairs for high in highs]
        self._legends = {
            "MATERIAL_ID": id_masks.material_legend(set_highs, names, colours, remaps, settings.id_source),
            "OBJECT_ID": id_masks.object_legend(set_highs),
        }

        groups = []
        self._group_names = [group.name for group, _, _ in pairs]

        for index, (group, low_object, high_objects) in enumerate(pairs):
            with temporary_mesh(low_object, depsgraph, self._profile.phase("evaluate.low")) as mesh:
                uv_layer = resolve_uv_layer(mesh, settings.uv_map)

                if uv_layer is None:
                    self.report({"ERROR"}, f"{low_object.name} has no UV map to bake into")

                    return False

                with self._profile.phase("marshal.low"):
                    low = marshal_bake_mesh(
                        mesh,
                        low_object.matrix_world,
                        uv_layer,
                        material_remap=remaps[low_object.name],
                    )

                # The paint maps cover the whole set, and `paint_skew.stamp_layout` stamps
                # them with the first group's UV layout. So only that layout is checked.
                if index == 0:
                    self._check_paint_maps(settings, corner_uvs(uv_layer))

            highs = []

            for high_object in high_objects:
                with temporary_mesh(high_object, depsgraph, self._profile.phase("evaluate.high")) as mesh:
                    readable = transfer and attribute_is_readable(mesh, transfer)

                    if transfer and not readable:
                        self.report({"WARNING"}, f"{high_object.name} has no usable '{transfer}' attribute")

                    with self._profile.phase("marshal.high"):
                        highs.append(
                            marshal_bake_mesh(
                                mesh,
                                high_object.matrix_world,
                                attribute=transfer if readable else "",
                                material_remap=remaps[high_object.name],
                            )
                        )

            groups.append(
                native.BakeGroup(
                    low,
                    highs,
                    cage_minimum=group.cage_minimum,
                    cage_maximum=group.cage_maximum,
                    cage_inward=group.cage_inward,
                    bevel_radius=group.bevel_radius,
                    bevel_samples=group.bevel_samples,
                    bevel_convex_only=group.bevel_convex_only,
                    isolate=group.isolate,
                )
            )

        occluders = self._marshal_occluders(settings, pairs, depsgraph)

        paths = [settings.resolve_output_path(entry.suffix) for entry in self._maps]

        flip_x, flip_y, flip_z = settings.resolve_flips()
        points, directions = bake_maps.object_transforms(pairs[0][1])

        with self._profile.phase("marshal.paint_maps"):
            cage_map, cage_map_size = self._paint_map(settings.resolve_cage_map())
            skew_map, skew_map_size = self._paint_map(settings.resolve_skew_map())

        resolution_x, resolution_y = settings.resolve_resolution()

        self._job = native.BakeJob(
            groups,
            native.BakeSettings(
                resolution_x=resolution_x,
                resolution_y=resolution_y,
                maps=[entry.native_id for entry in self._maps],
                map_paths=paths,
                ssaa=int(settings.ssaa),
                cage_map=cage_map,
                cage_map_size=cage_map_size,
                occluders=occluders,
                average_sources=settings.average_sources,
                skew_map=skew_map,
                skew_map_size=skew_map_size,
                hit_policy=HIT_POLICY_VALUES[settings.hit_policy],
                max_hit_angle=settings.max_hit_angle,
                cull_backfaces=settings.cull_backfaces,
                max_ray_distance=settings.max_ray_distance,
                flip_x=flip_x,
                flip_y=flip_y,
                flip_z=flip_z,
                axis=AXIS_VALUES[settings.axis],
                normal_space=SPACE_VALUES[settings.normal_space],
                position_space=SPACE_VALUES[settings.position_space],
                height_extent=settings.resolve_height_extent(),
                wireframe_thickness=settings.wireframe_thickness,
                curvature_scale=settings.resolve_curvature_scale(),
                position_scale=settings.resolve_position_scale(),
                derivative_scale=settings.derivative_scale,
                id_source=ID_SOURCE_VALUES[settings.id_source],
                material_colours=colours,
                object_from_world=points,
                object_normals_from_world=directions,
                bent_tangent_space=settings.bent_space == "TANGENT",
                bent_hemisphere=settings.bent_hemisphere,
                occlusion_rays=settings.occlusion_rays,
                occlusion_distance=settings.occlusion_distance,
                occlusion_cone=settings.occlusion_cone,
                occlusion_bias=settings.occlusion_bias,
                occlusion_cull_backfaces=settings.occlusion_cull_backfaces,
                thickness_distance=settings.thickness_distance,
                exposure_mode=EXPOSURE_MODE_VALUES[settings.exposure_mode],
                exposure_falloff=settings.exposure_falloff,
                exposure_spread=settings.exposure_spread,
                seam_dilation=settings.seam_dilation,
                smooth_dilation=settings.smooth_dilation,
                bit_depth=int(settings.bit_depth),
                thread_count=preferences.thread_count,
            ),
        )

        return True

    # The gathers only test whether an occluder blocks a ray, so occluders are marshalled
    # without a UV layer, an attribute or a material remap. A mesh that is already in the
    # set is skipped, because a second copy of its triangles blocks the same rays.
    def _marshal_occluders(self, settings: UvenBakeSet, pairs: Any, depsgraph: Any) -> list[Any]:
        if settings.occluders is None:
            return []

        baked = {obj.name for _, low, highs in pairs for obj in (low, *highs)}
        occluders = []

        for obj in settings.occluders.all_objects:
            if obj.type != "MESH" or obj.name in baked:
                continue

            with temporary_mesh(obj, depsgraph, self._profile.phase("evaluate.occluder")) as mesh:
                with self._profile.phase("marshal.occluder"):
                    occluders.append(marshal_bake_mesh(mesh, obj.matrix_world))

        return occluders

    # The bake samples a paint map bilinearly at the map's own resolution,
    # so the map is sent as a single-channel buffer and is never resized.
    def _paint_map(self, image: Optional[Image]) -> tuple[Optional[Any], tuple[int, int]]:
        if image is None:
            return None, (0, 0)

        # Unsaved strokes are in the image's buffer but not in the blend file. `keep_image` stores them,
        # so the strokes this bake uses are not lost when the file is reopened. This is only done for an
        # image stored in the blend file. Saving over an image file the user opened is left to the user.
        if images.is_in_blend_file(image):
            images.keep_image(image)

        return images.read_data_values(image), images.image_size(image)

    # If an image is not Non-Color, `pixels` returns its values through
    # the sRGB curve, so the values are not the weights that were painted.
    def _check_paint_maps(self, settings: UvenBakeSet, uvs: Any) -> None:
        for image in (settings.resolve_skew_map(), settings.resolve_cage_map()):
            if image is None:
                continue

            if paint_maps.uv_state_differs(image, uvs):
                self.report({"WARNING"}, f"{image.name} was painted on a different UV layout")

            if cast(Any, image.colorspace_settings).name != "Non-Color":
                self.report({"WARNING"}, f"{image.name} should use the Non-Color color space")

    # Each stage has its own bar: the tiles while baking, then the maps while writing. The curvature
    # maps are measured in one step after the last tile, so the bar is full while that step runs.
    def _report_progress(self, context: Context) -> None:
        stage, step = self._job.stage()
        done, total = self._job.progress()

        if stage == native.BAKE_STAGE_TRACING and total > 0:
            self.update_progress(context, min(done / total, 1.0), self._baking_status(step, done, total), estimate=True)
        elif stage == native.BAKE_STAGE_CURVATURE:
            self.update_progress(context, 1.0, "Measuring curvature")
        elif stage == native.BAKE_STAGE_WRITING:
            count = len(self._maps)
            self.update_progress(context, step / count, f"Baking maps · map {_count(step + 1, count)}", estimate=True)
        else:
            self.update_progress(context, None, "Preparing the bake")

    # The tile count covers the whole set, and the group is only named if the set has more than one.
    def _baking_status(self, step: int, done: int, total: int) -> str:
        tiles = f"tile {_count(done, total)}"
        count = len(self._group_names)

        if count < 2:
            return f"Baking · {tiles}"

        return f"Baking {self._group_names[step]} · group {_count(step + 1, count)} · {tiles}"

    def _apply(self, context: Context, result: Any) -> OperatorResult:
        if result.error:
            self.report({"ERROR"}, ERROR_MESSAGES.get(result.error) or str(result.error))

            return {"CANCELLED"}

        settings = get_bake_set(context.scene)
        settings.last_path = result.output_paths[0]
        settings.last_maps = len(result.output_paths)
        settings.last_duration_ms = result.duration_ms
        settings.last_valid_texels = result.valid_texels
        settings.last_recovered = result.recovered
        settings.last_nearest = result.nearest
        settings.last_misses = result.misses
        settings.last_dilated = result.dilated_texels
        settings.last_overlaps = result.overlaps
        settings.last_shared = result.shared_texels
        settings.last_skipped = result.triangles_outside + result.triangles_degenerate
        settings.last_height_extent = result.height_extent
        settings.baked_maps = set(settings.baked_maps) | {entry.identifier for entry in self._maps}

        # `output_paths` is in the same order as `self._maps`, so each file is loaded with its own map's colour space.
        with self._profile.phase("load_back"):
            for entry, path in zip(self._maps, result.output_paths):
                image = bake_maps.load_map_image(path, entry)

                if entry.identifier in self._legends:
                    id_masks.store(image, self._legends[entry.identifier])

        # A miss is a ray that no fallback resolved, so dilation filled its texel. Misses
        # mean the cage needs fixing, so they are reported and recovered rays are not.
        if result.misses:
            self.report({"WARNING"}, f"{result.misses} rays missed the high-poly. The cage may be too tight")

        if result.overlaps:
            self.report({"WARNING"}, f"{result.overlaps} pixels are covered by overlapping UV islands")

        if result.triangles_outside:
            self.report({"WARNING"}, f"Skipped {result.triangles_outside} triangles outside the 0–1 UV tile")

        # A later bake must use the same extent to match this one, so the fitted extent is reported as well as stored.
        if any(entry.identifier == "HEIGHT" for entry in self._maps) and settings.height_range_mode == "AUTO":
            self.report({"INFO"}, f"Fitted Extent to {result.height_extent:.4f}")

        curved = any(entry.identifier in bake_maps.CURVATURE_MAPS for entry in self._maps)

        if curved and settings.curvature_scale_mode == "AUTO":
            self.report({"INFO"}, f"Fitted Curvature Scale to {result.curvature_scale:.4f}")

        if any(entry.identifier == "POSITION" for entry in self._maps) and settings.position_scale_mode == "AUTO":
            self.report({"INFO"}, f"Fitted Position Scale to {result.position_scale:.4f}")

        count = len(result.output_paths)
        written = os.path.basename(result.output_paths[0]) if count == 1 else f"{count} maps"

        self.report(
            {"INFO"},
            f"Baked {written} at {result.resolution_x} × {result.resolution_y} "
            f"in {result.duration_ms / 1000.0:.1f} s",
        )

        self._report_profile(result, settings)

        return {"FINISHED"}

    # The wall time comes from the profile, not from `result.duration_ms`. The
    # job's clock starts with its thread, after the meshes are marshalled.
    def _report_profile(self, result: Any, settings: UvenBakeSet) -> None:
        preferences = get_preferences(UvenPreferences)

        if not preferences.debug_timings:
            return

        wall_ms = self._profile.elapsed_milliseconds()

        print(bake_profile.format_profile(self._profile, result, wall_ms))

        context = {
            "resolution": [result.resolution_x, result.resolution_y],
            "maps": [entry.identifier for entry in self._maps],
            "ssaa": int(settings.ssaa),
            "groups": len(settings.groups),
            "threads": preferences.thread_count,
            # The gathers take most of the time in a bake with a hemisphere map, and their
            # distances set how much of the BVH each ray traverses. A distance of zero
            # means the bake used the bounding box diagonal of each group's high-polys.
            "occlusion_rays": settings.occlusion_rays,
            "occlusion_distance": settings.occlusion_distance,
            "occlusion_cone": settings.occlusion_cone,
            "thickness_distance": settings.thickness_distance,
        }

        try:
            path = bake_profile.write_profile(
                os.path.dirname(result.output_paths[0]),
                self._profile,
                result,
                wall_ms,
                context,
            )
            print(f"--- UVEN: profile written to {path}")
        except OSError as error:
            log(f"Could not write the profile: {error}")

    # Only once the job's result is taken: the job holds the cache until it ends, so
    # clearing it any earlier would wait for the bake with Blender's interface frozen.
    def _finish(self, context: Context) -> None:
        if get_preferences(UvenPreferences).free_bake_memory:
            bake_cache.clear()

        self._cleanup(context)

    def _cleanup(self, context: Context) -> None:
        self.end_progress(context)

        self._job = None
        self._maps = []
        self._group_names = []
        self._legends = {}
        self._profile = None


CLASSES: tuple[type[Operator], ...] = (
    OBJECT_OT_uven_bake,
)


def _list_names(names: list[str]) -> str:
    listed = ", ".join(names[:LISTED_NAMES])

    return listed + ", …" if len(names) > LISTED_NAMES else listed


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
