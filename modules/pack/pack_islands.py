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

from typing import Any
from bpy.types import Context, Event, Object, Operator

from ... import HOST
from .. import native
from ..lib.polling import PACK
from ...common.errors import reports_errors
from ...common.preferences import get_preferences
from ..core.operator_base import UvenOperatorBase
from ..properties.accessors import get_pack_settings
from ..preferences.preferences import UvenPreferences
from ...common.operators import ModalProgress, OperatorResult
from ...common.polling import ctx_is_edit_mesh_mode, poll_with_message
from ..lib.mesh_data import PackTarget, collect_pack_targets, write_uvs
from ..properties.pack_settings import (
    DENSITY_MODE_VALUES, LOCK_MODE_VALUES, PACK_REPORT_STATS, PACK_SCALE_MODE_VALUES, ROTATION_MODE_VALUES,
    STACK_OFFSET_VALUES, UvenPackSettings,
)


ERROR_MESSAGES: dict[str, str] = {
    "does_not_fit": "The UV islands do not fit at the current settings",
    "no_islands": "No unlocked UV islands are selected",
}

NO_TARGETS_MESSAGE = "No mesh in Edit Mode has the UV map to pack"

GUTTER_TOO_WIDE_MESSAGE = "The padding and border cannot be wider than the texture"


# The packer always works on the selected faces, which only exist
# in Edit Mode, so the meshes in Edit Mode are the whole scope.
def target_objects(context: Context) -> list[Object]:
    return [obj for obj in (context.objects_in_mode or ()) if obj.type == "MESH"]


class UV_OT_uven_pack_islands(ModalProgress, UvenOperatorBase):
    bl_idname = "uv.uven_pack_islands"
    bl_label = "Pack Islands"
    bl_description = "Pack the selected faces by UV island. Press Esc to stop early and keep the best pack so far"

    _job: Any = None
    _targets: list[PackTarget] = []
    _was_edit_mode: bool = False
    # The last layout written to the mesh. The final report describes this
    # layout, because the search's own result only says how the search ended.
    _best: Any = None

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *PACK)

    @reports_errors(HOST, clean_up=lambda operator, context: operator._cleanup(context))
    def invoke(self, context: Context, event: Event) -> OperatorResult:
        if not self._prepare(context):
            self._cleanup(context)

            return {"CANCELLED"}

        self._job.start()

        # The best layout so far is kept, so Esc stops the search rather than cancelling it.
        self.begin_progress(context, cancel_label="Stop")

        return {"RUNNING_MODAL"}

    # Esc stops the search and does not undo it. The best layout found so far is
    # already on the mesh, so nothing is rolled back and no cancellation is reported.
    @reports_errors(HOST, clean_up=lambda operator, context: operator._cleanup(context))
    def modal(self, context: Context, event: Event) -> OperatorResult:
        if event.type == "ESC" and event.value == "PRESS":
            self._job.stop()

            return {"RUNNING_MODAL"}

        if event.type != "TIMER":
            return {"RUNNING_MODAL"}

        self._drain()
        self._report_progress(context)

        if not self._job.is_finished():
            return {"RUNNING_MODAL"}

        result = self._job.take_result()

        # The search publishes its last improvement as it exits, which can be
        # after the last timer event, so the improvements are read once more here.
        self._drain()

        outcome = self._finish(context, result)
        self._cleanup(context)

        return outcome

    # Scripts and the redo panel call `execute`, so the search runs synchronously with the
    # same time limits. `take_result` releases the GIL while it waits for the search thread.
    @reports_errors(HOST)
    def execute(self, context: Context) -> OperatorResult:
        try:
            if not self._prepare(context):
                return {"CANCELLED"}

            self._job.start()
            result = self._job.take_result()
            self._drain()

            return self._finish(context, result)
        finally:
            self._cleanup(context)

    # bmesh has no `foreach_get`, so the arrays can only be read from the mesh datablock, which
    # needs Object Mode. Object Mode also stops the user editing the geometry during the search.
    def _prepare(self, context: Context) -> bool:
        settings = get_pack_settings(context.scene)
        objects = target_objects(context)

        gutter = max(settings.resolve_padding(), settings.resolve_border())

        # `PackJob` raises an error for a padding or border wider than the texture. It is
        # checked here so that it is reported as a message, and before the mode changes.
        if gutter > max(settings.resolution_x, settings.resolution_y):
            self.report({"ERROR"}, GUTTER_TOO_WIDE_MESSAGE)

            return False

        if ctx_is_edit_mesh_mode(context):
            self._was_edit_mode = True
            bpy.ops.object.mode_set(mode="OBJECT")

        self._targets = collect_pack_targets(objects, settings.uv_map)
        self._best = None

        if not self._targets:
            self.report({"ERROR"}, NO_TARGETS_MESSAGE)

            return False

        self._job = native.PackJob(
            [target.native for target in self._targets],
            native.PackSettings(
                resolution_x=settings.resolution_x,
                resolution_y=settings.resolution_y,
                search_seconds=settings.search_seconds,
                stall_seconds=settings.stall_seconds,
                padding_texels=settings.resolve_padding(),
                border_texels=settings.resolve_border(),
                grid_factor=settings.resolve_grid_factor(),
                rotation_mode=ROTATION_MODE_VALUES[settings.resolve_rotation_mode()],
                rotation_steps=settings.resolve_rotation_steps(),
                scale_mode=PACK_SCALE_MODE_VALUES[settings.resolve_pack_scale_mode()],
                normalize_density=settings.texel_density_mode != "KEEP",
                density_mode=DENSITY_MODE_VALUES[settings.texel_density_mode],
                density_target=settings.density_px_per_meter,
                stack_enabled=settings.stack_enabled,
                stack_offset=STACK_OFFSET_VALUES[settings.stack_offset],
                lock_mode=LOCK_MODE_VALUES[settings.lock_mode],
                selected_faces_only=True,
                thread_count=get_preferences(UvenPreferences).thread_count,
            ),
        )

        return True

    # Every improvement is written to the mesh at once, so the best layout found
    # so far is kept if the user presses Esc, or if Blender crashes or is closed.
    def _drain(self) -> None:
        improvement = self._job.take_improvement()

        if improvement is None:
            return

        for index, target in enumerate(self._targets):
            write_uvs(target, improvement.mesh_uvs(index))

        self._best = improvement

    def _report_progress(self, context: Context) -> None:
        packs, elapsed_ms, fill, scale, time_to_best_ms, _ = self._job.stats()
        settings = get_pack_settings(context.scene)
        fraction = self._progress_fraction(settings, elapsed_ms, time_to_best_ms)

        if self._best is None:
            self.update_progress(context, fraction, f"Packing · nothing fits yet · {packs:,} packs")

            return

        if settings.resolve_pack_scale_mode() == "MAXIMIZE":
            measure = f"×{scale:.3f} scale"
        else:
            measure = f"{fill:.1%} fill"

        self.update_progress(context, fraction, f"Packing · best {measure} · {packs:,} packs")

    # The bar shows how close the search is to stopping, so it follows whichever time limit is nearer.
    # Stall Time measures the time since the last improvement, so a better layout sets that bar back
    # to zero. If neither limit is set, only Esc stops the search, so there is no progress to show.
    def _progress_fraction(self, settings: UvenPackSettings, elapsed_ms: int, time_to_best_ms: int) -> float | None:
        fractions: list[float] = []

        if settings.search_seconds > 0.0:
            fractions.append(elapsed_ms / (settings.search_seconds * 1000.0))

        if settings.stall_seconds > 0.0:
            fractions.append((elapsed_ms - time_to_best_ms) / (settings.stall_seconds * 1000.0))

        if not fractions:
            return None

        return min(max(fractions), 1.0)

    def _finish(self, context: Context, result: Any) -> OperatorResult:
        settings = get_pack_settings(context.scene)

        # A card that runs the packer's shaders correctly never returns an overlapping layout, so one is a driver
        # or packer bug. Those layouts were discarded and the UVs are correct, so this only asks for the report.
        if result.rejected_layouts:
            self.report(
                {"WARNING"},
                f"The GPU returned {result.rejected_layouts} overlapping layouts, which were discarded. "
                "Please report this, with your GPU and driver version",
            )

        # If the search never wrote a layout, the error says why,
        # and names the island if one is too large for the texture.
        if self._best is None:
            self.report({"ERROR"}, self._failure(result, settings))

            return {"CANCELLED"}

        for name in PACK_REPORT_STATS:
            setattr(settings, f"prior_{name}", getattr(settings, f"last_{name}"))

        settings.last_island_count = self._best.island_count
        settings.last_stacked_count = self._best.stacked_count
        settings.last_locked_count = self._best.locked_count
        settings.last_fill = self._best.fill
        settings.last_scale = self._best.scale
        settings.last_duration_ms = result.duration_ms
        settings.last_padding_px = settings.resolve_padding()
        settings.last_density_minimum = self._best.density_minimum
        settings.last_density_maximum = self._best.density_maximum
        settings.last_density_mean = self._best.density_mean
        settings.last_packs_tried = result.packs_tried
        settings.last_time_to_best_ms = result.time_to_best_ms

        # A non-uniform scale changes the texel density differently along each axis, and
        # no packer setting can correct that, so the objects are named in a warning.
        skewed = [target.object_name for target in self._targets if target.non_uniform_scale]

        if skewed:
            names = ", ".join(skewed)
            self.report({"WARNING"}, f"Non-uniform scale skews texel density on {names}. Apply the scale to fix it")

        # A failed settle is not reported, because the layout is already correct without it. The search grid keeps the
        # padding, and the fill is measured from island areas and not cells. So a settle that closes nothing only loses
        # a fraction of a percent of tightness. `settle_failure` records why a settle failed, for `pack_bench` to read.

        summary = f"Packed {self._best.island_count} UV islands at {self._best.fill:.1%} fill"
        counts: list[str] = []

        if self._best.stacked_count:
            counts.append(f"{self._best.stacked_count} stacked")

        if self._best.locked_count:
            counts.append(f"{self._best.locked_count} locked")

        if counts:
            summary += f" ({', '.join(counts)})"

        seconds = result.duration_ms / 1000.0
        self.report({"INFO"}, f"{summary} in {seconds:.1f} s")

        return {"FINISHED"}

    def _failure(self, result: Any, settings: UvenPackSettings) -> str:
        if result.error == "too_large":
            island = "A UV island" if result.error_island is None else f"UV island {result.error_island}"

            return f"{island} is larger than the texture at its current scale"

        # The search can run for any length of time, so running out of time does not mean that
        # no layout exists. So the message names the time limits and not the texture size.
        if result.error == "out_of_time":
            if settings.search_seconds <= 0.0 and settings.stall_seconds <= 0.0:
                return "Stopped before the UV islands fit"

            return "The UV islands did not fit within Search Time or Stall Time"

        if result.error == "device":
            return result.error_detail or "The GPU could not run the packer"

        return ERROR_MESSAGES.get(result.error) or str(result.error)

    def _cleanup(self, context: Context) -> None:
        self.end_progress(context)

        self._job = None
        self._targets = []
        self._best = None

        if self._was_edit_mode:
            self._was_edit_mode = False
            bpy.ops.object.mode_set(mode="EDIT")


CLASSES: tuple[type[Operator], ...] = (
    UV_OT_uven_pack_islands,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
