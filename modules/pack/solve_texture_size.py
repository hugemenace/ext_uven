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

from typing import Any
from bpy.props import IntProperty
from bpy.types import Context, Event, Operator

from ... import HOST
from .. import native
from ...common.errors import report_error
from ...common.preferences import get_preferences
from ..core.operator_base import UvenOperatorBase
from ..properties.accessors import get_pack_settings
from ..preferences.preferences import UvenPreferences
from ..lib.polling import SOLVE, NO_DENSITY_TARGET_MESSAGE
from ..lib.mesh_data import PackTarget, collect_pack_targets
from .pack_islands import NO_TARGETS_MESSAGE, target_objects
from ...common.operators import ModalProgress, OperatorResult
from ...common.polling import ctx_is_edit_mesh_mode, poll_with_message
from ..properties.pack_settings import (
    DENSITY_MODE_VALUES, LOCK_MODE_VALUES, PACK_SCALE_MODE_VALUES, PADDING_MODE_VALUES, ROTATION_MODE_VALUES,
    STACK_OFFSET_VALUES, UvenPackSettings,
)


ERROR_MESSAGES: dict[str, str] = {
    "no_islands": "No unlocked UV islands are selected",
    "no_target": NO_DENSITY_TARGET_MESSAGE,
    "does_not_fit": "No texture size fits the UV islands at the target texel density",
}


class UV_OT_uven_solve_texture_size(ModalProgress, UvenOperatorBase):
    bl_idname = "uv.uven_solve_texture_size"
    bl_label = "Solve Texture Size"
    bl_description = "Find the smallest texture sizes that fit the selected faces at the target texel density"

    _job: Any = None
    _targets: list[PackTarget] = []
    _was_edit_mode: bool = False

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *SOLVE)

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
            self._cleanup(context)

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
            self._cleanup(context)

    def _prepare(self, context: Context) -> bool:
        settings = get_pack_settings(context.scene)
        objects = target_objects(context)

        if ctx_is_edit_mesh_mode(context):
            self._was_edit_mode = True
            bpy.ops.object.mode_set(mode="OBJECT")

        self._targets = collect_pack_targets(objects, settings.uv_map)

        if not self._targets:
            self.report({"ERROR"}, NO_TARGETS_MESSAGE)

            return False

        self._job = native.SolveJob(
            [target.native for target in self._targets],
            native.PackSettings(
                resolution_x=settings.resolution_x,
                resolution_y=settings.resolution_y,
                padding_texels=settings.padding_px,
                border_texels=settings.border_px,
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
            # The resolution changes with every candidate, so the solver
            # resolves the padding itself, where a pack is given one number.
            native.SolveSettings(
                padding_mode=PADDING_MODE_VALUES[settings.padding_mode],
                smallest_useful_size=settings.smallest_useful_size,
                safety_gutter=settings.safety_gutter,
                allow_non_pot=False,
                minimum_size=min(settings.solve_minimum_size, settings.solve_maximum_size),
                maximum_size=max(settings.solve_minimum_size, settings.solve_maximum_size),
                search_seconds=settings.solve_seconds,
                tolerance=settings.solve_tolerance / 100.0,
            ),
        )

        return True

    def _report_progress(self, context: Context) -> None:
        done, total = self._job.progress()

        if total <= 0:
            return

        # The total is an upper limit that the search does not usually reach, so no time remaining is estimated from it.
        self.update_progress(context, min(done / total, 1.0), f"Solving the texture size · {done:,} trial packs")

    def _apply(self, context: Context, result: Any) -> OperatorResult:
        settings = get_pack_settings(context.scene)

        # Each read of `candidates` builds a new list in Rust, so it is read once.
        candidates = list(result.candidates)
        self._store(settings, result, candidates)

        if result.error:
            self.report({"ERROR"}, ERROR_MESSAGES.get(result.error) or str(result.error))

            return {"CANCELLED"}

        if result.winner is None:
            self.report({"ERROR"}, result.message or ERROR_MESSAGES["does_not_fit"])

            return {"CANCELLED"}

        winner = candidates[result.winner]

        self.report(
            {"INFO"},
            f"Found {len(candidates)} texture sizes. The smallest is {winner.resolution_x} × {winner.resolution_y}",
        )

        return {"FINISHED"}

    def _store(self, settings: UvenPackSettings, result: Any, candidates: list[Any]) -> None:
        settings.solve_candidates.clear()
        settings.solve_winner = -1 if result.winner is None else result.winner
        settings.solve_message = result.message or ""
        settings.last_solve_packs = result.packs_run
        settings.last_solve_duration_ms = result.duration_ms

        for candidate in candidates:
            row = settings.solve_candidates.add()
            row.resolution_x = candidate.resolution_x
            row.resolution_y = candidate.resolution_y
            row.padding_px = candidate.padding_px
            row.border_px = candidate.border_px
            row.status = candidate.status
            row.fill = candidate.fill
            row.density_change = candidate.density / settings.density_px_per_meter - 1.0

    def _cleanup(self, context: Context) -> None:
        self.end_progress(context)

        self._job = None
        self._targets = []

        if self._was_edit_mode:
            self._was_edit_mode = False
            bpy.ops.object.mode_set(mode="EDIT")


# A size that only fits within the tolerance fits at a lower density than the one entered. So instead of
# guessing that density, using the size sets Texel Density to Equalize and turns on Maximize UV Fill. Equalize
# keeps the islands matched to each other, and Maximize UV Fill finds the largest scale that fits the texture.
class UV_OT_uven_load_texture_size(UvenOperatorBase):
    bl_idname = "uv.uven_load_texture_size"
    bl_label = "Use Size"
    bl_description = (
        "Use this texture size. If scaling was required to fit, it also sets Texel Density to Equalize and turns "
        "on Maximize UV Fill"
    )
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    index: IntProperty(name="Index", default=0, min=0, options={"HIDDEN"})

    def execute(self, context: Context) -> OperatorResult:
        settings = get_pack_settings(context.scene)

        if self.index >= len(settings.solve_candidates):
            return {"CANCELLED"}

        candidate = settings.solve_candidates[self.index]

        # If the resolution is linked, the other axis is set to match, so a size that is not square would become square.
        if candidate.resolution_x != candidate.resolution_y:
            settings.link_resolution = False

        settings.resolution_x = candidate.resolution_x
        settings.resolution_y = candidate.resolution_y

        if candidate.status == "within_tolerance":
            settings.texel_density_mode = "EQUALIZE"
            settings.maximize_coverage = True

        return {"FINISHED"}


class UV_OT_uven_clear_solve(UvenOperatorBase):
    bl_idname = "uv.uven_clear_solve"
    bl_label = "Clear Results"
    bl_description = "Clear the texture size results"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    def execute(self, context: Context) -> OperatorResult:
        settings = get_pack_settings(context.scene)
        settings.solve_candidates.clear()
        settings.solve_winner = -1
        settings.solve_message = ""
        settings.last_solve_packs = 0
        settings.last_solve_duration_ms = 0.0

        return {"FINISHED"}


CLASSES: tuple[type[Operator], ...] = (
    UV_OT_uven_solve_texture_size,
    UV_OT_uven_load_texture_size,
    UV_OT_uven_clear_solve,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
