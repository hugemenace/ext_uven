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

from contextlib import ExitStack
from typing import Any, Optional, cast
from bpy.types import Context, Event, Image, Operator

from ... import HOST
from .. import native
from ...common import images
from ..lib.polling import SHADER_BAKE
from ...common.errors import report_error
from ...common.objects import selected_alone
from ...common.files import prepare_directory
from ..lib.mesh_data import marshal_bake_mesh
from ..lib import output_textures, shader_bake
from ...common.polling import poll_with_message
from ...common.preferences import get_preferences
from ..core.operator_base import UvenOperatorBase
from ..lib.shader_bake import Channel, ChannelError
from ..preferences.preferences import UvenPreferences
from ..lib.bake_maps import BY_IDENTIFIER as MAPS_BY_IDENTIFIER
from ..properties.accessors import get_bake_set, get_shader_bake_settings
from ..properties.shader_bake_settings import SAMPLES, UvenShaderBakeSettings
from ..lib.output_textures import CHANNEL_NAMES, SOURCE_VALUES, SWIZZLE_VALUES
from ...common.meshes import resolve_uv_layer, temporary_mesh, untriangulated_names
from ...common.operators import JobWatch, ModalProgress, OperatorResult, run_operator


ERROR_MESSAGES: dict[str, str] = {
    "no_triangles": "The object has no faces",
    "no_uvs": "The object has no UV map to bake into",
    "missing_source": "A channel's source could not be read",
    "write_failed": "Could not save the images to the output folder",
}


# Blender's bake job takes Esc to stop the bake, so the shader bake does not receive it while Cycles runs. This
# is invoked after each bake job starts, and notes Esc for the shader bake to read once the job has finished.
class OBJECT_OT_uven_watch_bake(JobWatch, Operator):
    bl_idname = "object.uven_watch_bake"
    bl_label = "Watch Bake"
    bl_options = {"INTERNAL"}

    job_type = "OBJECT_BAKE"


# Cycles shades only the sockets that an enabled output uses, and the outputs are composed from those
# buffers. In the modal bake, each socket is baked by Blender's bake job, so Blender keeps drawing and
# the status bar keeps updating while Cycles runs. Each timer event checks whether the job has finished.
class OBJECT_OT_uven_bake_shader(ModalProgress, UvenOperatorBase):
    bl_idname = "object.uven_bake_shader"
    bl_label = "Bake Textures"
    bl_description = "Bake each enabled output texture from the object's material"

    _settings: Any = None
    _bake: Any = None
    _outputs: list[Any] = []
    _image: Optional[Image] = None
    _queue: list[Channel] = []
    _status: str = ""
    # The material copies, the bake settings and the selection that the running bake job uses. If
    # it is `None`, no job is running. They are restored when the job finishes, or the bake ends.
    _running: Optional[ExitStack] = None
    _channel: Optional[Channel] = None
    _done: int = 0
    _total: int = 0
    _shaded: int = 0
    _written: int = 0
    _cancelled: bool = False

    @classmethod
    def poll(cls, context: Context) -> bool:
        return poll_with_message(cls, context, *SHADER_BAKE)

    def invoke(self, context: Context, event: Event) -> OperatorResult:
        try:
            if not self._prepare(context):
                self._cleanup(context)

                return {"CANCELLED"}

            self.begin_progress(context)

            return {"RUNNING_MODAL"}
        except Exception as error:
            self._cleanup(context)
            report_error(context, HOST, error)

            return {"CANCELLED"}

    def modal(self, context: Context, event: Event) -> OperatorResult:
        if event.type == "ESC" and event.value == "PRESS":
            self._cancelled = True

            return {"RUNNING_MODAL"}

        if event.type != "TIMER":
            return {"RUNNING_MODAL"}

        # The time elapsed is updated while the job runs, but the bar only moves between
        # sockets, because Blender does not give Python the progress of its jobs.
        if self._running is not None and bpy.app.is_job_running("OBJECT_BAKE"):
            self._update_status(context)

            return {"RUNNING_MODAL"}

        try:
            if self._running is not None:
                self._cancelled = self._cancelled or OBJECT_OT_uven_watch_bake.escaped
                self._take_shade(keep=not self._cancelled)
                self._done += 1

            if self._cancelled:
                self.report({"WARNING"}, f"Bake cancelled after {self._shaded} of {self._total} sockets")
                self._cleanup(context)

                return {"CANCELLED"}

            # The queue is empty if the enabled outputs use only raytraced maps and
            # constants. Then nothing is shaded, and the outputs are composed straight away.
            if self._queue:
                self._advance(context, wait=False)
        except Exception as error:
            self._cleanup(context)
            report_error(context, HOST, error)

            return {"CANCELLED"}

        if self._queue or self._running is not None:
            return {"RUNNING_MODAL"}

        self._finish(context)
        self._cleanup(context)

        return {"FINISHED"}

    # Scripts call `execute`, which bakes every socket with a blocking call to Cycles. A bake job needs a window
    # and its own modal handler, and a script that runs to the end gives Blender no chance to start either one.
    def execute(self, context: Context) -> OperatorResult:
        try:
            if not self._prepare(context):
                return {"CANCELLED"}

            while self._queue:
                self._advance(context, wait=True)

            self._finish(context)

            return {"FINISHED"}
        except Exception as error:
            report_error(context, HOST, error)

            return {"CANCELLED"}
        finally:
            self._cleanup(context)

    def _prepare(self, context: Context) -> bool:
        settings = get_shader_bake_settings(context.scene)
        obj = settings.target_object
        depsgraph = context.evaluated_depsgraph_get()
        outputs = output_textures.enabled_outputs(settings.outputs)
        queue = output_textures.required_sockets(settings.outputs)

        if queue and not shader_bake.bakeable_materials(obj):
            self.report({"ERROR"}, f"{obj.name} has no node-based material to bake")

            return False

        if untriangulated_names([obj], depsgraph):
            self.report({"ERROR"}, f"{obj.name} must be triangulated. Add a Triangulate modifier to fix it")

            return False

        problem = prepare_directory(settings.output_directory or "//")

        if problem is not None:
            self.report({"ERROR"}, problem)

            return False

        with temporary_mesh(obj, depsgraph) as mesh:
            uv_layer = resolve_uv_layer(mesh, settings.uv_map)

            if uv_layer is None:
                self.report({"ERROR"}, f"{obj.name} has no UV map to bake into")

                return False

            low = marshal_bake_mesh(mesh, obj.matrix_world, uv_layer)

        assert context.scene is not None and context.scene.view_settings is not None

        view = context.scene.view_settings

        # `shader_bake.bake_scene` sets the view transform for the bake and restores it afterwards,
        # so the user is told that the bake used a different view transform. The stubs type
        # `view_transform` as one literal, but its values come from the colour management config.
        if queue and view.view_transform != shader_bake.VIEW_TRANSFORM:  # pyright: ignore[reportUnnecessaryComparison]
            self.report(
                {"INFO"},
                f"View Transform set to {shader_bake.VIEW_TRANSFORM} for the bake, then restored",
            )

        preferences = get_preferences(UvenPreferences)
        flip_x, flip_y, flip_z = settings.resolve_flips()
        resolution_x, resolution_y = settings.resolve_resolution()

        self._bake = native.OutputBake(
            low,
            native.ShadeSettings(
                resolution_x=resolution_x,
                resolution_y=resolution_y,
                flip_x=flip_x,
                flip_y=flip_y,
                flip_z=flip_z,
                seam_dilation=settings.seam_dilation,
                smooth_dilation=settings.smooth_dilation,
                thread_count=preferences.thread_count,
            ),
        )

        self._settings = settings
        self._outputs = outputs
        self._queue = queue
        self._total = len(queue)
        self._done = 0
        self._shaded = 0
        self._written = 0
        self._cancelled = False
        self._image = None
        self._running = None
        self._channel = None

        settings.last_outputs = 0
        settings.last_sockets = 0
        settings.last_duration_ms = 0.0
        settings.last_valid_texels = 0
        settings.last_unshaded = 0
        settings.last_dilated = 0
        settings.last_overlaps = 0
        settings.last_skipped = 0

        # The images that the outputs read need no Cycles bake, so each one
        # is read once here, and not once for each output that uses it.
        self._add_sheets(context, settings)

        return True

    # If a material graph cannot be read, its channel is reported and
    # skipped, so the outputs that do not use the channel are still written.
    def _advance(self, context: Context, wait: bool) -> None:
        channel = self._queue.pop(0)

        self._report_progress(context, channel)

        try:
            self._bake_socket(context, channel, wait)
        except ChannelError as error:
            # The message names the channel, because the error only describes the material graph.
            self.report({"WARNING"}, f"Skipped {channel.label}. {error}")

        if self._running is None:
            self._done += 1

    # A constant socket is not baked with Cycles. `add_constant` fills an image at the
    # full resolution, because channel packing needs every source at the same size.
    def _bake_socket(self, context: Context, channel: Channel, wait: bool) -> None:
        settings = self._settings
        key = output_textures.socket_key(channel.identifier)
        constant = shader_bake.uniform_constant(settings.target_object, channel)

        if constant is not None:
            self._bake.add_constant(key, constant)
            self._shaded += 1

            return

        self._start_shade(context, channel, wait)

    # Cycles bakes into the active image texture node of each material. So the target image is cleared, and added
    # to a copy of every material. The bake job reads the materials and the scene's settings while it runs, so they
    # stay changed until `_take_shade`. `prepared_materials` and `bake_scene` restore them however the bake ends.
    def _start_shade(self, context: Context, channel: Channel, wait: bool) -> None:
        settings = self._settings
        obj = settings.target_object
        image = self._ensure_image(settings)

        images.clear_pixels(image)

        with ExitStack() as stack:
            if stack.enter_context(shader_bake.prepared_materials(obj, channel, image)) == 0:
                self.report({"WARNING"}, f"Cycles could not bake the {channel.label} channel")

                return

            stack.enter_context(shader_bake.bake_scene(context, SAMPLES))
            stack.enter_context(selected_alone(context, obj))

            outcome = run_operator(
                "object.bake",
                "EXEC_DEFAULT" if wait else "INVOKE_DEFAULT",
                type=channel.pass_type,
                margin=0,
                use_clear=False,
                uv_layer=settings.uv_map,
            )

            if not outcome & {"FINISHED", "RUNNING_MODAL"}:
                self.report({"WARNING"}, f"Cycles could not bake the {channel.label} channel")

                return

            # Background Blender runs `object.bake` straight away, even when it is invoked.
            if "RUNNING_MODAL" in outcome:
                run_operator("object.uven_watch_bake", "INVOKE_DEFAULT")

            self._running = stack.pop_all()
            self._channel = channel

        if "RUNNING_MODAL" not in outcome:
            self._take_shade(keep=True)

    # If `keep` is not set, as when the bake was cancelled, the job's result is left out.
    def _take_shade(self, keep: bool) -> None:
        running, channel = self._running, self._channel
        assert running is not None and channel is not None

        self._running = None
        self._channel = None
        running.close()

        if not keep or self._image is None:
            return

        self._bake.add_socket(output_textures.socket_key(channel.identifier), images.read_pixels(self._image))
        self._shaded += 1

    # A `MAP` source reads the file of the bake set's last bake of that map, so baking the maps again updates the
    # outputs with no change to their sources. An `IMAGE` source reads any image, such as a map baked in another file.
    def _add_sheets(self, context: Context, settings: UvenShaderBakeSettings) -> None:
        resolution_x, resolution_y = settings.resolve_resolution()

        for channel in output_textures.required_sheets(settings.outputs):
            key = output_textures.source_key(channel)
            image = self._resolve_sheet(context, channel)

            if image is None:
                continue

            width, height = images.image_size(image)

            if width == 0 or height == 0:
                self.report({"WARNING"}, f"{image.name} has no pixels to read")
                continue

            # Channel packing needs every source at the same size, so a source at another size is
            # resampled. Resampling a large map into a small output loses detail, so it is reported.
            if (width, height) != (resolution_x, resolution_y):
                self.report(
                    {"WARNING"},
                    f"{image.name} is {width} × {height} and was resampled to "
                    f"{resolution_x} × {resolution_y}",
                )

            self._bake.add_sheet(key, images.read_pixels(image), width, height)

    def _resolve_sheet(self, context: Context, channel: Any) -> Optional[Image]:
        if channel.source == "IMAGE":
            return channel.image

        entry = MAPS_BY_IDENTIFIER.get(channel.map)

        if entry is None:
            return None

        path = get_bake_set(context.scene).resolve_output_path(entry.suffix)

        if not os.path.exists(path):
            self.report({"WARNING"}, f"{os.path.basename(path)} has not been baked yet")

            return None

        image = bpy.data.images.load(path, check_existing=True)
        image.reload()

        return image

    # Every socket uses the same resolution, so the image is created once and reused.
    def _ensure_image(self, settings: UvenShaderBakeSettings) -> Image:
        if self._image is not None:
            return self._image

        resolution_x, resolution_y = settings.resolve_resolution()
        self._image = shader_bake.target_image(resolution_x, resolution_y)

        return self._image

    def _report_progress(self, context: Context, channel: Channel) -> None:
        if self._total <= 0:
            return

        self._status = f"Baking {channel.label} · {self._done + 1} of {self._total}"
        self._update_status(context)

    def _update_status(self, context: Context) -> None:
        self.update_progress(context, self._done / self._total, self._status, estimate=True)

    def _finish(self, context: Context) -> None:
        settings = self._settings
        settings.last_sockets = self._shaded
        settings.last_valid_texels = self._bake.valid_texels
        settings.last_unshaded = self._bake.misses
        settings.last_overlaps = self._bake.overlaps
        settings.last_skipped = self._bake.skipped_triangles

        for output in self._outputs:
            self._write(output)

        settings.last_outputs = self._written

        # `_write` reports why it skipped each output, so this message only
        # says that every output was skipped and where to find the reasons.
        if not self._written:
            self.report({"ERROR"}, f"All {len(self._outputs)} output textures were skipped. See the Info log")

            return

        # Cycles only shades a texel whose centre is inside a triangle, so a border texel inside the coverage can
        # come back unshaded. Dilation fills those texels, so they are reported as information and not as a warning.
        if settings.last_unshaded:
            self.report({"INFO"}, f"{settings.last_unshaded} border pixels were filled by dilation")

        if settings.last_overlaps:
            self.report({"WARNING"}, f"{settings.last_overlaps} pixels are covered by overlapping UV islands")

        resolution_x, resolution_y = settings.resolve_resolution()

        self.report(
            {"INFO"},
            f"Baked {self._written} texture{'' if self._written == 1 else 's'} at "
            f"{resolution_x} × {resolution_y} in {settings.last_duration_ms / 1000.0:.1f} s",
        )

    def _write(self, output: Any) -> None:
        settings = self._settings
        channels = output_textures.channels_of(output)
        missing = [
            name.upper()
            for name, channel in zip(CHANNEL_NAMES, channels)
            if channel.source in ("SOCKET", "MAP", "IMAGE")
            and not self._bake.has_source(output_textures.source_key(channel))
        ]

        if missing:
            self.report({"WARNING"}, f"Skipped '{output.name}'. {', '.join(missing)} has no source to read")

            return

        srgb, mixed = output_textures.output_space(output)

        # An output that combines an sRGB colour with a linear mask has no
        # correct colour space, so it is saved as Non-Color with a warning.
        if mixed:
            self.report({"WARNING"}, f"'{output.name}' mixes sRGB and Non-Color sources. Saved as Non-Color")

        result = self._bake.write(
            settings.resolve_output_path(output.name),
            [_native_channel(channel) for channel in channels],
            bit_depth=int(output.bit_depth),
            srgb=srgb and not mixed,
            normal_key=output_textures.NORMAL_KEY,
            dither=output_textures.DITHER_VALUES[output.dither],
        )

        if result.error:
            self.report({"WARNING"}, f"{output.name}: {ERROR_MESSAGES.get(result.error, result.error)}")

            return

        self._written += 1
        settings.last_duration_ms += result.duration_ms

        # This keeps the highest dilated texel count of all the outputs, not the last one's. An output made
        # only from constants and images dilates nothing, and would hide the holes in the shaded outputs.
        settings.last_dilated = max(settings.last_dilated, result.dilated_texels)
        self._load_back(result.output_path, srgb and not mixed)

    # `check_existing` and `reload` update an image that is already loaded, so an open Image Editor and any material
    # using it show the new bake. Without them, Blender would load a second image, such as `output.png.001`.
    def _load_back(self, path: str, srgb: bool) -> Image:
        image = bpy.data.images.load(path, check_existing=True)
        image.reload()

        # Blender does not save an image with no users, so the fake user keeps an output that nothing uses yet.
        image.use_fake_user = True

        cast(Any, image.colorspace_settings).name = "sRGB" if srgb else "Non-Color"

        return image

    def _cleanup(self, context: Context) -> None:
        self.end_progress(context)

        if self._running is not None:
            self._running.close()
            self._running = None
            self._channel = None

        if self._image is not None:
            bpy.data.images.remove(self._image)
            self._image = None

        self._bake = None
        self._settings = None
        self._outputs = []
        self._queue = []


def _native_channel(channel: Any) -> Any:
    return native.OutputChannel(
        source=SOURCE_VALUES[channel.source],
        key=output_textures.source_key(channel),
        swizzle=SWIZZLE_VALUES[channel.swizzle],
        invert=channel.invert,
        constant=channel.constant,
    )


CLASSES: tuple[type[Operator], ...] = (
    OBJECT_OT_uven_watch_bake,
    OBJECT_OT_uven_bake_shader,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
