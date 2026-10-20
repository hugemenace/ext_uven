# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


# This module runs inside Blender, with the add-on installed and enabled by `blender_session.run`.


import os
import bpy
import json
import time
import bmesh
import importlib
import addon_utils
import numpy as np

from typing import Any, cast
from types import ModuleType
from bpy.types import Mesh, Object
from collections.abc import Callable, Sequence


UV_MAP = "UVMap"
PIN_ATTRIBUTE_PREFIX = ".pn."
ERROR_REPORTED = "ERROR_REPORTED"
CORNERS_PER_QUAD = 4

# `fake-bpy-module` types most members of the context as optional, and they are always set in a background session.
CONTEXT: Any = bpy.context

_results: dict[str, Any] = {}
_errors: list[str] = []


def start() -> None:
    addon_utils.enable(os.environ["UVEN_TEST_MODULE"], default_set=True)


def finish() -> None:
    _results["errors"] = _errors

    with open(os.environ["UVEN_TEST_RESULTS"], "w", encoding="utf-8") as results:
        json.dump(_results, results)


def record(key: str, value: Any) -> None:
    _results[key] = value


def addon(path: str = "") -> ModuleType:
    name = os.environ["UVEN_TEST_MODULE"]

    return importlib.import_module(f"{name}.{path}" if path else name)


def operator(idname: str) -> Any:
    category, name = idname.split(".")

    return getattr(getattr(bpy.ops, category), name)


# If an operator reports an error, `bpy.ops` raises it when called from a script, so what the
# operator returned cannot be seen. The error is recorded and the result is `ERROR_REPORTED`.
def call(idname: str, **properties: Any) -> list[str]:
    try:
        return sorted(operator(idname)(**properties))
    except RuntimeError as error:
        _errors.append(str(error).strip())

        return [ERROR_REPORTED]


def polls(idname: str) -> bool:
    return bool(operator(idname).poll())


# CI runners have no GPU, so a test of a poll's other checks gives the GPU checks fixed answers. The polls read
# `gpu_problem` and `gpu_compute_problem` from the native module on every call, so replacing them there is enough.
def fake_gpu(bake_problem: str | None = None, pack_problem: str | None = None) -> None:
    native: Any = addon("modules.native")
    native.gpu_problem = lambda: bake_problem
    native.gpu_compute_problem = lambda: pack_problem


def operator_classes() -> dict[str, type]:
    module = os.environ["UVEN_TEST_MODULE"]
    classes = (getattr(bpy.types, name) for name in dir(bpy.types))

    return {
        cls.bl_idname: cls
        for cls in classes
        if isinstance(cls, type) and issubclass(cls, bpy.types.Operator) and cls.__module__.startswith(module)
    }


# `bpy.ops` reports only whether a poll passed, and background Blender has no editors to poll in. So
# the poll is called on a plain copy of the class, with a `poll_message_set` that records the message.
# `None` means the poll passed, and an empty string means that the poll failed without a message.
def poll_message(cls: type, context: Any = CONTEXT) -> str | None:
    messages: list[str] = []
    copy = plain_class(cls)

    def record(_cls: type, message: str) -> None:
        messages.append(message)

    copy.poll_message_set = classmethod(record)

    if not hasattr(copy, "poll") or copy.poll(context):
        return None

    return messages[-1] if messages else ""


def poll_messages(context: Any = CONTEXT) -> dict[str, str | None]:
    return {idname: poll_message(cls, context) for idname, cls in sorted(operator_classes().items())}


def clear_scene() -> None:
    if CONTEXT.object is not None and CONTEXT.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)

    CONTEXT.view_layer.update()


# Separate square quads, one UV island each, laid out like the native pack tests'
# `quad_grid`. Each quad is one square metre in 3D, so its texel density is a round number.
def quad_grid(name: str, columns: int, rows: int, size: float) -> Object:
    positions: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    uvs: list[float] = []

    for row in range(rows):
        for column in range(columns):
            base = len(positions)
            x, y = column * 4.0, row * 4.0
            positions += [(x, y, 0.0), (x + 1.0, y, 0.0), (x + 1.0, y + 1.0, 0.0), (x, y + 1.0, 0.0)]
            faces.append((base, base + 1, base + 2, base + 3))
            u, v = column * size * 2.0, row * size * 2.0
            uvs += [u, v, u + size, v, u + size, v + size, u, v + size]

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(positions, [], faces)
    layer = mesh.uv_layers.new(name=UV_MAP)
    layer.uv.foreach_set("vector", uvs)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    CONTEXT.scene.collection.objects.link(obj)

    return obj


def make_active(objects: Sequence[Object]) -> None:
    for obj in CONTEXT.scene.objects:
        obj.select_set(obj in objects)

    CONTEXT.view_layer.objects.active = objects[0]


def edit(objects: Sequence[Object]) -> None:
    make_active(objects)
    bpy.ops.object.mode_set(mode="EDIT")


def leave_edit() -> None:
    bpy.ops.object.mode_set(mode="OBJECT")


def mesh_of(obj: Object) -> Mesh:
    mesh = obj.data
    assert isinstance(mesh, Mesh)

    return mesh


# Faces and UV corners are selected through bmesh in Edit Mode, since Blender recomputes face selection from
# the vertices when Edit Mode starts. UV Sync Selection is turned off, so the UV selection is kept separately.
def select_quads(obj: Object, quads: Sequence[int], uv: bool = True) -> None:
    chosen = set(quads)
    CONTEXT.scene.tool_settings.use_uv_select_sync = False
    edit([obj])
    mesh = bmesh.from_edit_mesh(mesh_of(obj))
    layer = cast(Any, mesh.loops.layers.uv)[UV_MAP]

    for face in mesh.faces:
        selected = face.index in chosen
        face.select_set(selected)

        for loop in face.loops:
            _select_uv_corner(loop, layer, selected and uv)

    mesh.select_flush_mode()
    bmesh.update_edit_mesh(mesh_of(obj))
    leave_edit()


def pin_quads(obj: Object, quads: Sequence[int]) -> None:
    mesh = mesh_of(obj)
    pins = np.zeros(len(mesh.loops), dtype=bool)

    for quad in quads:
        pins[quad * CORNERS_PER_QUAD : (quad + 1) * CORNERS_PER_QUAD] = True

    layer = mesh.uv_layers[UV_MAP]

    # Blender creates the pin layer the first time a corner is pinned, and the collection is empty until then.
    if len(layer.pin) == 0:
        mesh.attributes.new(f"{PIN_ATTRIBUTE_PREFIX}{UV_MAP}", "BOOLEAN", "CORNER")

    mesh.uv_layers[UV_MAP].pin.foreach_set("value", pins)
    mesh.update()


def read_uvs(obj: Object) -> list[float]:
    mesh = mesh_of(obj)
    uvs = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    mesh.uv_layers[UV_MAP].uv.foreach_get("vector", uvs)

    return uvs.tolist()


def read_face_attribute(obj: Object, name: str) -> list[int] | None:
    attribute = mesh_of(obj).attributes.get(name)

    if attribute is None:
        return None

    values = np.empty(len(mesh_of(obj).polygons), dtype=np.int32)
    attribute.data.foreach_get("value", values)

    return values.tolist()


def pack_settings() -> Any:
    return CONTEXT.scene.uven.pack


def bake_settings() -> Any:
    return CONTEXT.scene.uven.bake_set


def in_edit_mode(objects: Sequence[Object], action: Callable[[], Any]) -> Any:
    edit(objects)

    try:
        return action()
    finally:
        leave_edit()


# Blender 5.0 selects UV corners on the loop. Blender 4.5 selects them on the loop's UV data.
def _select_uv_corner(loop: Any, layer: Any, selected: bool) -> None:
    if hasattr(loop, "uv_select_vert_set"):
        loop.uv_select_vert_set(selected)
        loop.uv_select_edge_set(selected)
    else:
        loop[layer].select = selected
        loop[layer].select_edge = selected


# The class attributes that decide where a class appears and what it is called.
CLASS_ATTRIBUTES = (
    "bl_idname",
    "bl_label",
    "bl_description",
    "bl_space_type",
    "bl_region_type",
    "bl_category",
    "bl_parent_id",
    "bl_context",
    "bl_order",
    "bl_options",
)


# Everything the add-on registers that a user or a saved file can see: class names and their
# placement, every property's identifier, type, default and items, and the handlers the add-on adds.
def registration_snapshot() -> dict[str, Any]:
    module = os.environ["UVEN_TEST_MODULE"]
    classes: dict[str, Any] = {}

    for name in dir(bpy.types):
        cls = getattr(bpy.types, name, None)

        if not isinstance(cls, type) or not getattr(cls, "__module__", "").startswith(module):
            continue

        attributes = [attribute for attribute in CLASS_ATTRIBUTES if hasattr(cls, attribute)]
        entry = {attribute: _plain(getattr(cls, attribute)) for attribute in attributes}
        entry["properties"] = _struct_properties(cls.bl_rna, set())
        classes[name] = entry

    handlers = {
        kind: sorted(
            _qualified_name(module, handler)
            for handler in getattr(bpy.app.handlers, kind)
            if handler.__module__.startswith(module)
        )
        for kind in ("depsgraph_update_post", "load_post")
    }
    menu: Any = bpy.types.NODE_MT_add
    ours = [draw for draw in menu._dyn_ui_initialize() if draw.__module__.startswith(module)]
    appended = [_qualified_name(module, draw) for draw in ours]
    preferences = CONTEXT.preferences.addons[module].preferences

    return {
        "classes": classes,
        "scene": _struct_properties(CONTEXT.scene.uven.bl_rna, set()),
        "preferences": _struct_properties(preferences.bl_rna, set()),
        "handlers": handlers,
        "node_add_menu": appended,
    }


def _qualified_name(module: str, function: Any) -> str:
    return f"{function.__module__.removeprefix(module + '.')}.{function.__name__}"


# Only the properties the add-on defines. Those of the base struct, such
# as `Panel` or `PropertyGroup`, are Blender's own and are left out.
def _struct_properties(rna: Any, seen: set[str]) -> dict[str, Any]:
    inherited = {prop.identifier for prop in rna.base.properties} if rna.base is not None else set()
    properties: dict[str, Any] = {}

    for prop in rna.properties:
        if prop.identifier == "rna_type" or prop.identifier in inherited:
            continue

        properties[prop.identifier] = _property(prop, seen)

    return properties


def _property(prop: Any, seen: set[str]) -> dict[str, Any]:
    entry: dict[str, Any] = {"type": prop.type, "name": prop.name}

    if prop.type in ("BOOLEAN", "INT", "FLOAT"):
        entry["default"] = _plain(prop.default_array) if getattr(prop, "is_array", False) else _plain(prop.default)

    if prop.type in ("INT", "FLOAT"):
        entry["range"] = [_plain(prop.hard_min), _plain(prop.hard_max)]
        entry["subtype"] = prop.subtype

    if prop.type == "STRING":
        entry["default"] = prop.default

    if prop.type == "ENUM":
        entry["items"] = [item.identifier for item in prop.enum_items]
        entry["default"] = sorted(prop.default_flag) if prop.is_enum_flag else prop.default

    if prop.type in ("POINTER", "COLLECTION"):
        target = prop.fixed_type
        entry["target"] = target.identifier

        if target.identifier not in seen and _is_property_group(target):
            seen.add(target.identifier)
            entry["properties"] = _struct_properties(target, seen)

    return entry


def _is_property_group(rna: Any) -> bool:
    base = rna.base

    while base is not None:
        if base.identifier == "PropertyGroup":
            return True

        base = base.base

    return False


# Floats are rounded, so a default stored as 0.1 in single precision compares equal across platforms.
def _plain(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)

    if isinstance(value, (set, frozenset)):
        return sorted(value)

    if isinstance(value, (list, tuple)) or hasattr(value, "__len__") and not isinstance(value, str):
        return [_plain(item) for item in value]

    return value


# The layout methods that return a new layout, and those that only add an item to it.
NESTING_METHODS = {"row", "column", "box", "split", "grid_flow", "column_flow"}
ITEM_METHODS = {"label", "separator", "separator_spacer", "template_icon"}

# Each editor a panel can be drawn in, as the context of a panel there would describe it.
EDITORS: dict[str, dict[str, Any]] = {
    "IMAGE_EDITOR": {
        "area": {"type": "IMAGE_EDITOR", "ui_type": "UV"},
        "space": {"type": "IMAGE_EDITOR", "image": None},
    },
    "VIEW_3D": {"area": {"type": "VIEW_3D", "ui_type": "VIEW_3D"}, "space": {"type": "VIEW_3D"}},
    "NODE_EDITOR": {
        "area": {"type": "NODE_EDITOR", "ui_type": "ShaderNodeTree"},
        "space": {"type": "NODE_EDITOR", "tree_type": "ShaderNodeTree", "edit_tree": None},
    },
}


# Background Blender has no layout to draw into, so a draw function draws into this instead. Every property,
# operator, menu and list it names is checked against what is registered, so a draw function that names something
# renamed or removed is reported, which Blender itself only shows as a missing row when the panel is open.
class LayoutRecorder:
    _context: Any
    _problems: list[str]
    _where: str

    def __init__(self, context: Any, problems: list[str], where: str) -> None:
        self.__dict__["_context"] = context
        self.__dict__["_problems"] = problems
        self.__dict__["_where"] = where

    def __getattr__(self, name: str) -> Any:
        if name in NESTING_METHODS:
            return self._nested

        if name in ITEM_METHODS:
            return self._item

        raise AttributeError(f"{self._where}: the recorder has no layout method {name}")

    def _nested(self, *arguments: Any, **options: Any) -> "LayoutRecorder":
        return LayoutRecorder(self._context, self._problems, self._where)

    def _item(self, *arguments: Any, **options: Any) -> None:
        pass

    def prop(self, data: Any, name: str, **options: Any) -> None:
        self._check_property(data, name)

    def prop_enum(self, data: Any, name: str, value: str, **options: Any) -> None:
        self._check_property(data, name)

        if not _has_property(data, name):
            return

        if value not in {item.identifier for item in data.bl_rna.properties[name].enum_items}:
            self._problems.append(f"{self._where}: {name} has no item {value}")

    def prop_search(self, data: Any, name: str, search_data: Any, search_name: str, **options: Any) -> None:
        self._check_property(data, name)
        self._check_property(search_data, search_name)

    def operator(self, idname: str, **options: Any) -> "OperatorRecorder":
        return OperatorRecorder(idname, self._problems, self._where)

    def operator_menu_enum(self, idname: str, name: str, **options: Any) -> None:
        if not OperatorRecorder(idname, self._problems, self._where).has_property(name):
            self._problems.append(f"{self._where}: {idname} has no property {name}")

    def template_ID(self, data: Any, name: str, **options: Any) -> None:
        self._check_property(data, name)

    def menu(self, idname: str, **options: Any) -> None:
        if not hasattr(bpy.types, idname):
            self._problems.append(f"{self._where}: no menu {idname}")

    def popover(self, idname: str, **options: Any) -> None:
        if not hasattr(bpy.types, idname):
            self._problems.append(f"{self._where}: no panel {idname}")

    # Each item in the list is drawn too, with the list's own `draw_item`.
    def template_list(
        self, list_type: str, list_id: str, data: Any, name: str, active_data: Any, active_name: str, **options: Any
    ) -> None:
        self._check_property(data, name)
        self._check_property(active_data, active_name)
        cls = getattr(bpy.types, list_type, None)

        if cls is None:
            self._problems.append(f"{self._where}: no list {list_type}")

            return

        drawer = plain_instance(cls)

        for index, item in enumerate(getattr(data, name, ())):
            layout = LayoutRecorder(self._context, self._problems, f"{list_type}[{index}]")
            drawer.draw_item(self._context, layout, data, item, 0, active_data, active_name, index)

    def _check_property(self, data: Any, name: str) -> None:
        if data is None:
            self._problems.append(f"{self._where}: {name} is drawn from None")
        elif not _has_property(data, name):
            self._problems.append(f"{self._where}: {type(data).__name__} has no property {name}")


# If a button sets a property its operator does not have, pressing the button fails, so the recorder reports it.
class OperatorRecorder:
    _problems: list[str]
    _where: str
    _properties: set[str]

    def __init__(self, idname: str, problems: list[str], where: str) -> None:
        self.__dict__["_problems"] = problems
        self.__dict__["_where"] = where
        self.__dict__["_properties"] = set()

        try:
            self.__dict__["_properties"] = {prop.identifier for prop in operator(idname).get_rna_type().properties}
        except (AttributeError, KeyError, ValueError):
            problems.append(f"{where}: no operator {idname}")

    # An operator that was not found has already been reported, so its properties are not reported as well.
    def has_property(self, name: str) -> bool:
        return not self._properties or name in self._properties

    def __setattr__(self, name: str, value: Any) -> None:
        if not self.has_property(name):
            self._problems.append(f"{self._where}: the operator has no property {name}")


def _has_property(data: Any, name: str) -> bool:
    return name in data.bl_rna.properties


# Replaces `bpy.context` for a panel in a given editor. Everything is read from Blender's
# context, except the area and the space, which background Blender does not have.
class ContextProxy:
    def __init__(self, editor: str) -> None:
        description = EDITORS[editor]
        self.area = _Namespace(description["area"])
        self.space_data = _Namespace(description["space"])

    def __getattr__(self, name: str) -> Any:
        return getattr(CONTEXT, name)


class _Namespace:
    def __init__(self, values: dict[str, Any]) -> None:
        self.__dict__.update(values)


# A plain class with the same methods, since Blender's UI classes cannot be created from
# Python. The methods of the class and of every UVen class it inherits from are copied.
def plain_class(cls: type) -> Any:
    methods: dict[str, Any] = {}

    for base in reversed(cls.__mro__):
        if base.__module__.startswith("bpy"):
            continue

        methods.update({name: value for name, value in vars(base).items() if not name.startswith("__")})

    return type(cls.__name__, (), methods)


def plain_instance(cls: type) -> Any:
    return plain_class(cls)()


# Draws every UVen panel and menu, the entries UVen adds to Blender's menus, and the
# preferences into recorders. Returns, for each one, whether it drew, and the problems found.
def draw_everything() -> dict[str, Any]:
    module = os.environ["UVEN_TEST_MODULE"]
    problems: list[str] = []
    drawn: dict[str, Any] = {}

    for name in sorted(dir(bpy.types)):
        cls = getattr(bpy.types, name, None)

        if not isinstance(cls, type) or not getattr(cls, "__module__", "").startswith(module):
            continue

        if issubclass(cls, bpy.types.Panel):
            context = ContextProxy(cls.bl_space_type)
        elif issubclass(cls, bpy.types.Menu):
            context = ContextProxy("NODE_EDITOR")
        else:
            continue

        poll = getattr(cls, "poll", None)

        if poll is not None and not poll(context):
            drawn[name] = "hidden"
            continue

        drawer = plain_instance(cls)
        drawer.layout = LayoutRecorder(context, problems, name)

        try:
            drawer.draw(context)
            drawn[name] = "drawn"
        except Exception as error:
            drawn[name] = f"{type(error).__name__}: {error}"

    menu: Any = bpy.types.NODE_MT_add

    for draw in menu._dyn_ui_initialize():
        if not draw.__module__.startswith(module):
            continue

        name = f"NODE_MT_add {draw.__name__}"
        drawer = _Namespace({"layout": LayoutRecorder(CONTEXT, problems, name)})

        try:
            draw(drawer, ContextProxy("NODE_EDITOR"))
            drawn[name] = "drawn"
        except Exception as error:
            drawn[name] = f"{type(error).__name__}: {error}"

    preferences: Any = CONTEXT.preferences.addons[module].preferences

    for tab in [item.identifier for item in preferences.bl_rna.properties["tab"].enum_items]:
        preferences.tab = tab
        proxy = _PreferencesProxy(preferences, LayoutRecorder(CONTEXT, problems, f"preferences {tab}"))

        try:
            type(preferences).draw(proxy, CONTEXT)
            drawn[f"preferences {tab}"] = "drawn"
        except Exception as error:
            drawn[f"preferences {tab}"] = f"{type(error).__name__}: {error}"

    return {"drawn": drawn, "problems": problems}


# The preferences draw from their own properties, so reads go to the real preferences and only `layout` is replaced.
class _PreferencesProxy:
    def __init__(self, preferences: Any, layout: LayoutRecorder) -> None:
        self.__dict__["_preferences"] = preferences
        self.__dict__["layout"] = layout

    def __getattr__(self, name: str) -> Any:
        return getattr(self._preferences, name)


# The operators add a timer that fires this often, and the driver waits as long between timer events.
TIMER_STEP = 1.0 / 30.0

# How long the driver waits for a modal operator to finish.
MODAL_SECONDS = 120.0


# Background Blender has no window, so timers and modal handlers cannot be added. This replaces
# the window manager in a modal operator's context, and records what the operator asked of it.
class WindowManagerRecorder:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def progress_begin(self, minimum: float, maximum: float) -> None:
        self.calls.append("progress_begin")

    def progress_update(self, value: float) -> None:
        if "progress_update" not in self.calls:
            self.calls.append("progress_update")

    def progress_end(self) -> None:
        self.calls.append("progress_end")

    def event_timer_add(self, step: float, window: Any = None) -> str:
        self.calls.append("event_timer_add")

        return "timer"

    def event_timer_remove(self, timer: Any) -> None:
        self.calls.append("event_timer_remove")

    def modal_handler_add(self, handler: Any) -> None:
        self.calls.append("modal_handler_add")

    def __getattr__(self, name: str) -> Any:
        return getattr(CONTEXT.window_manager, name)


class ModalContext:
    def __init__(self) -> None:
        self.window_manager = WindowManagerRecorder()
        self.window = None

    def __getattr__(self, name: str) -> Any:
        return getattr(CONTEXT, name)


class Event:
    def __init__(self, kind: str, value: str = "NOTHING") -> None:
        self.type = kind
        self.value = value


# Runs an operator as Blender runs a modal one: `invoke`, then `modal` on each timer event until it
# ends. If `escape_when` is given, Esc is pressed once, before the first timer event at which it
# returns `True` for the operator. Returns the result, the reports and the window manager's calls.
def drive_modal(cls: type, escape_when: Callable[[Any], bool] | None = None, **properties: Any) -> dict[str, Any]:
    reports: list[list[Any]] = []
    instance = plain_instance(cls)
    def report(kinds: set[str], text: str) -> None:
        reports.append([sorted(kinds), text])

    instance.report = report

    for name, value in properties.items():
        setattr(instance, name, value)

    context = ModalContext()
    result = instance.invoke(context, Event("NONE"))
    deadline = time.monotonic() + MODAL_SECONDS
    escaped = False

    while result == {"RUNNING_MODAL"} and time.monotonic() < deadline:
        if escape_when is not None and not escaped and escape_when(instance):
            instance.modal(context, Event("ESC", "PRESS"))
            escaped = True

        time.sleep(TIMER_STEP)
        result = instance.modal(context, Event("TIMER"))

    return {"result": sorted(result), "reports": reports, "calls": context.window_manager.calls}
