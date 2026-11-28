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


import re
import ast
import inspect
import tomllib

from tests.native_module import CRATE, native


# `PackJob.take_improvement` returns this class, but the module does not export it.
RETURNED_ONLY = {"PackImprovement"}

PYCLASS = re.compile(r"#\[pyclass\((?P<options>[^)]*)\)\][^{;]*?\bstruct\s+(?P<rust>\w+)")
PYCLASS_NAME = re.compile(r'\bname\s*=\s*"(?P<name>\w+)"')
PYMETHODS = re.compile(r"#\[pymethods\]\s*impl\s+(?P<rust>\w+)\s*\{")
PYFUNCTION = re.compile(r"#\[pyfunction\]")
RUST_FUNCTION = re.compile(r"\bfn\s+(?P<name>\w+)\s*(?:<[^>]*>)?\s*\(")
RUST_ARRAY = re.compile(r"(?P<optional>Option<)?\s*(?:PyReadonlyArray|PyArray)1<(?:'\w+,\s*)?(?P<dtype>\w+)>")
NUMPY_DTYPES = {"bool": "bool", "i32": "int32", "u32": "uint32", "f32": "float32"}


def _stub_block() -> list[ast.stmt]:
    tree = ast.parse((CRATE / "__init__.py").read_text(encoding="utf-8"))

    for statement in tree.body:
        if isinstance(statement, ast.If) and isinstance(statement.test, ast.Name):
            if statement.test.id == "TYPE_CHECKING":
                return statement.body

    raise AssertionError("The native group has no `if TYPE_CHECKING:` block")


def _declared_names(body: list[ast.stmt]) -> set[str]:
    names: set[str] = set()

    for statement in body:
        if isinstance(statement, (ast.FunctionDef, ast.ClassDef)):
            names.add(statement.name)
        elif isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
            names.add(statement.target.id)

    return {name for name in names if not name.startswith("_")}


def _stub_classes() -> dict[str, ast.ClassDef]:
    return {statement.name: statement for statement in _stub_block() if isinstance(statement, ast.ClassDef)}


def _closing(text: str, start: int) -> int:
    pairs = {"(": ")", "{": "}"}
    opening = text[start]
    depth = 0

    for index in range(start, len(text)):
        if text[index] == opening:
            depth += 1
        elif text[index] == pairs[opening]:
            depth -= 1

            if depth == 0:
                return index

    raise AssertionError(f"Unbalanced {opening!r} at {start}")


# Each parameter of a Rust signature, split on the commas outside any generic or tuple type.
def _rust_parameters(parameters: str) -> dict[str, str]:
    split: list[str] = []
    depth = 0
    current = ""

    for character in parameters:
        if character in "<(":
            depth += 1
        elif character in ">)":
            depth -= 1

        if character == "," and depth == 0:
            split.append(current)
            current = ""
        else:
            current += character

    split.append(current)
    named = [parameter.split(":", 1) for parameter in split if ":" in parameter]

    return {name.strip(): kind.strip() for name, kind in named}


def _stub_annotation(rust_type: str) -> str | None:
    array = RUST_ARRAY.search(rust_type)

    if array is None:
        return None

    annotation = f"NDArray[np.{NUMPY_DTYPES[array.group('dtype')]}]"

    return f"{annotation} | None" if array.group("optional") else annotation


# Each array a Rust function takes, keyed by its parameter, and `return` if it returns one.
def _function_arrays(text: str, function: re.Match[str]) -> tuple[dict[str, str], int]:
    close = _closing(text, function.end() - 1)
    body = text.index("{", close)
    arrays: dict[str, str] = {}

    for name, kind in _rust_parameters(text[function.end() : close]).items():
        annotation = _stub_annotation(kind)

        if annotation is not None:
            arrays[name] = annotation

    returned = _stub_annotation(text[close:body])

    if returned is not None:
        arrays["return"] = returned

    return arrays, _closing(text, body)


# Each array parameter and returned array of the Rust API, keyed by class (empty for a module function),
# member and parameter, mapped to its stub annotation. A getter's array is keyed by `return`, like a method's.
def _rust_arrays() -> dict[tuple[str, str, str], str]:
    sources = [path.read_text(encoding="utf-8") for path in sorted((CRATE / "src").rglob("*.rs"))]
    classes: dict[str, str] = {}

    for text in sources:
        for pyclass in PYCLASS.finditer(text):
            renamed = PYCLASS_NAME.search(pyclass.group("options"))
            classes[pyclass.group("rust")] = renamed.group("name") if renamed else pyclass.group("rust")

    arrays: dict[tuple[str, str, str], str] = {}

    for text in sources:
        for attribute in PYFUNCTION.finditer(text):
            function = RUST_FUNCTION.search(text, attribute.end())
            assert function is not None

            for parameter, annotation in _function_arrays(text, function)[0].items():
                arrays[("", function.group("name"), parameter)] = annotation

        for block in PYMETHODS.finditer(text):
            end = _closing(text, block.end() - 1)
            position = block.end()

            while (function := RUST_FUNCTION.search(text, position, end)) is not None:
                constructor = "#[new]" in text[position : function.start()]
                name = "__init__" if constructor else function.group("name")
                found, position = _function_arrays(text, function)

                for parameter, annotation in found.items():
                    arrays[(classes[block.group("rust")], name, parameter)] = annotation

    return arrays


def _ndarray(annotation: ast.expr | None) -> str | None:
    text = ast.unparse(annotation) if annotation is not None else ""

    return text if text.startswith("NDArray") else None


def _stubbed_function_arrays(owner: str, function: ast.FunctionDef) -> dict[tuple[str, str, str], str]:
    annotations = {argument.arg: _ndarray(argument.annotation) for argument in function.args.args}
    annotations["return"] = _ndarray(function.returns)

    return {(owner, function.name, name): text for name, text in annotations.items() if text is not None}


def _stubbed_arrays() -> dict[tuple[str, str, str], str]:
    arrays: dict[tuple[str, str, str], str] = {}

    for statement in _stub_block():
        if isinstance(statement, ast.FunctionDef):
            arrays.update(_stubbed_function_arrays("", statement))

        if not isinstance(statement, ast.ClassDef):
            continue

        for member in statement.body:
            if isinstance(member, ast.FunctionDef):
                arrays.update(_stubbed_function_arrays(statement.name, member))
            elif isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name):
                annotation = _ndarray(member.annotation)

                if annotation is not None:
                    arrays[(statement.name, member.target.id, "return")] = annotation

    return arrays


def test_native_version_matches_the_crate() -> None:
    with open(CRATE / "Cargo.toml", "rb") as cargo:
        assert native.version() == tomllib.load(cargo)["package"]["version"]


def test_the_stubs_declare_every_export_and_nothing_else() -> None:
    exported = {name for name in dir(native) if not name.startswith("_")}

    assert _declared_names(_stub_block()) - RETURNED_ONLY == exported


def test_the_stubs_declare_every_member_of_each_class() -> None:
    for name, stub in _stub_classes().items():
        if name in RETURNED_ONLY:
            continue

        members = {member for member in dir(getattr(native, name)) if not member.startswith("_")}

        assert _declared_names(stub.body) == members, name


def _constructor(stub: ast.ClassDef) -> ast.FunctionDef | None:
    for statement in stub.body:
        if isinstance(statement, ast.FunctionDef) and statement.name == "__init__":
            return statement

    return None


def test_the_stubs_give_each_constructor_its_parameters_in_order() -> None:
    for name, stub in _stub_classes().items():
        constructor = _constructor(stub)

        if constructor is None or name in RETURNED_ONLY:
            continue

        stubbed = [argument.arg for argument in constructor.args.args[1:]]

        assert stubbed == list(inspect.signature(getattr(native, name)).parameters), name


# The binary does not say what dtype each array takes, so the stubs are compared with the Rust source.
def test_the_stubs_give_each_array_the_dtype_in_the_rust_signature() -> None:
    rust = _rust_arrays()

    assert rust
    assert _stubbed_arrays() == rust


# The tests pass with or without a capable GPU. They check that each answer is well formed,
# because if a poll returns an empty message, Blender greys out the button and shows no reason.
def test_gpu_problem_is_none_or_a_reason() -> None:
    problem = native.gpu_problem()

    assert problem is None or problem.strip()


def test_gpu_compute_problem_is_none_or_a_reason() -> None:
    problem = native.gpu_compute_problem()

    assert problem is None or problem.strip()
