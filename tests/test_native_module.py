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


import ast
import inspect
import tomllib

from tests.native_module import CRATE, native


# `PackJob.take_improvement` returns this class, but the module does not export it.
RETURNED_ONLY = {"PackImprovement"}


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


# The tests pass with or without a capable GPU. They check that each answer is well formed,
# because if a poll returns an empty message, Blender greys out the button and shows no reason.
def test_gpu_problem_is_none_or_a_reason() -> None:
    problem = native.gpu_problem()

    assert problem is None or problem.strip()


def test_gpu_compute_problem_is_none_or_a_reason() -> None:
    problem = native.gpu_compute_problem()

    assert problem is None or problem.strip()
