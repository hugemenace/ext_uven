# ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
# ██║   ██║██║   ██║██╔════╝████╗  ██║
# ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
# ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
# ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
#  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
# UVen: GPU UV packing and hardware ray-traced texture baking
# Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
# ~~~


import os
import json
import pytest
import zipfile
import tomllib
import subprocess

from typing import Any
from pathlib import Path
from dataclasses import dataclass
from tooling.lib.native import host_platform
from tooling.lib.project import load_project
from tooling.lib.packaging import is_included


ROOT = Path(__file__).resolve().parents[1]
SCENES = Path(__file__).resolve().with_name("blender_scenes.py")
REPOSITORY = "user_default"
BLENDERS = [variable for variable in ("BLENDER_MIN", "BLENDER_LATEST") if os.environ.get(variable)]

# If set, each Blender run records the coverage of the installed add-on. The value is a folder
# holding the `coverage` package, and the data is written to the `data` folder beside it.
COVERAGE_VARIABLE = "UVEN_TEST_COVERAGE"

NEEDS_BLENDER = pytest.mark.skipif(not BLENDERS, reason="Set BLENDER_MIN or BLENDER_LATEST to run the Blender tests")

# Folders that are never part of the add-on, so the walk does not enter them.
SKIPPED_FOLDERS = {".git", ".venv", "target", "tests", "__pycache__", ".ruff_cache"}


@dataclass(frozen=True)
class Session:
    blender: str
    profile: Path
    module: str


# `errors` holds the error reports of the operators the script called, in order.
@dataclass(frozen=True)
class Outcome:
    results: dict[str, Any]
    errors: list[str]
    output: str


def extension_id() -> str:
    with open(ROOT / "blender_manifest.toml", "rb") as manifest:
        return str(tomllib.load(manifest)["id"])


# The package script lists the files that git tracks, so it cannot package a working tree with uncommitted files. This
# zips the same files from the working tree instead: the ones `ext.toml` includes, and this machine's native module.
def build_archive(folder: Path) -> Path:
    project = load_project(ROOT)
    archive = folder / f"{extension_id()}.zip"

    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for directory, folders, files in os.walk(ROOT):
            folders[:] = sorted(name for name in folders if name not in SKIPPED_FOLDERS)

            for name in sorted(files):
                path = Path(directory) / name
                relative = path.relative_to(ROOT).as_posix()

                if is_included(relative, project.include):
                    bundle.write(path, relative)

        for crate in project.crates:
            binary = Path(crate) / host_platform().binary_name
            bundle.write(ROOT / binary, binary.as_posix())

    return archive


def install(blender: str, folder: Path) -> Session:
    profile = folder / "profile"
    environment = {**os.environ, "BLENDER_USER_RESOURCES": str(profile)}
    command = [blender, "--factory-startup", "--command", "extension", "install-file", "--repo", REPOSITORY]
    subprocess.run([*command, str(build_archive(folder))], env=environment, check=True, capture_output=True)

    return Session(blender, profile, f"bl_ext.{REPOSITORY}.{extension_id()}")


# The script runs after the add-on is enabled, with `blender_scenes` imported as `scenes`. Each
# call to `scenes.record` adds one result, and the results are returned when Blender exits.
def run(session: Session, script: str, folder: Path) -> Outcome:
    results = folder / "results.json"
    results.unlink(missing_ok=True)
    environment = {
        **os.environ,
        "BLENDER_USER_RESOURCES": str(session.profile),
        "UVEN_TEST_MODULE": session.module,
        "UVEN_TEST_RESULTS": str(results),
    }
    prelude = f"import sys\nsys.path.insert(0, {str(SCENES.parent)!r})\n"
    epilogue = "\nscenes.finish()\n"
    coverage = os.environ.get(COVERAGE_VARIABLE)

    # Coverage starts before the add-on is enabled, so that the code run on import and on registration is counted.
    if coverage:
        data = Path(coverage).parent / "data" / "coverage"
        source = session.profile / "extensions" / REPOSITORY / extension_id()
        prelude += f"sys.path.insert(0, {coverage!r})\nimport coverage\n"
        options = f"data_file={str(data)!r}, data_suffix=True, source=[{str(source)!r}]"
        prelude += f"_coverage = coverage.Coverage({options})\n"
        prelude += "_coverage.start()\n"
        epilogue += "_coverage.stop()\n_coverage.save()\n"

    prelude += "import blender_scenes as scenes\nscenes.start()\n"
    arguments = ["--background", "--factory-startup", "--python-exit-code", "1"]
    arguments += ["--python-expr", prelude + script + epilogue]
    completed = subprocess.run(
        [session.blender, *arguments],
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    output = completed.stdout + completed.stderr

    if completed.returncode != 0 or not results.is_file():
        raise AssertionError(f"Blender failed:\n{output}")

    recorded = json.loads(results.read_text(encoding="utf-8"))
    errors = recorded.pop("errors")

    return Outcome(recorded, errors, output)
