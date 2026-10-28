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
import shutil
import pytest

from pathlib import Path
from scripts.compile_shaders import SHADERS, PINNED_VERSION, compile_shader, shader_sources, compiler_version


SLANGC = shutil.which("slangc")
SLANGC_VERSION = compiler_version(SLANGC) if SLANGC is not None else None


# CI installs the pinned `slangc`, so a missing or different `slangc` fails there instead of skipping.
def require_pinned_slangc() -> str:
    if SLANGC is None or SLANGC_VERSION != PINNED_VERSION:
        found = "slangc is not installed" if SLANGC is None else f"slangc is {SLANGC_VERSION}"
        reason = f"{found}, and the SPIR-V is compiled with {PINNED_VERSION}"

        if os.environ.get("CI"):
            pytest.fail(reason)

        pytest.skip(reason)

    return SLANGC


# The SPIR-V is committed beside each shader, and the crate embeds it. If a shader is edited
# without rebuilding its SPIR-V, the old shader is shipped. The pinned compiler gives the
# same bytes for the same source, so the committed file must match a fresh build exactly.
@pytest.mark.parametrize("source", shader_sources(), ids=lambda path: path.stem)
def test_each_committed_spirv_matches_its_shader(tmp_path: Path, source: Path) -> None:
    compiler = require_pinned_slangc()
    built = tmp_path / f"{source.stem}.spv"
    compile_shader(compiler, source, built)

    assert built.read_bytes() == source.with_suffix(".spv").read_bytes()


def test_every_shader_has_its_spirv_and_every_spirv_its_shader() -> None:
    shaders = {path.stem for path in shader_sources()}
    binaries = {path.stem for path in SHADERS.glob("*.spv")}

    assert shaders == binaries
