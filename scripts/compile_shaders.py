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


# Compiles each shader to the SPIR-V committed beside it. `build_native.py` runs
# this script before each build, because `ext.toml` names it as `pre_build`.

import sys
import shutil
import tomllib
import tempfile
import subprocess

from pathlib import Path


ROOT = Path(__file__).parents[1]
SHADERS = ROOT / "modules" / "native" / "src" / "shaders"

# Another `slangc` version can compile different SPIR-V from the same shader, so `ext.toml` pins the version.
PINNED_VERSION: str = tomllib.loads((ROOT / "ext.toml").read_text(encoding="utf-8"))["slangc"]

# `VK_KHR_ray_query` needs SPIR-V 1.4, and `sm_6_6` is the profile that produces SPIR-V 1.4.
OPTIONS = ["-target", "spirv", "-profile", "sm_6_6", "-entry", "main", "-matrix-layout-row-major", "-O3"]


# The modules that the shaders import are in `shared/`, so they are not compiled on their own.
def shader_sources() -> list[Path]:
    return sorted(SHADERS.glob("*.slang"))


def compile_shader(compiler: str, source: Path, output: Path) -> None:
    subprocess.run([compiler, str(source), *OPTIONS, "-o", str(output)], check=True, capture_output=True, text=True)


# `slangc` prints its version on stderr. Some builds put a `v` before it.
def compiler_version(compiler: str) -> str:
    result = subprocess.run([compiler, "-version"], check=True, capture_output=True, text=True)

    return result.stderr.strip().removeprefix("v")


def main() -> int:
    compiler = shutil.which("slangc")

    # The crate embeds the committed SPIR-V, so the crate still builds without the pinned `slangc`.
    if compiler is None:
        print("compile_shaders: slangc is not on PATH, so the committed SPIR-V is used")

        return 0

    version = compiler_version(compiler)

    if version != PINNED_VERSION:
        print(f"compile_shaders: slangc is {version}, not {PINNED_VERSION}, so the committed SPIR-V is used")

        return 0

    with tempfile.TemporaryDirectory() as folder:
        for source in shader_sources():
            built = Path(folder) / f"{source.stem}.spv"

            try:
                compile_shader(compiler, source, built)
            except subprocess.CalledProcessError as error:
                print(f"compile_shaders: {source.name} failed to compile\n{error.stderr}", file=sys.stderr)

                return 1

            committed = source.with_suffix(".spv")

            # An unchanged file is not rewritten, to avoid cargo rebuilding the crate.
            if committed.exists() and committed.read_bytes() == built.read_bytes():
                continue

            shutil.copyfile(built, committed)
            print(f"Compiled {committed.relative_to(ROOT).as_posix()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
