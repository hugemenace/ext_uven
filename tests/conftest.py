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
import pytest

from tests.blender_session import BLENDERS, Session, install


# Installing takes a few seconds, so each Blender gets one profile for the
# whole run. Every test still starts its own Blender with the factory settings.
@pytest.fixture(scope="session", params=BLENDERS)
def blender(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Session:
    variable = str(request.param)

    return install(os.environ[variable], tmp_path_factory.mktemp(variable.lower()))
