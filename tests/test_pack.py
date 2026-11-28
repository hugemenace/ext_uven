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


import time
import pytest
import numpy as np

from typing import Any
from tests.native_module import NEEDS_GPU_COMPUTE, native


pytestmark = NEEDS_GPU_COMPUTE

CORNERS_PER_QUAD = 4


# Each quad is one square metre in 3D, so its texel density is a round number. Each quad is also
# one island and one face, so a quad's index is also the index of its island and of its face.
def quad_grid(
    columns: int,
    rows: int,
    size: float,
    selected: bool = True,
    pinned: list[int] | None = None,
    stack_groups: dict[int, int] | None = None,
    uv_selected: list[int] | None = None,
) -> native.PackMesh:
    triangle_loops: list[int] = []
    triangle_vertices: list[int] = []
    triangle_polygons: list[int] = []
    corner_uvs: list[float] = []
    vertex_positions: list[float] = []

    for row in range(rows):
        for column in range(columns):
            base = len(corner_uvs) // 2
            x = column * size * 2.0
            y = row * size * 2.0
            corner_uvs += [x, y, x + size, y, x + size, y + size, x, y + size]

            offset_x = column * 4.0
            offset_y = row * 4.0
            vertex_positions += [
                offset_x, offset_y, 0.0,
                offset_x + 1.0, offset_y, 0.0,
                offset_x + 1.0, offset_y + 1.0, 0.0,
                offset_x, offset_y + 1.0, 0.0,
            ]

            polygon = len(triangle_polygons) // 2
            triangle_loops += [base, base + 1, base + 2, base, base + 2, base + 3]
            triangle_vertices += [base, base + 1, base + 2, base, base + 2, base + 3]
            triangle_polygons += [polygon, polygon]

    quads = columns * rows
    corner_pinned = np.zeros(quads * CORNERS_PER_QUAD, dtype=bool)
    corner_selected = np.zeros(quads * CORNERS_PER_QUAD, dtype=bool)
    polygon_stack_group = np.zeros(quads, dtype=np.int32)

    for quad in pinned or ():
        corner_pinned[quad * CORNERS_PER_QUAD : (quad + 1) * CORNERS_PER_QUAD] = True

    for quad in uv_selected or ():
        corner_selected[quad * CORNERS_PER_QUAD : (quad + 1) * CORNERS_PER_QUAD] = True

    for quad, group in (stack_groups or {}).items():
        polygon_stack_group[quad] = group

    return native.PackMesh(
        np.array(triangle_loops, dtype=np.int32),
        np.array(triangle_vertices, dtype=np.int32),
        np.array(triangle_polygons, dtype=np.int32),
        np.array(corner_uvs, dtype=np.float32),
        np.array(vertex_positions, dtype=np.float32),
        np.full(quads, selected, dtype=bool),
        corner_pinned,
        corner_selected,
        polygon_stack_group,
    )


# The error and the counters are read from the result. The layout
# is read from the last improvement that the search published.
class Packed:
    # The module does not export `PackImprovement`, so its annotation is a string. Python before 3.14
    # evaluates an annotation when the function is defined, and the attribute lookup would fail.
    def __init__(self, result: native.PackResult, improvement: "native.PackImprovement | None") -> None:
        self.result = result
        self.improvement = improvement
        self.error = result.error
        self.error_island = result.error_island
        self.packs_tried = result.packs_tried

    def __getattr__(self, name: str) -> Any:
        if self.improvement is None:
            raise AssertionError(f"The search placed nothing: {self.result.error}")

        return getattr(self.improvement, name)


def run_pack(meshes: list[native.PackMesh], **settings: Any) -> Packed:
    settings.setdefault("resolution_x", 512)
    settings.setdefault("resolution_y", 512)
    # The search is limited by rounds instead of by time, so that every run gives the same result.
    settings.setdefault("search_seconds", 0.0)
    settings.setdefault("stall_seconds", 0.0)
    settings.setdefault("round_limit", 8)

    job = native.PackJob(meshes, native.PackSettings(**settings))
    job.start()
    result = job.take_result()

    return Packed(result, job.take_improvement())


def test_a_pack_returns_one_uv_array_per_mesh() -> None:
    meshes = [quad_grid(2, 2, 0.05), quad_grid(1, 3, 0.05)]
    result = run_pack(meshes)

    assert result.error is None
    assert result.mesh_count == 2
    assert len(result.mesh_uvs(0)) == meshes[0].corner_count * 2
    assert len(result.mesh_uvs(1)) == meshes[1].corner_count * 2


def test_every_island_is_inside_the_tile() -> None:
    result = run_pack([quad_grid(3, 3, 0.05)], padding_texels=8, border_texels=8)

    assert result.error is None
    assert result.island_count == 9

    uvs = result.mesh_uvs(0)

    assert uvs.min() >= 0.0
    assert uvs.max() <= 1.0


def test_scale_to_fit_reports_its_scale_and_fill() -> None:
    result = run_pack([quad_grid(3, 3, 0.05)], scale_mode=native.SCALE_TO_FIT)

    assert result.error is None
    assert result.scale > 1.0
    assert 0.0 < result.fill <= 1.0


def test_a_pack_reports_how_many_candidates_it_tried() -> None:
    result = run_pack([quad_grid(3, 3, 0.05)])

    assert result.error is None
    assert result.packs_tried > 0


def test_preserve_reports_does_not_fit_when_the_islands_are_too_large() -> None:
    result = run_pack(
        [quad_grid(6, 6, 0.2)], scale_mode=native.SCALE_PRESERVE, resolution_x=256, resolution_y=256
    )

    assert result.error == "does_not_fit"


def test_nothing_selected_reports_no_islands() -> None:
    result = run_pack([quad_grid(2, 2, 0.05, selected=False)], selected_faces_only=True)

    assert result.error == "no_islands"


def test_the_same_input_packs_to_the_same_result() -> None:
    first = run_pack([quad_grid(3, 3, 0.05)], rotation_mode=native.ROTATION_STEPS, rotation_steps=4)
    second = run_pack([quad_grid(3, 3, 0.05)], rotation_mode=native.ROTATION_STEPS, rotation_steps=4)

    assert np.array_equal(first.mesh_uvs(0), second.mesh_uvs(0))


def test_the_thread_count_does_not_change_the_result() -> None:
    every_core = run_pack([quad_grid(3, 3, 0.05)], rotation_mode=native.ROTATION_STEPS, rotation_steps=4)
    one_thread = run_pack(
        [quad_grid(3, 3, 0.05)], rotation_mode=native.ROTATION_STEPS, rotation_steps=4, thread_count=1
    )

    assert np.array_equal(every_core.mesh_uvs(0), one_thread.mesh_uvs(0))


def test_fixed_density_puts_every_island_at_the_target() -> None:
    result = run_pack(
        [quad_grid(3, 3, 0.05)],
        scale_mode=native.SCALE_PRESERVE,
        normalize_density=True,
        density_mode=native.DENSITY_TARGET,
        density_target=96.0,
    )

    assert result.error is None
    assert abs(result.density_target - 96.0) < 1e-3
    assert abs(result.density_minimum - 96.0) < 0.1
    assert abs(result.density_maximum - 96.0) < 0.1


def test_fixed_density_normalises_across_every_mesh_in_the_pack() -> None:
    result = run_pack(
        [quad_grid(2, 2, 0.05), quad_grid(2, 2, 0.15)],
        scale_mode=native.SCALE_PRESERVE,
        normalize_density=True,
        density_target=64.0,
    )

    assert result.error is None
    assert result.island_count == 8
    assert abs(result.density_maximum - result.density_minimum) < 0.1


# Scale to Fit scales the whole layout to fill the sheet, so an absolute density target has no effect. The
# islands are normalised to the mean of their measured densities, 25.6 and 76.8 px/m, which is 51.2 px/m.
def test_scale_to_fit_normalises_before_it_fills_the_sheet() -> None:
    result = run_pack(
        [quad_grid(2, 2, 0.05), quad_grid(2, 2, 0.15)],
        scale_mode=native.SCALE_TO_FIT,
        normalize_density=True,
        density_target=64.0,
    )

    assert result.error is None
    assert result.scale > 0.0
    assert abs(result.density_target - 51.2) < 0.01
    assert abs(result.density_maximum - result.density_minimum) < 0.1
    assert abs(result.density_mean - result.scale * result.density_target) < 0.1


def test_preserve_reports_the_density_the_islands_already_have() -> None:
    result = run_pack(
        [quad_grid(2, 2, 0.05)], scale_mode=native.SCALE_PRESERVE, resolution_x=512, resolution_y=512
    )

    assert result.error is None
    # A 0.05 by 0.05 island on a 512 by 512 sheet, over one square metre, has a density of 0.05 × 512 = 25.6 px/m.
    assert abs(result.density_mean - 25.6) < 1e-2


def test_marked_islands_are_placed_on_top_of_each_other() -> None:
    mesh = quad_grid(3, 1, 0.1, stack_groups={0: 1, 2: 1})
    result = run_pack(
        [mesh], scale_mode=native.SCALE_PRESERVE, stack_enabled=True, resolution_x=256, resolution_y=256
    )

    assert result.error is None
    assert result.stacked_count == 1

    uvs = result.mesh_uvs(0).reshape(-1, 2)
    representative = uvs[0:4]
    member = uvs[8:12]

    assert np.allclose(representative.min(axis=0), member.min(axis=0), atol=1e-4)
    assert np.allclose(representative.max(axis=0), member.max(axis=0), atol=1e-4)


def test_stacking_disabled_ignores_the_marks() -> None:
    mesh = quad_grid(3, 1, 0.1, stack_groups={0: 1, 2: 1})
    result = run_pack([mesh], scale_mode=native.SCALE_PRESERVE, resolution_x=256, resolution_y=256)

    assert result.error is None
    assert result.stacked_count == 0


# The first island stays in the 0 to 1 tile. Each other member is
# placed one more whole tile along X than the member before it.
def test_the_tile_offset_moves_members_outside_the_first_tile() -> None:
    mesh = quad_grid(3, 1, 0.1, stack_groups={0: 1, 1: 1, 2: 1})
    result = run_pack(
        [mesh],
        scale_mode=native.SCALE_PRESERVE,
        stack_enabled=True,
        stack_offset=native.STACK_OFFSET_X,
        resolution_x=256,
        resolution_y=256,
    )

    assert result.error is None
    assert result.stacked_count == 2

    uvs = result.mesh_uvs(0).reshape(-1, 2)
    representative = uvs[0:4]

    assert representative.min() >= 0.0 and representative.max() <= 1.0

    for member, tiles in ((uvs[4:8], 1.0), (uvs[8:12], 2.0)):
        assert abs(member[:, 0].min() - representative[:, 0].min() - tiles) < 1e-4
        assert abs(member[:, 1].min() - representative[:, 1].min()) < 1e-4


def test_a_pinned_island_keeps_its_uvs() -> None:
    result = run_pack(
        [quad_grid(3, 3, 0.05, pinned=[4])],
        scale_mode=native.SCALE_PRESERVE,
        lock_mode=native.LOCK_PINNED,
        resolution_x=256,
        resolution_y=256,
    )

    assert result.error is None
    assert result.locked_count == 1

    uvs = result.mesh_uvs(0).reshape(-1, 2)
    expected = np.array([[0.1, 0.1], [0.15, 0.1], [0.15, 0.15], [0.1, 0.15]], dtype=np.float32)

    assert np.allclose(uvs[16:20], expected, atol=1e-7)


def test_pins_are_ignored_when_locking_is_off() -> None:
    result = run_pack(
        [quad_grid(3, 3, 0.05, pinned=[4])], scale_mode=native.SCALE_PRESERVE, resolution_x=256, resolution_y=256
    )

    assert result.error is None
    assert result.locked_count == 0


def test_island_selection_names_the_fully_selected_islands() -> None:
    mesh = quad_grid(3, 1, 0.1, uv_selected=[0, 2], stack_groups={1: 5})
    selection = native.island_selection([mesh], native.PackSettings(resolution_x=256, resolution_y=256))

    assert selection.mesh_count == 1
    assert selection.island_count == 3
    assert list(selection.selected) == [True, False, True]
    assert list(selection.stack_groups) == [0, 5, 0]
    assert list(selection.mesh_polygons(0)) == [0, 1, 2]


def run_solve(
    meshes: list[native.PackMesh], solve: dict[str, Any] | None = None, **settings: Any
) -> native.SolveResult:
    settings.setdefault("resolution_x", 1024)
    settings.setdefault("resolution_y", 1024)
    settings.setdefault("scale_mode", native.SCALE_PRESERVE)
    settings.setdefault("normalize_density", True)
    settings.setdefault("density_mode", native.DENSITY_TARGET)
    settings.setdefault("padding_texels", 4)
    settings.setdefault("border_texels", 4)

    options: dict[str, Any] = {
        "padding_mode": native.PADDING_MANUAL,
        "minimum_size": 64,
        "maximum_size": 1024,
        "search_seconds": 0.0,
    }
    options.update(solve or {})

    job = native.SolveJob(meshes, native.PackSettings(**settings), native.SolveSettings(**options))
    job.start()

    return job.take_result()


def test_the_solver_returns_a_size_that_packs() -> None:
    result = run_solve([quad_grid(3, 3, 0.05)], density_target=48.0)

    assert result.error is None
    assert result.winner is not None
    assert result.packs_run > 0

    winner = result.candidates[result.winner]

    assert winner.status == "fits"
    assert 0.0 < winner.fill <= 1.0

    repack = run_pack(
        [quad_grid(3, 3, 0.05)],
        scale_mode=native.SCALE_PRESERVE,
        normalize_density=True,
        density_target=48.0,
        padding_texels=4,
        border_texels=4,
        resolution_x=winner.resolution_x,
        resolution_y=winner.resolution_y,
    )

    assert repack.error is None


def test_a_tolerance_only_reports_sizes_that_work() -> None:
    exact = run_solve([quad_grid(3, 3, 0.05)], density_target=48.0)
    tolerant = run_solve([quad_grid(3, 3, 0.05)], solve={"tolerance": 0.25}, density_target=48.0)

    assert all(candidate.status in ("fits", "within_tolerance") for candidate in tolerant.candidates)
    assert any(candidate.status == "fits" for candidate in tolerant.candidates)
    assert exact.winner is not None and tolerant.winner is not None

    exact_winner = exact.candidates[exact.winner]
    tolerant_winner = tolerant.candidates[tolerant.winner]

    assert (
        tolerant_winner.resolution_x * tolerant_winner.resolution_y
        <= exact_winner.resolution_x * exact_winner.resolution_y
    )


def test_the_solver_refuses_a_pack_that_is_not_at_a_fixed_target_density() -> None:
    result = run_solve([quad_grid(2, 2, 0.05)], normalize_density=False, density_target=48.0)

    assert result.error == "no_target"
    assert result.winner is None


# Automatic padding grows with the size of the sheet. So if the safety gutter is large enough, no size fits.
def test_an_impossible_safety_gutter_is_named() -> None:
    result = run_solve(
        [quad_grid(4, 4, 0.05)],
        solve={"padding_mode": native.PADDING_AUTOMATIC, "smallest_useful_size": 16, "safety_gutter": 16},
        density_target=48.0,
    )

    assert result.error is None
    assert result.winner is None
    assert result.packs_run == 0
    assert "Safety Gutter" in (result.message or "")


def test_automatic_padding_doubles_per_protected_mip_level() -> None:
    for width, height, gutter, expected in [
        (2048, 2048, 2, (32, 16)),
        (1024, 1024, 2, (16, 8)),
        (128, 128, 3, (3, 2)),
        (64, 64, 2, (2, 1)),
        (2048, 256, 2, (32, 16)),
    ]:
        assert native.automatic_padding(width, height, 128, gutter) == expected, (width, height)


# A 1024 sheet is searched on a grid of 512 cells, half the texel resolution, so the layout
# is settled on the texel grid afterwards. The settle is only kept if it packs tighter.
def test_scale_to_fit_settles_a_layout_searched_on_a_coarser_grid() -> None:
    coarse = run_pack([quad_grid(3, 3, 0.05)], resolution_x=1024, resolution_y=1024)
    fine = run_pack([quad_grid(3, 3, 0.05)], resolution_x=512, resolution_y=512)
    uvs = coarse.mesh_uvs(0)

    assert coarse.error is None
    assert coarse.settle_failure is None
    assert uvs.min() >= 0.0 and uvs.max() <= 1.0
    assert coarse.fill > fine.fill


# If the settle packs no tighter than the search did, the search's layout is kept and
# the reason is reported. With Preserve, these islands are no tighter after the settle.
def test_preserve_keeps_the_search_layout_when_the_settle_is_no_tighter() -> None:
    result = run_pack([quad_grid(3, 3, 0.05)], scale_mode=native.SCALE_PRESERVE, resolution_x=1024, resolution_y=1024)

    assert result.error is None
    assert (result.settle_failure or "").startswith("the texel grid packed no tighter than the search grid")


def test_a_search_at_texel_resolution_needs_no_settle() -> None:
    result = run_pack([quad_grid(3, 3, 0.05)], grid_factor=1.0)

    assert result.settle_failure == "the search already ran at texel resolution"


# The search runs until it is stopped, so the time budgets are far longer than the test.
UNBOUNDED_SECONDS = 600.0

# How long a test waits for the search to publish its first layout before it fails.
WAIT_SECONDS = 30.0


def test_a_stopped_pack_keeps_the_best_layout_it_found() -> None:
    settings = native.PackSettings(512, 512, search_seconds=UNBOUNDED_SECONDS, stall_seconds=UNBOUNDED_SECONDS)
    job = native.PackJob([quad_grid(3, 3, 0.05)], settings)
    job.start()
    deadline = time.monotonic() + WAIT_SECONDS

    while job.take_improvement() is None:
        assert time.monotonic() < deadline, "The search published no layout"

    packs, elapsed_ms, fill, scale, time_to_best_ms, improvements = job.stats()
    job.stop()
    result = job.take_result()

    assert result.error is None
    assert result.packs_tried > 0 and packs > 0
    assert elapsed_ms >= 0 and time_to_best_ms >= 0
    assert 0.0 < fill <= 1.0 and scale > 0.0
    assert improvements > 0


def test_a_pack_job_runs_once_and_gives_its_result_once() -> None:
    job = native.PackJob([quad_grid(2, 2, 0.05)], native.PackSettings(256, 256, search_seconds=0.0, round_limit=1))

    assert not job.is_finished()

    with pytest.raises(RuntimeError, match="this job has no result to take"):
        job.take_result()

    job.start()

    with pytest.raises(RuntimeError, match="this job has already been started"):
        job.start()

    assert job.take_result().error is None

    with pytest.raises(RuntimeError, match="this job has no result to take"):
        job.take_result()


def test_a_mesh_index_outside_the_pack_is_refused() -> None:
    result = run_pack([quad_grid(2, 2, 0.05)])
    selection = native.island_selection([quad_grid(1, 1, 0.1)], native.PackSettings(256, 256))

    with pytest.raises(RuntimeError, match="mesh index out of range"):
        result.mesh_uvs(1)

    with pytest.raises(RuntimeError, match="mesh index out of range"):
        selection.mesh_polygons(1)


# If a solve is cancelled, the sizes it did not try are left off the
# report, so a size is never reported as the winner without a trial pack.
def test_a_solve_cancelled_before_it_starts_reports_no_winner() -> None:
    settings = native.PackSettings(
        1024, 1024, scale_mode=native.SCALE_PRESERVE, normalize_density=True, density_target=48.0
    )
    solve = native.SolveSettings(
        padding_mode=native.PADDING_MANUAL, minimum_size=64, maximum_size=8192, search_seconds=UNBOUNDED_SECONDS
    )
    job = native.SolveJob([quad_grid(3, 3, 0.05)], settings, solve)
    job.cancel()
    job.start()
    result = job.take_result()

    assert result.error is None
    assert result.winner is None
    assert result.packs_run == 0
    assert result.candidates == []


def test_a_solve_reports_its_progress_in_trial_packs() -> None:
    settings = native.PackSettings(
        1024, 1024, scale_mode=native.SCALE_PRESERVE, normalize_density=True, density_target=48.0
    )
    solve = native.SolveSettings(padding_mode=native.PADDING_MANUAL, minimum_size=64, maximum_size=1024)
    job = native.SolveJob([quad_grid(3, 3, 0.05)], settings, solve)
    job.start()
    result = job.take_result()
    done, total = job.progress()

    assert result.winner is not None
    assert 0 < done <= total


def test_a_solve_job_runs_once_and_gives_its_result_once() -> None:
    job = native.SolveJob([quad_grid(2, 2, 0.05)], native.PackSettings(256, 256), native.SolveSettings())

    with pytest.raises(RuntimeError, match="this job has no result to take"):
        job.take_result()

    job.start()

    with pytest.raises(RuntimeError, match="this job has already been started"):
        job.start()

    job.take_result()

    assert not job.is_finished()
