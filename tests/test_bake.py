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


import math
import pytest
import numpy as np

from pathlib import Path
from tests.native_module import NEEDS_GPU, native
from tests.bake_scenes import (
    RGBA, CAGE_DEPTH, SHEET_SIZE, EDGE_TEXELS, SIXTEEN_BIT_MAXIMUM, EIGHT_BIT_MAXIMUM, run_bake, interior, low_plane,
    texel_values, plane, group, encoded_unit, encoded_component,
)


pytestmark = NEEDS_GPU

MAP_NAMES = sorted(name for name in dir(native) if name.startswith("MAP_"))

# A scalar map is written as grey and alpha. A vector or colour map is written as RGBA.
SCALAR_MAPS = {
    "MAP_HEIGHT",
    "MAP_WIREFRAME",
    "MAP_AMBIENT_OCCLUSION",
    "MAP_THICKNESS",
    "MAP_CURVATURE",
    "MAP_CONVEXITY",
    "MAP_CONCAVITY",
    "MAP_EXPOSURE",
}
GREY_ALPHA = 2

# The high-poly slopes up along one axis by this much per unit, so its normal is (-SLOPE, 0, 1) normalised.
SLOPE = 0.2

# An open plane has nothing over it, but a ray that leaves at a grazing angle can still hit the plane's edge.
OPEN_OCCLUSION_MINIMUM = 240

RIDGE_HEIGHT = 0.1
RIDGE_FALLOFF = 0.02

# A high-poly this far above the low-poly is past where a cage this deep starts its rays, so every ray along
# the cage misses it, and within the cage's whole depth, where the closest-surface search still finds it.
NEAREST_GAP = 0.07
NEAREST_CAGE = 0.05

# Low enough that neither curvature bake at two sizes clips, so the brightest texel reads the curvature it was given.
LOCKED_CURVATURE_SCALE = 0.3


def rotation_about_x(angle: float) -> np.ndarray:
    cosine, sine = math.cos(angle), math.sin(angle)

    return np.array([[1.0, 0.0, 0.0], [0.0, cosine, -sine], [0.0, sine, cosine]], dtype=np.float32)


def rotation_about_z(angle: float) -> np.ndarray:
    cosine, sine = math.cos(angle), math.sin(angle)

    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def bumpy(x: float, y: float) -> float:
    return 0.03 * math.sin(x * 6.0) * math.sin(y * 6.0)


def sloped_along_x(x: float, y: float) -> float:
    return SLOPE * x


def sloped_along_y(x: float, y: float) -> float:
    return SLOPE * y


def slope_normal() -> tuple[float, float]:
    length = math.hypot(SLOPE, 1.0)

    return -SLOPE / length, 1.0 / length


@pytest.mark.parametrize("name", MAP_NAMES)
def test_every_map_writes_its_file_at_the_requested_size(tmp_path: Path, name: str) -> None:
    result, (image,) = run_bake(tmp_path, [getattr(native, name)], [group(plane(12, bumpy))])
    channels = GREY_ALPHA if name in SCALAR_MAPS else RGBA

    assert result.error is None
    assert image.shape == (SHEET_SIZE, SHEET_SIZE, channels)
    assert (result.resolution_x, result.resolution_y) == (SHEET_SIZE, SHEET_SIZE)


def test_one_bake_writes_every_map_it_was_asked_for_in_order(tmp_path: Path) -> None:
    maps = [getattr(native, name) for name in MAP_NAMES]
    result, images = run_bake(tmp_path, maps, [group(plane(12, bumpy))])

    assert result.error is None
    assert result.output_paths == [str(tmp_path / f"map_{index}.png") for index in range(len(maps))]
    assert result.output_path == result.output_paths[0]
    assert len(images) == len(maps)


def test_the_same_bake_writes_the_same_bytes(tmp_path: Path) -> None:
    maps = [getattr(native, name) for name in MAP_NAMES]
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    run_bake(first, maps, [group(plane(12, bumpy))])
    run_bake(second, maps, [group(plane(12, bumpy))])

    for index in range(len(maps)):
        name = f"map_{index}.png"

        assert (first / name).read_bytes() == (second / name).read_bytes(), MAP_NAMES[index]


def test_every_texel_of_a_covered_sheet_is_hit(tmp_path: Path) -> None:
    result, _ = run_bake(tmp_path, [native.MAP_NORMAL], [group(plane(12, bumpy))])

    assert result.valid_texels == SHEET_SIZE * SHEET_SIZE
    assert result.hits == result.valid_texels
    assert result.misses == 0
    assert result.triangles_outside == 0


def test_a_flat_high_poly_gives_the_neutral_tangent_normal(tmp_path: Path) -> None:
    _, (image,) = run_bake(tmp_path, [native.MAP_NORMAL], [group(plane(4))])
    neutral = [encoded_component(0.0), encoded_component(0.0), encoded_component(1.0), EIGHT_BIT_MAXIMUM]

    assert texel_values(image).tolist() == [neutral]


def test_a_sloped_high_poly_is_encoded_with_its_own_normal(tmp_path: Path) -> None:
    across, up = slope_normal()
    _, (along_x,) = run_bake(tmp_path, [native.MAP_NORMAL], [group(plane(8, sloped_along_x))])
    _, (along_y,) = run_bake(tmp_path, [native.MAP_NORMAL], [group(plane(8, sloped_along_y))])
    level = encoded_component(0.0)

    assert texel_values(interior(along_x)).tolist() == [
        [encoded_component(across), level, encoded_component(up), EIGHT_BIT_MAXIMUM]
    ]
    assert texel_values(interior(along_y)).tolist() == [
        [level, encoded_component(across), encoded_component(up), EIGHT_BIT_MAXIMUM]
    ]


def test_sixteen_bits_keep_the_normal_at_full_precision(tmp_path: Path) -> None:
    across, up = slope_normal()
    _, (image,) = run_bake(tmp_path, [native.MAP_NORMAL], [group(plane(8, sloped_along_x))], bit_depth=16)
    expected = [
        encoded_component(across, SIXTEEN_BIT_MAXIMUM),
        encoded_component(0.0, SIXTEEN_BIT_MAXIMUM),
        encoded_component(up, SIXTEEN_BIT_MAXIMUM),
        SIXTEEN_BIT_MAXIMUM,
    ]

    assert texel_values(interior(image)).tolist() == [expected]


@pytest.mark.parametrize(("flip", "channel"), [("flip_x", 0), ("flip_y", 1), ("flip_z", 2)])
def test_each_flip_inverts_only_its_own_channel(tmp_path: Path, flip: str, channel: int) -> None:
    high = plane(8, lambda x, y: SLOPE * (x + y))
    _, (plain,) = run_bake(tmp_path, [native.MAP_NORMAL], [group(high)])
    _, (flipped,) = run_bake(tmp_path, [native.MAP_NORMAL], [group(high)], **{flip: True})
    plain_texel = texel_values(interior(plain))[0].astype(int)
    flipped_texel = texel_values(interior(flipped))[0].astype(int)
    others = [index for index in range(3) if index != channel]

    assert flipped_texel[channel] == EIGHT_BIT_MAXIMUM - plain_texel[channel]
    assert flipped_texel[others].tolist() == plain_texel[others].tolist()


def test_the_material_id_map_colours_each_slot_with_its_hue(tmp_path: Path) -> None:
    high = plane(8, materials=lambda column, row: 0 if column < 4 else 1)
    _, (image,) = run_bake(tmp_path, [native.MAP_MATERIAL_ID], [group(high)])
    left = texel_values(image[:, : SHEET_SIZE // 2 - 1])
    right = texel_values(image[:, SHEET_SIZE // 2 + 1 :])

    for texels, slot in ((left, 0), (right, 1)):
        hue = [encoded_unit(value) for value in native.hue_colour(slot)]

        assert texels.tolist() == [[*hue, EIGHT_BIT_MAXIMUM]]


def test_the_viewport_id_source_uses_the_colours_it_was_given(tmp_path: Path) -> None:
    colours = np.array([0.2, 0.4, 0.6], dtype=np.float32)
    _, (image,) = run_bake(
        tmp_path,
        [native.MAP_MATERIAL_ID],
        [group(plane(4, materials=lambda column, row: 0))],
        id_source=native.ID_SOURCE_VIEWPORT,
        material_colours=colours,
    )

    assert texel_values(image).tolist() == [[*(encoded_unit(float(value)) for value in colours), EIGHT_BIT_MAXIMUM]]


def test_the_object_id_map_colours_a_lone_object_with_the_first_hue(tmp_path: Path) -> None:
    _, (image,) = run_bake(tmp_path, [native.MAP_OBJECT_ID], [group(plane(4))])
    hue = [encoded_unit(value) for value in native.hue_colour(0)]

    assert texel_values(image).tolist() == [[*hue, EIGHT_BIT_MAXIMUM]]


@pytest.mark.parametrize("corners", [False, True])
def test_the_transfer_map_copies_the_high_polys_attribute(tmp_path: Path, corners: bool) -> None:
    colour = (0.25, 0.5, 0.75, 1.0)
    high = plane(4, attribute=colour, attribute_corners=corners)
    _, (image,) = run_bake(tmp_path, [native.MAP_TRANSFER], [group(high)])

    assert texel_values(image).tolist() == [[encoded_unit(value) for value in colour]]


# An automatic height range is fitted to the largest distance found. A locked range is centred on
# the low-poly surface, so an offset of half the extent is stored three quarters of the way up.
def test_the_height_map_reports_and_uses_its_range(tmp_path: Path) -> None:
    offset = 0.1
    automatic, (fitted,) = run_bake(tmp_path, [native.MAP_HEIGHT], [group(plane(4, lambda x, y: offset))])
    locked, (fixed,) = run_bake(
        tmp_path, [native.MAP_HEIGHT], [group(plane(4, lambda x, y: offset))], height_extent=offset * 2
    )

    assert automatic.height_extent == pytest.approx(offset)
    assert texel_values(fitted).tolist() == [[EIGHT_BIT_MAXIMUM, EIGHT_BIT_MAXIMUM]]
    assert locked.height_extent == pytest.approx(offset * 2)
    assert texel_values(fixed).tolist() == [[encoded_component(0.5), EIGHT_BIT_MAXIMUM]]


# The same asset at full and half size, with the low-poly and the cage scaled with it.
def bake_convexity(folder: Path, size: float, **settings: float) -> tuple[native.BakeResult, int]:
    baked = native.BakeGroup(
        plane(1, size=size),
        [plane(32, bumpy, size=size)],
        cage_maximum=CAGE_DEPTH * size,
        cage_inward=CAGE_DEPTH * size,
    )
    result, (image,) = run_bake(folder, [native.MAP_CONVEXITY], [baked], **settings)

    return result, int(interior(image)[..., 0].max())


# Curvature is measured in inverse scene units, so an asset at half the size has bends twice as tight. With the
# same locked scale, its map is twice as strong, and Auto Fit picks half the scale to give it the same strength.
def test_a_smaller_asset_needs_a_lower_curvature_scale(tmp_path: Path) -> None:
    _, full = bake_convexity(tmp_path, 1.0, curvature_scale=LOCKED_CURVATURE_SCALE)
    _, half = bake_convexity(tmp_path, 0.5, curvature_scale=LOCKED_CURVATURE_SCALE)
    full_fit, _ = bake_convexity(tmp_path, 1.0)
    half_fit, _ = bake_convexity(tmp_path, 0.5)

    assert 0 < full < EIGHT_BIT_MAXIMUM // 2
    assert half == pytest.approx(full * 2, abs=2)
    assert half_fit.curvature_scale == pytest.approx(full_fit.curvature_scale / 2, rel=1e-3)


# Two ridges along Y, 0.1 high at x = ¼ and x = ¾. The outer slopes are on the convex hull, and
# the middle of each inner slope is 0.05 inside it, so the image's columns read the hull directly.
def ridges(x: float, y: float) -> float:
    return RIDGE_HEIGHT * (1.0 - abs(4.0 * x % 2.0 - 1.0))


# The mean of the column of texels whose centres are nearest `x`, leaving out the rows at the sheet's edges.
def column(image: np.ndarray, x: float) -> int:
    return int(image[EDGE_TEXELS:-EDGE_TEXELS, int(x * SHEET_SIZE), 0].mean())


def test_exposure_distance_is_white_on_the_hull_and_black_inside_it(tmp_path: Path) -> None:
    _, (image,) = run_bake(
        tmp_path,
        [native.MAP_EXPOSURE],
        [group(plane(16, ridges))],
        exposure_mode=native.EXPOSURE_DISTANCE,
        exposure_falloff=RIDGE_FALLOFF,
    )

    assert column(image, 0.125) == EIGHT_BIT_MAXIMUM
    assert column(image, 0.375) == 0
    assert column(image, 0.625) == 0
    assert column(image, 0.875) == EIGHT_BIT_MAXIMUM


# The sheet's own edge is the sharpest edge of its hull, where the outer slope meets the underside. The count fades
# from that edge across the outer slope, and the inner slopes, which are inside the hull, touch in no orientation.
def test_exposure_contact_fades_from_the_hulls_sharpest_edge(tmp_path: Path) -> None:
    _, (image,) = run_bake(tmp_path, [native.MAP_EXPOSURE], [group(plane(16, ridges))], exposure_falloff=RIDGE_FALLOFF)

    assert column(image, 0.0) > column(image, 0.0625) > column(image, 0.125) > 0
    assert column(image, 0.375) == 0


def test_an_occluder_over_the_set_darkens_its_ambient_occlusion(tmp_path: Path) -> None:
    lid = plane(2, lambda x, y: 0.05, uvs=False)
    _, (open_plane,) = run_bake(tmp_path, [native.MAP_AMBIENT_OCCLUSION], [group(plane(4))])
    _, (covered,) = run_bake(tmp_path, [native.MAP_AMBIENT_OCCLUSION], [group(plane(4))], occluders=[lid])

    assert interior(open_plane)[..., 0].min() >= OPEN_OCCLUSION_MINIMUM
    assert interior(covered)[..., 0].max() < interior(open_plane)[..., 0].min()


def test_a_cage_that_does_not_reach_the_high_poly_reports_misses(tmp_path: Path) -> None:
    result, _ = run_bake(
        tmp_path,
        [native.MAP_NORMAL],
        [group(plane(4, lambda x, y: 0.2), cage_maximum=0.05, cage_inward=0.05)],
        hit_policy=native.HIT_CLOSEST,
    )

    assert result.error is None
    assert result.misses > 0
    assert result.hits + result.recovered + result.nearest + result.misses >= result.valid_texels


# The cache is keyed by a hash of each high-poly's positions, triangles
# and transform, so a second bake of the same geometry builds nothing new.
def test_the_cache_keeps_each_high_poly_by_its_contents(tmp_path: Path) -> None:
    native.clear_bvh_cache()
    run_bake(tmp_path, [native.MAP_NORMAL], [group(plane(4))])
    run_bake(tmp_path, [native.MAP_NORMAL], [group(plane(4))])

    assert native.bvh_cache_size() == 1

    run_bake(tmp_path, [native.MAP_NORMAL], [group(plane(5))])

    assert native.bvh_cache_size() == 2
    assert native.clear_bvh_cache() == 2
    assert native.bvh_cache_size() == 0


def test_clearing_an_empty_cache_drops_nothing() -> None:
    native.clear_bvh_cache()

    assert native.clear_bvh_cache() == 0


@pytest.mark.parametrize(
    ("low", "high", "maps", "error"),
    [
        (plane(1, uvs=False), plane(4), [native.MAP_POSITION], "no_uvs"),
        (plane(1, tangents=False), plane(4), [native.MAP_NORMAL], "no_tangents"),
    ],
)
def test_a_low_poly_that_cannot_be_baked_is_a_result(
    tmp_path: Path, low: native.BakeMesh, high: native.BakeMesh, maps: list[int], error: str
) -> None:
    group = native.BakeGroup(low, [high])
    result, images = run_bake(tmp_path, maps, [group])

    assert result.error == error
    assert images == []


def test_a_bake_with_no_groups_is_a_result(tmp_path: Path) -> None:
    result, _ = run_bake(tmp_path, [native.MAP_NORMAL], [])

    assert result.error == "no_triangles"


def test_a_cancelled_bake_reports_that_it_was_cancelled(tmp_path: Path) -> None:
    settings = native.BakeSettings(SHEET_SIZE, SHEET_SIZE, [native.MAP_NORMAL], [str(tmp_path / "normal.png")])
    job = native.BakeJob([group(plane(4))], settings)
    job.cancel()
    job.start()

    assert job.take_result().error == "cancelled"


def test_a_job_runs_once_and_gives_its_result_once(tmp_path: Path) -> None:
    settings = native.BakeSettings(SHEET_SIZE, SHEET_SIZE, [native.MAP_NORMAL], [str(tmp_path / "normal.png")])
    job = native.BakeJob([group(plane(4))], settings)

    assert not job.is_finished()

    with pytest.raises(RuntimeError, match="this job has no result to take"):
        job.take_result()

    job.start()

    with pytest.raises(RuntimeError, match="this job has already been started"):
        job.start()

    result = job.take_result()
    done, total = job.progress()

    assert result.error is None
    assert total > 0 and done == total

    with pytest.raises(RuntimeError, match="this job has no result to take"):
        job.take_result()


def test_a_bake_reports_the_phases_it_ran(tmp_path: Path) -> None:
    result, _ = run_bake(tmp_path, [native.MAP_NORMAL], [group(plane(4))])

    assert result.timings
    assert all(milliseconds >= 0.0 and calls > 0 for _, milliseconds, calls in result.timings)


def test_two_groups_share_one_sheet(tmp_path: Path) -> None:
    result, (image,) = run_bake(tmp_path, [native.MAP_OBJECT_ID], [group(plane(4)), group(plane(4))])

    assert result.error is None
    assert image.shape == (SHEET_SIZE, SHEET_SIZE, RGBA)


def test_an_unwrapped_low_poly_is_needed_for_every_group(tmp_path: Path) -> None:
    unwrapped = group(plane(4))
    flat = native.BakeGroup(plane(1, uvs=False), [plane(4)])
    result, _ = run_bake(tmp_path, [native.MAP_POSITION], [unwrapped, flat])

    assert result.error == "no_uvs"


def test_the_low_poly_helper_covers_the_whole_sheet() -> None:
    assert low_plane().triangle_count == 2


# The ray outcome map's colours for a clean hit and a miss, as `resolve_outcome.slang` writes them.
OUTCOME_HIT = (0.0, 0.62, 0.45)
OUTCOME_MISS = (1.0, 0.0, 1.0)


# Each texel takes the worst outcome among its rays, so a cage that reaches the high-poly is green everywhere, and
# one that falls short of it is magenta everywhere. Neither changes the counts, which come from the same rays.
@pytest.mark.parametrize(("cage", "colour"), [(CAGE_DEPTH, OUTCOME_HIT), (0.05, OUTCOME_MISS)])
def test_the_ray_outcome_map_colours_each_texel_by_its_worst_ray(
    tmp_path: Path, cage: float, colour: tuple[float, float, float]
) -> None:
    result, (image,) = run_bake(
        tmp_path,
        [native.MAP_RAY_OUTCOME],
        [group(plane(4, lambda x, y: 0.2), cage_maximum=cage, cage_inward=cage)],
        hit_policy=native.HIT_CLOSEST,
    )

    assert texel_values(image).tolist() == [[*(encoded_unit(value) for value in colour), EIGHT_BIT_MAXIMUM]]
    assert (result.misses > 0) == (colour == OUTCOME_MISS)
    assert result.dilated_texels == 0


# The ray outcome map is not dilated, so the texels outside the low-poly's island stay empty, while the
# normal map from the same bake fills them. The island covers a quarter of the sheet, in its corner.
def test_the_ray_outcome_map_leaves_the_texels_outside_the_islands_empty(tmp_path: Path) -> None:
    low = plane(1, uv_scale=0.5)
    baked = native.BakeGroup(low, [plane(4, bumpy)], cage_maximum=CAGE_DEPTH, cage_inward=CAGE_DEPTH)
    result, (outcomes, normals) = run_bake(tmp_path, [native.MAP_RAY_OUTCOME, native.MAP_NORMAL], [baked])
    outside = (slice(SHEET_SIZE // 2 + 1, None), slice(SHEET_SIZE // 2 + 1, None))

    assert result.dilated_texels > 0
    assert (normals[outside][..., 3] > 0).all()
    assert (outcomes[outside] == 0).all()


# The high-poly is above the cage's reach and within the closest-surface search, so every ray falls back to the
# closest surface. Rotating the low-poly and high-poly together, with the object space turned to match, must
# find the same point on the high-poly, so the object space Position map is the same, and so are the counts.
def test_a_closest_surface_hit_is_the_same_at_any_rotation(tmp_path: Path) -> None:
    def bake(rotation: np.ndarray) -> tuple[native.BakeResult, np.ndarray]:
        object_from_world = np.zeros((3, 4), dtype=np.float32)
        object_from_world[:, :3] = rotation.T
        baked = native.BakeGroup(
            plane(1, rotation=rotation),
            [plane(4, lambda x, y: NEAREST_GAP, rotation=rotation)],
            cage_maximum=NEAREST_CAGE,
            cage_inward=NEAREST_CAGE,
        )
        result, (image,) = run_bake(
            tmp_path,
            [native.MAP_POSITION],
            [baked],
            position_space=native.SPACE_OBJECT,
            object_from_world=object_from_world.ravel(),
            bit_depth=16,
        )

        return result, interior(image).astype(np.int64)

    turned = rotation_about_x(0.4) @ rotation_about_z(0.3)
    plain_result, plain = bake(np.identity(3, dtype=np.float32))
    turned_result, rotated = bake(turned)

    assert plain_result.nearest > 0 and plain_result.hits == 0
    assert (turned_result.hits, turned_result.nearest) == (plain_result.hits, plain_result.nearest)
    assert int(np.abs(plain - rotated).max()) <= 1
