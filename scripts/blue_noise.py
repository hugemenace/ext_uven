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


# Generates `modules/native/src/image/blue_noise_256.bin`, the dither mask the encoder embeds. The mask is
# committed, and this script is run by hand, not by the build. The script exists to make the mask reproducible:
#
#     python scripts/blue_noise.py
#
# The method is void-and-cluster (Ulichney 1993). Every threshold level of the finished
# mask is a blue noise pattern, so it can be used as a rounding offset: quantizing
# against it keeps the error at high frequencies at every signal level, not just one.

import numpy as np

from pathlib import Path


SIZE = 256

# Ulichney's filter. `SIGMA` sets how far the cluster and void searches reach. At `RADIUS`, the
# Gaussian is small enough to truncate, so convolving over the whole torus would change nothing.
SIGMA = 1.9
RADIUS = 8

# A tenth of the pixels, which is well inside the range where the initial pattern converges.
INITIAL_FRACTION = 10

SEED = 20260905

OUTPUT = Path(__file__).parents[1] / "modules" / "native" / "src" / "image" / "blue_noise_256.bin"


def gaussian() -> np.ndarray:
    offsets = np.arange(-RADIUS, RADIUS + 1)
    x, y = np.meshgrid(offsets, offsets, indexing="ij")

    return np.exp(-(x**2 + y**2) / (2.0 * SIGMA**2)).astype(np.float32)


KERNEL = gaussian()


# The kernel wraps around the edges, so the mask tiles without a seam in its spectrum.
# That is why the tile can be repeated, and why a random offset per tile would be
# wrong: the continuity is in the noise itself, not in where the tile is placed.
def splat(energy: np.ndarray, position: tuple[int, int], sign: float) -> None:
    rows = (position[0] + np.arange(-RADIUS, RADIUS + 1)) % SIZE
    columns = (position[1] + np.arange(-RADIUS, RADIUS + 1)) % SIZE

    energy[np.ix_(rows, columns)] += sign * KERNEL


def unravel(index: int) -> tuple[int, int]:
    return (index // SIZE, index % SIZE)


def tightest_cluster(binary: np.ndarray, energy: np.ndarray) -> tuple[int, int]:
    return unravel(int(np.where(binary, energy, -np.inf).argmax()))


def largest_void(binary: np.ndarray, energy: np.ndarray) -> tuple[int, int]:
    return unravel(int(np.where(binary, np.inf, energy).argmin()))


# The prototype pattern: points are scattered at random, then the most clustered point
# is moved into the largest void, until the move would put it back where it was.
def prototype() -> tuple[np.ndarray, np.ndarray]:
    generator = np.random.default_rng(SEED)
    binary = np.zeros((SIZE, SIZE), dtype=bool)
    energy = np.zeros((SIZE, SIZE), dtype=np.float32)

    chosen = generator.choice(SIZE * SIZE, size=SIZE * SIZE // INITIAL_FRACTION, replace=False)

    for index in chosen:
        position = unravel(int(index))
        binary[position] = True
        splat(energy, position, 1.0)

    while True:
        cluster = tightest_cluster(binary, energy)
        binary[cluster] = False
        splat(energy, cluster, -1.0)

        void = largest_void(binary, energy)

        if void == cluster:
            binary[cluster] = True
            splat(energy, cluster, 1.0)

            return binary, energy

        binary[void] = True
        splat(energy, void, 1.0)


# Ulichney ranks in three phases, and the third swaps the roles of ones and zeros. With a
# linear filter on a torus, the third phase is the same as the second: the kernel sums to the
# same constant everywhere, so the complement's energy is `constant − energy`, and the
# tightest cluster of zeros is the largest void of ones. So phases two and three are one loop.
def ranks() -> np.ndarray:
    initial, initial_energy = prototype()
    ordering = np.zeros((SIZE, SIZE), dtype=np.int32)
    placed = int(initial.sum())

    binary = initial.copy()
    energy = initial_energy.copy()

    for rank in range(placed - 1, -1, -1):
        cluster = tightest_cluster(binary, energy)
        binary[cluster] = False
        splat(energy, cluster, -1.0)
        ordering[cluster] = rank

    binary = initial.copy()
    energy = initial_energy.copy()

    for rank in range(placed, SIZE * SIZE):
        void = largest_void(binary, energy)
        binary[void] = True
        splat(energy, void, 1.0)
        ordering[void] = rank

    return ordering


def main() -> None:
    ordering = ranks()

    # 65536 ranks become 256 levels, so every byte value occurs exactly 256 times.
    # The mask is then uniform over the unit interval, so the offset is unbiased.
    mask = (ordering >> 8).astype(np.uint8)

    OUTPUT.write_bytes(mask.tobytes())

    print(f"wrote {OUTPUT} ({mask.size} bytes)")


if __name__ == "__main__":
    main()
