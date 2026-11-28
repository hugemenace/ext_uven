//
//     ▗ ▐▖  ▂▏  ▃▅ ▄▇▛▀▔
//    ▕█▁█▏▟▘▓▌▗▓▀▁ █▙▅▏
//    ▟█▜▓▕█▕█▘▓▘▝▒▏█▒▃▄▖ ▂           ▁  ▂▂▃▅▆▇▛
//    ▟▌▟▌▕█▓▀ ▜▅▆▛ ▀▀▔▔ ▟▓▏  ▅▅   ▄▇█▓▀▐██▛▀▀▔
//    ▔▏▓▘▕▃   ▁▂▂▄▄ ▃  ▗█▛  ▟█▓ ▕██▀▔  ▓█▂▃▖
//   ▗▆▖  ▓█▏▗▇█▒▛▀▔▐█▙ ▟▓▏ ▟█▜█▂▟█▏    ██▀▀▔
//   ███▏▟██▏▟█▒▂▂  ▓██▌█▛▗▆███▒▛▜█▄▂▂▃▃█▙▄▄▄▄▏
//  ▗██▒▓███▏██▓▛▘ ▕█████▌▐█▀▔▐█▙ ▀▜▓▛▀▔▀▀▀▀▔▔
//  ▟█▘██▛▓█▏█▙▂▂▃▃▕██░██▏▝▘  ▕██
//  █▌ ▝▘ ██▏▜▛▛▀▀▔ ▔▔ ▐█▏
//  ▝▏    ▜█▖
//        ▝█▏
//
// UVen: Ray-traced map and texture baker with fast GPU UV packing
// Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
// ~~~


import shared.gpu;
import shared.raster;


// The visibility pass on Metal, which has no conservative rasteriser and, on its first GPUs, no 64-bit atomic.
// The host sorts the UV triangles into bins of `BIN_SIZE` by `BIN_SIZE` subtexels by their bounds, and each
// workgroup is one bin, with one thread per subtexel. Each thread clips every triangle of its bin against its
// own subtexel, as the fragment shader does for each fragment, and writes the same `winners` and `totals` for
// the resolve. A thread owns its subtexel, so the maximum and the sum need no atomic. Both are also
// independent of the order the triangles are visited in, so the result is the same as the fragment shader's.

// Every workgroup is one bin, so a bin is as many subtexels as a workgroup has threads.
static const uint BIN_SIZE = 8;

[[vk::binding(0, 0)]] StructuredBuffer<RasterTriangle> triangles;
// Where each bin's triangles start in `bin_triangles`, with one more entry after the last bin, where they end.
[[vk::binding(1, 0)]] StructuredBuffer<uint> bin_starts;
[[vk::binding(2, 0)]] StructuredBuffer<uint> bin_triangles;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint64_t> winners;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> totals;

[[vk::push_constant]] ConstantBuffer<RasterTile> tile;


[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 group: SV_GroupID, uint3 lane: SV_GroupThreadID) {
    uint bin = group.x;
    uint bins_across = (tile.width + BIN_SIZE - 1) / BIN_SIZE;
    uint local_x = (bin % bins_across) * BIN_SIZE + lane.x % BIN_SIZE;
    uint local_y = (bin / bins_across) * BIN_SIZE + lane.x / BIN_SIZE;

    // The bins at the right and bottom edges of a tile can reach past it.
    if (local_x >= tile.width || local_y >= tile.height) {
        return;
    }

    float2 minimum = float2(tile.first_x + local_x, tile.first_y + local_y);
    uint64_t best = 0;
    uint total = 0;

    for (uint entry = bin_starts[bin]; entry < bin_starts[bin + 1]; entry++) {
        uint index = bin_triangles[entry];
        RasterTriangle raster = triangles[index];
        float2 corners[3] = { raster.a, raster.b, raster.c };

        if (abs(signed_area(corners)) < DEGENERATE_AREA) {
            continue;
        }

        float covered = unit_square_overlap(corners, minimum);

        if (covered <= 0.0) {
            continue;
        }

        total += uint(covered * COVERAGE_SCALE);

        // The same key as the fragment shader's, so a tie goes to the lower index here too.
        best = max(best, (uint64_t(asuint(covered)) << 32) | uint64_t(~index));
    }

    // Every subtexel of the tile is written, so neither buffer needs clearing first.
    uint slot = local_y * tile.width + local_x;

    winners[slot] = best;
    totals[slot] = total;
}
