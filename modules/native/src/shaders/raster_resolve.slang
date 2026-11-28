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


import shared.bake;
import shared.gpu;
import shared.raster;


// Coverage above this is more surface than a subtexel can hold, so two islands are on the same
// texels. Clipping error alone stays far below it (`OVERLAP_THRESHOLD` in `conservative.rs`).
static const float OVERLAP_THRESHOLD = 1.001;


struct ResolveTile {
    uint first_x;
    uint first_y;
    uint width;
    uint height;
    uint ssaa;
    uint texel_width;
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterTriangle> triangles;
[[vk::binding(1, 0)]] StructuredBuffer<uint64_t> winners;
[[vk::binding(2, 0)]] StructuredBuffer<uint> totals;
[[vk::binding(3, 0)]] RWStructuredBuffer<RasterSample> samples;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> overlaps;

[[vk::push_constant]] ConstantBuffer<ResolveTile> tile;


float2 clamp_to_triangle(float2 bary) {
    float u = clamp(bary.x, 0.0, 1.0);
    float v = clamp(bary.y, 0.0, 1.0);
    float total = u + v;

    if (total > 1.0) {
        return float2(u / total, v / total);
    }

    return float2(u, v);
}


// The barycentric of the nearest point on the triangle, for a centre outside it: the centre of a
// square that the triangle only clips a corner from is outside the triangle, and the extrapolated
// weights would put the sampled position off the surface. Everything after this interpolates with
// these weights, so they are clamped onto the triangle and not assumed to be in range.
float2 closest_point_barycentric(float2 corners[3], float2 location) {
    float2 best = float2(0.0, 0.0);
    float best_distance = 1e30;

    for (uint corner = 0; corner < 3; corner++) {
        float2 start = corners[corner];
        float2 end = corners[(corner + 1) % 3];
        float2 edge = end - start;
        float length_squared = dot(edge, edge);
        float2 position = start;

        if (length_squared > 0.0) {
            position = start + edge * clamp(dot(edge, location - start) / length_squared, 0.0, 1.0);
        }

        float2 offset = location - position;
        float distance = dot(offset, offset);

        if (distance < best_distance) {
            best_distance = distance;
            best = position;
        }
    }

    return clamp_to_triangle(barycentric(corners, best));
}


[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id: SV_DispatchThreadID) {
    uint slot = id.x;

    if (slot >= tile.width * tile.height) {
        return;
    }

    RasterSample answer;
    answer.bary = float2(0.0, 0.0);
    answer.coverage = 0.0;
    answer.triangle = EMPTY;

    uint64_t winner = winners[slot];

    // The key's coverage half is a positive float's bit pattern, so a subtexel that a
    // triangle covers can never have a key of zero, and an uncovered one always does.
    if (winner != 0) {
        uint index = ~uint(winner & 0xffffffff);
        RasterTriangle raster = triangles[index];
        float2 corners[3] = { raster.a, raster.b, raster.c };

        uint local_x = slot % tile.width;
        uint local_y = slot / tile.width;
        float2 centre = float2(tile.first_x + local_x, tile.first_y + local_y) + 0.5;
        // Recomputed here and not carried through the raster: a fragment cannot store a barycentric beside
        // its atomic max without a second write that the atomic does not cover, and two triangles covering a
        // subtexel in an unpredictable order would leave the winner's index beside the loser's barycentric.
        float2 bary = barycentric(corners, centre);
        float total = float(totals[slot]);

        answer.bary = is_inside(bary) ? bary : closest_point_barycentric(corners, centre);
        answer.coverage = min(total / COVERAGE_SCALE, 1.0);
        answer.triangle = index;

        // Counted in texels and not subtexels, because the warning is in texels. It is a
        // max of one and not a count, so a texel whose subtexels overlap many times is
        // still one texel, and the result does not depend on how many invocations reach it.
        if (total > OVERLAP_THRESHOLD * COVERAGE_SCALE) {
            InterlockedMax(overlaps[(local_y / tile.ssaa) * tile.texel_width + (local_x / tile.ssaa)], 1u);
        }
    }

    samples[slot] = answer;
}
