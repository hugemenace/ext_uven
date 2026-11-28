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


import shared.raster;


struct Varying {
    float4 position : SV_Position;
    nointerpolation uint triangle : TEXCOORD0;
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterTriangle> triangles;
// The single triangle that gives each subtexel its barycentric, which is the triangle covering the
// most of it. The key packs the coverage above the complemented triangle index, so one `atomicMax`
// decides both: greater coverage wins, and on a tie the lower index wins. So on a tie the triangle
// already there is kept, and the result does not depend on the order the fragments arrive in.
[[vk::binding(1, 0)]] RWStructuredBuffer<uint64_t> winners;
// The sum of every triangle's coverage, so two triangles of one island that split a subtexel between them resolve
// as one covered subtexel, and not two half-weighted ones. It uses fixed point and an integer atomic, and never a
// float atomic, because an integer sum is exact and does not depend on order, and a float atomic add is neither.
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> totals;

[[vk::push_constant]] ConstantBuffer<RasterTile> tile;


[shader("fragment")]
void main(Varying input) {
    uint2 local = uint2(input.position.xy);

    // A conservative rasteriser may produce more fragments than requested, and a fragment outside the render area
    // would index another row's slot. Rejecting it here is simpler than relying on how generous each driver is.
    if (local.x >= tile.width || local.y >= tile.height) {
        return;
    }

    RasterTriangle raster = triangles[input.triangle];
    float2 corners[3] = { raster.a, raster.b, raster.c };

    if (abs(signed_area(corners)) < DEGENERATE_AREA) {
        return;
    }

    float2 minimum = float2(tile.first_x + local.x, tile.first_y + local.y);
    float covered = unit_square_overlap(corners, minimum);

    // Most of the extra fragments from overestimation return here: the triangle's
    // bounding box touches them, but the triangle covers none of them.
    if (covered <= 0.0) {
        return;
    }

    uint slot = local.y * tile.width + local.x;

    InterlockedAdd(totals[slot], uint(covered * COVERAGE_SCALE));

    // The coverage goes in as the float's own bit pattern and not as fixed point: a non-negative float orders
    // the same way as its bits read as an integer, so the comparison matches the CPU's exactly. `~triangle`
    // and not `triangle` makes a tie go to the lower index, and makes the key non-zero for every covering
    // triangle, which is how the resolve tells an uncovered subtexel from one covered by triangle zero.
    uint64_t claim = (uint64_t(asuint(covered)) << 32) | uint64_t(~input.triangle);

    InterlockedMax(winners[slot], claim);
}
