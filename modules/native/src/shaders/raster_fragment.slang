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
// UVen: GPU UV packing and hardware ray-traced texture baking
// Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
// ~~~


import shared.raster;


// Clipping a square by three half-planes can add one vertex per plane, so a result has at most
// seven vertices. The buffer has room for eight, as `MAX_CLIP_VERTICES` in `coverage.rs` does.
static const uint MAX_CLIP_VERTICES = 8;

// A UV triangle thinner than this in subtexel units has no usable barycentric, so it is dropped,
// to avoid dividing by its area (`DEGENERATE_AREA` in `conservative.rs`). It is rejected here and
// not left out of the buffer, because the sample's triangle index is an index into the mesh's own
// list, and a buffer with gaps would renumber every triangle after the first degenerate one.
static const float DEGENERATE_AREA = 1e-9;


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


float signed_area(float2 corners[3]) {
    return cross2(corners[1] - corners[0], corners[2] - corners[0]) * 0.5;
}


// Cross products of absolute subtexel coordinates reach millions on a large map, where a
// float step is coarser than the sliver of a border texel: the area then quantises to noise
// or to zero, and the outermost row of an island is lost. Shifting onto the first vertex
// keeps every term the size of the polygon itself, which is never wider than one subtexel.
float polygon_area(float2 polygon[MAX_CLIP_VERTICES], uint count) {
    float2 origin = polygon[0];
    float total = 0.0;

    for (uint index = 0; index < count; index++) {
        float2 current = polygon[index] - origin;
        float2 next = polygon[(index + 1) % count] - origin;

        total += cross2(current, next);
    }

    return abs(total * 0.5);
}


uint clip_to_edge(inout float2 polygon[MAX_CLIP_VERTICES], uint count, float2 start, float2 end) {
    float2 output[MAX_CLIP_VERTICES];
    uint written = 0;
    float2 edge = end - start;

    for (uint index = 0; index < count; index++) {
        float2 current = polygon[index];
        float2 next = polygon[(index + 1) % count];
        float current_side = cross2(edge, current - start);
        float next_side = cross2(edge, next - start);

        if (current_side >= 0.0 && written < MAX_CLIP_VERTICES) {
            output[written] = current;
            written++;
        }

        if ((current_side >= 0.0) != (next_side >= 0.0) && written < MAX_CLIP_VERTICES) {
            float fraction = current_side / (current_side - next_side);

            output[written] = current + (next - current) * fraction;
            written++;
        }
    }

    for (uint index = 0; index < written; index++) {
        polygon[index] = output[index];
    }

    return written;
}


// The exact area of the overlap between the triangle and the unit square whose lower corner is `minimum`,
// which is the subtexel's real coverage. Conservative rasterisation only says that the triangle touches the
// square, and not how much of it the triangle covers. Sub-sampling was the alternative, but a sliver that
// misses every sample point would read as zero coverage, and bring back the border hole this exists to fill.
float unit_square_overlap(float2 corners[3], float2 minimum) {
    float2 polygon[MAX_CLIP_VERTICES];

    polygon[0] = minimum;
    polygon[1] = float2(minimum.x + 1.0, minimum.y);
    polygon[2] = float2(minimum.x + 1.0, minimum.y + 1.0);
    polygon[3] = float2(minimum.x, minimum.y + 1.0);

    uint count = 4;

    // Sutherland-Hodgman keeps whatever is to the left of each edge, so a clockwise triangle
    // must be reversed first, or every corner would clip everything away. A mirrored UV
    // island has clockwise triangles, which is also why nothing is culled earlier.
    float2 wound[3] = { corners[0], corners[1], corners[2] };

    if (signed_area(corners) < 0.0) {
        wound[1] = corners[2];
        wound[2] = corners[1];
    }

    bool whole = true;

    for (uint corner = 0; corner < 4; corner++) {
        whole = whole && is_inside(barycentric(wound, polygon[corner]));
    }

    if (whole) {
        return 1.0;
    }

    for (uint edge = 0; edge < 3; edge++) {
        count = clip_to_edge(polygon, count, wound[edge], wound[(edge + 1) % 3]);

        if (count < 3) {
            return 0.0;
        }
    }

    return polygon_area(polygon, count);
}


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
