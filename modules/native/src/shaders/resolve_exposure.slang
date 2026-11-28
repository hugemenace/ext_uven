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


// How exposed the high-poly is at each texel, measured against the convex hull of the high-polys. The hit
// position comes from the projection, so the map follows the high-poly's bevels and not the low-poly's edges.
//
// Each sample is measured on its own and the results are averaged, because neither measurement is linear in the
// position, so a texel split between a face and a recess comes out between the two and not at a point inside both.


// Numbered as `EXPOSURE_MODE_VALUES` in `lib/bake_maps.py`.
static const uint EXPOSURE_DISTANCE = 1;

// `exposure::MINIMUM_REACH`.
static const float MINIMUM_REACH = 1e-12;


struct ResolveSettings {
    // The tile, in output texels.
    uint width;
    uint height;
    uint ssaa;
    uint mode;
    uint direction_count;
    // Zero for a flat hull, which every point of the high-poly is on.
    uint plane_count;
    // The depth inside the hull that reads as black, in scene units.
    float falloff;
    // The angle the contact count lets the object tip through, in radians.
    float spread;
    // The contact count at a box's corner, so that a corner is white whatever the spread is.
    float corner;
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterSample> samples;
[[vk::binding(1, 0)]] StructuredBuffer<Projection> projections;
// Each contact orientation as a unit direction, with its support, the furthest any vertex reaches along it, in `w`.
[[vk::binding(2, 0)]] StructuredBuffer<float4> directions;
// The vertex that reaches each orientation's support, in step with `directions`.
[[vk::binding(3, 0)]] StructuredBuffer<float4> points;
// The hull's faces, as an outward normal and the offset of the face along it.
[[vk::binding(4, 0)]] StructuredBuffer<float4> planes;
// RGBA, four floats per texel, row-major from the tile's corner. Gray across RGB, which
// is how `MapKind::layout` writes a scalar map, and alpha holds the validity mask.
[[vk::binding(5, 0)]] RWStructuredBuffer<float> pixels;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> valid;

[[vk::push_constant]] ConstantBuffer<ResolveSettings> settings;


// `Hull::depth`. A point inside a convex hull is as far from its surface as from the nearest face's plane.
float depth(float3 point) {
    if (settings.plane_count == 0) {
        return 0.0;
    }

    float nearest = 3.402823466e38;

    for (uint index = 0; index < settings.plane_count; index++) {
        float4 plane = planes[index];

        nearest = min(nearest, plane.w - dot(plane.xyz, point));
    }

    return max(nearest, 0.0);
}


// `Hull::contact`, which explains the estimate of the angle the object must tip through.
float contact(float3 point) {
    float total = 0.0;

    for (uint index = 0; index < settings.direction_count; index++) {
        float4 direction = directions[index];
        float gap = max(direction.w - dot(direction.xyz, point), 0.0);
        float reach = length(points[index].xyz - point);
        float tip = reach > MINIMUM_REACH ? asin(min(gap / reach, 1.0)) : 0.0;

        total += saturate(1.0 - tip / settings.spread);
    }

    return total / max(float(settings.direction_count), 1.0);
}


float exposure(float3 point) {
    float near = 1.0 - saturate(depth(point) / settings.falloff);

    if (settings.mode == EXPOSURE_DISTANCE || near <= 0.0) {
        return near;
    }

    return min(near * contact(point) / settings.corner, 1.0);
}


[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id: SV_DispatchThreadID) {
    if (id.x >= settings.width * settings.height) {
        return;
    }

    uint texel_x = id.x % settings.width;
    uint texel_y = id.x / settings.width;
    uint stride = settings.width * settings.ssaa;

    float found = 0.0;
    float weight = 0.0;

    // Fixed order, row by row within the texel, and not a subgroup
    // reduction, so the sum is the same on every run and on every driver.
    for (uint sub_y = 0; sub_y < settings.ssaa; sub_y++) {
        for (uint sub_x = 0; sub_x < settings.ssaa; sub_x++) {
            uint slot = (texel_y * settings.ssaa + sub_y) * stride + texel_x * settings.ssaa + sub_x;
            RasterSample sample = samples[slot];

            if (sample.triangle == EMPTY) {
                continue;
            }

            Projection projection = projections[slot];

            if (projection.distance >= MISS) {
                continue;
            }

            found += exposure(projection.position) * sample.coverage;
            weight += sample.coverage;
        }
    }

    uint base = id.x * CHANNELS;

    if (weight <= 0.0) {
        // Black at zero alpha, so a texel that dilation never reaches adds no wear.
        pixels[base] = 0.0;
        pixels[base + 1] = 0.0;
        pixels[base + 2] = 0.0;
        pixels[base + 3] = 0.0;
        valid[id.x] = 0;

        return;
    }

    float value = found / weight;

    pixels[base] = value;
    pixels[base + 1] = value;
    pixels[base + 2] = value;
    pixels[base + 3] = 1.0;
    valid[id.x] = 1;
}
