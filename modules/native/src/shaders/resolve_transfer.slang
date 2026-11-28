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


// Any per-vertex or per-corner attribute of the high-poly, read at the hit's barycentric and
// written onto the low-poly's layout. A vertex colour, a UV map and a float mask are all channels
// on a domain Blender already provides, and `lib/mesh_data.py` marshals the one the bake set names.
//
// Mean and not mode, unlike the two ID maps: a transfer is a
// continuous value, so averaging two values across a texel is correct.
//
// Written as Non-Color like every other raytraced map: Blender stores a colour attribute as linear, so the value
// round-trips exactly, and an image loaded back as Non-Color gives a Base Color socket the value that was on the mesh.


struct ResolveSettings {
    // The tile, in output texels.
    uint width;
    uint height;
    uint ssaa;
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterSample> samples;
[[vk::binding(1, 0)]] StructuredBuffer<Projection> projections;
[[vk::binding(2, 0)]] StructuredBuffer<HitSurface> surfaces;
// Nine flat floats per high-poly triangle, three corners of three channels, in the same order
// and with the same stride reasoning as `high_normals`. A `StructuredBuffer<float3>` would have
// a stride of 16, and would cost half again as much on an asset large enough for it to matter.
[[vk::binding(3, 0)]] StructuredBuffer<float> attributes;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> pixels;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> valid;

[[vk::push_constant]] ConstantBuffer<ResolveSettings> settings;


float3 corner_value(uint triangle, uint corner) {
    uint base = (triangle * 3 + corner) * 3;

    return float3(attributes[base], attributes[base + 1], attributes[base + 2]);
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

    float3 found = float3(0.0, 0.0, 0.0);
    float weight = 0.0;

    // Fixed order, row by row within the texel, and not a subgroup
    // reduction, so the sum is the same on every run and on every driver.
    for (uint sub_y = 0; sub_y < settings.ssaa; sub_y++) {
        for (uint sub_x = 0; sub_x < settings.ssaa; sub_x++) {
            uint slot = (texel_y * settings.ssaa + sub_y) * stride + texel_x * settings.ssaa + sub_x;
            RasterSample sample = samples[slot];

            if (sample.triangle == EMPTY || projections[slot].distance >= MISS) {
                continue;
            }

            HitSurface surface = surfaces[slot];
            float3 weights = float3(1.0 - surface.bary.x - surface.bary.y, surface.bary.x, surface.bary.y);
            // The hit's barycentric on the high-poly's triangle, not the raster's on the low-poly's.
            // They are two different triangles, and the sample holds both for that reason.
            float3 value = corner_value(surface.triangle, 0) * weights.x
                + corner_value(surface.triangle, 1) * weights.y
                + corner_value(surface.triangle, 2) * weights.z;

            found += value * sample.coverage;
            weight += sample.coverage;
        }
    }

    uint base = id.x * CHANNELS;

    if (weight <= 0.0) {
        pixels[base] = 0.0;
        pixels[base + 1] = 0.0;
        pixels[base + 2] = 0.0;
        pixels[base + 3] = 0.0;
        valid[id.x] = 0;

        return;
    }

    float3 value = found * (1.0 / weight);

    pixels[base] = value.x;
    pixels[base + 1] = value.y;
    pixels[base + 2] = value.z;
    pixels[base + 3] = 1.0;
    valid[id.x] = 1;
}
