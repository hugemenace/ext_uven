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


// The low-poly's own edges, drawn at a fixed width in scene units. It traces nothing:
// everything it needs is in the visibility buffer and the low-poly's corners, and it
// is the only map in the set that would resolve in a bake with no high-poly at all.
//
// The width is in scene units and not in barycentric units, so a long thin triangle has the
// same line weight as a short wide one. That is the convention of Blender's own Wireframe
// node, and it is why this needs the corners' positions and not only their barycentric.
//
// Each subtexel counts as zero or one, and the mean antialiases the line, so this is the one
// map in the set that really needs supersampling: at one sample, it is a hard-edged staircase.


struct ResolveSettings {
    // The tile, in output texels.
    uint width;
    uint height;
    uint ssaa;
    // How wide the line is, in scene units.
    float thickness;
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterSample> samples;
[[vk::binding(1, 0)]] StructuredBuffer<LowCorner> corners;
// RGBA, four floats per texel, row-major from the tile's corner. Grey across
// RGB, since the wireframe is a scalar map, and alpha holds the validity mask.
[[vk::binding(2, 0)]] RWStructuredBuffer<float> pixels;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> valid;

[[vk::push_constant]] ConstantBuffer<ResolveSettings> settings;


// The perpendicular distance from a barycentric point to the nearest of its triangle's
// three edges. Each corner's weight scales the triangle's height measured from the
// edge opposite that corner, which turns a unitless barycentric into a length.
float edge_distance(uint triangle, float2 bary) {
    float3 a = corners[triangle * 3].position;
    float3 b = corners[triangle * 3 + 1].position;
    float3 c = corners[triangle * 3 + 2].position;
    float doubled_area = length(cross(b - a, c - a));

    if (doubled_area <= 0.0) {
        return 0.0;
    }

    float3 weights = float3(1.0 - bary.x - bary.y, bary.x, bary.y);
    float3 opposite = float3(length(c - b), length(c - a), length(b - a));
    float nearest = 1e30;

    for (uint corner = 0; corner < 3; corner++) {
        if (opposite[corner] > 0.0) {
            nearest = min(nearest, weights[corner] * doubled_area / opposite[corner]);
        }
    }

    return nearest;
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

    float drawn = 0.0;
    float weight = 0.0;

    // Fixed order, row by row within the texel, and not a subgroup
    // reduction, so the sum is the same on every run and on every driver.
    for (uint sub_y = 0; sub_y < settings.ssaa; sub_y++) {
        for (uint sub_x = 0; sub_x < settings.ssaa; sub_x++) {
            uint slot = (texel_y * settings.ssaa + sub_y) * stride + texel_x * settings.ssaa + sub_x;
            RasterSample sample = samples[slot];

            // The projection is not read at all: a subtexel the raster covered is on the low-poly,
            // whether or not a ray found anything above it, and the low-poly's edges are the whole map.
            if (sample.triangle == EMPTY) {
                continue;
            }

            if (edge_distance(sample.triangle, sample.bary) <= settings.thickness) {
                drawn += sample.coverage;
            }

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

    float line = drawn / weight;

    pixels[base] = line;
    pixels[base + 1] = line;
    pixels[base + 2] = line;
    pixels[base + 3] = 1.0;
    valid[id.x] = 1;
}
