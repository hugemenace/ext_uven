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


// How each texel's rays found the high-poly, as one of four colours, so the cage can be fixed where it fails. A texel
// takes the worst outcome among its samples, and not the most common one, so a single miss under SSAA still shows.


struct ResolveSettings {
    // The tile, in output texels.
    uint width;
    uint height;
    uint ssaa;
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterSample> samples;
[[vk::binding(1, 0)]] StructuredBuffer<HitSurface> surfaces;
// RGBA, four floats per texel, row-major from the tile's corner, and alpha holds the validity mask.
[[vk::binding(2, 0)]] RWStructuredBuffer<float> pixels;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> valid;

[[vk::push_constant]] ConstantBuffer<ResolveSettings> settings;


// Indexed by the `OUTCOME_*` values. Green, yellow, orange and magenta, which differ in lightness as well as hue, so a
// reader who cannot tell red from green can still tell them apart. Magenta is the usual colour for something missing.
static const float3 COLOURS[OUTCOMES] = {
    float3(0.0, 0.62, 0.45),
    float3(0.94, 0.89, 0.26),
    float3(0.90, 0.38, 0.0),
    float3(1.0, 0.0, 1.0),
};


[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id: SV_DispatchThreadID) {
    if (id.x >= settings.width * settings.height) {
        return;
    }

    uint texel_x = id.x % settings.width;
    uint texel_y = id.x / settings.width;
    uint stride = settings.width * settings.ssaa;

    bool covered = false;
    uint worst = OUTCOME_HIT;

    for (uint sub_y = 0; sub_y < settings.ssaa; sub_y++) {
        for (uint sub_x = 0; sub_x < settings.ssaa; sub_x++) {
            uint slot = (texel_y * settings.ssaa + sub_y) * stride + texel_x * settings.ssaa + sub_x;

            if (samples[slot].triangle == EMPTY) {
                continue;
            }

            covered = true;
            worst = max(worst, surfaces[slot].outcome);
        }
    }

    uint base = id.x * CHANNELS;

    if (!covered) {
        pixels[base] = 0.0;
        pixels[base + 1] = 0.0;
        pixels[base + 2] = 0.0;
        pixels[base + 3] = 0.0;
        valid[id.x] = 0;

        return;
    }

    float3 colour = COLOURS[worst];

    pixels[base] = colour.x;
    pixels[base + 1] = colour.y;
    pixels[base + 2] = colour.z;
    pixels[base + 3] = 1.0;
    valid[id.x] = 1;
}
