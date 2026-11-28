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


// The occlusion pass's results per sample, averaged down to texels and inverted into the map an
// engine reads, where white is open sky. The occlusion pass uses the other polarity, because that
// is what counting blocked rays gives, and inverting once here is cheaper than inverting per ray.
//
// The average is weighted by coverage and not counted, so a partly covered border texel comes out at its
// real value, and is not pulled toward what an uncovered sample would have added. A sample whose projection
// ray found no high-poly gathered nothing and is left out: it is a hole for dilation, not a bright spot.


struct ResolveSettings {
    // The tile, in output texels.
    uint width;
    uint height;
    uint ssaa;
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterSample> samples;
// One value per AA sample, 0 where nothing blocked the sky and 1 where everything did.
[[vk::binding(1, 0)]] StructuredBuffer<float> occlusions;
// RGBA, four floats per texel, row-major from the tile's corner. Grey across RGB, which
// is how `MapKind::layout` writes a scalar map, and alpha holds the validity mask.
[[vk::binding(2, 0)]] RWStructuredBuffer<float> pixels;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> valid;

[[vk::push_constant]] ConstantBuffer<ResolveSettings> settings;


[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id: SV_DispatchThreadID) {
    if (id.x >= settings.width * settings.height) {
        return;
    }

    uint texel_x = id.x % settings.width;
    uint texel_y = id.x / settings.width;
    uint stride = settings.width * settings.ssaa;

    float occluded = 0.0;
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

            float occlusion = occlusions[slot];

            if (occlusion == NO_SAMPLE) {
                continue;
            }

            occluded += occlusion * sample.coverage;
            weight += sample.coverage;
        }
    }

    uint base = id.x * CHANNELS;

    if (weight <= 0.0) {
        // Open sky, at zero alpha. White and not black, so the image can be read before
        // dilation runs, and so a texel that dilation never reaches darkens nothing.
        pixels[base] = 1.0;
        pixels[base + 1] = 1.0;
        pixels[base + 2] = 1.0;
        pixels[base + 3] = 0.0;
        valid[id.x] = 0;

        return;
    }

    float ambient = 1.0 - occluded / weight;

    pixels[base] = ambient;
    pixels[base + 1] = ambient;
    pixels[base + 2] = ambient;
    pixels[base + 3] = 1.0;
    valid[id.x] = 1;
}
