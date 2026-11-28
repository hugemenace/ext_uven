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


// The inward gather's results per sample, averaged down to texels and inverted into the map a pipeline reads. Dark is
// thick, which is the convention in Marmoset and Substance. `thicken.slang` reports the physical quantity, the
// fraction of the distance an inward ray crosses before it comes out the other side, and the inversion happens here
// for the same reason as ambient occlusion's: the tracer reports what it measured, and the map follows the convention.
//
// The average is weighted by coverage and not counted, and a sample with
// no surface under it is left out, and not counted as either extreme.


struct ResolveSettings {
    // The tile, in output texels.
    uint width;
    uint height;
    uint ssaa;
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterSample> samples;
// One value per AA sample: 0 where the far side is directly behind
// the surface, and 1 where no ray found one within the distance.
[[vk::binding(1, 0)]] StructuredBuffer<float> thicknesses;
// RGBA, four floats per texel, row-major from the tile's corner. Grey across
// RGB, because thickness is a scalar map, and alpha holds the validity mask.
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

    float crossed = 0.0;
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

            float thickness = thicknesses[slot];

            if (thickness == NO_SAMPLE) {
                continue;
            }

            crossed += thickness * sample.coverage;
            weight += sample.coverage;
        }
    }

    uint base = id.x * CHANNELS;

    if (weight <= 0.0) {
        // White at zero alpha, the thin end and not the thick one, so a texel that nothing reached does not
        // darken the mask if dilation never fills it. A texel that was reached and found no far side within
        // the distance reads black, which is correct, because that is the thickest value this map has.
        pixels[base] = 1.0;
        pixels[base + 1] = 1.0;
        pixels[base + 2] = 1.0;
        pixels[base + 3] = 0.0;
        valid[id.x] = 0;

        return;
    }

    float thickness = 1.0 - crossed / weight;

    pixels[base] = thickness;
    pixels[base + 1] = thickness;
    pixels[base + 2] = thickness;
    pixels[base + 3] = 1.0;
    valid[id.x] = 1;
}
