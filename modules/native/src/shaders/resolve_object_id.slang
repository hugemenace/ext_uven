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


// A flat colour per high-poly object across the whole set, resolved by mode as the material ID map is. The ID is
// `instanceCustomIndex`, which `job.rs` numbers across the set and not within the group, because two groups' objects
// with the same colour would defeat the purpose of the map. The palette is only the generated hue: the viewport
// source reads the set's material table, and an object index must not index into it (`object_palette` in `job.rs`).


struct ResolveSettings {
    // The tile, in output texels.
    uint width;
    uint height;
    uint ssaa;
    // How many entries the palette holds. An ID past the end wraps into the palette
    // and does not read past the end of the buffer: a slot the host did not count is
    // a bug, and a wrapped colour shows it, where an out-of-bounds read is undefined.
    uint palette;
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterSample> samples;
[[vk::binding(1, 0)]] StructuredBuffer<Projection> projections;
[[vk::binding(2, 0)]] StructuredBuffer<HitSurface> surfaces;
// One RGB triple per source object in the set, built by the host.
[[vk::binding(3, 0)]] StructuredBuffer<float> palette;
[[vk::binding(4, 0)]] RWStructuredBuffer<float> pixels;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> valid;

[[vk::push_constant]] ConstantBuffer<ResolveSettings> settings;


uint identity(uint slot) {
    return surfaces[slot].object;
}


// The slot of this texel's `index`-th AA sample, in the same row-by-row order as every other resolve.
uint sample_slot(uint texel_x, uint texel_y, uint stride, uint index) {
    uint sub_y = index / settings.ssaa;
    uint sub_x = index % settings.ssaa;

    return (texel_y * settings.ssaa + sub_y) * stride + texel_x * settings.ssaa + sub_x;
}


bool has_surface(uint slot) {
    return samples[slot].triangle != EMPTY && projections[slot].distance < MISS;
}


// Averaging two ID colours across a texel gives a third colour that belongs to
// neither, so a boundary resolved by the mean is blurred. The ID with the most
// coverage takes the whole texel, and the boundary stays where the geometry put it.
//
// A vote table would need one entry per AA sample, which is half a kilobyte of local memory per lane to
// spill, so the votes are counted by rescanning the samples. The rescan is quadratic in the AA samples,
// but a texel nearly always holds one or two distinct IDs, and the inner loops exit at the first.
uint mode(uint texel_x, uint texel_y, uint stride) {
    uint count = settings.ssaa * settings.ssaa;
    uint winner = EMPTY;
    float best = 0.0;

    for (uint index = 0; index < count; index++) {
        uint slot = sample_slot(texel_x, texel_y, stride, index);

        if (!has_surface(slot)) {
            continue;
        }

        uint id = identity(slot);
        bool counted = false;

        for (uint earlier = 0; earlier < index; earlier++) {
            uint other = sample_slot(texel_x, texel_y, stride, earlier);

            counted = counted || (has_surface(other) && identity(other) == id);
        }

        if (counted) {
            continue;
        }

        float total = 0.0;

        for (uint later = index; later < count; later++) {
            uint other = sample_slot(texel_x, texel_y, stride, later);

            if (has_surface(other) && identity(other) == id) {
                total += samples[other].coverage;
            }
        }

        // On a tie, the lower ID wins, so the colour does not depend on the order of the samples.
        if (winner == EMPTY || total > best || (total == best && id < winner)) {
            best = total;
            winner = id;
        }
    }

    return winner;
}


[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id: SV_DispatchThreadID) {
    if (id.x >= settings.width * settings.height) {
        return;
    }

    uint winner = mode(id.x % settings.width, id.x / settings.width, settings.width * settings.ssaa);
    uint base = id.x * CHANNELS;

    if (winner == EMPTY) {
        // Black at zero alpha. An ID map is a mask, and a texel that nothing reached belongs
        // to no region, which black shows. Dilation fills it from a neighbour anyway.
        pixels[base] = 0.0;
        pixels[base + 1] = 0.0;
        pixels[base + 2] = 0.0;
        pixels[base + 3] = 0.0;
        valid[id.x] = 0;

        return;
    }

    uint entry = (winner % max(settings.palette, 1u)) * 3;

    pixels[base] = palette[entry];
    pixels[base + 1] = palette[entry + 1];
    pixels[base + 2] = palette[entry + 2];
    pixels[base + 3] = 1.0;
    valid[id.x] = 1;
}
