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
import shared.tangent;


// The tangent-space normal: the AA samples averaged down to texels, and the
// world-space normal the projection found, converted to the one an engine reads.
//
// Normals are averaged in world space and encoded afterwards, never the other way round. A
// tangent basis is not constant across a texel, which is why a texel has AA samples, so
// averaging encoded values would average numbers expressed in different frames. The basis is
// averaged with them, and the encoding happens once, at the end, against the resolved basis.
//
// The average is weighted by coverage and not counted, so a partly covered border texel comes
// out at its real value, and is not darkened toward what an uncovered sample would have added.


struct ResolveSettings {
    // The tile, in output texels.
    uint width;
    uint height;
    uint ssaa;
    // The engine profile, as channel flips on the encoded result only.
    uint flip_x;
    uint flip_y;
    uint flip_z;
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterSample> samples;
[[vk::binding(1, 0)]] StructuredBuffer<LowCorner> corners;
[[vk::binding(2, 0)]] StructuredBuffer<Projection> projections;
// RGBA, four floats per texel, row-major from the tile's corner. Alpha holds
// the validity mask, so an invalid texel is transparent and not black.
[[vk::binding(3, 0)]] RWStructuredBuffer<float> pixels;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint> valid;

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

    float3 found = float3(0.0, 0.0, 0.0);
    float3 shading = float3(0.0, 0.0, 0.0);
    float3 tangent = float3(0.0, 0.0, 0.0);
    float sign_total = 0.0;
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

            // A sample whose ray found nothing adds to neither the normal nor the basis. It is a hole for
            // dilation to fill, and weighting it in would pull the texel toward a surface that is not there.
            if (projection.distance >= MISS) {
                continue;
            }

            float3 weights = float3(1.0 - sample.bary.x - sample.bary.y, sample.bary.x, sample.bary.y);
            LowCorner a = corners[sample.triangle * 3];
            LowCorner b = corners[sample.triangle * 3 + 1];
            LowCorner c = corners[sample.triangle * 3 + 2];
            float coverage = sample.coverage;

            found += projection.normal * coverage;
            shading += (a.normal * weights.x + b.normal * weights.y + c.normal * weights.z) * coverage;
            tangent += (a.tangent * weights.x + b.tangent * weights.y + c.tangent * weights.z) * coverage;
            sign_total += (a.bitangent_sign * weights.x + b.bitangent_sign * weights.y
                + c.bitangent_sign * weights.z) * coverage;
            weight += coverage;
        }
    }

    uint base = id.x * CHANNELS;

    if (weight <= 0.0) {
        // The flat normal, a high-poly surface parallel to the low-poly surface, which is what a miss writes.
        // Alpha is zero, so dilation fills the texel from a neighbour and does not spread this value.
        pixels[base] = 0.5;
        pixels[base + 1] = 0.5;
        pixels[base + 2] = 1.0;
        pixels[base + 3] = 0.0;
        valid[id.x] = 0;

        return;
    }

    float3 basis_tangent;
    float3 basis_bitangent;
    float3 basis_normal;

    tangent_basis(shading, tangent, sign_total, basis_tangent, basis_bitangent, basis_normal);

    // Normalised again, because this is a resolved average and not a single sample.
    float3 world = normalize(found);
    float3 local = normalize(float3(dot(world, basis_tangent), dot(world, basis_bitangent), dot(world, basis_normal)));

    if (settings.flip_x != 0) {
        local.x = -local.x;
    }

    if (settings.flip_y != 0) {
        local.y = -local.y;
    }

    if (settings.flip_z != 0) {
        local.z = -local.z;
    }

    pixels[base] = local.x * 0.5 + 0.5;
    pixels[base + 1] = local.y * 0.5 + 0.5;
    pixels[base + 2] = local.z * 0.5 + 0.5;
    pixels[base + 3] = 1.0;
    valid[id.x] = 1;
}
