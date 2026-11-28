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


// The bent normal: the mean unblocked direction the gather found, averaged down to texels and encoded in the
// frame the map is written in. It is the only map that can be written in either basis. In tangent space,
// which is the default, the encoding is exactly that of `resolve_normal.slang`, including the averaged basis
// and the fallback tangent. Otherwise it follows `normal_space`, as the object-space normal map does.
//
// The direction is averaged in world space and encoded once at the end, for the same
// reason as the tangent normal: a tangent basis is not constant across a texel, so
// averaging encoded values would average numbers expressed in different frames.


struct ResolveSettings {
    // The tile, in output texels.
    uint width;
    uint height;
    uint ssaa;
    // The engine profile, as channel flips on the encoded result only.
    uint flip_x;
    uint flip_y;
    uint flip_z;
    // Blender is Z-up and every engine UVen targets is Y-up. Only the object-space path reads
    // this, because a tangent-space map is in the surface's frame and has no world axis.
    uint axis;
    // `MapOptions::normal_space`, which only the object-space path reads.
    uint space;
    // Whether the map is written against the low-poly's tangent basis. On by default, because the
    // bent normal combines with the normal map, and the two must be in the same frame for that.
    uint tangent;
    // `MapOptions::object_normals_from_world`, a 3 × 4 row-major transform as twelve floats.
    float transform[12];
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterSample> samples;
[[vk::binding(1, 0)]] StructuredBuffer<LowCorner> corners;
[[vk::binding(2, 0)]] StructuredBuffer<Projection> projections;
// Three floats per AA sample: the mean direction that was not blocked, from `occlude.slang`.
[[vk::binding(3, 0)]] StructuredBuffer<float> bent;
// RGBA, four floats per texel, row-major from the tile's corner. Alpha holds the validity mask.
[[vk::binding(4, 0)]] RWStructuredBuffer<float> pixels;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> valid;

[[vk::push_constant]] ConstantBuffer<ResolveSettings> settings;


// `Affine::direction`: the translation column is dropped, because a direction has no origin to move.
float3 into_object(float3 direction) {
    return float3(
        settings.transform[0] * direction.x + settings.transform[1] * direction.y
            + settings.transform[2] * direction.z,
        settings.transform[4] * direction.x + settings.transform[5] * direction.y
            + settings.transform[6] * direction.z,
        settings.transform[8] * direction.x + settings.transform[9] * direction.y
            + settings.transform[10] * direction.z
    );
}


// `AxisConvention::apply`.
float3 into_axis(float3 vector) {
    return settings.axis == AXIS_Y_UP ? float3(vector.x, vector.z, -vector.y) : vector;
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

            if (projection.distance >= MISS) {
                continue;
            }

            float3 weights = float3(1.0 - sample.bary.x - sample.bary.y, sample.bary.x, sample.bary.y);
            LowCorner a = corners[sample.triangle * 3];
            LowCorner b = corners[sample.triangle * 3 + 1];
            LowCorner c = corners[sample.triangle * 3 + 2];
            float coverage = sample.coverage;
            float3 direction = float3(bent[slot * 3], bent[slot * 3 + 1], bent[slot * 3 + 2]);

            found += direction * coverage;
            shading += (a.normal * weights.x + b.normal * weights.y + c.normal * weights.z) * coverage;
            tangent += (a.tangent * weights.x + b.tangent * weights.y + c.tangent * weights.z) * coverage;
            sign_total += (a.bitangent_sign * weights.x + b.bitangent_sign * weights.y
                + c.bitangent_sign * weights.z) * coverage;
            weight += coverage;
        }
    }

    uint base = id.x * CHANNELS;

    if (weight <= 0.0) {
        // Straight out of the surface in tangent space, and mid-grey in any other
        // frame: the neutral value of each encoding. Alpha is zero either way, so
        // dilation fills the texel from a neighbour and does not spread this value.
        pixels[base] = 0.5;
        pixels[base + 1] = 0.5;
        pixels[base + 2] = settings.tangent != 0 ? 1.0 : 0.5;
        pixels[base + 3] = 0.0;
        valid[id.x] = 0;

        return;
    }

    // Normalised again, because this is a resolved average and not a single sample.
    float3 world = normalize(found);
    float3 encoded;

    if (settings.tangent != 0) {
        float3 basis_tangent;
        float3 basis_bitangent;
        float3 basis_normal;

        tangent_basis(shading, tangent, sign_total, basis_tangent, basis_bitangent, basis_normal);

        encoded = normalize(float3(
            dot(world, basis_tangent),
            dot(world, basis_bitangent),
            dot(world, basis_normal)
        ));
    } else {
        float3 framed = settings.space == SPACE_OBJECT ? normalize(into_object(world)) : world;

        encoded = into_axis(framed);
    }

    if (settings.flip_x != 0) {
        encoded.x = -encoded.x;
    }

    if (settings.flip_y != 0) {
        encoded.y = -encoded.y;
    }

    if (settings.flip_z != 0) {
        encoded.z = -encoded.z;
    }

    pixels[base] = encoded.x * 0.5 + 0.5;
    pixels[base + 1] = encoded.y * 0.5 + 0.5;
    pixels[base + 2] = encoded.z * 0.5 + 0.5;
    pixels[base + 3] = 1.0;
    valid[id.x] = 1;
}
