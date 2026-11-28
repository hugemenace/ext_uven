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


// The same averaged world normal that `resolve_normal.slang` encodes, kept in the object's own
// frame. It has no tangent basis, so it has no seams, and needs none of that file's basis averaging.
//
// The average is taken in world space and the frame is applied once, at the end. The
// transform is linear, so the order would not change the mean itself, but the normalization
// after it would, and a non-uniform object scale makes the two orders give different results.


struct ResolveSettings {
    // The tile, in output texels.
    uint width;
    uint height;
    uint ssaa;
    // The engine profile, as channel flips on the encoded result only.
    uint flip_x;
    uint flip_y;
    uint flip_z;
    // Blender is Z-up and every engine UVen targets is Y-up.
    uint axis;
    // Whether the map is written in the object's own frame or left in world space.
    uint space;
    // `MapOptions::object_normals_from_world`, the inverse transpose of the linear part, because
    // a direction does not transform by the same matrix as a point. Its translation column is
    // passed and ignored, so the block is the same twelve floats as a point transform. A float
    // array and not three `float4`s, because Vulkan lays out a push constant block by std430's
    // rules, where a float array's stride is its own size, and a `float4`'s alignment is not.
    float transform[12];
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterSample> samples;
[[vk::binding(1, 0)]] StructuredBuffer<Projection> projections;
// RGBA, four floats per texel, row-major from the tile's corner. Alpha holds the validity mask.
[[vk::binding(2, 0)]] RWStructuredBuffer<float> pixels;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> valid;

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

            found += projection.normal * sample.coverage;
            weight += sample.coverage;
        }
    }

    uint base = id.x * CHANNELS;

    if (weight <= 0.0) {
        // The zero direction, encoded. Mid-gray and not a plausible normal, at zero alpha,
        // so a texel that dilation never reaches reads as empty and not as a surface.
        pixels[base] = 0.5;
        pixels[base + 1] = 0.5;
        pixels[base + 2] = 0.5;
        pixels[base + 3] = 0.0;
        valid[id.x] = 0;

        return;
    }

    // Normalized because this is a resolved average and not a single sample, and normalized
    // again after the transform, because a non-uniform scale changes the length.
    float3 world = normalize(found);
    float3 framed = settings.space == SPACE_OBJECT ? normalize(into_object(world)) : world;
    float3 axis = into_axis(framed);

    if (settings.flip_x != 0) {
        axis.x = -axis.x;
    }

    if (settings.flip_y != 0) {
        axis.y = -axis.y;
    }

    if (settings.flip_z != 0) {
        axis.z = -axis.z;
    }

    pixels[base] = axis.x * 0.5 + 0.5;
    pixels[base + 1] = axis.y * 0.5 + 0.5;
    pixels[base + 2] = axis.z * 0.5 + 0.5;
    pixels[base + 3] = 1.0;
    valid[id.x] = 1;
}
