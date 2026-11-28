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


// Where on the high-poly each texel's ray hit, normalized to a cube centered on the high-poly's bounds. One scale
// for all three axes (`maps::position_scale`): a separate remap per axis would fill every channel whatever the
// proportions are, and could not be inverted back to a point without all three sizes, none of which the map holds.
//
// The host also provides the center, and it is the center after the axis convention:
// a convention that negates an axis swaps that end of the box, and the remap must
// follow it, or the channel's gradient would run backwards against its own bounds.


// A bake set with no size at all has no cube to normalize to, so the result is mid-gray, and not a division by zero.
static const float MINIMUM_SCALE = 1.17549435e-38;


struct ResolveSettings {
    // The tile, in output texels.
    uint width;
    uint height;
    uint ssaa;
    // Blender is Z-up and every engine UVen targets is Y-up.
    uint axis;
    // Whether the map is written in the object's own frame or left in world space.
    uint space;
    // The cube the map is normalized to: its center, already through the axis
    // convention, and the side that `maps::position_scale` measured or the user entered.
    float center_x;
    float center_y;
    float center_z;
    float scale;
    // `MapOptions::object_from_world`, a 3 × 4 row-major transform as twelve floats. It is
    // the point transform, including translation, unlike the normal resolve's transform.
    float transform[12];
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterSample> samples;
[[vk::binding(1, 0)]] StructuredBuffer<Projection> projections;
// RGBA, four floats per texel, row-major from the tile's corner. Alpha holds the validity mask.
[[vk::binding(2, 0)]] RWStructuredBuffer<float> pixels;
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> valid;

[[vk::push_constant]] ConstantBuffer<ResolveSettings> settings;


// `Affine::point`: the translation column applies, unlike in the direction transform that the object-space normal uses.
float3 into_object(float3 point) {
    return float3(
        settings.transform[0] * point.x + settings.transform[1] * point.y + settings.transform[2] * point.z
            + settings.transform[3],
        settings.transform[4] * point.x + settings.transform[5] * point.y + settings.transform[6] * point.z
            + settings.transform[7],
        settings.transform[8] * point.x + settings.transform[9] * point.y + settings.transform[10] * point.z
            + settings.transform[11]
    );
}


// `AxisConvention::apply`.
float3 into_axis(float3 vector) {
    return settings.axis == AXIS_Y_UP ? float3(vector.x, vector.z, -vector.y) : vector;
}


// Maps a coordinate into 0-1 within the cube around `center`.
float centered(float value, float center) {
    if (!isfinite(settings.scale) || settings.scale <= MINIMUM_SCALE) {
        return 0.5;
    }

    return clamp((value - center) / settings.scale + 0.5, 0.0, 1.0);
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

            // Averaged in the frame the map is written in, so the transform runs once per
            // subtexel and not once per texel. It is affine, so both orders give the same result.
            float3 point = settings.space == SPACE_OBJECT ? into_object(projection.position) : projection.position;

            found += point * sample.coverage;
            weight += sample.coverage;
        }
    }

    uint base = id.x * CHANNELS;

    if (weight <= 0.0) {
        // Black at zero alpha: outside the cube and not at a corner of it, so
        // a texel that dilation never reaches is not a plausible position.
        pixels[base] = 0.0;
        pixels[base + 1] = 0.0;
        pixels[base + 2] = 0.0;
        pixels[base + 3] = 0.0;
        valid[id.x] = 0;

        return;
    }

    float3 point = into_axis(found * (1.0 / weight));

    pixels[base] = centered(point.x, settings.center_x);
    pixels[base + 1] = centered(point.y, settings.center_y);
    pixels[base + 2] = centered(point.z, settings.center_z);
    pixels[base + 3] = 1.0;
    valid[id.x] = 1;
}
