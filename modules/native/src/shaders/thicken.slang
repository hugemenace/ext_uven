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
import shared.sampling;


// The smallest normal `float`.
static const float FLOAT_MIN = 1.17549435e-38;

struct ThickenSettings {
    // AA samples in the tile, which is this dispatch's extent.
    uint count;
    // The tile's corner in output texels. The sampler is seeded from the absolute
    // texel, so the same texel draws the same sequence whatever tile size it was in.
    uint tile_x;
    uint tile_y;
    // The tile, in output texels.
    uint width;
    uint ssaa;
    // Rays per AA sample, the same share as the occlusion pass uses.
    uint share;
    // How far a ray searches for the far side. A zero is resolved from the
    // group's own bounds before this is dispatched, as the occlusion distance is.
    float distance;
    float bias;
    // The cosine of the cone's half-angle. 0 is the full hemisphere.
    float cone_cosine;
};

[[vk::binding(0, 0)]] RaytracingAccelerationStructure scene;
[[vk::binding(1, 0)]] StructuredBuffer<RasterSample> samples;
[[vk::binding(2, 0)]] StructuredBuffer<Projection> projections;
// One value per AA sample: 0 where the far side is directly behind the surface, 1 where no
// ray found one within the distance, and `NO_SAMPLE` where there was no surface. The gather
// reports the physical quantity, where a long inward ray means a lot of model to cross.
// `resolve_thickness.slang` converts that into the map's own polarity, where dark is thick.
[[vk::binding(3, 0)]] RWStructuredBuffer<float> thicknesses;

[[vk::push_constant]] ConstantBuffer<ThickenSettings> settings;


[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id: SV_DispatchThreadID) {
    if (id.x >= settings.count) {
        return;
    }

    uint stride = settings.width * settings.ssaa;
    uint sub_x = id.x % stride;
    uint sub_y = id.x / stride;

    RasterSample sample = samples[id.x];
    Projection projection = projections[id.x];

    if (sample.triangle == EMPTY || projection.distance >= MISS) {
        thicknesses[id.x] = NO_SAMPLE;

        return;
    }

    // The texel's sampler, sliced by this subtexel's offset into it, exactly as the occlusion
    // pass slices it, and with the same sequence on purpose, so a bake of both maps casts the two
    // gathers through the same points on the hemisphere, and not through two uncorrelated sets.
    uint2 scramble = scramble_for(settings.tile_x + sub_x / settings.ssaa, settings.tile_y + sub_y / settings.ssaa);
    uint first = ((sub_y % settings.ssaa) * settings.ssaa + (sub_x % settings.ssaa)) * settings.share;

    // Inward, which is the only difference between this pass and the occlusion pass. The
    // bias moves the origin into the model for the same reason it moves the other origin
    // out of it: a ray starting exactly on the surface hits it again about half the time.
    float3 inward = -projection.normal;
    float3 origin = projection.position + inward * settings.bias;
    float reach = max(settings.distance, FLOAT_MIN);

    // A closest hit and not an any hit, because the result is where the far side is, not
    // whether there is one. Nothing is culled, because the far side of a solid is a backface
    // from inside it, and culling it would report every closed model as infinitely thick.
    float total = 0.0;

    for (uint offset = 0; offset < settings.share; offset++) {
        RayDesc desc;
        desc.Origin = origin;
        desc.TMin = 0.0;
        desc.Direction = cosine_cone(inward, point_at(scramble, first + offset), settings.cone_cosine);
        desc.TMax = reach;

        RayQuery<RAY_FLAG_NONE> query;
        query.TraceRayInline(scene, RAY_FLAG_FORCE_OPAQUE, 0xff, desc);

        while (query.Proceed()) {}

        // A miss crossed the whole distance without finding a far side, and counts as the full distance: an
        // open shell is not thin but unbounded, and the distance is the only value the map has for that.
        total += query.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? query.CommittedRayT() : reach;
    }

    thicknesses[id.x] = clamp(total / float(max(settings.share, 1)) / reach, 0.0, 1.0);
}
