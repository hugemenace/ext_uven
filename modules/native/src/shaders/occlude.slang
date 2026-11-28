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


struct OccludeSettings {
    // AA samples in the tile, which is this dispatch's extent.
    uint count;
    // The tile's corner in output texels. The sampler is seeded from the absolute
    // texel, so the same texel draws the same sequence whatever tile size it was in.
    uint tile_x;
    uint tile_y;
    // The tile, in output texels.
    uint width;
    uint ssaa;
    // Rays per AA sample: the ray setting divided by the supersampling, which exists
    // to antialias geometric edges and not to multiply the occlusion integral.
    uint share;
    float distance;
    float bias;
    // The cosine of the cone's half-angle. 0 is the full hemisphere.
    float cone_cosine;
    uint cull_backfaces;
    // Whether the bent normal is in the map set. If not, `bent` is one float and
    // nothing writes it, because three floats per AA sample are tens of megabytes
    // per tile, and a bake without a bent normal has no reason to pay for them.
    uint wants_bent;
};

[[vk::binding(0, 0)]] RaytracingAccelerationStructure scene;
[[vk::binding(1, 0)]] StructuredBuffer<RasterSample> samples;
[[vk::binding(2, 0)]] StructuredBuffer<Projection> projections;
// One value per AA sample: 0 where nothing blocked the sky, 1 where everything did, and
// `NO_SAMPLE` where there was no surface. The resolve applies the map's own polarity.
[[vk::binding(3, 0)]] RWStructuredBuffer<float> occlusions;
// Three floats per AA sample: the mean direction that was not blocked, unnormalised. It is
// only written if `wants_bent` is set, and is one float wide otherwise. The descriptor is
// always bound, because an unbound descriptor is a validation error, and a placeholder is not.
[[vk::binding(4, 0)]] RWStructuredBuffer<float> bent;

[[vk::push_constant]] ConstantBuffer<OccludeSettings> settings;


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

    // No surface under this sample, or no high-poly under the ray that left it. Either way there
    // is nothing to gather from, and a zero here would read as open sky and not as a hole.
    if (sample.triangle == EMPTY || projection.distance >= MISS) {
        occlusions[id.x] = NO_SAMPLE;

        if (settings.wants_bent != 0) {
            bent[id.x * 3] = 0.0;
            bent[id.x * 3 + 1] = 0.0;
            bent[id.x * 3 + 2] = 0.0;
        }

        return;
    }

    // The texel's sampler, sliced by this subtexel's offset into it, and not one sampler per subtexel.
    // Seeding each subtexel separately would turn a texel's rays into that many independent draws from
    // that many scrambles, which is white noise, and it gets worse as the supersampling rises and each
    // share falls toward one ray. Sliced, the texel's rays stay one stratified sequence.
    uint2 scramble = scramble_for(settings.tile_x + sub_x / settings.ssaa, settings.tile_y + sub_y / settings.ssaa);
    uint first = ((sub_y % settings.ssaa) * settings.ssaa + (sub_x % settings.ssaa)) * settings.share;

    float3 normal = projection.normal;
    // A ray that starts exactly on the surface it left hits that surface
    // at once about half the time, which gives speckled ambient occlusion.
    float3 origin = projection.position + normal * settings.bias;

    // `FORCE_OPAQUE` with `ACCEPT_FIRST_HIT_AND_END_SEARCH` is the cheapest ray the hardware can trace.
    // Culling back faces is the Ignore Backfaces setting: a ray that meets the back of something is
    // inside geometry and not under it, and on an open shell, counting those rays darkens the whole map.
    uint flags = RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;

    if (settings.cull_backfaces != 0) {
        flags |= RAY_FLAG_CULL_BACK_FACING_TRIANGLES;
    }

    // An integer count in a fixed order, never a float atomic add. The division
    // happens once, at the end, so the result is the same on every run.
    uint blocked = 0;
    // The bent normal: the sum of the directions that were not blocked, kept
    // in the loop's own fixed order, so that the float sum stays reproducible.
    float3 unoccluded = float3(0.0, 0.0, 0.0);

    for (uint offset = 0; offset < settings.share; offset++) {
        RayDesc desc;
        desc.Origin = origin;
        desc.TMin = 0.0;
        desc.Direction = cosine_cone(normal, point_at(scramble, first + offset), settings.cone_cosine);
        desc.TMax = settings.distance;

        RayQuery<RAY_FLAG_NONE> query;
        query.TraceRayInline(scene, flags, 0xff, desc);

        while (query.Proceed()) {}

        if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            blocked++;
        } else {
            unoccluded += desc.Direction;
        }
    }

    occlusions[id.x] = float(blocked) / float(max(settings.share, 1));

    if (settings.wants_bent != 0) {
        // The surface normal where nothing got through: a fully occluded texel
        // has no unblocked direction to report, and zero is not a normal.
        float3 direction = length(unoccluded) > 0.0 ? normalize(unoccluded) : normal;

        bent[id.x * 3] = direction.x;
        bent[id.x * 3 + 1] = direction.y;
        bent[id.x * 3 + 2] = direction.z;
    }
}
