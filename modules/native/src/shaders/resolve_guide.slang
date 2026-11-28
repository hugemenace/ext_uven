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


// A guide is a normal and a position, three floats each, as `GUIDE_FLOATS` in `resolve.rs` is.
static const uint GUIDE_FLOATS = 6;

// The world-space normal and hit position a texel resolved to, passed to the host unencoded. Curvature is a pass
// over the resolved normals and not a trace, and it needs a neighbourhood that no tile-local resolve has, because
// the neighbour of a texel on a tile's edge is in the next tile. `bake/curvature.rs` differentiates this across the
// whole image once every tile is done, and the three curvature maps are three encodings of that one measurement.


// Set in the validity slot where the island covers only part of the texel, which `curvature::measure`
// cannot work out for itself. The average below is over the subtexels the island reaches, so a texel the
// border crosses is sampled at the centroid of its covered sliver and not at its centre, which shifts it
// inward by up to half a texel. Along an axis-aligned border, that shift is the same on every texel and
// cancels out of the measurement. Along a diagonal, it repeats with the rasteriser's stair steps, and a
// field that wobbles off the lattice differentiates into a curvature that ripples along the island edge.
// It is a bit and not a seventh float, since chart IDs are per low-poly triangle and far below 2^31.
static const uint PARTIAL = 0x80000000;

// How much of a texel the island must reach for the texel to count as wholly covered. Exact
// clipping of a square entirely inside the triangle returns 1.0 for each subtexel, but the sum runs
// over every subtexel, and the border case depends on a float area, so this is slightly under one.
static const float WHOLE_COVERAGE = 0.999;


struct ResolveSettings {
    // The tile, in output texels.
    uint width;
    uint height;
    uint ssaa;
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterSample> samples;
[[vk::binding(1, 0)]] StructuredBuffer<Projection> projections;
// The target's UV chart per low-poly triangle, indexed by `RasterSample::triangle`.
[[vk::binding(2, 0)]] StructuredBuffer<uint> charts;
// Six floats per texel, row-major from the tile's corner: the normal, then the position.
// Nothing here is a colour, so nothing is encoded, clamped or normalised into 0-1.
[[vk::binding(3, 0)]] RWStructuredBuffer<float> guides;
// The texel's chart plus one, or zero where nothing resolved: a texel with no chart and a texel with no
// hit are the same texel, so they are one number and not two buffers. The chart stops `curvature::measure`
// differentiating from one packed island into the next (`geom::adjacency::chart_ids`). It is the target's
// chart, numbered across the whole bake set, so two groups never share one.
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

    float3 normal = float3(0.0, 0.0, 0.0);
    float3 position = float3(0.0, 0.0, 0.0);
    float weight = 0.0;
    // The largest coverage any one subtexel had, and the chart it was on.
    float claimed = 0.0;
    uint chart = 0;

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

            normal += projection.normal * sample.coverage;
            position += projection.position * sample.coverage;
            weight += sample.coverage;

            // The subtexel that covered the most of this texel, and not a blend: a chart ID is a name, and the average
            // of two names is neither of them. Only a texel across a chart boundary has two to choose between.
            if (sample.coverage > claimed) {
                claimed = sample.coverage;
                chart = charts[sample.triangle];
            }
        }
    }

    uint base = id.x * GUIDE_FLOATS;

    if (weight <= 0.0) {
        for (uint channel = 0; channel < GUIDE_FLOATS; channel++) {
            guides[base + channel] = 0.0;
        }

        valid[id.x] = 0;

        return;
    }

    // Normalised again, because the mean of several unit vectors is shorter than one wherever they disagree,
    // and a length that varied with that disagreement would differentiate into curvature that is not there.
    float3 direction = normalize(normal);
    float3 point = position * (1.0 / weight);
    float covered = weight / float(settings.ssaa * settings.ssaa);

    guides[base] = direction.x;
    guides[base + 1] = direction.y;
    guides[base + 2] = direction.z;
    guides[base + 3] = point.x;
    guides[base + 4] = point.y;
    guides[base + 5] = point.z;
    valid[id.x] = (chart + 1) | (covered >= WHOLE_COVERAGE ? 0 : PARTIAL);
}
