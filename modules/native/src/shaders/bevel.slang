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


static const float PI = 3.14159265358979323846;


// Newton's method on the bevel profile's CDF, which has no closed-form inverse. These are Cycles' own values. The
// iteration count is a limit and not a target: the tolerance is met in three or four iterations from a start of 0.25.
static const uint ROOT_STEPS = 10;
static const float ROOT_TOLERANCE = 1e-6;

// How far above the shading point's own tangent plane a crossing must be before the convex-only
// bevel treats it as concave. A crossing on the same face is exactly in that plane, so a strict
// test would drop about half of those crossings through rounding, and they are the heaviest
// term in the average. It is a sine and not a distance, so it means the same at any radius.
static const float CONVEX_SLACK = 1e-3;


struct BevelSettings {
    // AA samples in the tile, which is this dispatch's extent.
    uint count;
    // The tile's corner in output texels. The sampler is seeded from the absolute
    // texel, so the same texel draws the same sequence whatever tile size it was in.
    uint tile_x;
    uint tile_y;
    // The tile, in output texels.
    uint width;
    uint ssaa;
    // The radius of the ball the normal is averaged over, in scene units and per group.
    float radius;
    uint samples;
    // Whether a crossing above the shading point's own tangent plane
    // is left out, which restricts the rounding to convex edges.
    uint convex;
};

[[vk::binding(0, 0)]] RaytracingAccelerationStructure scene;
[[vk::binding(1, 0)]] RWStructuredBuffer<Projection> projections;
// The high-poly's shading normals, nine floats per triangle: the same
// buffer as in `project.slang`, bound here unchanged and read the same way.
[[vk::binding(2, 0)]] StructuredBuffer<float> high_normals;
// Where each instance's triangles start in `high_normals`, in the order the top-level structure was built.
[[vk::binding(3, 0)]] StructuredBuffer<uint> instance_bases;

[[vk::push_constant]] ConstantBuffer<BevelSettings> settings;


float3 high_normal(uint triangle, uint corner) {
    uint base = (triangle * 3 + corner) * 3;

    return float3(high_normals[base], high_normals[base + 1], high_normals[base + 2]);
}


// Cycles' `svm_bevel_cubic_eval`: the (R − r)³ profile the bevel's disk is sampled from, normalised over the
// disk. It is zero past the radius, which keeps a hit outside the ball out of the average without a second test.
float cubic_pdf(float radius, float distance) {
    if (distance >= radius) {
        return 0.0;
    }

    float fifth = (radius * radius) * (radius * radius) * radius;
    float remainder = radius - distance;

    return (10.0 * remainder * remainder * remainder) / (fifth * PI);
}


// `svm_bevel_cubic_quintic_root_find`: the profile's CDF inverted
// by Newton's method, because that quintic has no closed form.
float cubic_root(float xi) {
    float x = 0.25;

    for (uint step = 0; step < ROOT_STEPS; step++) {
        float square = x * x;
        float cube = square * x;
        float remainder = 1.0 - x;

        float value = 10.0 * square - 20.0 * cube + 15.0 * square * square - 4.0 * square * cube - xi;
        float slope = 20.0 * (x * remainder) * (remainder * remainder);

        if (abs(value) < ROOT_TOLERANCE || slope == 0.0) {
            break;
        }

        x = saturate(x - value / slope);
    }

    return x;
}


// The high-poly's normal averaged over a ball of `settings.radius` around the hit, so a
// hard surface with split normals at every edge bakes a chamfer it does not have. This is
// Cycles' Bevel node, which solves the same problem against the same kind of structure.
//
// The rays are disks, not a spray of directions from the hit. Each sample picks one axis of the hit's own
// frame, draws a point on a disk of the radius facing that axis, and casts from the ball's surface straight
// through. So every crossing inside the ball is found, on both faces of an edge, whatever angle a face makes
// with the axis. There are three axes and not one, because a disk facing one face finds nothing on a face
// perpendicular to it. The multiple importance sampling weight combines the three estimators into one result.
//
// The surface the hit is on is part of the average, and is not blended back in afterwards. Its
// own disk ray crosses it at a radius near zero, where the profile is heaviest, so it dominates
// on a flat surface and has less weight as a second face enters the ball. That is why there is
// no strength setting, and why a small radius blends smoothly into no bevel at all.
//
// Cycles weights by the geometric normal and reads the shading normal for the result. Only the shading normal
// is resident here, and on the flat or split-normal high-polys this is for, the two are the same vector anyway.
float3 bevel_normal(float3 origin, float3 normal, uint2 subtexel) {
    // The sampler is the texel's, sliced by this subtexel's offset into it, exactly as
    // `occlude.slang` slices the gather's sampler. Seeding each subtexel separately would
    // turn a texel's samples into that many independent draws, which is white noise.
    uint2 scramble = scramble_for(
        settings.tile_x + subtexel.x / settings.ssaa,
        settings.tile_y + subtexel.y / settings.ssaa
    );
    uint first = ((subtexel.y % settings.ssaa) * settings.ssaa + (subtexel.x % settings.ssaa)) * settings.samples;

    float3 tangent;
    float3 bitangent;

    orthonormal_basis(normal, tangent, bitangent);

    float3 sum = float3(0.0, 0.0, 0.0);

    for (uint sample = 0; sample < settings.samples; sample++) {
        float2 point = point_at(scramble, first + sample);

        // The axis is drawn from the same dimension as the azimuth, rescaled back to [0, 1)
        // after the pick. This is Cycles' own method, and it keeps the sequence two-dimensional.
        float3 disk_normal = normal;
        float3 disk_tangent = tangent;
        float3 disk_bitangent = bitangent;
        float pick_normal;
        float pick_tangent;
        float pick_bitangent;
        float azimuth = point.x;

        if (azimuth < 0.5) {
            pick_normal = 0.5;
            pick_tangent = 0.25;
            pick_bitangent = 0.25;
            azimuth *= 2.0;
        } else if (azimuth < 0.75) {
            disk_normal = tangent;
            disk_tangent = normal;
            pick_normal = 0.25;
            pick_tangent = 0.5;
            pick_bitangent = 0.25;
            azimuth = (azimuth - 0.5) * 4.0;
        } else {
            disk_normal = bitangent;
            disk_bitangent = normal;
            pick_normal = 0.25;
            pick_tangent = 0.25;
            pick_bitangent = 0.5;
            azimuth = (azimuth - 0.75) * 4.0;
        }

        // `svm_bevel_cubic_sample`: the radius from the profile, and the
        // height that puts the disk on the ball's own surface: h² + r² = R².
        float disk_radius = cubic_root(point.y) * settings.radius;
        float disk_height = sqrt(max(settings.radius * settings.radius - disk_radius * disk_radius, 0.0));
        float phi = TAU * azimuth;
        float3 offset = disk_tangent * (disk_radius * cos(phi)) + disk_bitangent * (disk_radius * sin(phi));

        RayDesc desc;
        desc.Origin = origin + disk_normal * disk_height + offset;
        desc.TMin = 0.0;
        desc.Direction = -disk_normal;
        desc.TMax = 2.0 * disk_height;

        // Every crossing and not only the nearest, because the far face of an edge is what
        // the bevel needs, and the surface the hit is on is a crossing this ray should
        // make. Forcing the geometry non-opaque makes them candidates, as `trace` does.
        RayQuery<RAY_FLAG_NONE> query;
        query.TraceRayInline(scene, RAY_FLAG_FORCE_NON_OPAQUE, 0xff, desc);

        while (query.Proceed()) {
            if (query.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) {
                continue;
            }

            uint triangle = instance_bases[query.CandidateInstanceIndex()] + query.CandidatePrimitiveIndex();
            float2 bary = query.CandidateTriangleBarycentrics();
            float3 found = normalize(
                high_normal(triangle, 0) * (1.0 - bary.x - bary.y)
                    + high_normal(triangle, 1) * bary.x
                    + high_normal(triangle, 2) * bary.y
            );
            float3 crossing = desc.Origin + desc.Direction * query.CandidateTriangleRayT();
            float3 reach = crossing - origin;

            // A neighbouring surface that falls away below the shading point's own tangent
            // plane is on a convex edge, and one that rises above it is in a concave crease. It
            // is measured against the shading point's normal and not the crossing's, so a
            // crossing on the same face is at exactly zero, whatever that face's neighbours do.
            float span = length(reach);

            if (settings.convex != 0 && span > 0.0 && dot(normal, reach) > span * CONVEX_SLACK) {
                continue;
            }

            float pdf_normal = pick_normal * abs(dot(disk_normal, found));
            float pdf_tangent = pick_tangent * abs(dot(disk_tangent, found));
            float pdf_bitangent = pick_bitangent * abs(dot(disk_bitangent, found));
            float weight = pdf_normal
                / (pdf_normal * pdf_normal + pdf_tangent * pdf_tangent + pdf_bitangent * pdf_bitangent);

            // The profile at the crossing's actual distance, divided by the profile at the distance
            // the disk was drawn from, which turns the disk's samples into samples of the ball.
            weight *= cubic_pdf(settings.radius, span) / cubic_pdf(settings.radius, disk_radius);

            sum += found * weight;
        }
    }

    // Every sample can miss: a radius smaller than the gap to anything, or a convex-only
    // pass in an entirely concave crease. The hit's own normal is the correct result then.
    return length(sum) > 0.0 ? normalize(sum) : normal;
}


[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id: SV_DispatchThreadID) {
    if (id.x >= settings.count) {
        return;
    }

    Projection projection = projections[id.x];

    // No surface under this sample, or no high-poly under the ray that left it. The sentinel
    // normal is zero, and a bevel of it would also be zero, so there is nothing to round.
    if (projection.distance >= MISS) {
        return;
    }

    uint stride = settings.width * settings.ssaa;
    uint2 subtexel = uint2(id.x % stride, id.x / stride);

    projections[id.x].normal = bevel_normal(projection.position, projection.normal, subtexel);
}
