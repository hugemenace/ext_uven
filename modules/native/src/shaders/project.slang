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


// Numbered as `input.rs`'s `HIT_*` constants and Blender's own `HIT_POLICY_VALUES`.
static const uint POLICY_CLOSEST = 0;
static const uint POLICY_FRONT_FACING = 1;
static const uint POLICY_BEST_ALIGNED = 2;
static const uint POLICY_MATCH_ID = 3;

// The material of a mesh marshalled without materials. Two of these must not count as a match,
// so the `MatchId` tier checks the low-poly's slot for it, and does not only compare the pair.
static const int NO_MATERIAL = -1;

// How much further the first fallback reaches than the cage did. The other fallbacks change the direction,
// and this one only changes the length, for a cage that is a little too tight but aimed correctly.
static const float FALLBACK_REACH = 2.0;

// The directions the fallbacks try in turn.
static const uint FALLBACK_STAGES = 4;

// Two directions this close together are the same direction, so a fallback that would trace one
// already tried is skipped. On an unpainted skew map, the projection direction is the averaged
// normal, so without this the second fallback would repeat the first on every missed ray.
static const float SAME_DIRECTION = 0.9999;

// A fixed fan and not a closest-point query: a ray query can only cast rays, so the
// nearest surface within the cage radius is found by casting in every direction at
// once. It is only cast for a subtexel that has already failed five traces.
static const uint NEAREST_RAYS = 32;

// π × (3 − √5), the increment that spaces a Fibonacci sphere evenly. It is deterministic and needs no seed.
static const float GOLDEN_ANGLE = 2.39996322972865332;

// A tangent shorter than this once it is made perpendicular to the projection direction is too
// close to parallel to it, or to zero, to give the closest-surface fan a stable starting direction.
static const float FAN_SIDE_MINIMUM = 1e-4;


struct ProjectSettings {
    // AA samples in the tile, which is this dispatch's extent.
    uint count;
    // The tile's corner in output texels. Both painted maps are sampled
    // at the subtexel's own UV, and only the tile gives that coordinate.
    uint tile_x;
    uint tile_y;
    // The tile, in output texels.
    uint width;
    uint ssaa;
    // The whole image, in output texels, because a UV is a fraction of the image and not of
    // the tile. `RasterSettings::subtexel_uv` is the host's copy of the arithmetic below.
    uint sheet_width;
    uint sheet_height;
    // The two ends of the cage map's range, and how far past the surface the ray continues. Both
    // distances belong to the group: one image holds every group's islands, each in its own region,
    // so white can mean a different distance in each group without two groups reading the same texel.
    float cage_minimum;
    float cage_maximum;
    float cage_inward;
    uint cage_width;
    uint cage_height;
    uint skew_width;
    uint skew_height;
    // A hard limit on the traced length, separate from the cage. Zero is no limit.
    float max_ray_distance;
    // Whether a map that reads `HitSurface` is in the set, and so whether `surfaces`
    // is a real buffer or a single placeholder element that nothing writes.
    uint wants_surface;
    uint policy;
    // The cosine of the maximum hit angle, so a candidate is rejected by a dot
    // product and not by an arc cosine. −1 accepts every hit, which is the default.
    float max_hit_cosine;
    uint cull_backfaces;
};

[[vk::binding(0, 0)]] RaytracingAccelerationStructure scene;
[[vk::binding(1, 0)]] StructuredBuffer<RasterSample> samples;
[[vk::binding(2, 0)]] StructuredBuffer<LowCorner> corners;
// The high-poly's shading normals, nine floats per triangle: three corners of three components.
// A flat float array and not a `float3` array, because std430 gives `StructuredBuffer<float3>`
// a stride of 16, and a dense asset would then spend gigabytes here.
[[vk::binding(3, 0)]] StructuredBuffer<float> high_normals;
// Where each instance's triangles start in `high_normals` and `high_materials`, in the order the
// top-level structure was built. It is indexed by the instance's own slot, so the build order
// decides what a group holds, and the caller does not have to keep a second number in step.
[[vk::binding(4, 0)]] StructuredBuffer<uint> instance_bases;
[[vk::binding(5, 0)]] RWStructuredBuffer<Projection> projections;
// The four outcomes, per group and not per tile, so the host reads them back once a group's tiles are
// done (`job.rs`). A group's own worst case still fits in a `uint`, where a whole set's would not.
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> counts;
// Both painted maps, single channel at their own resolutions, with row 0 at v = 0
// (`paint.rs`). A bake with no map of either kind binds one neutral texel instead. White
// has no effect in either map: the cage's maximum everywhere, and no skew correction.
[[vk::binding(7, 0)]] StructuredBuffer<float> cage_map;
[[vk::binding(8, 0)]] StructuredBuffer<float> skew_map;
// One material slot per high-poly triangle, for the `MatchId` policy.
[[vk::binding(9, 0)]] StructuredBuffer<int> high_materials;
// The part of the hit that `HitSurface` holds. One per AA sample if `wants_surface`
// is set, and one element in total if it is not. The descriptor is bound either way,
// because an unbound descriptor is a validation error, and a placeholder is not.
[[vk::binding(10, 0)]] RWStructuredBuffer<HitSurface> surfaces;

[[vk::push_constant]] ConstantBuffer<ProjectSettings> settings;

// One workgroup's share of the four counters, so there are four device atomics per workgroup and not
// four per invocation: millions of invocations on the same four addresses would cost more than the
// traces they count. Integer addition is associative, so the order of the reduction does not matter.
groupshared uint tally[OUTCOMES];


float3 high_normal(uint triangle, uint corner) {
    uint base = (triangle * 3 + corner) * 3;

    return float3(high_normals[base], high_normals[base + 1], high_normals[base + 2]);
}


// `PaintMap::sample` in Slang, which `gpu_project.rs` checks against the host copy. Bilinear, clamped
// to the edge and to 0–1: the weights are taken before the indices are clamped, so a UV in the outer
// half-texel reads the border value flat, without folding back inward. The host's check for finite
// values is not copied, because a UV here is the centre of a subtexel of an image with a non-zero size.
float sample_map(StructuredBuffer<float> map, uint width, uint height, float2 uv) {
    float x = uv.x * float(width) - 0.5;
    float y = uv.y * float(height) - 0.5;
    float left = floor(x);
    float bottom = floor(y);

    uint x0 = uint(clamp(left, 0.0, float(width - 1)));
    uint x1 = uint(clamp(left + 1.0, 0.0, float(width - 1)));
    uint y0 = uint(clamp(bottom, 0.0, float(height - 1)));
    uint y1 = uint(clamp(bottom + 1.0, 0.0, float(height - 1)));

    float fraction_x = clamp(x - left, 0.0, 1.0);
    float fraction_y = clamp(y - bottom, 0.0, 1.0);

    float lower = lerp(map[y0 * width + x0], map[y0 * width + x1], fraction_x);
    float upper = lerp(map[y1 * width + x0], map[y1 * width + x1], fraction_x);

    return clamp(lerp(lower, upper, fraction_y), 0.0, 1.0);
}


// The centre of this subtexel's own square in UV, from the tile's corner and the image's size. It
// matches `RasterSettings::subtexel_uv`, and the calculation `occlude.slang` makes for its sampler seed.
float2 subtexel_uv(uint2 subtexel) {
    float x = float(settings.tile_x * settings.ssaa + subtexel.x) + 0.5;
    float y = float(settings.tile_y * settings.ssaa + subtexel.y) + 0.5;

    return float2(x / float(settings.sheet_width * settings.ssaa), y / float(settings.sheet_height * settings.ssaa));
}


// Separate from the cage, because a large cage on a perforated
// mesh would let rays reach unrelated geometry through a hole.
float clamped_reach(float reach) {
    return settings.max_ray_distance > 0.0 ? min(reach, settings.max_ray_distance) : reach;
}


void found_nothing(out HitSurface surface) {
    surface.bary = float2(0.0, 0.0);
    surface.material = NO_MATERIAL;
    surface.object = 0;
    surface.triangle = 0;
    surface.outcome = OUTCOMES;
}


void cast_nothing(out Projection answer) {
    answer.position = float3(0.0, 0.0, 0.0);
    answer.distance = MISS;
    answer.normal = float3(0.0, 0.0, 0.0);
    answer.height = 0.0;
}


// Hit selection: every crossing the ray makes, ranked by the set's
// policy, and not whichever crossing the hardware would have committed.
//
// `RAY_FLAG_FORCE_NON_OPAQUE` makes the crossings visible. The geometry is built opaque, so a
// forced-opaque query commits the nearest hit and `Proceed` never iterates. Forcing it non-opaque
// makes every triangle a candidate instead. Nothing is ever committed, because `BestAligned` and
// `MatchId` are not decided by the nearest hit, and committing would shorten `TMax` past the best hit.
//
// The angle is measured against the hit's interpolated shading normal, not its geometric normal.
// The geometric normal is not resident: position fetch would need `ALLOW_DATA_ACCESS` on every BLAS
// build, and a per-triangle normal buffer beside `high_normals` would cost hundreds of megabytes on
// a dense asset. The shading normal is already read for the result, and it is what the map records.
bool trace(RayDesc desc, int low_material, out Projection answer, out HitSurface surface) {
    cast_nothing(answer);
    found_nothing(surface);

    uint flags = RAY_FLAG_FORCE_NON_OPAQUE;

    if (settings.cull_backfaces != 0) {
        flags |= RAY_FLAG_CULL_BACK_FACING_TRIANGLES;
    }

    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(scene, flags, 0xff, desc);

    bool found = false;
    uint best_tier = 0;
    float best_score = 0.0;

    while (query.Proceed()) {
        if (query.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) {
            continue;
        }

        uint triangle = instance_bases[query.CandidateInstanceIndex()] + query.CandidatePrimitiveIndex();
        float2 bary = query.CandidateTriangleBarycentrics();
        float distance = query.CandidateTriangleRayT();
        bool front = query.CandidateTriangleFrontFace();

        // The high-poly's interpolated normal, and not the face normal the positions would give.
        // A faceted normal is what the map exists to avoid, and position fetch cannot provide
        // this one, which is why a shading attribute buffer is kept beside the structure at all.
        float3 normal = normalize(
            high_normal(triangle, 0) * (1.0 - bary.x - bary.y)
                + high_normal(triangle, 1) * bary.x
                + high_normal(triangle, 2) * bary.y
        );
        // Two unit vectors can have a dot product slightly past ±1, and a maximum angle of a half turn
        // is exactly −1, so an unclamped −1.0000001 would reject a hit that should not be rejected.
        float alignment = clamp(dot(normal, -desc.Direction), -1.0, 1.0);

        if (alignment < settings.max_hit_cosine) {
            continue;
        }

        if (settings.policy == POLICY_FRONT_FACING && !front) {
            continue;
        }

        // One ranking for four policies: a tier that only `MatchId` ever leaves at zero, and a
        // score that breaks ties within a tier by distance. `BestAligned` is decided by something
        // other than distance, so its score is the alignment negated and not the distance.
        uint tier = 0;
        float score = distance;

        if (settings.policy == POLICY_BEST_ALIGNED) {
            score = -alignment;
        } else if (settings.policy == POLICY_MATCH_ID) {
            bool matched = low_material != NO_MATERIAL && high_materials[triangle] == low_material;

            tier = matched ? 0 : (front ? 1 : 2);
        }

        if (found && (tier > best_tier || (tier == best_tier && score >= best_score))) {
            continue;
        }

        found = true;
        best_tier = tier;
        best_score = score;

        answer.normal = normal;
        answer.distance = distance;
        // Computed along the ray and not from the structure's own vertices. Position fetch would
        // put the point exactly on the triangle, but in the instance's space, and this stays in
        // world space whatever transform an instance has. The two differ by the rounding in one
        // multiply-add, which is far below the bias the occlusion rays are moved by anyway.
        answer.position = desc.Origin + desc.Direction * distance;
        surface.bary = bary;
        surface.material = high_materials[triangle];
        surface.object = query.CandidateInstanceID();
        surface.triangle = triangle;
    }

    return found;
}


// The cage ray: out along `way` by the cage offset, then back along it for `reach`. The height
// comes from the ray, with no dot product, because what is left of the cage offset when the ray
// stopped is the signed distance from the low-poly surface, positive above it and negative below.
bool cast_along(
    float3 position,
    float3 way,
    float outward,
    float reach,
    int low_material,
    out Projection answer,
    out HitSurface surface,
) {
    RayDesc desc;
    desc.Origin = position + way * outward;
    desc.TMin = 0.0;
    desc.Direction = -way;
    desc.TMax = reach;

    if (!trace(desc, low_material, answer, surface)) {
        return false;
    }

    answer.height = outward - answer.distance;

    return true;
}


// One direction of the fan, spaced by the golden angle, so `NEAREST_RAYS` directions cover the sphere about as evenly
// as that many directions can. The fan is placed around `axis`, starting from `side`, which both come from the
// low-poly. So the fan turns with the object, and a closest-surface hit does not depend on how the object is rotated.
float3 fan(uint index, float3 axis, float3 side) {
    float z = 1.0 - (2.0 * float(index) + 1.0) / float(NEAREST_RAYS);
    float radius = sqrt(max(1.0 - z * z, 0.0));
    float phi = float(index) * GOLDEN_ANGLE;

    return side * (radius * cos(phi)) + cross(axis, side) * (radius * sin(phi)) + axis * z;
}


// The fan's starting direction: the low-poly's tangent, made perpendicular to `axis`. If the tangent
// is zero or parallel to `axis`, such as on a triangle with degenerate UVs, the world axis furthest
// from `axis` is used instead. Only that texel's fan then depends on the object's rotation.
float3 fan_side(float3 axis, float3 tangent) {
    float3 side = tangent - axis * dot(tangent, axis);

    if (length(side) > FAN_SIDE_MINIMUM) {
        return normalize(side);
    }

    float3 size = abs(axis);
    float3 furthest = size.x <= size.y && size.x <= size.z ? float3(1.0, 0.0, 0.0)
        : (size.y <= size.z ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, 1.0));

    return normalize(furthest - axis * dot(furthest, axis));
}


// The last fallback: the nearest surface within the cage's own radius, in any direction. The
// policy does not apply, because this is no longer a cage ray, but a check for whether there is
// anything near this point at all, made once before the texel is given up. The low-poly is not in
// the structure, so a ray leaving its surface cannot hit the surface it left, and needs no bias.
//
// The height is measured along `axis`, the projection direction, and not along the fan direction
// that found the hit: a hit found sideways is not above or below the surface by the length of
// that ray, and a height map that reported it that way would show a crater as a mountain.
bool nearest_surface(
    float3 origin,
    float3 axis,
    float3 side,
    float reach,
    int low_material,
    out Projection answer,
    out HitSurface surface,
) {
    cast_nothing(answer);
    found_nothing(surface);

    bool found = false;
    float best = reach;

    for (uint index = 0; index < NEAREST_RAYS; index++) {
        RayDesc desc;
        desc.Origin = origin;
        desc.TMin = 0.0;
        desc.Direction = fan(index, axis, side);
        desc.TMax = best;

        RayQuery<RAY_FLAG_NONE> query;
        query.TraceRayInline(scene, RAY_FLAG_FORCE_OPAQUE, 0xff, desc);

        while (query.Proceed()) {}

        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            continue;
        }

        float distance = query.CommittedRayT();
        float2 bary = query.CommittedTriangleBarycentrics();
        uint triangle = instance_bases[query.CommittedInstanceIndex()] + query.CommittedPrimitiveIndex();

        found = true;
        best = distance;

        answer.normal = normalize(
            high_normal(triangle, 0) * (1.0 - bary.x - bary.y)
                + high_normal(triangle, 1) * bary.x
                + high_normal(triangle, 2) * bary.y
        );
        answer.distance = distance;
        answer.position = desc.Origin + desc.Direction * distance;
        answer.height = dot(answer.position - origin, axis);
        surface.bary = bary;
        surface.material = high_materials[triangle];
        surface.object = query.CommittedInstanceID();
        surface.triangle = triangle;
    }

    return found;
}


// One AA sample's ray, and the fallbacks behind it. `answer` is written on every path,
// so a sample that found nothing holds the sentinel, and not whatever was in the buffer.
uint cast_sample(RasterSample sample, uint2 subtexel, out Projection answer, out HitSurface surface) {
    cast_nothing(answer);
    found_nothing(surface);

    // The weights are (1 - u - v, u, v) over the triangle's corners, the convention the raster wrote
    // and `geom::triangle::Hit` reads, so a rasterised sample and a ray hit interpolate identically.
    float3 weights = float3(1.0 - sample.bary.x - sample.bary.y, sample.bary.x, sample.bary.y);
    LowCorner a = corners[sample.triangle * 3];
    LowCorner b = corners[sample.triangle * 3 + 1];
    LowCorner c = corners[sample.triangle * 3 + 2];

    float3 position = a.position * weights.x + b.position * weights.y + c.position * weights.z;
    float3 shading = a.normal * weights.x + b.normal * weights.y + c.normal * weights.z;
    float3 cast = a.cast * weights.x + b.cast * weights.y + c.cast * weights.z;

    // Three valid averaged normals can cancel to zero at one point, and a vertex that no triangle uses
    // never got one. `BakeMesh::averaged_normal` uses the shading normal in both cases, and so does this.
    cast = normalize(length(cast) > 0.0 ? cast : shading);

    // The geometric normal is the triangle's, so it needs no interpolation. A degenerate face has
    // none (`Vec3::normalised` gives zero), and the cage direction is the correct result then.
    float3 flat = length(a.geometric) > 0.0 ? normalize(a.geometric) : cast;
    float2 uv = subtexel_uv(subtexel);

    // White on the cage map is the group's maximum offset. White on the skew map is no
    // correction, which is the cage normal. Black is full correction, casting straight
    // out from the face, which is what an off-axis projection on a chamfer needs.
    float outward = lerp(
        settings.cage_minimum,
        settings.cage_maximum,
        sample_map(cage_map, settings.cage_width, settings.cage_height, uv)
    );
    float3 blended = lerp(flat, cast, sample_map(skew_map, settings.skew_width, settings.skew_height, uv));
    float3 direction = normalize(length(blended) > 0.0 ? blended : cast);
    float reach = clamped_reach(outward + settings.cage_inward);

    if (cast_along(position, direction, outward, reach, a.material, answer, surface)) {
        return OUTCOME_HIT;
    }

    // A longer ray along the direction already tried, then the averaged, shading and geometric
    // normals in turn. A fallback whose direction an earlier one already covered is skipped
    // and not traced again, which on an unpainted skew map is the second fallback every time.
    float extended = clamped_reach(reach * FALLBACK_REACH);
    float3 chain[FALLBACK_STAGES];

    chain[0] = direction;
    chain[1] = cast;
    chain[2] = normalize(length(shading) > 0.0 ? shading : cast);
    chain[3] = flat;

    for (uint step = 0; step < FALLBACK_STAGES; step++) {
        bool repeated = step == 0 && extended <= reach;

        for (uint earlier = 0; earlier < step; earlier++) {
            repeated = repeated || dot(chain[step], chain[earlier]) > SAME_DIRECTION;
        }

        if (repeated) {
            continue;
        }

        if (cast_along(position, chain[step], outward, extended, a.material, answer, surface)) {
            return OUTCOME_RECOVERED;
        }
    }

    float3 tangent = a.tangent * weights.x + b.tangent * weights.y + c.tangent * weights.z;

    if (nearest_surface(position, direction, fan_side(direction, tangent), reach, a.material, answer, surface)) {
        return OUTCOME_NEAREST;
    }

    cast_nothing(answer);
    found_nothing(surface);

    return OUTCOME_MISS;
}


[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id: SV_DispatchThreadID, uint lane: SV_GroupIndex) {
    if (lane < OUTCOMES) {
        tally[lane] = 0;
    }

    GroupMemoryBarrierWithGroupSync();

    // The body is in a branch and not after an early return, because every lane
    // must reach both barriers, and a workgroup at the end is partly out of range.
    if (id.x < settings.count) {
        uint stride = settings.width * settings.ssaa;
        RasterSample sample = samples[id.x];
        Projection answer;
        HitSurface surface;

        if (sample.triangle == EMPTY) {
            // The raster never covered this subtexel, so it is none of the four outcomes.
            // Counting it would report every tile's empty margin as a cage that needs loosening.
            cast_nothing(answer);
            found_nothing(surface);
        } else {
            uint outcome = cast_sample(sample, uint2(id.x % stride, id.x / stride), answer, surface);

            surface.outcome = outcome;
            InterlockedAdd(tally[outcome], 1);
        }

        projections[id.x] = answer;

        if (settings.wants_surface != 0) {
            surfaces[id.x] = surface;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (lane < OUTCOMES) {
        InterlockedAdd(counts[lane], tally[lane]);
    }
}
