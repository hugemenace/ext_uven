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
// UVen: GPU UV packing and hardware ray-traced texture baking
// Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
// ~~~


import shared.gpu;


// A batch of rays from the host, traced against a top-level structure, with the hits returned. This is
// not a bake pass: the bake's own passes build their rays from the visibility buffer and reduce their
// results on the device, with no ray buffer between them. The query itself is the same either way.

static const uint ANY_HIT = 0;
static const uint CLOSEST_HIT = 1;


// Both structs below follow std430, which is the layout Slang gives a `StructuredBuffer`: a `float`
// aligns to 4, a `float2` to 8, a `float3` or `float4` to 16, and the struct's size rounds up to its
// widest member's alignment. Writing the host struct to Rust's packing and assuming the two agree would
// fail without an error, so the layout test in `gpu/vulkan/trace.rs` checks that both sides match.
//
// A scalar after each vector makes the whole ray two aligned loads, with no scalar unpacking.
struct TraceRay {
    float3 origin;
    float far;
    float3 direction;
    uint kind;
};

// `distance` is `MISS` if nothing was hit, a finite sentinel and not an infinity, so that a host
// reading it back never has to handle a NaN comparison. `bary` comes first because a `float2` must be
// at a multiple of 8, and every member after it is 4 bytes, so the struct is 24 bytes with no padding.
struct TraceHit {
    float2 bary;
    float distance;
    uint triangle;
    // `instanceCustomIndex`, which every chunk of one object shares, and not the instance's slot.
    uint instance;
    uint front_facing;
};

[[vk::binding(0, 0)]] RaytracingAccelerationStructure scene;
[[vk::binding(1, 0)]] StructuredBuffer<TraceRay> rays;
[[vk::binding(2, 0)]] RWStructuredBuffer<TraceHit> hits;

struct Chunk {
    uint offset;
    uint count;
};

[[vk::push_constant]] ConstantBuffer<Chunk> chunk;


[shader("compute")]
[numthreads(WORKGROUP_SIZE, 1, 1)]
void main(uint3 id: SV_DispatchThreadID) {
    if (id.x >= chunk.count) {
        return;
    }

    uint index = chunk.offset + id.x;
    TraceRay ray = rays[index];
    bool closest = ray.kind == CLOSEST_HIT;

    // `FORCE_OPAQUE` because the geometry has no alpha test and there is no any-hit shader to run: it lets the
    // traversal commit without returning to the shader, which is most of why an occlusion ray is the cheapest kind.
    uint flags = RAY_FLAG_FORCE_OPAQUE;

    if (!closest) {
        flags |= RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }

    RayDesc desc;
    desc.Origin = ray.origin;
    desc.TMin = 0.0;
    desc.Direction = ray.direction;
    desc.TMax = ray.far;

    // `RAY_FLAG_NONE` as the template argument, so every flag above is set at run time. Fixing them in the
    // template would need a pipeline per query kind, and a bake's traversals mix both kinds in one warp.
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(scene, flags, 0xff, desc);

    // All-opaque geometry produces no candidate to decide between, so this returns false on the first
    // call. It is a loop because the API requires one, and an empty loop over no candidates costs nothing.
    while (query.Proceed()) {}

    TraceHit hit;
    hit.bary = float2(0.0, 0.0);
    hit.distance = MISS;
    hit.triangle = 0xffffffff;
    hit.instance = 0xffffffff;
    hit.front_facing = 0;

    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        // (u, v) weights the second and third corners, so the first
        // corner takes 1 - u - v, the same convention the raster uses.
        hit.bary = query.CommittedTriangleBarycentrics();
        hit.distance = query.CommittedRayT();
        hit.triangle = query.CommittedPrimitiveIndex();
        hit.instance = query.CommittedInstanceID();
        hit.front_facing = query.CommittedTriangleFrontFace() ? 1 : 0;
    }

    hits[index] = hit;
}
