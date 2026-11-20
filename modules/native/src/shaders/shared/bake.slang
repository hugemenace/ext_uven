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


module bake;


// An output pixel is RGBA, as `CHANNELS` in `bake/target.rs` is.
public static const uint CHANNELS = 4;


// What every pass after `raster_resolve.slang` rebuilds a sample from. std430 puts the `float2` at 0 with an alignment
// of 8, `coverage` at 8 and `triangle` at 12, and the struct rounds to 16 either way. The layout test in
// `gpu/vulkan/raster.rs` checks the host side against it. `coverage` is a real partial area and not a count of covered
// sub-samples, because a sliver passing between sample points would read as zero and drop the island's outermost row.
public struct RasterSample {
    public float2 bary;
    public float coverage;
    public uint triangle;
};


// What one AA sample's ray found. Each `float3` is followed by the scalar std430 would have padded it with
// anyway. `position` is the point on the high-poly, kept because the occlusion rays leave from there.
// Otherwise the occlusion shader would have to repeat the whole ray construction in `project.slang`.
public struct Projection {
    public float3 position;
    public float distance;
    public float3 normal;
    // The signed distance from the low-poly surface to the hit, along the direction the ray was cast.
    // It is written here because the resolve has neither the cage offset nor the fallback's direction.
    public float height;
};


// One corner of one low-poly triangle, expanded from the vertex and corner domains Blender
// marshals, so the shader only indexes `triangle * 3 + corner`. std430 puts a `float3` at a
// multiple of 16, so each one is followed by a scalar, whether or not that scalar is named.
public struct LowCorner {
    public float3 position;
    public float pad0;
    public float3 normal;
    public float pad1;
    public float3 tangent;
    public float bitangent_sign;
    // The averaged normal, which does not depend on split edges, that an uncorrected ray is cast along.
    // Averaging keeps the rays from fanning apart at a hard edge, which would leave a gap along the crease.
    public float3 cast;
    public float pad2;
    // The geometric face normal, which is the skew map's target: black casts the ray straight
    // out from the face. It is per triangle, and written into all three of its corners.
    public float3 geometric;
    // Blender's material slot, numbered against the same table as the high-poly's, for the `MatchId` policy.
    public int material;
};


// What the transfer, material ID, object ID and ray outcome maps need from the hit that the
// projection does not keep. It is only written if one of those maps is in the map set, because
// a large tile would otherwise pay hundreds of megabytes for data most bakes never read.
public struct HitSurface {
    public float2 bary;
    // The high-poly's material slot at the hit, or `NO_MATERIAL` on a mesh marshalled without one.
    public int material;
    // `instanceCustomIndex`, which `job.rs` numbers across the whole set and not
    // within the group, because two groups' objects must not share an ID colour.
    public uint object;
    // The global triangle index, the same one `high_normals` is indexed by.
    public uint triangle;
    // One of the `OUTCOME_*` values, for the ray outcome map, or `OUTCOMES` where the raster covered nothing.
    public uint outcome;
};


// How one AA sample's ray found the high-poly, from best to worst, so the worst of a texel's
// samples is the largest. They are also the slots of the `counts` buffer, in the order
// `RayCounts::read` returns them. A subtexel the raster never covered is none of them.
public static const uint OUTCOME_HIT = 0;
public static const uint OUTCOME_RECOVERED = 1;
public static const uint OUTCOME_NEAREST = 2;
public static const uint OUTCOME_MISS = 3;
public static const uint OUTCOMES = 4;


// Numbered as `AXIS_VALUES` in `lib/bake_maps.py`.
public static const uint AXIS_Y_UP = 1;

// Numbered as `SPACE_VALUES` in `lib/bake_maps.py`.
public static const uint SPACE_OBJECT = 1;
