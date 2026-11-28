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


module tangent;


// Below this length, the interpolated tangent has collapsed onto the
// normal and has no direction (`DEGENERATE_TANGENT` in `geom/tangent.rs`).
public static const float DEGENERATE_TANGENT = 1e-6;


// A tangent that was lost in marshalling or in interpolation must still give an orthonormal basis,
// or the encode divides by zero. Crossing with the axis most nearly perpendicular to the normal is
// never degenerate, and is deterministic, so two texels with the same normal get the same basis.
public float3 fallback_tangent(float3 normal) {
    float3 axis = float3(0.0, 0.0, 1.0);

    if (abs(normal.x) <= abs(normal.y) && abs(normal.x) <= abs(normal.z)) {
        axis = float3(1.0, 0.0, 0.0);
    } else if (abs(normal.y) <= abs(normal.z)) {
        axis = float3(0.0, 1.0, 0.0);
    }

    return normalize(cross(normal, axis));
}


// The same basis as `geom/tangent.rs`: Blender's own MikkTSpace tangent, Gram-Schmidt orthonormalised
// against the interpolated normal. Tangents are never recomputed here, because Blender owns them.
public void tangent_basis(
    float3 normal,
    float3 tangent,
    float bitangent_sign,
    out float3 out_tangent,
    out float3 out_bitangent,
    out float3 out_normal,
) {
    out_normal = normalize(normal);

    float3 projected = tangent - out_normal * dot(out_normal, tangent);

    out_tangent = length(projected) > DEGENERATE_TANGENT ? normalize(projected) : fallback_tangent(out_normal);
    out_bitangent = cross(out_normal, out_tangent) * (bitangent_sign < 0.0 ? -1.0 : 1.0);
}
