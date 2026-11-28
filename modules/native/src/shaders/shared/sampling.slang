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


module sampling;


public static const float TAU = 6.28318530717958647692;

// The Laine-Karras constants, and 2⁻²⁴. `bake/sampling.rs` explains each value.
public static const uint LAINE_KARRAS_0 = 0x6c50b47c;
public static const uint LAINE_KARRAS_1 = 0xb82f1e52;
public static const uint LAINE_KARRAS_2 = 0xc7afe638;
public static const uint LAINE_KARRAS_3 = 0x8d22f6e6;

public static const float UNIT = 1.0 / 16777216.0;


public uint hash(uint value) {
    value ^= value >> 16;
    value *= 0x7feb352d;
    value ^= value >> 15;
    value *= 0x846ca68b;
    value ^= value >> 16;

    return value;
}


// Owen's nested uniform scramble as a hash on the reversed word, as Burley formulates
// it. Reversing puts the most significant bit last, where the permutation's carries
// can reach every bit below it, which makes the scramble nested and not per bit.
public uint owen(uint value, uint seed) {
    uint scrambled = reversebits(value) + seed;

    scrambled ^= scrambled * LAINE_KARRAS_0;
    scrambled ^= scrambled * LAINE_KARRAS_1;
    scrambled ^= scrambled * LAINE_KARRAS_2;
    scrambled ^= scrambled * LAINE_KARRAS_3;

    return reversebits(scrambled);
}


// Dimension 1: the Sobol' sequence for the primitive polynomial x² + x + 1, whose
// direction numbers come from the running xor-shift below instead of a table.
public uint sobol(uint index) {
    uint result = 0;
    uint direction = 1u << 31;

    while (index != 0) {
        if ((index & 1) != 0) {
            result ^= direction;
        }

        direction ^= direction >> 1;
        index >>= 1;
    }

    return result;
}


public float unit(uint value) {
    return float(value >> 8) * UNIT;
}


// One point of the texel's sequence, in [0, 1)². Dimension 0 is
// the radical inverse in base 2, which is the reversed index.
public float2 point_at(uint2 scramble, uint index) {
    return float2(
        unit(owen(reversebits(index), scramble.x)),
        unit(owen(sobol(index), scramble.y))
    );
}


// The two dimensions have different seeds. With one seed, the scramble
// would move them together and keep the sequence on its diagonal.
public uint2 scramble_for(uint x, uint y) {
    uint seed = hash(hash(x) + 0x9e3779b1 + y);

    return uint2(hash(seed ^ 0x51633e2d), hash(seed ^ 0x68bc21eb));
}


// `Vec3::orthonormal_basis`, Duff et al.'s branchless frame. The sign keeps it stable as z approaches
// −1, where the usual cross-product construction collapses. Any frame works, because a hemisphere
// sampler only needs the directions spread around the normal, in no particular orientation.
public void orthonormal_basis(float3 normal, out float3 tangent, out float3 bitangent) {
    float sign = normal.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (sign + normal.z);
    float b = normal.x * normal.y * a;

    tangent = float3(1.0 + sign * normal.x * normal.x * a, sign * b, -sign * normal.x);
    bitangent = float3(b, sign + normal.y * normal.y * a, -normal.y);
}


// A cosine-weighted direction around `normal`, restricted to a cone of the given half-angle. `cone_cosine` is
// that angle's cosine, so a full hemisphere is 0, and the expression becomes the plain cosine-weighted sample.
public float3 cosine_cone(float3 normal, float2 point, float cone_cosine) {
    float3 tangent;
    float3 bitangent;

    orthonormal_basis(normal, tangent, bitangent);

    // cos²θ uniform over [cos²α, 1] is the cosine-weighted distribution inside the cone.
    float cosine = sqrt(max(1.0 - point.x * (1.0 - cone_cosine * cone_cosine), 0.0));
    float sine = sqrt(max(1.0 - cosine * cosine, 0.0));
    float phi = TAU * point.y;

    return tangent * (sine * cos(phi)) + bitangent * (sine * sin(phi)) + normal * cosine;
}
