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


module raster;


// The fixed-point scale of the accumulated coverage. 2^20 leaves room for about four thousand triangles on one subtexel
// before a `uint` overflows, and resolves coverage a thousand times finer than the overlap warning's threshold.
public static const float COVERAGE_SCALE = 1048576.0;


// The low-poly's UV triangles, in absolute subtexels from the image corner, so one upload serves
// every tile, and only the push constant changes between tiles. There is no vertex or index
// buffer: the triangle is read from a storage buffer by `SV_VertexID`, so the pipeline needs no
// vertex input state, and the fragment stage reads the same buffer again to clip against it.
public struct RasterTriangle {
    public float2 a;
    public float2 b;
    public float2 c;
};


// Which subtexels of the image this pass covers, and how large the
// render area is. Only the vertex shader maps subtexels to clip space.
public struct RasterTile {
    public uint first_x;
    public uint first_y;
    public uint width;
    public uint height;
};


public float cross2(float2 first, float2 second) {
    return first.x * second.y - first.y * second.x;
}


// The weights are (1 - u - v, u, v). The caller checks for a degenerate triangle before calling this.
public float2 barycentric(float2 corners[3], float2 location) {
    float2 edge1 = corners[1] - corners[0];
    float2 edge2 = corners[2] - corners[0];
    float2 offset = location - corners[0];
    float determinant = cross2(edge1, edge2);

    return float2(cross2(offset, edge2) / determinant, cross2(edge1, offset) / determinant);
}


public bool is_inside(float2 bary) {
    return bary.x >= 0.0 && bary.y >= 0.0 && bary.x + bary.y <= 1.0;
}
