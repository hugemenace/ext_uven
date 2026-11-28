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


import shared.raster;


struct Varying {
    float4 position : SV_Position;
    // Flat, so the fragment shader reads the same triangle from every corner of it. Only the index
    // is passed and not the three corners, because the fragment stage has the buffer bound anyway.
    nointerpolation uint triangle : TEXCOORD0;
};

[[vk::binding(0, 0)]] StructuredBuffer<RasterTriangle> triangles;

[[vk::push_constant]] ConstantBuffer<RasterTile> tile;


[shader("vertex")]
Varying main(uint vertex: SV_VertexID) {
    uint index = vertex / 3;
    uint corner = vertex % 3;

    RasterTriangle raster = triangles[index];
    float2 corners[3] = { raster.a, raster.b, raster.c };
    float2 local = corners[corner] - float2(tile.first_x, tile.first_y);

    Varying output;

    // No Y flip. Clip -1 is framebuffer row 0, which this maps to subtexel `first_y`, so
    // the fragment shader's `SV_Position.y` counts the same way as the subtexel index.
    output.position = float4(local / float2(tile.width, tile.height) * 2.0 - 1.0, 0.0, 1.0);
    output.triangle = index;

    return output;
}
