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


// Clipping a square by three half-planes can add one vertex per plane, so a result has at most
// seven vertices. The buffer has room for eight, as `MAX_CLIP_VERTICES` in `coverage.rs` does.
public static const uint MAX_CLIP_VERTICES = 8;

// A UV triangle thinner than this in subtexel units has no usable barycentric, so it is dropped, to
// avoid dividing by its area (`DEGENERATE_AREA` in `conservative.rs`). Each raster shader rejects it,
// and it is not left out of the buffer, because the sample's triangle index is an index into the mesh's
// own list, and a buffer with gaps would renumber every triangle after the first degenerate one.
public static const float DEGENERATE_AREA = 1e-9;


public float signed_area(float2 corners[3]) {
    return cross2(corners[1] - corners[0], corners[2] - corners[0]) * 0.5;
}


// Cross products of absolute subtexel coordinates reach millions on a large map, where a
// float step is coarser than the sliver of a border texel: the area then quantizes to noise
// or to zero, and the outermost row of an island is lost. Shifting onto the first vertex
// keeps every term the size of the polygon itself, which is never wider than one subtexel.
public float polygon_area(float2 polygon[MAX_CLIP_VERTICES], uint count) {
    float2 origin = polygon[0];
    float total = 0.0;

    for (uint index = 0; index < count; index++) {
        float2 current = polygon[index] - origin;
        float2 next = polygon[(index + 1) % count] - origin;

        total += cross2(current, next);
    }

    return abs(total * 0.5);
}


public uint clip_to_edge(inout float2 polygon[MAX_CLIP_VERTICES], uint count, float2 start, float2 end) {
    float2 output[MAX_CLIP_VERTICES];
    uint written = 0;
    float2 edge = end - start;

    for (uint index = 0; index < count; index++) {
        float2 current = polygon[index];
        float2 next = polygon[(index + 1) % count];
        float current_side = cross2(edge, current - start);
        float next_side = cross2(edge, next - start);

        if (current_side >= 0.0 && written < MAX_CLIP_VERTICES) {
            output[written] = current;
            written++;
        }

        if ((current_side >= 0.0) != (next_side >= 0.0) && written < MAX_CLIP_VERTICES) {
            float fraction = current_side / (current_side - next_side);

            output[written] = current + (next - current) * fraction;
            written++;
        }
    }

    for (uint index = 0; index < written; index++) {
        polygon[index] = output[index];
    }

    return written;
}


// The exact area of the overlap between the triangle and the unit square whose lower corner is `minimum`,
// which is the subtexel's real coverage. Conservative rasterization only says that the triangle touches the
// square, and not how much of it the triangle covers. Sub-sampling was the alternative, but a sliver that
// misses every sample point would read as zero coverage, and bring back the border hole this exists to fill.
public float unit_square_overlap(float2 corners[3], float2 minimum) {
    float2 polygon[MAX_CLIP_VERTICES];

    polygon[0] = minimum;
    polygon[1] = float2(minimum.x + 1.0, minimum.y);
    polygon[2] = float2(minimum.x + 1.0, minimum.y + 1.0);
    polygon[3] = float2(minimum.x, minimum.y + 1.0);

    uint count = 4;

    // Sutherland-Hodgman keeps whatever is to the left of each edge, so a clockwise triangle
    // must be reversed first, or every corner would clip everything away. A mirrored UV
    // island has clockwise triangles, which is also why nothing is culled earlier.
    float2 wound[3] = { corners[0], corners[1], corners[2] };

    if (signed_area(corners) < 0.0) {
        wound[1] = corners[2];
        wound[2] = corners[1];
    }

    bool whole = true;

    for (uint corner = 0; corner < 4; corner++) {
        whole = whole && is_inside(barycentric(wound, polygon[corner]));
    }

    if (whole) {
        return 1.0;
    }

    for (uint edge = 0; edge < 3; edge++) {
        count = clip_to_edge(polygon, count, wound[edge], wound[(edge + 1) % 3]);

        if (count < 3) {
            return 0.0;
        }
    }

    return polygon_area(polygon, count);
}
