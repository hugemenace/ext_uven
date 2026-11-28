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

// Every shader the engine ships, as the SPIR-V and the MSL that `scripts/compile_shaders.py`
// writes beside its Slang source. The binary embeds them, so end users need no shader compiler
// for Vulkan, and Metal compiles the MSL with the compiler macOS includes. The shaders are listed
// in one place, so everything embedded can be seen at once and is not spread across the passes.
//
// The SPIR-V is embedded on macOS too, because the tests in `reflect.rs` read it, and it is a few hundred kilobytes.
#[derive(Clone, Copy)]
pub struct Shader {
    pub name: &'static str,
    pub spirv: &'static [u8],
    #[cfg(target_os = "macos")]
    pub msl: &'static str,
}

macro_rules! shader {
    ($name:literal) => {
        Shader {
            name: $name,
            spirv: include_bytes!(concat!("../shaders/", $name, ".spv")),
            #[cfg(target_os = "macos")]
            msl: include_str!(concat!("../shaders/", $name, ".metal")),
        }
    };
}

pub const PROBE: Shader = shader!("probe");
pub const TRACE: Shader = shader!("trace");

// The packer: the searched tier's scan and the filled tier's shelves.
// Neither traces a ray, so they are listed apart from the bake's shaders.
pub const PACK_SCAN: Shader = shader!("pack_scan");
pub const PACK_SHELF: Shader = shader!("pack_shelf");

// The visibility pass. It has three files because each source is compiled with one `-entry main`, and the
// raster is two pipeline stages and a compute dispatch: the vertex stage places the UV triangle, the fragment
// stage marks the subtexels it covers, and the resolve turns the two accumulators into the visibility buffer.
pub const RASTER_VERTEX: Shader = shader!("raster_vertex");
pub const RASTER_FRAGMENT: Shader = shader!("raster_fragment");
pub const RASTER_RESOLVE: Shader = shader!("raster_resolve");

// The visibility pass on Metal, which replaces the vertex and fragment stages with one
// compute dispatch over bins of subtexels, because Metal has no conservative rasteriser.
pub const RASTER_BINS: Shader = shader!("raster_bins");

// The two passes that trace. The projection traces one ray per AA sample against the group's structure,
// and the occlusion pass traces a share of the ray budget per AA sample against the global one.
pub const PROJECT: Shader = shader!("project");
pub const OCCLUDE: Shader = shader!("occlude");

// The bevel rounds the high-poly's hard edges at the hit, and rewrites the projection's normal
// in place. It runs after the gathers and before the resolves, because a tilted hemisphere would
// send some of the gather's rays below the surface they left, and darken every convex edge.
pub const BEVEL: Shader = shader!("bevel");

// Thickness: the same hemisphere turned inward, with a closest hit and not an any
// hit. It has its own file because the value it keeps is a distance, not a count.
pub const THICKEN: Shader = shader!("thicken");

// One resolve shader per map. They read different accumulators, the normal one the
// projections and the occlusion one the gather's results, so a single shader would
// have to bind buffers that a given map never reads. Every new map adds an entry here.
pub const RESOLVE_NORMAL: Shader = shader!("resolve_normal");
pub const RESOLVE_OCCLUSION: Shader = shader!("resolve_occlusion");

// The core surface maps. All three read only the projections: the object-space normal is
// the same averaged world normal the tangent map encodes, kept in the object's frame. The
// height is the signed distance the pass measured, and the position is where the ray hit.
pub const RESOLVE_NORMAL_OBJECT: Shader = shader!("resolve_normal_object");
pub const RESOLVE_HEIGHT: Shader = shader!("resolve_height");
pub const RESOLVE_POSITION: Shader = shader!("resolve_position");

// Exposure reads the hit position too, and measures it against the hull the host built from the high-polys.
pub const RESOLVE_EXPOSURE: Shader = shader!("resolve_exposure");

// Not a map: curvature is a pass over the resolved normals, and this shader resolves them. It writes six floats per
// texel, read back unencoded and differentiated across the whole image by `bake/curvature.rs` once every tile is done.
pub const RESOLVE_GUIDE: Shader = shader!("resolve_guide");

// The bent normal reads the gather's second output and encodes in either basis.
// Thickness reads the inward gather and inverts it into the map's own polarity.
pub const RESOLVE_BENT: Shader = shader!("resolve_bent");
pub const RESOLVE_THICKNESS: Shader = shader!("resolve_thickness");

// The transfer maps, which all read `HitSurface`: which of the high-poly's triangles the
// ray hit, and where. The two ID maps resolve by mode against a palette the host built, and
// the attribute transfer resolves by mean against the high-poly's own marshalled array.
pub const RESOLVE_MATERIAL_ID: Shader = shader!("resolve_material_id");
pub const RESOLVE_OBJECT_ID: Shader = shader!("resolve_object_id");
pub const RESOLVE_TRANSFER: Shader = shader!("resolve_transfer");

// How each texel's rays found the high-poly, from the outcome the projection keeps in `HitSurface`.
pub const RESOLVE_OUTCOME: Shader = shader!("resolve_outcome");

// The only map here that traces nothing: the low-poly's own edges, from the visibility buffer and
// the corner positions alone. The derivative has no shader of its own. It is the tangent normal
// read as a slope, and `normal::slope_from_normal` is the only implementation of that conversion.
pub const RESOLVE_WIREFRAME: Shader = shader!("resolve_wireframe");
