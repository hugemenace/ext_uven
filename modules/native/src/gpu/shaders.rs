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

// Every shader the engine ships, as the SPIR-V committed beside its Slang source, so end users and CI need no
// shader compiler. `tests/test_shaders.py` checks that each committed file matches a fresh build. The shaders
// are listed in one place, so everything embedded can be seen at once and is not spread across the passes.

pub const PROBE: &[u8] = include_bytes!("../shaders/probe.spv");
pub const TRACE: &[u8] = include_bytes!("../shaders/trace.spv");

// The packer: the searched tier's scan and the filled tier's shelves.
// Neither traces a ray, so they are listed apart from the bake's shaders.
pub const PACK_SCAN: &[u8] = include_bytes!("../shaders/pack_scan.spv");
pub const PACK_SHELF: &[u8] = include_bytes!("../shaders/pack_shelf.spv");

// The visibility pass. It has three files because each source is compiled with one `-entry main`, and the
// raster is two pipeline stages and a compute dispatch: the vertex stage places the UV triangle, the fragment
// stage marks the subtexels it covers, and the resolve turns the two accumulators into the visibility buffer.
pub const RASTER_VERTEX: &[u8] = include_bytes!("../shaders/raster_vertex.spv");
pub const RASTER_FRAGMENT: &[u8] = include_bytes!("../shaders/raster_fragment.spv");
pub const RASTER_RESOLVE: &[u8] = include_bytes!("../shaders/raster_resolve.spv");

// The two passes that trace. The projection traces one ray per AA sample against the group's structure,
// and the occlusion pass traces a share of the ray budget per AA sample against the global one.
pub const PROJECT: &[u8] = include_bytes!("../shaders/project.spv");
pub const OCCLUDE: &[u8] = include_bytes!("../shaders/occlude.spv");

// The bevel rounds the high-poly's hard edges at the hit, and rewrites the projection's normal
// in place. It runs after the gathers and before the resolves, because a tilted hemisphere would
// send some of the gather's rays below the surface they left, and darken every convex edge.
pub const BEVEL: &[u8] = include_bytes!("../shaders/bevel.spv");

// Thickness: the same hemisphere turned inward, with a closest hit and not an any
// hit. It has its own file because the value it keeps is a distance, not a count.
pub const THICKEN: &[u8] = include_bytes!("../shaders/thicken.spv");

// One resolve shader per map. They read different accumulators, the normal one the
// projections and the occlusion one the gather's results, so a single shader would
// have to bind buffers that a given map never reads. Every new map adds an entry here.
pub const RESOLVE_NORMAL: &[u8] = include_bytes!("../shaders/resolve_normal.spv");
pub const RESOLVE_OCCLUSION: &[u8] = include_bytes!("../shaders/resolve_occlusion.spv");

// The core surface maps. All three read only the projections: the object-space normal is
// the same averaged world normal the tangent map encodes, kept in the object's frame. The
// height is the signed distance the pass measured, and the position is where the ray hit.
pub const RESOLVE_NORMAL_OBJECT: &[u8] = include_bytes!("../shaders/resolve_normal_object.spv");
pub const RESOLVE_HEIGHT: &[u8] = include_bytes!("../shaders/resolve_height.spv");
pub const RESOLVE_POSITION: &[u8] = include_bytes!("../shaders/resolve_position.spv");

// Exposure reads the hit position too, and measures it against the hull the host built from the high-polys.
pub const RESOLVE_EXPOSURE: &[u8] = include_bytes!("../shaders/resolve_exposure.spv");

// Not a map: curvature is a pass over the resolved normals, and this shader resolves them. It writes six floats per
// texel, read back unencoded and differentiated across the whole image by `bake/curvature.rs` once every tile is done.
pub const RESOLVE_GUIDE: &[u8] = include_bytes!("../shaders/resolve_guide.spv");

// The bent normal reads the gather's second output and encodes in either basis.
// Thickness reads the inward gather and inverts it into the map's own polarity.
pub const RESOLVE_BENT: &[u8] = include_bytes!("../shaders/resolve_bent.spv");
pub const RESOLVE_THICKNESS: &[u8] = include_bytes!("../shaders/resolve_thickness.spv");

// The transfer maps, which all read `HitSurface`: which of the high-poly's triangles the
// ray hit, and where. The two ID maps resolve by mode against a palette the host built, and
// the attribute transfer resolves by mean against the high-poly's own marshalled array.
pub const RESOLVE_MATERIAL_ID: &[u8] = include_bytes!("../shaders/resolve_material_id.spv");
pub const RESOLVE_OBJECT_ID: &[u8] = include_bytes!("../shaders/resolve_object_id.spv");
pub const RESOLVE_TRANSFER: &[u8] = include_bytes!("../shaders/resolve_transfer.spv");

// How each texel's rays found the high-poly, from the outcome the projection keeps in `HitSurface`.
pub const RESOLVE_OUTCOME: &[u8] = include_bytes!("../shaders/resolve_outcome.spv");

// The only map here that traces nothing: the low-poly's own edges, from the visibility buffer and
// the corner positions alone. The derivative has no shader of its own. It is the tangent normal
// read as a slope, and `normal::slope_from_normal` is the only implementation of that conversion.
pub const RESOLVE_WIREFRAME: &[u8] = include_bytes!("../shaders/resolve_wireframe.spv");
