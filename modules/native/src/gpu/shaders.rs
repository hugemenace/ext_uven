// ██╗   ██╗██╗   ██╗███████╗███╗   ██╗
// ██║   ██║██║   ██║██╔════╝████╗  ██║
// ██║   ██║██║   ██║█████╗  ██╔██╗ ██║
// ██║   ██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║
// ╚██████╔╝ ╚████╔╝ ███████╗██║ ╚████║
//  ╚═════╝   ╚═══╝  ╚══════╝╚═╝  ╚═══╝
// UVen: GPU UV packing and hardware ray-traced texture baking
// Copyright (C) 2026 Tristan S. & Ian J. (Huge Menace)
// ~~~

// Every shader the engine ships, as the SPIR-V committed beside its Slang source, so end users and CI need no
// shader compiler. `tests/test_shaders.py` checks that each committed file matches a fresh build. The shaders
// are listed in one place, so everything embedded can be seen at once and is not spread across the passes.

pub const PROBE: &[u8] = include_bytes!("../shaders/probe.spv");

// The packer: the searched tier's scan and the filled tier's shelves.
pub const PACK_SCAN: &[u8] = include_bytes!("../shaders/pack_scan.spv");
pub const PACK_SHELF: &[u8] = include_bytes!("../shaders/pack_shelf.spv");
