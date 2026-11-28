# UVen

Ray-traced map and texture baker with fast GPU UV packing, for Blender. UVen has three tools, each in the sidebar's UVen tab of its editor:

- **UV Packer** (UV Editor): packs UV islands, solves the smallest texture size for a texel density, and stacks islands that share a footprint.
- **Map Baker** (3D Viewport): bakes maps from high-polys onto low-polys, such as normal, height, ambient occlusion and ID maps, by tracing rays against the high-polys on the GPU.
- **Texture Baker** (Shader Editor): bakes a material's channels with Cycles, then packs those and the baked maps into output textures, one source per channel.

The 3D Viewport's **Object › UVen** menu, also at the bottom of the viewport's right-click menu in Object Mode, has **Simplify Geometry**, which copies dense high-polys with their flat areas merged and their shading kept, so they draw and bake faster.

The packing and baking happen in a Rust native module that drives the GPU through Vulkan, or through Metal on macOS. Python reads from Blender, passes flat arrays to the module, and writes the results back.

The shared conventions in `tooling/agents/conventions.md` apply here too. Read them before changing anything:

@tooling/agents/conventions.md


## Layout

```
ext_uven/
├── __init__.py               METADATA and HOST, then the common.bootstrap call
├── blender_manifest.toml
├── ext.toml                  year, crate, platforms, shader compile, slangc version, the files the zip includes
├── modules/
│   ├── native/               the Rust crate, the typed stubs for its module, and the loader for its binary
│   ├── config/               the panels' tab, layout values and resolution presets, the paint maps' resolution, and
│   │                         the limits the native module enforces
│   ├── preferences/          UvenPreferences, with its General and About tabs, and the usage stats setting
│   ├── properties/           scene.uven (pack settings, bake set, shader bake settings) and its typed accessors
│   ├── lib/                  marshalling, bake groups and maps, the baked maps' material, BVH cache, ID masks, output
│   │                         textures, paint maps, polls, planar decimation
│   ├── core/                 the operator base and the Set Resolution operators each editor shares
│   ├── pack/                 Pack Islands, Solve Texture Size, stacking, Set Target Density and Reset Pack Settings
│   ├── bake/                 the map bake, the shader bake, bake sets, Create Material, output textures, paint maps,
│   │                         ID masks and Simplify Geometry
│   └── ui/                   the three panels, the Object and Add menu entries, the cage, stack and map preview
│                             overlays
├── scripts/                  development only: compile_shaders.py (the pre_build) and blue_noise.py
├── tests/                    pytest, including the Blender tests
├── common/                   ← ext_common (submodule)
└── tooling/                  ← ext_tooling (submodule, never shipped)
```

The crate, in `modules/native/`:

```
modules/native/
├── __init__.py               NATIVE_AVAILABLE and the stubs
├── src/
│   ├── lib.rs                the Python module: its functions, classes and constants
│   ├── pack/                 islands, sort orders, the GPU search, the size solver, stacking and density
│   ├── bake/                 the bake job: inputs, maps, the cage, the acceleration structures, dilation, composition
│   ├── gpu/                  the device survey, the embedded shaders and each pass; vulkan/ and metal/ each hold a
│   │                         backend's device, allocation, pipelines and acceleration structures
│   ├── raster/, geom/        texel coverage, triangles, tangents, averaged normals and planar decimation
│   ├── math/, image/         vectors and transforms, encoding and dithering
│   └── shaders/              each shader's Slang source and its untracked SPIR-V and MSL; shared/ holds the modules they
│                             import
├── tests/                    integration tests that need a GPU
└── examples/pack_bench.rs    replays a pack dump outside Blender
```

The feature groups are `pack`, `bake` and `ui`. They keep the default `ORDER` of 0.


## Rules for This Repository

- **Generic code goes in `common`.** Mesh arrays, images, profiling, polls and the modal progress bar live there. `lib` keeps only what belongs to UVen's own features.
- **Scene settings are read through their accessors:** `get_pack_settings`, `get_bake_set` and `get_shader_bake_settings` in `properties/accessors.py`.
- **The stubs follow the Rust API.** `modules/native/__init__.py` declares every function, class and constant the module exports. `tests/test_native_module.py` checks that the stubs and the binary agree on each export, each class member and each constructor's parameters, and that each array's dtype in the stubs matches its Rust signature.
- **Limits.** Each property passed to the native module that it refuses past a value, such as a resolution, has that value as its hard `max`, from `config.limits`. `test_every_limited_property_stops_at_the_native_limit` checks each against the binary.
- **Python tables of native values** map an enum item to the number Rust expects, such as `ROTATION_MODE_VALUES`. They hold the numbers as literals. If a Rust constant changes, change the table too: `test_every_value_table_matches_the_native_constants` checks each table against the binary.
- **The compiled shaders are built, not committed.** The binary embeds the `.spv` and `.metal` files beside each shader (`gpu/shaders.rs`), and `shaders/.gitignore` keeps those files out of git. Vulkan runs the SPIR-V. Metal compiles the MSL when a pass first needs it, with the compiler macOS includes, so no Xcode is needed. Every platform embeds the SPIR-V, because the tests in `gpu/reflect.rs` read it.
  - `scripts/compile_shaders.py` writes them. It is the `pre_build`, so `build_native.py` and the rust check run it first. Run it by hand after changing a `.slang` file if you build with cargo directly.
  - It needs the `slangc` version that `ext.toml` pins, because another version can compile different SPIR-V or MSL from the same source. With any other version, or none, it fails and names the command that installs the pinned one.
  - CI compiles the shaders on each platform's runner, so each release's binaries carry shaders built from the sources at that commit.
  - Each top-level `.slang` file is one shader, compiled with `-entry main`, which `slangc` renames to `main_0` in MSL. The modules in `shared/` are only imported.
- **The backends.** `gpu/mod.rs` picks Metal on macOS and Vulkan everywhere else. Both provide the same types, so each pass in `gpu/` is written once and records through `Commands`. The Vulkan backend is also compiled on macOS, without being used, so the checks on a Mac still check it.
  - **Metal's bindings.** Slang gives each binding the buffer index of its Vulkan binding number, and the push constant block the index after the last binding, which `Commands::dispatch` sets with `setBytes`.
  - **Metal's math.** Fast math is turned off, because Metal's default would let the compiler reorder float operations, and the results would differ from Vulkan's.
  - **Metal's raster.** Metal has no conservative rasteriser, and the M1 has no 64-bit atomic, so `raster_bins.slang` replaces the vertex and fragment stages. The host sorts each tile's UV triangles into 8 × 8 subtexel bins, and each thread clips its bin's triangles against its own subtexel with the same functions as the fragment shader (`shared/raster.slang`). It writes the same winners and totals, so `raster_resolve.slang` runs unchanged, and the visibility is the same as Vulkan's.
  - **Metal's structures.** An instance refers to its bottom-level structure by an index into an array, and not by an address, so a top-level `Structure` keeps the bottom-level ones it was built over, and each dispatch that traces makes them resident. The instances use the user ID descriptor, which carries the object index that the shaders read as the instance ID.
- **Rust and Slang agree through tests.** Values both sides use, such as the workgroup size, the sentinels and the structs passed to the GPU, are declared once in Rust and once in `shaders/shared/`. The tests in `gpu/reflect.rs` read the compiled SPIR-V and the Slang sources, and check each pipeline's workgroup size, push constant size and bindings, and each shared constant, against Rust. A new pipeline or shared value gets the same check.
- **Every operator idname, menu, panel and property name is permanent.** See Compatibility in the conventions. UVen also stores these names in users' files, so they are permanent too:
  - `scene.uven` and every property under it;
  - the `uven_stack` mesh attribute, which holds each island's stack group;
  - the `uven_uv_state` custom property on paint maps, and `uven_id_legend` on baked ID maps;
  - the "UVen ID Mask" node group. It is an exception to the conventions' `<Prefix>.<Name>` pattern, because users see it in the Shader Editor.


## Testing

- **pytest without Blender** loads the native module with `tooling.lib.native.load_binary`, so build it first with `build_native.py`. These tests cover the packer, every map the baker writes, output texture composition, planar decimation, the stubs and `lib/bake_groups.py`.
- **The Blender tests** (`tests/test_blender_*.py`) zip the working tree as `package.py` would, install it into a throwaway profile on each of `BLENDER_MIN` and `BLENDER_LATEST`, and run each test's script in a background Blender, through `ext_tooling`'s harness (see the conventions). UVen's own helpers, such as `quad_grid` and `fake_gpu`, are in `tests/uven_scenes.py`. The Blender tests run every operator, including the modal ones, and also cover the properties, the handlers, the overlays' data and every panel. They skip if neither variable is set.
- **Snapshots.** `tests/snapshots/registration.json` holds everything UVen registers, and `polls.json` every operator's poll message in each tested state. If a change is intended, rewrite them with `EXT_UPDATE_SNAPSHOTS=1` and check the diff.
- **GPU tests.** CI runners have no GPU, so the pytest and Rust tests that need one are skipped there, with the reason printed. Run them on a machine with a card that can bake before handing back a change to the GPU code.
- **Rust** runs through `check.py`'s `rust` check. Setting `UVEN_VULKAN_VALIDATION` to any value turns on the Vulkan validation layer. On macOS, `MTL_DEBUG_LAYER=1` and `MTL_SHADER_VALIDATION=1` turn on Metal's API and shader validation. Each slows every command, so timings taken under them mean nothing.
- **Checked by hand** in a running Blender: the cage shell, stack and map preview overlays, painting the cage and skew maps, the progress and Esc on Pack Islands, Solve Texture Size, Bake Maps and Bake Textures, the Info panel's GPU memory box during a bake, and Create Material's confirmation dialog.


## How the Modules Fit Together

### Jobs

- **Pack Islands, Solve Texture Size and Bake Maps** each start a native job (`PackJob`, `SolveJob`, `BakeJob`) that runs on a Rust worker thread. The operator reads the meshes into flat arrays (`lib.mesh_data`), builds the native settings from `scene.uven`, and starts the job.
- **Modal.** `invoke` makes the operator modal. `common.operators.ModalProgress` runs a timer, each timer event reads the job's progress, and `take_result` ends it. Esc stops a pack and keeps the best layout found so far, and cancels a solve or a bake. A second Esc during a pack's settle skips the settle and keeps the search's own layout.
- **`execute`** runs the same job synchronously, for scripts and the redo panel. `take_result` releases the GIL while it waits.
- **Errors.** `common.errors.reports_errors` reports an unexpected exception and cancels the operator. `core.UvenOperatorBase`'s `invoke` is decorated with it, and so is any `execute`, `invoke` or `modal` that can fail, since a script, the redo panel and the job's timer call them without that `invoke`. A job's operator passes its clean-up, which runs first. A bake's expected failures, such as a cage that misses its high-poly, come back as codes in the result, and Python has a message for each.
- **Polls** check that the native module is loaded and, for an operator that uses the GPU, that the card supports what it needs. `lib.polling` has the bundles. The message for a GPU check is the module's own reason, from `gpu_problem()` or `gpu_compute_problem()`. The survey behind them starts on a thread of its own when the native group registers (`start_gpu_survey()`), so the first poll finds it done, and the group's `unregister` joins it (`finish_gpu_survey()`). Blender disables extensions as it quits, and a survey still inside the Vulkan driver when the driver is unloaded deadlocks the exit.

### Packing

- **Input.** Each mesh is read in Object Mode, because bmesh has no `foreach_get`. Pinned or selected islands can be locked in place. Islands that share a `uven_stack` group are packed as one: each member is placed on the group's representative island, or a whole tile away from it if Tile Offset is set.
- **The search** tries many candidate layouts a round on the GPU, varying the islands' sort order, small perturbations of it, and where each shelf's bands start. The largest islands, which cover most of the area, are placed by a scan over a grid (`pack_scan.slang`), and the rest are filled in on shelves (`pack_shelf.slang`). Each improvement is passed to the operator, which writes the UVs at the next timer event. Before a candidate is used, the host replays its layout on its own map (`population::placements`) and refuses one that puts an island on blocked cells. A card that runs the shaders correctly never has one refused. Below texel resolution nothing else would catch it, because only a settled layout is measured, so Pack Islands warns with the count.
- **Solve Texture Size** tries square, 2:1 and 4:1 image sizes at the target texel density, with short trials of the same search, and lists the sizes that work. Use Size sets the packer's resolution to one of them.
- **Pack dumps.** If `UVEN_PACK_DUMP` is set to a path, each pack writes its input there, and `examples/pack_bench.rs` replays it outside Blender.

### Baking Maps

- **The bake set** (`scene.uven.bake_set`) is built by Create Bake Set from the selected meshes, which are grouped by their low and high name suffixes (`lib.bake_groups`). Each group is one or more low-polys and their high-polys. Each group's cage Maximum and Inward start at `CAGE_SHARE` of its evaluated low-poly's world-space bounding box diagonal, so a new set fits parts at any scale.
- **Acceleration structures.** Each group traces against a top-level structure over the bottom-level structures of its high-polys. The bottom-level structures stay in a session cache keyed by mesh contents (`bake/scene.rs`), so a bake of an unchanged scene does not build them again. `lib.bake_cache` clears the cache on a file load, and when an object's geometry or transform changes, only to free memory. A shading change doesn't clear it: it changes no structure, and loading a bake's maps back sends one to every object whose material uses them.
  - **Memory.** Each build is planned against a quarter of the free video memory, read from `VK_EXT_memory_budget`, or on Metal, what this process has not allocated of the device's recommended working set. If a high-poly's build doesn't fit, the cache first evicts the structures used least recently, except those the current group and the shared occlusion tier hold. If it still doesn't fit, the mesh is split spatially into chunks, each a bottom-level structure and an instance of its own, so the peak is one chunk's build.
  - **Running out.** The device notes any allocation or submit that fails for want of video memory, and a bake that fails after one returns the `out_of_memory` code, with the driver's message printed to the console. A retry that recovers clears the note.
  - **Freeing.** With the Free GPU Memory After Baking preference on, the bake operator clears the cache once it has taken the job's result. Otherwise the Info panel shows what is kept and has a Free GPU Memory button. The job holds the cache's lock for the whole bake, so anything that runs at redraw rate reads it through `bvh_cache_usage()`, which never waits and returns `None` while a bake holds it.
  - **Instances.** A hit's instance slot finds its triangles through `instance_bases`, uploaded in `Residency::placements` order, and its custom index is the object, which every chunk of one object shares.
- **The passes,** tile by tile, over only the tiles the group's UV triangles reach (`schedule::reached`): the low-poly's UV triangles are rasterised, and a ray per sample is projected from the cage onto the high-polys. The occlusion, thickness and bevel passes run if the chosen maps need them, and each map's resolve shader turns the results into texels. Dilation, curvature and encoding run on the CPU.
- **The exposure hull** (`bake/exposure.rs`) is built on the host from the high-polys of every group that is not isolated, and an isolated group builds its own. For each of a fixed set of directions, the furthest vertex along it is found, and the hull is the convex hull of those vertices. The resolve reads each sample's hit position: Distance is its depth inside the hull, and Contact estimates how far the object must tip, from each direction's resting orientation, before the sample touches the ground. Contact is divided by its value at a box's corner, so white means as exposed as a right-angled corner at any spread.
- **The cage and skew maps** are images painted on the low-poly (Paint Cage, Paint Skew). The bake samples them for each texel's cage offset and skew correction. Each map is stamped with the UV layout it was painted on, so a bake after a repack warns that the paint no longer matches.
- **Output.** Rust writes each map to a PNG in the bake set's output folder, and Python loads the files back. No image buffer crosses back to Python. `lib.bake_maps.MAPS` lists every map in the map list with its native constant. `ALL_MAPS` adds the ray outcome map, which the Info panel turns on: it colours each texel by the worst outcome of its rays, from the outcome the projection keeps in `HitSurface`, and is not dilated.
- **Results.** The Results subpanel works from the loaded images, found by their output paths, with no bake of its own.
  - **Preview** (`ui.map_preview`) draws each visible low-poly of the included groups with one baked map, in a draw handler, so no material or object in the file changes. Blender encodes a custom shader's output to sRGB on 4.5 and 5.x, so the shader decodes the map first, and the viewport shows the values the file stores. A small depth bias keeps the low-poly's own surface from showing through.
  - **Create Material** (`lib.bake_material`) builds one material for the set, because every low-poly shares one UV layout and one set of maps, and assigns it to every low-poly. If a low-poly already has a material, it asks first, and a replaced material that nothing else uses gets a fake user, so it stays in the file. The tangent space normal map is used if it was baked, with any flipped channel inverted back to OpenGL. Ambient occlusion multiplies a grey Base Color, and the height map drives a Displacement node at twice the last bake's extent. Every other baked map from the map list is added unlinked, and the ray outcome map is left out.

### Baking Textures

- **Output textures** (`scene.uven.shader_bake.outputs`) each have four channels. A channel's source is a constant, a material socket, a map from the bake set's last bake, any image, or nothing.
- **Sockets** are baked with Cycles one at a time: `lib.shader_bake` links the socket's input to an Emission shader in a copy of each material, bakes, reads the image back, and restores the materials and the scene's settings however the bake ends. A socket that is unlinked and holds the same value in every material is not baked.
- **The modal bake** runs each socket's Cycles bake as Blender's bake job, so Blender keeps drawing and the status bar keeps updating. The job reads the material copies and the scene's settings while it runs, so they are held in an `ExitStack` until the job finishes. The job takes Esc for itself, so `object.uven_watch_bake`, a `common.operators.JobWatch` invoked after each job starts, notes Esc for the bake to read. `execute` bakes each socket with a blocking call instead, for scripts.
- **Composition.** `native.OutputBake` takes every source, composes each output's channels, dilates the result once and writes it.
- **ID masks.** A baked ID map stores its legend on the image. In the Shader Editor, **Add › UVen › ID Mask** adds a black and white mask for the chosen IDs, using the legend and the "UVen ID Mask" node group.

### Simplify Geometry

- **The copy.** Run from a menu, the operator first opens a dialog with its options, since a dense mesh can take seconds, and it has no redo panel. Each selected mesh is then evaluated, decimated by `native.planar_decimate` (`geom/decimate.rs`), and written to a new `<name>_proxy` object with the original's transform, parent and material slots, and none of its modifiers. The original is hidden, and it and the bake set are otherwise left alone. Create Bake Set removes the `_proxy` suffix before it matches names, so a proxy pairs with its original's low-poly.
- **Regions.** Triangles are grouped into planar regions. A triangle joins a region if its face is within the angle of the region's first triangle, and its corner normals within twice the angle. Material boundaries and sharp edges can be delimited.
- **Curves are kept.** A triangle with a corner normal more than half the angle from its own face is shaded as part of a curve, such as the shading of a fillet spreading onto the flat beside it. It keeps its corners, and so do the triangles within the operator's Margin, counted in rings, around it. A merged triangle blends its corner normals along its whole length, so it would spread that shading much further than the original faces did, and a mirror finish shows each such triangle as a streak.
- **Collapses.** Each vertex inside a region, and each vertex on a straight stretch of a region's border, is collapsed onto a neighbour, so no vertex moves and none is created. The collapses are made best-shaped first, from a queue, and a collapse that would leave a triangle with an angle under 15 degrees is refused. Without that floor, a flat area becomes a fan of slivers from its border, and a mirror finish shows the normal blended along each sliver as a streak.
- **Flips.** Edges inside a region are then flipped where that rounds out the triangles. A triangle no collapse changed keeps its corners exactly, and a sharp edge is never flipped.
- **Shading.** Every output corner names the original corner it came from, so the custom normals and the point, corner and face attributes are copied by index, with no search. The corner gate bounds how far the shading can move to three times the angle.
