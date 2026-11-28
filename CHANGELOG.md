# Changelog

## 1.5.0 — 2026-11-28

### Features

- Add a Metal backend so the packer runs on macOS
- Bake on macOS with Metal ray tracing and a binned compute raster
- Use US spelling throughout the interface

### Bug Fixes

- Refuse pack and bake settings large enough to hang or crash Blender
- Let a second Esc skip the settle pass of a slow pack
- Keep the previous baked map if writing a new one fails
- Free the graphics card's handles when opening it fails
- Move the cage shell with its low-poly when the object is moved or edited

## 1.4.0 — 2026-11-20

### Features

- Add a ray outcome map that shows where rays fell back or missed

### Bug Fixes

- Correct the curvature scale tooltip
- Say that rotating the object, not moving it, changes a World space map
- Show Spread for Thickness, and hide Ignore Backfaces, which Thickness does not use
- Make a closest-surface hit the same however the object is rotated

## 1.3.0 — 2026-11-19

### Features

- Keep the panels' buttons out of the operator search

## 1.2.0 — 2026-11-11

### Features

- Show how much each stat changed since the last pack in the Last Pack panel
- Add an option to preview the baked maps on the low-polys in the viewport
- Add an option to create a base material on the low-polys from the baked maps
- Size each group's cage from its low-poly when the bake set is created
- Show packing and baking progress in the status bar, with the time elapsed and an estimate of the time left
- Keep Blender responsive while baking textures, so Esc cancels straight away

### Bug Fixes

- Disable the map and texture Bake buttons until the .blend file is saved when the output folder is relative
- Keep the baked output textures in the file with a fake user

## 1.1.1 — 2026-11-05

Maintenance release.

## 1.1.0 — 2026-11-03

### Features

- Explain what to try when a bake runs out of GPU memory
- Add a preference to free GPU memory after each bake, and a button to free it by hand
- Add an Exposure map that shows where the high-poly is most exposed to knocks
- Add a Simplify Geometry operator to create lightweight proxy meshes for baking

### Bug Fixes

- Give each object in a multi-group bake its own colour in the object ID map
- Split dense high-polys and free cached structures when a bake would run out of video memory
- Keep the GPU structures cached after a bake whose maps are used by a material
- Discard GPU pack layouts that would overlap, and warn when one is discarded

### Performance

- Skip the tiles a bake group's UVs don't reach
- Read the high-polys' material slots faster when baking maps
- Open the UVen panel without a pause the first time

## 1.0.2 — 2026-10-24

### Bug Fixes

- Load only one copy when the add-on is installed from two repositories

## 1.0.1 — 2026-10-24

### Bug Fixes

- Stop four tracebacks printing when UVen is enabled

## 1.0.0 — 2026-10-20

### Features

- Add the UV packer, with island stacking, texel density and resolution presets
- Add solve texture size, which lists the image sizes that fit a texel density
- Add the map baker, with bake sets, the cage overlay, and cage and skew painting
- Add ID masks for baked ID maps in the shader editor
- Add the texture baker, which bakes material channels and packs them into output textures
