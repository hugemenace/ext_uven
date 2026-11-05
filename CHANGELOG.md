# Changelog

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
