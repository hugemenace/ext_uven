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

use std::collections::HashMap;
use std::sync::Arc;

use crate::gpu::device::Device;
use crate::gpu::vulkan::accel::{self, Instance, Structure};
use crate::gpu::vulkan::project::Placement;
use crate::math::vec3::Vec3;

// FNV-1a's 64-bit parameters. The hash is not cryptographic and does not need to
// be: it only decides whether this mesh is the mesh the structure was built from.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

// A build is planned against a quarter of what the card has free. The rest is for what comes after it:
// the compacted structures that stay, the group's uploads and tiles, and Blender, which shares the card.
const FREE_MEMORY_PARTS: u64 = 4;

// Without `VK_EXT_memory_budget` there is nothing to plan against, so a mesh is split at
// a size whose build takes a few hundred megabytes, and every structure the bake does not
// hold is evicted before each build, because nothing says whether it could have stayed.
const UNBUDGETED_CHUNK_TRIANGLES: usize = 4 << 20;

// A chunk smaller than this saves little in its build and adds an instance that every ray near it traverses.
const MINIMUM_CHUNK_TRIANGLES: usize = 1 << 16;

// The budget is the driver's estimate, and Blender can allocate between reading it and the build. So a
// failed build is tried again with twice the chunks, after evicting everything the bake does not hold.
const BUILD_ATTEMPTS: u32 = 3;

// One high-poly object as the engine holds it: a structure for each chunk of its triangles, and
// the clock reading of its last use, which decides what is evicted first when the card is full.
pub struct Resident {
    chunks: Vec<Chunk>,
    used: u64,
}

// One bottom-level structure over some of an object's triangles. `triangles` lists them in the structure's
// primitive order, and is `None` for an object built whole, whose primitive order is the mesh's own.
struct Chunk {
    blas: Structure,
    triangles: Option<Arc<[u32]>>,
}

// Every structure the session holds, and the only thing that frees one.
//
// The key is a hash of the mesh's world-space contents, so a later bake of an unchanged
// scene reuses each structure and skips its build, which takes seconds on a dense
// asset. A mesh that changed gets a new key, so an old structure is never used for it.
//
// The cache gives way to the bake: a build that would not fit evicts the structures used least recently first, and a
// mesh whose build would not fit even then is split into chunks, so the peak is one chunk's build and not the mesh's.
#[derive(Default)]
pub struct Residency {
    resident: HashMap<u64, Resident>,
    clock: u64,
    hits: u32,
    misses: u32,
    // A fixed chunk size in triangles, in place of the one the free memory decides.
    chunk_triangles: Option<usize>,
}

impl Residency {
    // A residency that splits every mesh into chunks of at most `triangles`, whatever the card has free, so
    // a test can trace a mesh built in chunks without a mesh too large for its card. The bake never uses it.
    pub fn chunked(triangles: usize) -> Residency {
        Residency {
            chunk_triangles: Some(triangles.max(1)),
            ..Default::default()
        }
    }

    // The structure for this mesh, which is built if it is not already held. `positions` and `triangles` are
    // the marshalled buffers, cast and not copied. `keep` holds the keys the caller still needs, such as the
    // other structures of a top-level structure it has yet to build, and these are never evicted for room.
    pub fn structure(
        &mut self,
        device: &mut Device,
        positions: &[Vec3],
        triangles: &[[u32; 3]],
        keep: &[u64],
    ) -> Result<u64, String> {
        let key = content_key(positions, triangles);

        self.clock += 1;

        if let Some(resident) = self.resident.get_mut(&key) {
            resident.used = self.clock;
            self.hits += 1;

            return Ok(key);
        }

        self.misses += 1;

        let (mut count, most) = match self.chunk_triangles {
            Some(limit) => {
                let count = triangles.len().div_ceil(limit).max(1);

                (count, count)
            }
            None => {
                let most = triangles.len().div_ceil(MINIMUM_CHUNK_TRIANGLES).max(1);

                (
                    self.plan(device, positions.len(), triangles.len(), keep).min(most),
                    most,
                )
            }
        };
        let mut attempt = 1;

        loop {
            match build_chunks(device, positions, triangles, count) {
                Ok(chunks) => {
                    // A retry that succeeded leaves no failure for the bake to report.
                    device.take_out_of_memory();
                    self.resident.insert(
                        key,
                        Resident {
                            chunks,
                            used: self.clock,
                        },
                    );

                    return Ok(key);
                }
                Err(_) if attempt < BUILD_ATTEMPTS => {
                    self.evict(device, keep);

                    count = (count * 2).min(most);
                    attempt += 1;
                }
                Err(error) => return Err(error),
            }
        }
    }

    // A mesh is built with as many chunks as keep each chunk's build within its share of the free memory. Before
    // it is split, the structures used least recently are evicted while that would let it be built whole.
    fn plan(&mut self, device: &mut Device, vertex_count: usize, triangle_count: usize, keep: &[u64]) -> usize {
        let Some(mut free) = device.available_bytes() else {
            self.evict(device, keep);

            return triangle_count.div_ceil(UNBUDGETED_CHUNK_TRIANGLES).max(1);
        };
        let peak = accel::build_peak(device, vertex_count, triangle_count);

        while free / FREE_MEMORY_PARTS < peak && self.evict_oldest(device, keep) {
            free = device.available_bytes().unwrap_or(free);
        }

        peak.div_ceil((free / FREE_MEMORY_PARTS).max(1)).max(1) as usize
    }

    fn evict_oldest(&mut self, device: &mut Device, keep: &[u64]) -> bool {
        let oldest = self
            .resident
            .iter()
            .filter(|(key, _)| !keep.contains(key))
            .min_by_key(|(_, resident)| resident.used)
            .map(|(key, _)| *key);
        let Some(resident) = oldest.and_then(|key| self.resident.remove(&key)) else {
            return false;
        };

        resident.destroy(device);

        true
    }

    // Frees every structure except those in `keep`, and returns how many it freed.
    pub fn evict(&mut self, device: &mut Device, keep: &[u64]) -> usize {
        let evicted: Vec<u64> = self
            .resident
            .keys()
            .filter(|key| !keep.contains(key))
            .copied()
            .collect();

        for key in &evicted {
            if let Some(resident) = self.resident.remove(key) {
                resident.destroy(device);
            }
        }

        evicted.len()
    }

    pub fn get(&self, key: u64) -> Option<&Resident> {
        self.resident.get(&key)
    }

    fn held(&self, key: u64) -> Result<&Resident, String> {
        self.get(key)
            .ok_or_else(|| format!("no structure is resident for {key:016x}"))
    }

    // Two kinds of top-level structure, both made of instances of the structures held here: a global one over every
    // occluder for the occlusion pass, and one for each group over its high-polys for projection and transfer.
    //
    // `keys` is in step with `custom_indices`, which hold the object index that the object and group ID maps read.
    // Every chunk of an object is an instance of its own with the object's index, in the order `placements` gives.
    pub fn top_level(&self, device: &mut Device, keys: &[u64], custom_indices: &[u32]) -> Result<Structure, String> {
        let mut instances = Vec::with_capacity(keys.len());

        for (key, custom_index) in keys.iter().zip(custom_indices) {
            for chunk in &self.held(*key)?.chunks {
                instances.push(Instance::identity(chunk.blas.address(device), *custom_index));
            }
        }

        accel::build_tlas(device, &instances)
    }

    // The instances of `top_level` over `keys`, in its order, which is the order a group uploads its high-polys'
    // shading attributes in: an instance's slot finds where its triangles start, and its primitive index the triangle.
    pub fn placements(&self, keys: &[u64]) -> Result<Vec<Placement>, String> {
        let mut placements = Vec::with_capacity(keys.len());

        for (mesh, key) in keys.iter().enumerate() {
            for chunk in &self.held(*key)?.chunks {
                placements.push(Placement {
                    mesh,
                    triangles: chunk.triangles.clone(),
                });
            }
        }

        Ok(placements)
    }

    // The compacted total, which is the only size that stays resident after a build.
    pub fn bytes(&self) -> u64 {
        self.resident.values().map(Resident::bytes).sum()
    }

    pub fn len(&self) -> usize {
        self.resident.len()
    }

    pub fn is_empty(&self) -> bool {
        self.resident.is_empty()
    }

    pub fn tally(&self) -> (u32, u32) {
        (self.hits, self.misses)
    }

    // This frees the structures and returns how many there were. A changed
    // mesh already gets a new key, so clearing is only needed to free memory.
    pub fn clear(&mut self, device: &mut Device) -> usize {
        let dropped = self.resident.len();

        for (_, resident) in self.resident.drain() {
            resident.destroy(device);
        }

        self.hits = 0;
        self.misses = 0;

        dropped
    }
}

impl Resident {
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    fn bytes(&self) -> u64 {
        self.chunks.iter().map(|chunk| chunk.blas.bytes()).sum()
    }

    fn destroy(self, device: &mut Device) {
        for chunk in self.chunks {
            chunk.blas.destroy(device);
        }
    }
}

// The mesh as `count` structures, or as one over its own buffers if it needs no splitting. A chunk
// that fails gives back the chunks built before it, so a failed build holds nothing on the card.
fn build_chunks(
    device: &mut Device,
    positions: &[Vec3],
    triangles: &[[u32; 3]],
    count: usize,
) -> Result<Vec<Chunk>, String> {
    if count <= 1 {
        let blas = accel::build_blas(device, bytemuck::cast_slice(positions), bytemuck::cast_slice(triangles))?;

        return Ok(vec![Chunk { blas, triangles: None }]);
    }

    let mut chunks = Vec::with_capacity(count);
    let mut local = vec![u32::MAX; positions.len()];

    for run in partition(positions, triangles, count) {
        let (run_positions, run_triangles) = gather(positions, triangles, &run, &mut local);
        let built = accel::build_blas(
            device,
            bytemuck::cast_slice(&run_positions),
            bytemuck::cast_slice(&run_triangles),
        );

        match built {
            Ok(blas) => chunks.push(Chunk {
                blas,
                triangles: Some(run),
            }),
            Err(error) => {
                for chunk in chunks {
                    chunk.blas.destroy(device);
                }

                return Err(error);
            }
        }
    }

    Ok(chunks)
}

// The triangles in `count` runs of nearly equal size, each half split at the median of its centroids along their
// longest extent. A run is then one compact region of the mesh, and a ray enters the bounds of few runs, where
// runs in the mesh's own order could each span the whole object, and every ray would traverse every one of them.
fn partition(positions: &[Vec3], triangles: &[[u32; 3]], count: usize) -> Vec<Arc<[u32]>> {
    let mut order: Vec<u32> = (0..triangles.len() as u32).collect();
    let mut runs = Vec::with_capacity(count);
    // Three times the centroid, which orders the triangles as the centroid does without the division.
    let centroid = |triangle: u32| {
        let [a, b, c] = triangles[triangle as usize].map(|vertex| positions[vertex as usize]);

        a + b + c
    };

    split(&mut order, count.min(triangles.len()), &centroid, &mut runs);

    runs
}

fn split(order: &mut [u32], count: usize, centroid: &impl Fn(u32) -> Vec3, runs: &mut Vec<Arc<[u32]>>) {
    if count <= 1 {
        runs.push(Arc::from(&*order));

        return;
    }

    let (low, high) = order.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(low, high), &triangle| (low.minimum(centroid(triangle)), high.maximum(centroid(triangle))),
    );
    let extent = high - low;
    let axis = match extent.x >= extent.y && extent.x >= extent.z {
        true => 0,
        false if extent.y >= extent.z => 1,
        false => 2,
    };
    // In proportion to the chunks on each side, so a count that is not a power of two still gives equal chunks.
    // `order` has at least `count` triangles, so the middle is never at either end and neither side is empty.
    let below = count / 2;
    let middle = order.len() * below / count;

    order.select_nth_unstable_by(middle, |first, second| {
        along(centroid(*first), axis).total_cmp(&along(centroid(*second), axis))
    });

    let (first, second) = order.split_at_mut(middle);

    split(first, below, centroid, runs);
    split(second, count - below, centroid, runs);
}

fn along(point: Vec3, axis: usize) -> f32 {
    [point.x, point.y, point.z][axis]
}

// One run's own geometry: only the vertices its triangles use, renumbered, so the build reads no more than
// it needs. `local` maps the mesh's vertices to the run's, and is left as it was found for the next run.
fn gather(positions: &[Vec3], triangles: &[[u32; 3]], run: &[u32], local: &mut [u32]) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let mut run_positions = Vec::new();
    let run_triangles = run
        .iter()
        .map(|&triangle| {
            triangles[triangle as usize].map(|vertex| {
                let slot = &mut local[vertex as usize];

                if *slot == u32::MAX {
                    *slot = run_positions.len() as u32;
                    run_positions.push(positions[vertex as usize]);
                }

                *slot
            })
        })
        .collect();

    for &triangle in run {
        for vertex in triangles[triangle as usize] {
            local[vertex as usize] = u32::MAX;
        }
    }

    (run_positions, run_triangles)
}

// The vertex count, the triangle count and a hash of the position buffer.
// The positions are in world space, so moving the object changes the key.
//
// The positions are hashed whole, not sampled. With a sampled hash, a sculpt that moved a few hundred
// vertices between two bakes could keep the same key, and the second bake would trace the first bake's
// geometry and look almost right. A full pass costs milliseconds, against a build that takes seconds.
fn content_key(positions: &[Vec3], triangles: &[[u32; 3]]) -> u64 {
    let mut hash = FNV_OFFSET;

    hash = mix(hash, positions.len() as u64);
    hash = mix(hash, triangles.len() as u64);

    for value in bytemuck::cast_slice::<Vec3, f32>(positions) {
        // The bits and not the value. Two positions that differ only in the sign of a
        // zero hash differently, which costs at most a rebuild, where hashing a NaN
        // by value would rebuild every time, because a NaN is never equal to itself.
        hash = mix(hash, u64::from(value.to_bits()));
    }

    // The topology too: two meshes can share a position buffer and
    // index it differently, and those are different structures.
    for triangle in triangles {
        for index in triangle {
            hash = mix(hash, u64::from(*index));
        }
    }

    hash
}

fn mix(hash: u64, value: u64) -> u64 {
    let mut hash = hash;

    for byte in value.to_le_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }

    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle() -> (Vec<Vec3>, Vec<[u32; 3]>) {
        (
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![[0, 1, 2]],
        )
    }

    #[test]
    fn the_same_mesh_keys_the_same() {
        let (positions, triangles) = triangle();

        assert_eq!(content_key(&positions, &triangles), content_key(&positions, &triangles));
    }

    // A sculpt that moved one vertex must rebuild, which a key built only from the counts would miss.
    #[test]
    fn moving_one_vertex_changes_the_key() {
        let (positions, triangles) = triangle();
        let mut moved = positions.clone();

        moved[2].z = 1e-6;

        assert_ne!(content_key(&positions, &triangles), content_key(&moved, &triangles));
    }

    // Two meshes can share a position buffer and index it differently, and those are different structures.
    #[test]
    fn rewinding_a_triangle_changes_the_key() {
        let (positions, triangles) = triangle();

        assert_ne!(
            content_key(&positions, &triangles),
            content_key(&positions, &[[0, 2, 1]])
        );
    }

    // A row of unit quads along x, two triangles each, sharing the vertices along their joins.
    fn strip(quads: u32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let positions = (0..=quads)
            .flat_map(|column| [Vec3::new(column as f32, 0.0, 0.0), Vec3::new(column as f32, 1.0, 0.0)])
            .collect();
        let triangles = (0..quads)
            .flat_map(|quad| {
                let corner = quad * 2;

                [[corner, corner + 2, corner + 3], [corner, corner + 3, corner + 1]]
            })
            .collect();

        (positions, triangles)
    }

    // A triangle in two runs would be traced twice, and one in no run could never be hit.
    #[test]
    fn every_triangle_is_in_exactly_one_run_and_the_runs_are_even() {
        let (positions, triangles) = strip(50);
        let runs = partition(&positions, &triangles, 7);
        let mut seen = vec![0u32; triangles.len()];

        for run in &runs {
            for &triangle in run.iter() {
                seen[triangle as usize] += 1;
            }
        }

        let sizes: Vec<usize> = runs.iter().map(|run| run.len()).collect();

        assert_eq!(runs.len(), 7);
        assert!(seen.iter().all(|&count| count == 1));
        assert!(
            sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1,
            "sizes {sizes:?}"
        );
    }

    // This is what the split is for: a run that spans the mesh puts its bounds in the way of every ray.
    #[test]
    fn a_run_holds_one_region_of_the_mesh() {
        let (positions, triangles) = strip(64);
        let runs = partition(&positions, &triangles, 4);

        for run in &runs {
            let columns: Vec<f32> = run
                .iter()
                .map(|&triangle| triangles[triangle as usize].map(|vertex| positions[vertex as usize].x)[0])
                .collect();
            let span = columns.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
                - columns.iter().cloned().fold(f32::INFINITY, f32::min);

            // 64 quads in four runs is 16 quads each, so a run's quads start within 16 columns of each other.
            assert!(span < 16.0, "a run spans {span} columns");
        }
    }

    #[test]
    fn more_runs_than_triangles_gives_one_run_for_each() {
        let (positions, triangles) = strip(1);

        assert_eq!(partition(&positions, &triangles, 8).len(), 2);
    }

    // The renumbered run must describe the same triangles, and the map must be clean for the next run, or
    // the next run would point at a vertex slot from this one and build a structure over the wrong geometry.
    #[test]
    fn a_gathered_run_is_the_same_geometry_and_leaves_the_map_clean() {
        let (positions, triangles) = strip(4);
        let run: Vec<u32> = vec![4, 5];
        let mut local = vec![u32::MAX; positions.len()];
        let (run_positions, run_triangles) = gather(&positions, &triangles, &run, &mut local);

        assert!(local.iter().all(|&slot| slot == u32::MAX));
        assert_eq!(
            run_positions.len(),
            4,
            "the two triangles of one quad share its four corners"
        );

        for (gathered, &triangle) in run_triangles.iter().zip(&run) {
            let expected = triangles[triangle as usize].map(|vertex| positions[vertex as usize]);
            let found = gathered.map(|vertex| run_positions[vertex as usize]);

            assert_eq!(found, expected);
        }
    }
}
