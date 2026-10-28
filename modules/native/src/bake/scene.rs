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

use crate::gpu::device::Device;
use crate::gpu::vulkan::accel::{self, Instance, Structure};
use crate::math::vec3::Vec3;

// FNV-1a's 64-bit parameters. The hash is not cryptographic and does not need to
// be: it only decides whether this mesh is the mesh the structure was built from.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

// One high-poly object as the engine holds it: the compacted structure and the key saying what it was built from.
pub struct Resident {
    pub blas: Structure,
}

// Every structure the session holds, and the only thing that frees one.
//
// The key is a hash of the mesh's world-space contents, so a later bake of an unchanged
// scene reuses each structure and skips its build, which takes seconds on a dense
// asset. A mesh that changed gets a new key, so an old structure is never used for it.
#[derive(Default)]
pub struct Residency {
    resident: HashMap<u64, Resident>,
    hits: u32,
    misses: u32,
}

impl Residency {
    // The structure for this mesh, which is built if it is not already held.
    // `positions` and `triangles` are the marshalled buffers, cast and not copied.
    pub fn structure(
        &mut self,
        device: &mut Device,
        positions: &[Vec3],
        triangles: &[[u32; 3]],
    ) -> Result<u64, String> {
        let key = content_key(positions, triangles);

        if self.resident.contains_key(&key) {
            self.hits += 1;

            return Ok(key);
        }

        self.misses += 1;

        let blas = accel::build_blas(device, bytemuck::cast_slice(positions), bytemuck::cast_slice(triangles))?;

        self.resident.insert(key, Resident { blas });

        Ok(key)
    }

    pub fn get(&self, key: u64) -> Option<&Resident> {
        self.resident.get(&key)
    }

    // Two kinds of top-level structure, both made of instances of the structures held here: a global one over every
    // occluder for the occlusion pass, and one for each group over its high-polys for projection and transfer.
    //
    // `keys` is in step with `custom_indices`, which hold the object index that the object and group ID maps read.
    pub fn top_level(&self, device: &mut Device, keys: &[u64], custom_indices: &[u32]) -> Result<Structure, String> {
        let mut instances = Vec::with_capacity(keys.len());

        for (key, custom_index) in keys.iter().zip(custom_indices) {
            let resident = self
                .get(*key)
                .ok_or_else(|| format!("no structure is resident for {key:016x}"))?;

            instances.push(Instance::identity(resident.blas.address(device), *custom_index));
        }

        accel::build_tlas(device, &instances)
    }

    // The compacted total, which is the only size that stays resident after a build.
    pub fn bytes(&self) -> u64 {
        self.resident.values().map(|resident| resident.blas.bytes()).sum()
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
            resident.blas.destroy(device);
        }

        self.hits = 0;
        self.misses = 0;

        dropped
    }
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
}
