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

// A pack's input exactly as it arrived, so the bench can replay a real asset outside Blender.
// The format is flat little-endian and versioned, and the extension never reads a dump back.

use std::io::{self, Read, Write};
use std::path::Path;

use crate::math::vec2::Vec2;
use crate::pack::input::{PackMesh, PackSettings};

const MAGIC: &[u8; 8] = b"UVENPACK";
const VERSION: u32 = 2;

pub const ENVIRONMENT_VARIABLE: &str = "UVEN_PACK_DUMP";

struct Writer<W: Write>(W);

impl<W: Write> Writer<W> {
    fn u8(&mut self, value: u8) -> io::Result<()> {
        self.0.write_all(&[value])
    }

    fn u32(&mut self, value: u32) -> io::Result<()> {
        self.0.write_all(&value.to_le_bytes())
    }

    fn u64(&mut self, value: u64) -> io::Result<()> {
        self.0.write_all(&value.to_le_bytes())
    }

    fn f32(&mut self, value: f32) -> io::Result<()> {
        self.0.write_all(&value.to_le_bytes())
    }

    fn bool(&mut self, value: bool) -> io::Result<()> {
        self.u8(u8::from(value))
    }

    fn u32s(&mut self, values: &[u32]) -> io::Result<()> {
        self.u64(values.len() as u64)?;

        for &value in values {
            self.u32(value)?;
        }

        Ok(())
    }

    fn f32s(&mut self, values: &[f32]) -> io::Result<()> {
        self.u64(values.len() as u64)?;

        for &value in values {
            self.f32(value)?;
        }

        Ok(())
    }

    fn bools(&mut self, values: &[bool]) -> io::Result<()> {
        self.u64(values.len() as u64)?;
        self.0
            .write_all(&values.iter().map(|&value| u8::from(value)).collect::<Vec<u8>>())
    }
}

struct Reader<R: Read>(R);

impl<R: Read> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut buffer = [0u8; N];
        self.0.read_exact(&mut buffer)?;

        Ok(buffer)
    }

    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.bytes::<1>()?[0])
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn f32(&mut self) -> io::Result<f32> {
        Ok(f32::from_le_bytes(self.bytes()?))
    }

    fn bool(&mut self) -> io::Result<bool> {
        Ok(self.u8()? != 0)
    }

    fn length(&mut self) -> io::Result<usize> {
        usize::try_from(self.u64()?).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "length overflow"))
    }

    fn u32s(&mut self) -> io::Result<Vec<u32>> {
        let length = self.length()?;

        (0..length).map(|_| self.u32()).collect()
    }

    fn f32s(&mut self) -> io::Result<Vec<f32>> {
        let length = self.length()?;

        (0..length).map(|_| self.f32()).collect()
    }

    fn bools(&mut self) -> io::Result<Vec<bool>> {
        let length = self.length()?;
        let mut buffer = vec![0u8; length];
        self.0.read_exact(&mut buffer)?;

        Ok(buffer.into_iter().map(|value| value != 0).collect())
    }
}

fn triples(flat: Vec<u32>) -> io::Result<Vec<[u32; 3]>> {
    if !flat.len().is_multiple_of(3) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "a triple array is not a multiple of three",
        ));
    }

    Ok(flat.as_chunks::<3>().0.to_vec())
}

pub fn write_to(output: impl Write, meshes: &[PackMesh], settings: &PackSettings) -> io::Result<()> {
    let mut writer = Writer(output);

    writer.0.write_all(MAGIC)?;
    writer.u32(VERSION)?;

    writer.u32(settings.resolution_x)?;
    writer.u32(settings.resolution_y)?;
    writer.f32(settings.search_seconds)?;
    writer.f32(settings.stall_seconds)?;
    writer.u32(settings.round_limit)?;
    writer.u64(settings.seed)?;
    writer.u32(settings.padding_texels)?;
    writer.u32(settings.border_texels)?;
    writer.u8(settings.rotation_mode)?;
    writer.u32(settings.rotation_steps)?;
    writer.bool(settings.allow_mirror)?;
    writer.u8(settings.scale_mode)?;
    writer.bool(settings.normalize_density)?;
    writer.u8(settings.density_mode)?;
    writer.f32(settings.density_target)?;
    writer.bool(settings.stack_enabled)?;
    writer.u8(settings.stack_offset)?;
    writer.u8(settings.lock_mode)?;
    writer.bool(settings.selected_faces_only)?;

    writer.u32(meshes.len() as u32)?;

    for mesh in meshes {
        writer.u32s(mesh.triangle_loops.as_flattened())?;
        writer.u32s(mesh.triangle_vertices.as_flattened())?;
        writer.u32s(&mesh.triangle_polygons)?;
        writer.f32s(bytemuck::cast_slice(&mesh.corner_uvs))?;
        writer.f32s(mesh.vertex_positions.as_flattened())?;
        writer.bools(&mesh.polygon_selection)?;
        writer.bools(&mesh.corner_pinned)?;
        writer.bools(&mesh.corner_selected)?;
        writer.u32s(bytemuck::cast_slice(&mesh.polygon_stack_group))?;
    }

    writer.0.flush()
}

pub fn read_from(input: impl Read) -> io::Result<(Vec<PackMesh>, PackSettings)> {
    let mut reader = Reader(input);

    if &reader.bytes::<{ MAGIC.len() }>()? != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a UVen pack dump"));
    }

    let version = reader.u32()?;

    if version != VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported dump version {version}"),
        ));
    }

    let settings = PackSettings {
        resolution_x: reader.u32()?,
        resolution_y: reader.u32()?,
        search_seconds: reader.f32()?,
        stall_seconds: reader.f32()?,
        round_limit: reader.u32()?,
        seed: reader.u64()?,
        padding_texels: reader.u32()?,
        border_texels: reader.u32()?,
        // Not in the format. A dump is a set of islands and an image,
        // and the grid to search it on is chosen by whoever replays it.
        grid_factor: 0.0,
        rotation_mode: reader.u8()?,
        rotation_steps: reader.u32()?,
        allow_mirror: reader.bool()?,
        scale_mode: reader.u8()?,
        normalize_density: reader.bool()?,
        density_mode: reader.u8()?,
        density_target: reader.f32()?,
        stack_enabled: reader.bool()?,
        stack_offset: reader.u8()?,
        lock_mode: reader.u8()?,
        selected_faces_only: reader.bool()?,
        // Not in the format either, because the thread count belongs to the machine that replays the dump.
        thread_count: 0,
    };

    let mesh_count = reader.u32()?;
    let mut meshes = Vec::with_capacity(mesh_count as usize);

    for _ in 0..mesh_count {
        let triangle_loops = triples(reader.u32s()?)?;
        let triangle_vertices = triples(reader.u32s()?)?;
        let triangle_polygons = reader.u32s()?;
        let corner_uvs = reader
            .f32s()?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| Vec2::new(pair[0], pair[1]))
            .collect();
        let vertex_positions = reader.f32s()?.as_chunks::<3>().0.to_vec();

        meshes.push(PackMesh {
            triangle_loops,
            triangle_vertices,
            triangle_polygons,
            corner_uvs,
            vertex_positions,
            polygon_selection: reader.bools()?,
            corner_pinned: reader.bools()?,
            corner_selected: reader.bools()?,
            polygon_stack_group: reader.u32s()?.into_iter().map(|group| group as i32).collect(),
        });
    }

    Ok((meshes, settings))
}

pub fn write(path: &Path, meshes: &[PackMesh], settings: &PackSettings) -> io::Result<()> {
    write_to(io::BufWriter::new(std::fs::File::create(path)?), meshes, settings)
}

pub fn read(path: &Path) -> io::Result<(Vec<PackMesh>, PackSettings)> {
    read_from(io::BufReader::new(std::fs::File::open(path)?))
}

// A failed dump is reported and otherwise ignored, because it
// is a diagnostic, and a pack should not fail because of one.
pub fn write_if_requested(meshes: &[PackMesh], settings: &PackSettings) {
    let Some(path) = std::env::var_os(ENVIRONMENT_VARIABLE) else {
        return;
    };

    if let Err(error) = write(Path::new(&path), meshes, settings) {
        eprintln!(
            "UVen: could not write the pack dump to {}: {error}",
            Path::new(&path).display()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::test_support::{grid_of_quads, mark_stack_group, pin_quads, settings};

    #[test]
    fn a_dump_reads_back_as_the_input_it_was_written_from() {
        let mut mesh = grid_of_quads(3, 2, 0.05);
        pin_quads(&mut mesh, &[1]);
        mark_stack_group(&mut mesh, 7, &[2, 3]);

        let mut options = settings(2048, 1024, 16);
        options.seed = 0xdead_beef_cafe;
        options.density_target = 512.5;
        options.allow_mirror = true;

        let mut bytes = Vec::new();
        write_to(&mut bytes, &[mesh.clone(), grid_of_quads(1, 1, 0.3)], &options).unwrap();

        let (meshes, read) = read_from(bytes.as_slice()).unwrap();

        assert_eq!(meshes.len(), 2);
        assert_eq!(meshes[0].triangle_loops, mesh.triangle_loops);
        assert_eq!(meshes[0].triangle_vertices, mesh.triangle_vertices);
        assert_eq!(meshes[0].triangle_polygons, mesh.triangle_polygons);
        assert_eq!(meshes[0].corner_uvs, mesh.corner_uvs);
        assert_eq!(meshes[0].vertex_positions, mesh.vertex_positions);
        assert_eq!(meshes[0].polygon_selection, mesh.polygon_selection);
        assert_eq!(meshes[0].corner_pinned, mesh.corner_pinned);
        assert_eq!(meshes[0].corner_selected, mesh.corner_selected);
        assert_eq!(meshes[0].polygon_stack_group, mesh.polygon_stack_group);

        assert_eq!(read.resolution_x, 2048);
        assert_eq!(read.resolution_y, 1024);
        assert_eq!(read.seed, 0xdead_beef_cafe);
        assert_eq!(read.density_target, 512.5);
        assert!(read.allow_mirror);
    }

    #[test]
    fn anything_but_a_dump_is_refused() {
        assert!(read_from(&b"NOTADUMP\x01\x00\x00\x00"[..]).is_err());
    }
}
