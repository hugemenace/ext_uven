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

use rayon::prelude::*;

use crate::bake::normal::{self, NormalConvention};
use crate::bake::target::{BakeImage, CHANNELS};
use crate::geom::adjacency::SeamEdge;
use crate::geom::mesh::BakeMesh;
use crate::math::vec2::Vec2;
use crate::raster::coverage;
use crate::raster::texel::RasterSettings;
use crate::timing::{self, Counter, Phase};

// How far a seam-aware fill reaches outside its own island, in texels. Bilinear filtering needs one
// texel and the first mip levels a few more. Past that, the nearest-valid fill is as good, and cheaper.
const SEAM_TEXELS: u32 = 4;

// A seam edge shorter than this in texel space has no usable frame to map across.
const DEGENERATE_EDGE: f32 = 1e-4;

// A UV triangle this thin has no barycentric to read a tangent basis at.
const DEGENERATE_AREA: f32 = 1e-9;

// What the seam-aware fill does with a texel it read from the other side of a seam. A
// tangent-space normal must be expressed again against the destination's basis. A colour
// channel has no basis, and is copied unchanged. The map decides which, and not the stage.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SeamFill {
    Rebase,
    // A derivative is the same texel read as a slope and not as a direction, so it is
    // rebased through the normal it came from and back, with the scale it was encoded with.
    RebaseDerivative(f32),
    Copy,
}

// The fill has no limit, and is safe because of that: every empty texel takes its colour from the
// nearest valid texel, so the gap between two islands is divided along the midline, with no distance
// to enter and no background beyond it to choose. The exact distance transform between the two
// optional stages makes it safe to turn either of them off, so the transform itself is not optional.
pub struct DilationSettings {
    pub seam_aware: bool,
    pub push_pull: bool,
    pub seam_fill: SeamFill,
    pub convention: NormalConvention,
}

impl Default for DilationSettings {
    fn default() -> Self {
        DilationSettings {
            seam_aware: true,
            push_pull: false,
            seam_fill: SeamFill::Rebase,
            convention: NormalConvention::OPEN_GL,
        }
    }
}

// Dilation works in texel space, where the disc that padding is specified in stays a disc. The tile
// origin is subtracted and not assumed to be zero, so a UDIM bake only needs a change of format.
pub fn texel_space(uvs: &[Vec2], settings: &RasterSettings) -> Vec<Vec2> {
    uvs.iter()
        .map(|uv| {
            Vec2::new(
                (uv.x - settings.udim_origin[0]) * settings.width as f32,
                (uv.y - settings.udim_origin[1]) * settings.height as f32,
            )
        })
        .collect()
}

// Fills every invalid texel and returns how many it filled. All three stages work
// on the validity mask and not on colour, so they fill a gap and do not spread one.
pub fn dilate(
    image: &mut BakeImage,
    low: &BakeMesh,
    seams: &[SeamEdge],
    uvs: &[Vec2],
    settings: &DilationSettings,
) -> usize {
    let mut filled = 0;

    if settings.seam_aware {
        let _timed = timing::scope(Phase::DilateSeams);

        filled += fill_across_seams(image, low, seams, uvs, settings);
    }

    // Seam fills are real samples of the neighbouring island, so they seed the transform like any traced texel.
    let seeds = image.valid.clone();

    {
        let _timed = timing::scope(Phase::DilateNearest);

        filled += fill_nearest(image, &seeds);
    }

    if settings.push_pull {
        let _timed = timing::scope(Phase::DilateSmooth);

        smooth(image, &seeds);
    }

    // What the stages allocate on top of the image, per map: the seam pass's own RGBA
    // copy and its `claimed` array, and the transform's two f32 and two u32 arrays.
    let texels = image.valid.len();
    let seam_bytes = if settings.seam_aware {
        texels * CHANNELS * size_of::<f32>() + texels * size_of::<f32>()
    } else {
        0
    };

    timing::count_peak(
        Counter::DilateBytes,
        (seam_bytes + texels * 2 * (size_of::<f32>() + size_of::<u32>()) + texels) as u64,
    );

    filled
}

// One side of a seam, as an orthonormal frame on its own edge. `inward` points at the
// triangle the edge belongs to, which shows which side is the island. `corners` is in the
// order `tangent_basis` indexes, so a barycentric against them can be passed to it directly.
struct Frame {
    origin: Vec2,
    along: Vec2,
    inward: Vec2,
    length: f32,
    triangle: usize,
    corners: [Vec2; 3],
}

fn frame(low: &BakeMesh, uvs: &[Vec2], triangle: u32, ends: [u32; 2], opposite: u32) -> Option<Frame> {
    let triangle = triangle as usize;
    let loops = low.triangle_loops[triangle];
    let corners = [uvs[loops[0] as usize], uvs[loops[1] as usize], uvs[loops[2] as usize]];

    let origin = uvs[ends[0] as usize];
    let edge = uvs[ends[1] as usize] - origin;
    let length = edge.length();

    if length < DEGENERATE_EDGE || coverage::signed_area(&corners).abs() < DEGENERATE_AREA {
        return None;
    }

    let along = edge * (1.0 / length);
    let perpendicular = along.perpendicular();
    let inward = if perpendicular.dot(uvs[opposite as usize] - origin) < 0.0 {
        -perpendicular
    } else {
        perpendicular
    };

    Some(Frame {
        origin,
        along,
        inward,
        length,
        triangle,
        corners,
    })
}

// A texel read across a seam was encoded against the other island's tangent basis, and the two
// bases differ at a sharp edge, so the texel is decoded to world space and encoded again against
// this side's basis. Copying the channels unchanged would pad the island with a normal from beyond
// its own border, which bilinear filtering pulls back in as the seam this pass exists to remove.
fn rebase(
    image: &BakeImage,
    low: &BakeMesh,
    source: &Frame,
    destination: &Frame,
    settings: &DilationSettings,
    read: usize,
    write_at: Vec2,
) -> Option<[f32; CHANNELS]> {
    let width = image.width as usize;
    let read_at = Vec2::new((read % width) as f32 + 0.5, (read / width) as f32 + 0.5);
    let source_bary = on_triangle(&source.corners, read_at);
    let destination_bary = on_triangle(&destination.corners, write_at);

    let source_basis = low.tangent_basis(
        source.triangle,
        source_bary,
        low.shading_normal(source.triangle, source_bary),
    )?;
    let destination_basis = low.tangent_basis(
        destination.triangle,
        destination_bary,
        low.shading_normal(destination.triangle, destination_bary),
    )?;

    let texel = &image.pixels[read * CHANNELS..read * CHANNELS + CHANNELS];
    let slope = match settings.seam_fill {
        SeamFill::RebaseDerivative(scale) => Some(scale),
        _ => None,
    };

    let read_as = match slope {
        Some(scale) => normal::normal_from_slope([texel[0], texel[1], texel[2]], scale),
        None => [texel[0], texel[1], texel[2]],
    };

    let world = normal::decode(&source_basis, read_as, settings.convention);
    let written = normal::encode(&destination_basis, world, settings.convention);

    let encoded = match slope {
        Some(scale) => normal::slope_from_normal(written, scale),
        None => written,
    };

    Some([encoded[0], encoded[1], encoded[2], texel[3]])
}

// The destination texel is outside its island by construction, and the source may be a border texel,
// so neither centre is reliably on its triangle. The frame is read at the nearest point that is.
fn on_triangle(corners: &[Vec2; 3], point: Vec2) -> [f32; 2] {
    let bary = coverage::barycentric(corners, point);

    if coverage::is_inside(bary) {
        bary
    } else {
        coverage::closest_point_barycentric(corners, point)
    }
}

// For each invalid texel just outside a border that is a UV seam, the triangle across the
// seam in 3D is known, so the matching texel in the neighbouring island can be read instead
// of guessed. The two sides are matched by a similarity scaled by the ratio of the edge
// lengths, which keeps the mapping correct when the islands are packed at different scales.
//
// Where there is no adjacency, nothing is written, and the distance transform fills the texel.
fn fill_across_seams(
    image: &mut BakeImage,
    low: &BakeMesh,
    seams: &[SeamEdge],
    uvs: &[Vec2],
    settings: &DilationSettings,
) -> usize {
    let width = image.width as i32;
    let height = image.height as i32;
    let radius = SEAM_TEXELS as f32;

    let mut pixels = vec![0.0f32; image.valid.len() * CHANNELS];
    let mut claimed = vec![f32::INFINITY; image.valid.len()];

    for seam in seams {
        for side in 0..2 {
            let Some(destination) = frame(low, uvs, seam.triangles[side], seam.corners[side], seam.opposite[side])
            else {
                continue;
            };
            let Some(source) = frame(
                low,
                uvs,
                seam.triangles[1 - side],
                seam.corners[1 - side],
                seam.opposite[1 - side],
            ) else {
                continue;
            };

            let end = destination.origin + destination.along * destination.length;
            let lowest = destination.origin.minimum(end);
            let highest = destination.origin.maximum(end);

            let start_x = ((lowest.x - radius).floor() as i32).max(0);
            let start_y = ((lowest.y - radius).floor() as i32).max(0);
            let end_x = ((highest.x + radius).ceil() as i32).min(width);
            let end_y = ((highest.y + radius).ceil() as i32).min(height);

            let ratio = source.length / destination.length;

            for y in start_y..end_y {
                for x in start_x..end_x {
                    let slot = (y * width + x) as usize;

                    if image.valid[slot] {
                        continue;
                    }

                    let centre = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                    let offset = centre - destination.origin;
                    let along = offset.dot(destination.along);
                    let outward = offset.dot(destination.inward);

                    // Only the outside of this side is filled. Inside it, either the
                    // island already covers the texel, or the gap belongs to another edge.
                    if outward >= 0.0 {
                        continue;
                    }

                    let overshoot = along - along.clamp(0.0, destination.length);
                    let distance = (overshoot * overshoot + outward * outward).sqrt();

                    // On a tie, the seam already there is kept, so the fill
                    // does not depend on the order the edges are listed in.
                    if distance > radius || distance >= claimed[slot] {
                        continue;
                    }

                    let target = source.origin + source.along * (along * ratio) + source.inward * (-outward * ratio);
                    let (read_x, read_y) = (target.x.floor() as i32, target.y.floor() as i32);

                    if read_x < 0 || read_y < 0 || read_x >= width || read_y >= height {
                        continue;
                    }

                    let read = (read_y * width + read_x) as usize;

                    if !image.valid[read] {
                        continue;
                    }

                    let colour = match settings.seam_fill {
                        SeamFill::Rebase | SeamFill::RebaseDerivative(_) => {
                            let rebased = rebase(image, low, &source, &destination, settings, read, centre);

                            match rebased {
                                Some(colour) => colour,
                                None => continue,
                            }
                        }
                        SeamFill::Copy => {
                            let texel = &image.pixels[read * CHANNELS..read * CHANNELS + CHANNELS];

                            [texel[0], texel[1], texel[2], texel[3]]
                        }
                    };

                    claimed[slot] = distance;
                    pixels[slot * CHANNELS..slot * CHANNELS + CHANNELS].copy_from_slice(&colour);
                }
            }
        }
    }

    let mut filled = 0;

    // The fills are applied in one pass at the end, so a fill is never read as a traced texel.
    for slot in 0..claimed.len() {
        if !claimed[slot].is_finite() {
            continue;
        }

        image.pixels[slot * CHANNELS..slot * CHANNELS + CHANNELS]
            .copy_from_slice(&pixels[slot * CHANNELS..slot * CHANNELS + CHANNELS]);
        image.valid[slot] = true;
        filled += 1;
    }

    filled
}

// Every invalid texel takes the colour of its true nearest valid
// texel. Nothing spreads in one direction, so there can be no streaks.
fn fill_nearest(image: &mut BakeImage, seeds: &[bool]) -> usize {
    let (_, nearest) = nearest_valid(image.width as usize, image.height as usize, seeds);

    let mut filled = 0;

    for slot in 0..seeds.len() {
        if seeds[slot] {
            continue;
        }

        // With no seed anywhere on the image, the bake resolved nothing, so the texel keeps its zeroes.
        if nearest[slot] == u32::MAX {
            continue;
        }

        let seed = nearest[slot] as usize * CHANNELS;
        image.pixels.copy_within(seed..seed + CHANNELS, slot * CHANNELS);

        // Alpha stays the validity mask: dilation changes the validity and does not ignore it.
        image.valid[slot] = true;
        filled += 1;
    }

    filled
}

// The squared distance to the nearest valid texel, and that texel's index, for every
// texel. Felzenszwalb-Huttenlocher: separable, with one pass down the columns and one
// across the rows, and each one-dimensional pass is an independent row or column.
fn nearest_valid(width: usize, height: usize, valid: &[bool]) -> (Vec<f32>, Vec<u32>) {
    let count = width * height;

    // Transposed, with one contiguous run per column, so the
    // column pass can give rayon one chunk each and not a stride.
    let mut column_distance = vec![0.0f32; count];
    let mut column_seed = vec![u32::MAX; count];

    column_distance
        .par_chunks_mut(height)
        .zip(column_seed.par_chunks_mut(height))
        .enumerate()
        .for_each(|(x, (distance, seed))| {
            let column: Vec<f32> = (0..height)
                .map(|y| if valid[y * width + x] { 0.0 } else { f32::INFINITY })
                .collect();

            envelope(&column, distance, seed);
        });

    let mut distance = vec![0.0f32; count];
    let mut nearest = vec![u32::MAX; count];

    distance
        .par_chunks_mut(width)
        .zip(nearest.par_chunks_mut(width))
        .enumerate()
        .for_each(|(y, (distance, nearest))| {
            let row: Vec<f32> = (0..width).map(|x| column_distance[x * height + y]).collect();
            let mut columns = vec![u32::MAX; width];

            envelope(&row, distance, &mut columns);

            // The row pass gives the column of the nearest seed, and the column pass
            // already gave its row within that column, so together they give the seed.
            for x in 0..width {
                if columns[x] == u32::MAX {
                    continue;
                }

                let column = columns[x] as usize;
                nearest[x] = (column_seed[column * height + y] as usize * width + column) as u32;
            }
        });

    (distance, nearest)
}

// The lower envelope of the parabolas rooted at each sample, keeping the argmin with the distance. The argmin is why
// this is used and not a plain distance transform: it makes the result an exact nearest-seed lookup at no extra cost.
//
// Samples at infinity are skipped and not passed to `intersection`, which would divide an infinity by an infinity.
fn envelope(samples: &[f32], distance: &mut [f32], argmin: &mut [u32]) {
    let mut vertices: Vec<usize> = Vec::with_capacity(samples.len());
    let mut breaks: Vec<f32> = Vec::with_capacity(samples.len());

    for current in 0..samples.len() {
        if !samples[current].is_finite() {
            continue;
        }

        while let Some(&last) = vertices.last() {
            let crossing = intersection(samples, current, last);

            if crossing > breaks[breaks.len() - 1] {
                vertices.push(current);
                breaks.push(crossing);
                break;
            }

            vertices.pop();
            breaks.pop();
        }

        if vertices.is_empty() {
            vertices.push(current);
            breaks.push(f32::NEG_INFINITY);
        }
    }

    if vertices.is_empty() {
        distance.fill(f32::INFINITY);
        argmin.fill(u32::MAX);

        return;
    }

    let mut index = 0;

    for current in 0..samples.len() {
        while index + 1 < vertices.len() && breaks[index + 1] < current as f32 {
            index += 1;
        }

        let vertex = vertices[index];
        let offset = current as f32 - vertex as f32;

        distance[current] = offset * offset + samples[vertex];
        argmin[current] = vertex as u32;
    }
}

// Where the parabola rooted at `current` crosses the one rooted at `previous`.
// The samples are visited in order, so the denominator is always positive.
fn intersection(samples: &[f32], current: usize, previous: usize) -> f32 {
    let (right, left) = (current as f32, previous as f32);

    ((samples[current] + right * right) - (samples[previous] + left * left)) / (2.0 * right - 2.0 * left)
}

// One level of the push-pull pyramid. `weights` is how much of the level's colour is real: one for a
// traced texel, zero for a texel nothing has reached, and a fraction wherever a reduction mixed the two.
#[derive(Clone)]
struct Level {
    width: usize,
    height: usize,
    pixels: Vec<f32>,
    weights: Vec<f32>,
}

impl Level {
    fn seed(image: &BakeImage, seeds: &[bool]) -> Self {
        Level {
            width: image.width as usize,
            height: image.height as usize,
            pixels: image.pixels.clone(),
            weights: seeds.iter().map(|valid| if *valid { 1.0 } else { 0.0 }).collect(),
        }
    }

    fn reduced(&self) -> Level {
        let width = self.width.div_ceil(2);
        let height = self.height.div_ceil(2);
        let mut pixels = vec![0.0f32; width * height * CHANNELS];
        let mut weights = vec![0.0f32; width * height];

        for y in 0..height {
            for x in 0..width {
                let mut total = 0.0;
                let mut colour = [0.0f32; CHANNELS];

                for offset_y in 0..2 {
                    for offset_x in 0..2 {
                        let (read_x, read_y) = (x * 2 + offset_x, y * 2 + offset_y);

                        if read_x >= self.width || read_y >= self.height {
                            continue;
                        }

                        let read = read_y * self.width + read_x;
                        total += self.weights[read];

                        for (channel, value) in colour.iter_mut().enumerate() {
                            *value += self.pixels[read * CHANNELS + channel] * self.weights[read];
                        }
                    }
                }

                let slot = y * width + x;
                weights[slot] = (total * 0.25).min(1.0);

                if total > 0.0 {
                    for (channel, value) in colour.iter().enumerate() {
                        pixels[slot * CHANNELS + channel] = value / total;
                    }
                }
            }
        }

        Level {
            width,
            height,
            pixels,
            weights,
        }
    }

    fn sample(&self, x: f32, y: f32) -> [f32; CHANNELS] {
        let x = x.clamp(0.0, self.width as f32 - 1.0);
        let y = y.clamp(0.0, self.height as f32 - 1.0);
        let (low_x, low_y) = (x.floor() as usize, y.floor() as usize);
        let high_x = (low_x + 1).min(self.width - 1);
        let high_y = (low_y + 1).min(self.height - 1);
        let (fraction_x, fraction_y) = (x - low_x as f32, y - low_y as f32);

        let mut colour = [0.0f32; CHANNELS];

        for (slot, weight) in [
            (low_y * self.width + low_x, (1.0 - fraction_x) * (1.0 - fraction_y)),
            (low_y * self.width + high_x, fraction_x * (1.0 - fraction_y)),
            (high_y * self.width + low_x, (1.0 - fraction_x) * fraction_y),
            (high_y * self.width + high_x, fraction_x * fraction_y),
        ] {
            for (channel, value) in colour.iter_mut().enumerate() {
                *value += self.pixels[slot * CHANNELS + channel] * weight;
            }
        }

        colour
    }

    fn pull(&mut self, coarse: &Level) {
        for y in 0..self.height {
            for x in 0..self.width {
                let slot = y * self.width + x;
                let weight = self.weights[slot];

                if weight >= 1.0 {
                    continue;
                }

                let coarser = coarse.sample(x as f32 * 0.5 - 0.25, y as f32 * 0.5 - 0.25);

                for (channel, value) in coarser.iter().enumerate() {
                    let own = self.pixels[slot * CHANNELS + channel];
                    self.pixels[slot * CHANNELS + channel] = own * weight + value * (1.0 - weight);
                }

                self.weights[slot] = 1.0;
            }
        }
    }
}

// A mipmap pyramid down and back up, so the fill is a smooth gradient and not a hard nearest-neighbour
// fill. It mips better under heavy minification, but it costs a whole pyramid, so it is off by default.
fn smooth(image: &mut BakeImage, seeds: &[bool]) {
    let mut levels = vec![Level::seed(image, seeds)];

    while levels[levels.len() - 1].width > 1 || levels[levels.len() - 1].height > 1 {
        levels.push(levels[levels.len() - 1].reduced());
    }

    for index in (1..levels.len()).rev() {
        let (finer, coarser) = levels.split_at_mut(index);

        finer[index - 1].pull(&coarser[0]);
    }

    // Only texels the fill reached are smoothed, so a traced texel keeps its own value.
    for (slot, seed) in seeds.iter().enumerate() {
        if *seed || !image.valid[slot] {
            continue;
        }

        let range = slot * CHANNELS..slot * CHANNELS + CHANNELS;
        image.pixels[range.clone()].copy_from_slice(&levels[0].pixels[range]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bake::target::BakeStats;
    use crate::geom::tangent::TangentBasis;
    use crate::math::vec3::Vec3;

    fn image(width: u32, height: u32) -> BakeImage {
        BakeImage {
            width,
            height,
            pixels: vec![0.0; (width * height) as usize * CHANNELS],
            valid: vec![false; (width * height) as usize],
            stats: BakeStats::default(),
        }
    }

    fn paint(image: &mut BakeImage, x: u32, y: u32, colour: [f32; CHANNELS]) {
        let slot = (y * image.width + x) as usize;

        image.pixels[slot * CHANNELS..slot * CHANNELS + CHANNELS].copy_from_slice(&colour);
        image.valid[slot] = true;
    }

    fn settings() -> DilationSettings {
        DilationSettings {
            seam_aware: false,
            ..Default::default()
        }
    }

    // The seam pass reads encoded normals and not arbitrary colours, because a value
    // that is not a unit vector does not survive a round trip through world space.
    fn encoded(x: f32, y: f32, z: f32) -> [f32; CHANNELS] {
        let normal = Vec3::new(x, y, z).normalised();

        [normal.x * 0.5 + 0.5, normal.y * 0.5 + 0.5, normal.z * 0.5 + 0.5, 1.0]
    }

    // Two triangles, one per island, meeting at a 3D edge whose UVs the layout below splits. `lean` tilts the
    // second island's shading normal away from the first's, as a sharp edge does. Every corner of a triangle
    // has the same normal and tangent, so each side's basis is constant and a test can state it directly.
    fn seam_mesh(lean: Vec3) -> BakeMesh {
        BakeMesh {
            triangle_loops: vec![[0, 1, 2], [3, 4, 5]],
            corner_normals: vec![
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(0.0, 0.0, 1.0),
                Vec3::new(0.0, 0.0, 1.0),
                lean.normalised(),
                lean.normalised(),
                lean.normalised(),
            ],
            corner_tangents: vec![Vec3::new(1.0, 0.0, 0.0); 6],
            bitangent_signs: vec![1.0; 6],
            ..Default::default()
        }
    }

    // Island A covers columns 2 to 5, and island B columns 10 to 13, both in rows
    // 2 to 5. The shared 3D edge is A's right border and B's left border. In texel
    // space, A's edge runs up x = 6 and B's up x = 10, both from y = 2 to y = 6.
    fn seam_layout() -> (Vec<Vec2>, [SeamEdge; 1]) {
        let uvs = vec![
            Vec2::new(6.0, 2.0),
            Vec2::new(6.0, 6.0),
            Vec2::new(2.0, 4.0),
            Vec2::new(10.0, 2.0),
            Vec2::new(10.0, 6.0),
            Vec2::new(14.0, 4.0),
        ];
        let seams = [SeamEdge {
            corners: [[0, 1], [3, 4]],
            opposite: [2, 5],
            triangles: [0, 1],
        }];

        (uvs, seams)
    }

    fn seam_settings() -> DilationSettings {
        DilationSettings {
            seam_aware: true,
            ..Default::default()
        }
    }

    fn brute_force(width: usize, height: usize, valid: &[bool]) -> Vec<u32> {
        let mut nearest = vec![u32::MAX; width * height];

        for y in 0..height {
            for x in 0..width {
                let mut best = f32::INFINITY;

                for seed_y in 0..height {
                    for seed_x in 0..width {
                        if !valid[seed_y * width + seed_x] {
                            continue;
                        }

                        let offset_x = (x as f32) - (seed_x as f32);
                        let offset_y = (y as f32) - (seed_y as f32);
                        let squared = offset_x * offset_x + offset_y * offset_y;

                        if squared < best {
                            best = squared;
                            nearest[y * width + x] = (seed_y * width + seed_x) as u32;
                        }
                    }
                }
            }
        }

        nearest
    }

    fn pseudo_random(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;

        *state
    }

    // An approximate transform passes a test that only checks whether texels were filled, and fails here.
    #[test]
    fn the_distance_transform_matches_a_brute_force_search() {
        let mut state = 0x51ed_270b_2731_1f3du64;

        for (width, height) in [(1, 1), (7, 3), (3, 7), (16, 16), (23, 11)] {
            for density in [1u64, 4, 16] {
                let valid: Vec<bool> = (0..width * height)
                    .map(|_| pseudo_random(&mut state).is_multiple_of(density))
                    .collect();

                let (distance, nearest) = nearest_valid(width, height, &valid);
                let expected = brute_force(width, height, &valid);

                for slot in 0..width * height {
                    // A tie can be broken either way as long as the distance agrees, which is all the fill depends on.
                    if nearest[slot] == expected[slot] {
                        continue;
                    }

                    assert_ne!(expected[slot], u32::MAX, "{width}×{height} invented a seed at {slot}");
                    assert_ne!(nearest[slot], u32::MAX, "{width}×{height} found no seed at {slot}");

                    let found = nearest[slot] as usize;
                    let offset_x = (slot % width) as f32 - (found % width) as f32;
                    let offset_y = (slot / width) as f32 - (found / width) as f32;

                    assert!((distance[slot] - (offset_x * offset_x + offset_y * offset_y)).abs() < 1e-3);
                }
            }
        }
    }

    #[test]
    fn a_grid_with_no_valid_texels_has_no_seeds() {
        let (distance, nearest) = nearest_valid(4, 4, &[false; 16]);

        assert!(nearest.iter().all(|seed| *seed == u32::MAX));
        assert!(distance.iter().all(|value| value.is_infinite()));
    }

    // Two islands eight texels apart: each one reaches exactly half
    // the gap and stops, which is why the fill needs no limit.
    #[test]
    fn dilation_partitions_the_gap_between_two_islands() {
        let mut sheet = image(16, 1);
        paint(&mut sheet, 3, 0, [1.0, 0.0, 0.0, 1.0]);
        paint(&mut sheet, 12, 0, [0.0, 1.0, 0.0, 1.0]);

        assert_eq!(dilate(&mut sheet, &BakeMesh::default(), &[], &[], &settings()), 14);

        for x in 0..16 {
            let expected = if x < 8 { 0 } else { 1 };

            assert_eq!(sheet.texel(x, 0)[expected], 1.0, "texel {x} took the wrong island");
            assert!(sheet.is_valid(x, 0));
        }
    }

    #[test]
    fn dilation_does_not_wrap_across_the_sheet() {
        let mut sheet = image(8, 1);
        paint(&mut sheet, 0, 0, [1.0, 0.0, 0.0, 1.0]);
        paint(&mut sheet, 1, 0, [0.0, 1.0, 0.0, 1.0]);

        dilate(&mut sheet, &BakeMesh::default(), &[], &[], &settings());

        // Wrapping would put the red texel one step from the right-hand edge.
        // Without wrapping, the green texel is the nearest seed all the way across.
        assert_eq!(sheet.texel(7, 0)[1], 1.0);
    }

    // The texel outside island A takes its colour from the matching texel
    // in island B, which differs from A's own nearest border texel.
    #[test]
    fn a_seam_fills_from_the_island_across_it() {
        let mut sheet = image(16, 8);

        // The two sides lean opposite ways along the bitangent, so the green channel shows
        // which row a fill came from, and its sign shows if the wrong island was read.
        for y in 2..6 {
            for x in 2..6 {
                paint(&mut sheet, x, y, encoded(0.0, -0.1 * y as f32, 1.0));
            }

            for x in 10..14 {
                paint(&mut sheet, x, y, encoded(0.0, 0.1 * y as f32, 1.0));
            }
        }

        let (uvs, seams) = seam_layout();

        // Both islands share a shading frame here, so the crossing is the identity and the fill is the
        // neighbour's value unchanged. This tests the mapping apart from the rebase, which the next test covers.
        dilate(
            &mut sheet,
            &seam_mesh(Vec3::new(0.0, 0.0, 1.0)),
            &seams,
            &uvs,
            &seam_settings(),
        );

        for y in 2..6 {
            let texel = sheet.texel(6, y);
            let expected = encoded(0.0, 0.1 * y as f32, 1.0);

            assert!(texel[1] > 0.5, "(6, {y}) took its own island's colour: {texel:?}");

            for channel in 0..3 {
                assert!(
                    (texel[channel] - expected[channel]).abs() < 1e-5,
                    "(6, {y}) is {texel:?}"
                );
            }
        }

        for y in 2..6 {
            let texel = sheet.texel(9, y);
            let expected = encoded(0.0, -0.1 * y as f32, 1.0);

            assert!(texel[1] < 0.5, "(9, {y}) took its own island's colour: {texel:?}");

            for channel in 0..3 {
                assert!(
                    (texel[channel] - expected[channel]).abs() < 1e-5,
                    "(9, {y}) is {texel:?}"
                );
            }
        }
    }

    // The world-space normal must survive the crossing, not the four channels.
    #[test]
    fn a_fill_across_a_sharp_seam_is_rebased_rather_than_copied() {
        let mut sheet = image(16, 8);
        let source = encoded(0.3, 0.0, 1.0);

        for y in 2..6 {
            for x in 10..14 {
                paint(&mut sheet, x, y, source);
            }
        }

        // Island B's face is turned 45 degrees from island A's, so the two bases differ.
        let lean = Vec3::new(1.0, 0.0, 1.0);
        let (uvs, seams) = seam_layout();

        dilate(&mut sheet, &seam_mesh(lean), &seams, &uvs, &seam_settings());

        let tangent = Vec3::new(1.0, 0.0, 0.0);
        let source_basis = TangentBasis::new(lean.normalised(), tangent, 1.0);
        let destination_basis = TangentBasis::new(Vec3::new(0.0, 0.0, 1.0), tangent, 1.0);

        let world = normal::decode(
            &source_basis,
            [source[0], source[1], source[2]],
            NormalConvention::OPEN_GL,
        );
        let expected = normal::encode(&destination_basis, world, NormalConvention::OPEN_GL);

        for y in 2..6 {
            let texel = sheet.texel(6, y);

            for channel in 0..3 {
                assert!(
                    (texel[channel] - expected[channel]).abs() < 1e-5,
                    "(6, {y}) is {texel:?}"
                );
            }
        }

        // The result must also differ from a copy, or the fixture proves nothing.
        assert!(
            (expected[0] - source[0]).abs() > 0.1,
            "the two bases agree: {expected:?}"
        );
    }

    // A shader channel is a colour and not a vector in a basis, so the same
    // fixture that a normal must be rebased across is copied unchanged here.
    #[test]
    fn a_colour_channel_copies_across_a_seam_rather_than_rebasing() {
        let mut sheet = image(16, 8);
        let source = encoded(0.3, 0.0, 1.0);

        for y in 2..6 {
            for x in 10..14 {
                paint(&mut sheet, x, y, source);
            }
        }

        let (uvs, seams) = seam_layout();

        let options = DilationSettings {
            seam_fill: SeamFill::Copy,
            ..seam_settings()
        };

        dilate(&mut sheet, &seam_mesh(Vec3::new(1.0, 0.0, 1.0)), &seams, &uvs, &options);

        for y in 2..6 {
            assert_eq!(sheet.texel(6, y), source, "(6, {y})");
        }
    }

    #[test]
    fn an_island_with_no_seams_is_still_filled() {
        let mut sheet = image(8, 8);
        paint(&mut sheet, 4, 4, [1.0, 1.0, 1.0, 1.0]);

        let options = DilationSettings {
            seam_aware: true,
            ..Default::default()
        };

        assert_eq!(dilate(&mut sheet, &BakeMesh::default(), &[], &[], &options), 63);
        assert!(sheet.valid.iter().all(|valid| *valid));
    }

    #[test]
    fn push_pull_smooths_the_fill_without_touching_the_traced_texels() {
        let mut hard = image(16, 1);
        paint(&mut hard, 3, 0, [1.0, 0.0, 0.0, 1.0]);
        paint(&mut hard, 12, 0, [0.0, 1.0, 0.0, 1.0]);

        let mut smoothed = image(16, 1);
        paint(&mut smoothed, 3, 0, [1.0, 0.0, 0.0, 1.0]);
        paint(&mut smoothed, 12, 0, [0.0, 1.0, 0.0, 1.0]);

        dilate(&mut hard, &BakeMesh::default(), &[], &[], &settings());

        let mut options = settings();
        options.push_pull = true;
        dilate(&mut smoothed, &BakeMesh::default(), &[], &[], &options);

        assert_eq!(smoothed.texel(3, 0), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(smoothed.texel(12, 0), [0.0, 1.0, 0.0, 1.0]);

        // On either side of the midline, the hard fill steps from
        // pure red to pure green, and the smoothed fill does not.
        assert_eq!(hard.texel(7, 0)[0] - hard.texel(8, 0)[0], 1.0);
        assert!(smoothed.texel(7, 0)[0] - smoothed.texel(8, 0)[0] < 0.9);
        assert!(smoothed.texel(7, 0)[1] > 0.0);
    }

    #[test]
    fn texel_space_scales_each_axis_by_its_own_resolution() {
        let uvs = [Vec2::new(0.5, 0.5), Vec2::new(1.0, 0.25)];
        let scaled = texel_space(&uvs, &RasterSettings::new(128, 64, 1));

        assert_eq!(scaled[0], Vec2::new(64.0, 32.0));
        assert_eq!(scaled[1], Vec2::new(128.0, 16.0));
    }
}
