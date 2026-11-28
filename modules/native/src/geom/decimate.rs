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

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use rayon::iter::{IntoParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use crate::math::vec3::Vec3;

// A triangle with no neighbour across an edge.
const NONE: u32 = u32::MAX;

// A collapse that would leave a triangle with a smaller angle than this is refused. A flat area then keeps
// some of its inner vertices, instead of becoming a fan of slivers from its border, and each normal is
// blended over a short distance. A mirror finish shows every change in the blend across a sliver as a streak.
const MINIMUM_ANGLE_DEGREES: f32 = 15.0;

// Flipping an edge can make a flip worthwhile on the edges around it, so the passes repeat until one flips nothing.
const MAXIMUM_FLIP_PASSES: usize = 8;

// A flip must raise the pair's smallest angle by more than this, as a sine, to avoid
// flipping back and forth between two triangulations that differ only by float error.
const FLIP_MARGIN: f32 = 1e-4;

// A merged triangle's corner normals may be this many times the angle from its region's normal. The flats of
// a voxel remesh are not exactly flat, so their smooth normals vary by about as much as a useful angle, and
// a gate at the angle itself would keep most of each flat out of its region. Twice the angle keeps a flat
// whole, while still excluding a normal that blends in the steeper faces at a fillet or an unmarked crease.
const CORNER_ANGLE_FACTOR: f32 = 2.0;

// A triangle with a corner normal more than this many times the angle from its own face
// is shaded as part of a curve. On a flat, each corner normal is close to its face's
// normal. Near a fillet, smooth shading turns the corner normals away from their faces.
const LEAN_FACTOR: f32 = 0.5;

pub struct PlanarMesh<'a> {
    pub positions: &'a [Vec3],
    pub triangle_vertices: &'a [[u32; 3]],
    pub triangle_loops: &'a [[u32; 3]],
    pub corner_normals: &'a [Vec3],
    // Triangles in different groups never merge. The caller passes each triangle's material.
    pub triangle_groups: &'a [i32],
    pub sharp_edges: &'a [[u32; 2]],
}

// Every output vertex, triangle and corner names the input element it came from, so the
// caller can carry each attribute across by indexing. No vertex moves, so the output's
// positions are the input's at `vertex_sources`, and every corner's vertex is unchanged.
#[derive(Debug, Default)]
pub struct Decimated {
    pub vertex_sources: Vec<u32>,
    pub triangle_vertices: Vec<[u32; 3]>,
    pub triangle_sources: Vec<u32>,
    pub corner_sources: Vec<u32>,
    pub corner_normals: Vec<Vec3>,
}

// Triangles are grouped into planar regions, then vertices are collapsed onto a neighbour: any vertex
// inside a region, and any vertex on a region's border where the border runs straight. Edges inside
// each region are then flipped where that gives rounder triangles. Triangles that no collapse changed
// keep their corners and normals exactly. A merged triangle takes its normals from the original corners
// at the same vertices, which needs no search, because a collapse never moves or creates a vertex.
//
// A region holds the triangles within `max_angle` of its first triangle, not of each neighbour. A chain of
// small steps around a curve would otherwise merge a whole cylinder, so this limits how far a region can bend.
pub fn decimate(mesh: &PlanarMesh, max_angle: f32, margin: u32) -> Decimated {
    let cosine = max_angle.cos();
    let face_normals = face_normals(mesh);
    let edges = Edges::new(mesh);
    let fans = Fans::new(mesh.positions.len(), mesh.triangle_vertices);
    let kept = kept_triangles(mesh, &face_normals, cosine, margin);
    let regions = Regions::grow(mesh, &face_normals, &edges, &kept, cosine);
    let kinds = classify(mesh, &fans, &edges, &regions);

    let mut collapse = Collapse::new(mesh, &fans, MINIMUM_ANGLE_DEGREES.to_radians().sin());
    collapse.run(&kinds, &regions, cosine);
    collapse.flip(&regions, cosine, &edges.sharp);

    let corners = Corners {
        mesh,
        fans: &fans,
        regions: &regions,
    };

    corners.assemble(&collapse)
}

fn face_normals(mesh: &PlanarMesh) -> Vec<Vec3> {
    mesh.triangle_vertices
        .iter()
        .map(|triangle| {
            let [a, b, c] = triangle.map(|vertex| mesh.positions[vertex as usize]);

            (b - a).cross(c - a).normalised()
        })
        .collect()
}

// A merged triangle blends its corner normals along its whole length. If a curve's shading reached into a
// flat, a long triangle would spread that shading much further than the original faces did, and a mirror
// finish would show each such triangle as a streak. So each triangle shaded as part of a curve is kept,
// with `margin` rings of triangles around it, and the shading fades out over the original faces. The
// smoothing that bends a flat beside a fillet works ring by ring too, so the margin is counted in rings.
fn kept_triangles(mesh: &PlanarMesh, face_normals: &[Vec3], cosine: f32, margin: u32) -> Vec<bool> {
    let lean_cosine = (cosine.acos() * LEAN_FACTOR).cos();
    let mut kept: Vec<bool> = (0..face_normals.len())
        .into_par_iter()
        .map(|triangle| {
            let face = face_normals[triangle];

            face != Vec3::ZERO
                && mesh.triangle_loops[triangle]
                    .iter()
                    .any(|&corner| mesh.corner_normals[corner as usize].dot(face) < lean_cosine)
        })
        .collect();

    for _ in 0..margin {
        let mut reached = vec![false; mesh.positions.len()];

        for (vertices, &is_kept) in mesh.triangle_vertices.iter().zip(&kept) {
            if is_kept {
                for &vertex in vertices {
                    reached[vertex as usize] = true;
                }
            }
        }

        for (vertices, is_kept) in mesh.triangle_vertices.iter().zip(&mut kept) {
            *is_kept |= vertices.iter().any(|&vertex| reached[vertex as usize]);
        }
    }

    kept
}

fn edge_key(first: u32, second: u32) -> u64 {
    (u64::from(first.min(second)) << 32) | u64::from(first.max(second))
}

// What lies across each edge of each triangle, where edge `k` runs from corner `k` to the next.
struct Edges {
    // The triangle across, or `NONE` on an open border or a non-manifold edge.
    across: Vec<[u32; 3]>,
    // `false` across a sharp edge or between two groups, which a region never grows across.
    linked: Vec<[bool; 3]>,
    // Each vertex that is on an edge shared by three or more triangles.
    non_manifold: Vec<bool>,
    // The key of every sharp edge, sorted.
    sharp: Vec<u64>,
}

impl Edges {
    // The sides are sorted rather than hashed, which is faster at this size and gives a stable order.
    fn new(mesh: &PlanarMesh) -> Self {
        let mut sharp: Vec<u64> = mesh.sharp_edges.iter().map(|edge| edge_key(edge[0], edge[1])).collect();
        sharp.sort_unstable();

        let mut sides: Vec<(u64, u32)> = Vec::with_capacity(mesh.triangle_vertices.len() * 3);

        for (triangle, vertices) in mesh.triangle_vertices.iter().enumerate() {
            for edge in 0..3 {
                let key = edge_key(vertices[edge], vertices[(edge + 1) % 3]);
                sides.push((key, (triangle * 3 + edge) as u32));
            }
        }

        sides.par_sort_unstable();

        let mut edges = Edges {
            across: vec![[NONE; 3]; mesh.triangle_vertices.len()],
            linked: vec![[false; 3]; mesh.triangle_vertices.len()],
            non_manifold: vec![false; mesh.positions.len()],
            sharp: Vec::new(),
        };

        for run in sides.chunk_by(|left, right| left.0 == right.0) {
            let (first, second) = match run {
                [_] => continue,
                [first, second] if first.1 / 3 != second.1 / 3 => (first.1 as usize, second.1 as usize),
                _ => {
                    edges.non_manifold[(run[0].0 >> 32) as usize] = true;
                    edges.non_manifold[(run[0].0 & u64::from(u32::MAX)) as usize] = true;

                    continue;
                }
            };

            let (first_triangle, second_triangle) = (first / 3, second / 3);
            let linked = sharp.binary_search(&run[0].0).is_err()
                && mesh.triangle_groups[first_triangle] == mesh.triangle_groups[second_triangle];

            edges.across[first_triangle][first % 3] = second_triangle as u32;
            edges.across[second_triangle][second % 3] = first_triangle as u32;
            edges.linked[first_triangle][first % 3] = linked;
            edges.linked[second_triangle][second % 3] = linked;
        }

        edges.sharp = sharp;

        edges
    }
}

// The triangles around each vertex in the input, in ascending order.
struct Fans {
    offsets: Vec<u32>,
    triangles: Vec<u32>,
}

impl Fans {
    fn new(vertex_count: usize, triangles: &[[u32; 3]]) -> Self {
        let mut offsets = vec![0u32; vertex_count + 1];

        for triangle in triangles {
            for &vertex in triangle {
                offsets[vertex as usize + 1] += 1;
            }
        }

        for vertex in 0..vertex_count {
            offsets[vertex + 1] += offsets[vertex];
        }

        let mut cursors = offsets.clone();
        let mut members = vec![0u32; triangles.len() * 3];

        for (index, triangle) in triangles.iter().enumerate() {
            for &vertex in triangle {
                members[cursors[vertex as usize] as usize] = index as u32;
                cursors[vertex as usize] += 1;
            }
        }

        Fans {
            offsets,
            triangles: members,
        }
    }

    fn of(&self, vertex: u32) -> &[u32] {
        let start = self.offsets[vertex as usize] as usize;
        let end = self.offsets[vertex as usize + 1] as usize;

        &self.triangles[start..end]
    }
}

struct Regions {
    of: Vec<u32>,
    normals: Vec<Vec3>,
    sizes: Vec<u32>,
}

impl Regions {
    // A triangle joins a region if its face is within the angle of the region's normal, and each of its corner
    // normals within `CORNER_ANGLE_FACTOR` times the angle. Every merged corner and the shading it replaces
    // are then both inside that bound, so the shading can move by at most three times the angle. A border
    // vertex's smooth normal also averages the steeper faces outside the region. If that normal were copied
    // onto a merged triangle, it would change the shading across the whole triangle. A triangle with such a
    // normal stays out of the region instead, which also keeps an unmarked crease's shading exactly as it was.
    //
    // A degenerate triangle has no normal to compare, and a kept triangle
    // must keep its corners, so each is a region of its own and never merges.
    fn grow(mesh: &PlanarMesh, face_normals: &[Vec3], edges: &Edges, kept: &[bool], cosine: f32) -> Self {
        let corner_cosine = (cosine.acos() * CORNER_ANGLE_FACTOR)
            .min(std::f32::consts::FRAC_PI_2)
            .cos();
        let fits = |triangle: usize, normal: Vec3| {
            face_normals[triangle] != Vec3::ZERO
                && !kept[triangle]
                && face_normals[triangle].dot(normal) >= cosine
                && mesh.triangle_loops[triangle]
                    .iter()
                    .all(|&corner| mesh.corner_normals[corner as usize].dot(normal) >= corner_cosine)
        };

        let mut of = vec![NONE; face_normals.len()];
        let mut normals = Vec::new();
        let mut sizes = Vec::new();
        let mut queue = Vec::new();

        for seed in 0..face_normals.len() {
            if of[seed] != NONE {
                continue;
            }

            let region = normals.len() as u32;
            let normal = face_normals[seed];
            let mut size = 1;

            of[seed] = region;

            if fits(seed, normal) {
                queue.push(seed as u32);
            }

            while let Some(triangle) = queue.pop() {
                for edge in 0..3 {
                    let neighbour = edges.across[triangle as usize][edge];

                    if neighbour == NONE || !edges.linked[triangle as usize][edge] || of[neighbour as usize] != NONE {
                        continue;
                    }

                    if !fits(neighbour as usize, normal) {
                        continue;
                    }

                    of[neighbour as usize] = region;
                    size += 1;
                    queue.push(neighbour);
                }
            }

            normals.push(normal);
            sizes.push(size);
        }

        Regions { of, normals, sizes }
    }

    fn is_merged(&self, triangle: u32) -> bool {
        self.sizes[self.of[triangle as usize] as usize] > 1
    }
}

fn corner_of(triangle: [u32; 3], vertex: u32) -> Option<usize> {
    triangle.iter().position(|&corner| corner == vertex)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    Pinned,
    Interior,
    Border,
}

fn classify(mesh: &PlanarMesh, fans: &Fans, edges: &Edges, regions: &Regions) -> Vec<Kind> {
    (0..mesh.positions.len() as u32)
        .map(|vertex| kind_of(vertex, mesh, fans, edges, regions))
        .collect()
}

// A vertex inside one merged region can collapse onto any neighbour. A vertex with exactly two border edges,
// whether a region ends there or the mesh does, can only collapse along that border. Every other vertex is
// kept: one where three borders meet, one on a non-manifold edge, one where two fans meet at a point, and
// one on a sharp edge with the same region on both sides, since nothing else would keep that edge.
fn kind_of(vertex: u32, mesh: &PlanarMesh, fans: &Fans, edges: &Edges, regions: &Regions) -> Kind {
    let fan = fans.of(vertex);

    if fan.is_empty() || edges.non_manifold[vertex as usize] || !is_one_sector(vertex, mesh, fan, edges) {
        return Kind::Pinned;
    }

    let mut borders = 0;

    for &triangle in fan {
        let corner =
            corner_of(mesh.triangle_vertices[triangle as usize], vertex).expect("a fan triangle holds its vertex");

        for edge in [corner, (corner + 2) % 3] {
            let across = edges.across[triangle as usize][edge];

            if across == NONE {
                borders += 1;
            } else if edge == corner {
                // An edge between two triangles of the fan is seen from both of them,
                // so it is counted only from the one whose edge leaves the vertex.
                if regions.of[triangle as usize] != regions.of[across as usize] {
                    borders += 1;
                } else if !edges.linked[triangle as usize][edge] {
                    return Kind::Pinned;
                }
            }
        }
    }

    match borders {
        0 if regions.is_merged(fan[0]) => Kind::Interior,
        2 => Kind::Border,
        _ => Kind::Pinned,
    }
}

// If the fan's triangles are not all reachable from one another across the edges at the vertex,
// two fans meet at a point, and collapsing the vertex would disconnect them. A triangle that holds
// the vertex twice is degenerate, and is reported as a second sector, so that its vertex is kept.
fn is_one_sector(vertex: u32, mesh: &PlanarMesh, fan: &[u32], edges: &Edges) -> bool {
    let mut reached = vec![fan[0]];
    let mut index = 0;

    while let Some(&triangle) = reached.get(index) {
        let vertices = mesh.triangle_vertices[triangle as usize];

        if vertices.iter().filter(|&&corner| corner == vertex).count() != 1 {
            return false;
        }

        let corner = corner_of(vertices, vertex).expect("a fan triangle holds its vertex");

        for edge in [corner, (corner + 2) % 3] {
            let across = edges.across[triangle as usize][edge];

            if across != NONE && !reached.contains(&across) {
                reached.push(across);
            }
        }

        index += 1;
    }

    reached.len() == fan.len()
}

// One vertex's best collapse, ordered by the smallest angle it would leave, with ties broken by the vertex
// so the order is the same on every run. `version` is the vertex's version when the candidate was found.
struct Candidate {
    sine: f32,
    vertex: u32,
    target: u32,
    version: u32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.sine
            .total_cmp(&other.sine)
            .then_with(|| other.vertex.cmp(&self.vertex))
    }
}

// The sine of a triangle's smallest angle. That angle is opposite the shortest edge, and its sine is twice
// the triangle's area over the product of the other two edges. A triangle's smallest angle is at most 60
// degrees, and the sine rises over that range, so comparing sines orders triangles by their smallest angle.
fn smallest_angle_sine(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let mut lengths = [(b - a).length(), (c - b).length(), (a - c).length()];
    lengths.sort_unstable_by(f32::total_cmp);

    let product = lengths[1] * lengths[2];

    if product <= 0.0 {
        return 0.0;
    }

    (b - a).cross(c - a).length() / product
}

struct Collapse<'a> {
    positions: &'a [Vec3],
    original: &'a [[u32; 3]],
    triangles: Vec<[u32; 3]>,
    alive: Vec<bool>,
    fans: Vec<Vec<u32>>,
    minimum_sine: f32,
}

impl<'a> Collapse<'a> {
    fn new(mesh: &PlanarMesh<'a>, fans: &Fans, minimum_sine: f32) -> Self {
        Collapse {
            positions: mesh.positions,
            original: mesh.triangle_vertices,
            triangles: mesh.triangle_vertices.to_vec(),
            alive: vec![true; mesh.triangle_vertices.len()],
            fans: (0..mesh.positions.len() as u32)
                .map(|vertex| fans.of(vertex).to_vec())
                .collect(),
            minimum_sine,
        }
    }

    // The best-shaped collapses go first. A vertex's version goes up whenever its fan changes, which makes
    // any candidate queued for it before then out of date, and a new one is queued in its place. A collapse
    // depends only on the vertex's own fan, apart from the link check, which reads the target's neighbours.
    // A neighbour's collapse can change those without touching this fan, so the link is checked again
    // before the collapse. `scratch` holds the vertex's ring after that check, which includes the target.
    fn run(&mut self, kinds: &[Kind], regions: &Regions, cosine: f32) {
        let mut versions = vec![0u32; kinds.len()];
        let mut scratch = Vec::new();

        // Filling the queue evaluates every vertex and changes nothing, so the vertices are evaluated in parallel.
        let initial: Vec<Candidate> = (0..kinds.len() as u32)
            .into_par_iter()
            .map_init(Vec::new, |ring, vertex| {
                self.candidate(vertex, kinds[vertex as usize], regions, cosine, ring)
                    .map(|(target, sine)| Candidate {
                        sine,
                        vertex,
                        target,
                        version: 0,
                    })
            })
            .flatten()
            .collect();

        let mut queue = BinaryHeap::from(initial);

        while let Some(candidate) = queue.pop() {
            let vertex = candidate.vertex;

            if self.fans[vertex as usize].is_empty() || candidate.version != versions[vertex as usize] {
                continue;
            }

            self.ring_into(vertex, &mut scratch);
            let sharing = self.fans[vertex as usize]
                .iter()
                .filter(|&&triangle| self.triangles[triangle as usize].contains(&candidate.target))
                .count();

            if !self.link_holds(candidate.target, &scratch, sharing) {
                versions[vertex as usize] += 1;

                if let Some((target, sine)) =
                    self.candidate(vertex, kinds[vertex as usize], regions, cosine, &mut scratch)
                {
                    queue.push(Candidate {
                        sine,
                        vertex,
                        target,
                        version: versions[vertex as usize],
                    });
                }

                continue;
            }

            // Only the fans of the vertex's neighbours and the target change, so only their candidates are worked out
            // again. The target's other neighbours keep theirs, since a candidate's link is checked before it is used.
            let changed = scratch.to_vec();
            let fan = self.fans[vertex as usize].clone();
            self.apply(vertex, candidate.target, &fan);

            for neighbour in changed {
                versions[neighbour as usize] += 1;

                if let Some((target, sine)) =
                    self.candidate(neighbour, kinds[neighbour as usize], regions, cosine, &mut scratch)
                {
                    queue.push(Candidate {
                        sine,
                        vertex: neighbour,
                        target,
                        version: versions[neighbour as usize],
                    });
                }
            }
        }
    }

    // The neighbour that leaves the largest smallest angle is chosen. Every new triangle must keep at
    // least the minimum angle, and stay within the angle of its own region's normal. A border vertex is
    // only collapsed if the border is straight within the angle there, so the border keeps its shape.
    //
    // `ring` is only somewhere to put the vertex's neighbours, kept by the caller to avoid an allocation per call.
    fn candidate(
        &self,
        vertex: u32,
        kind: Kind,
        regions: &Regions,
        cosine: f32,
        ring: &mut Vec<u32>,
    ) -> Option<(u32, f32)> {
        let fan = &self.fans[vertex as usize];

        if kind == Kind::Pinned || fan.is_empty() {
            return None;
        }

        self.ring_into(vertex, ring);

        let targets = match kind {
            Kind::Pinned => return None,
            Kind::Interior => ring.iter().map(|&target| (target, 2)).collect(),
            Kind::Border => {
                let [before, after] = self.border_neighbours(fan, ring, regions)?;

                let position = self.positions[vertex as usize];
                let incoming = (position - self.positions[before.0 as usize]).normalised();
                let outgoing = (self.positions[after.0 as usize] - position).normalised();

                if incoming.dot(outgoing) < cosine {
                    return None;
                }

                vec![before, after]
            }
        };

        let mut best: Option<(u32, f32)> = None;

        // The link check reads the target's whole fan, so it only runs for a target that would be the best yet.
        for (target, sharing) in targets {
            let floor = best.map_or(self.minimum_sine, |(_, best_sine)| best_sine);

            let Some(sine) = self.collapse_sine(vertex, target, fan, regions, cosine, floor) else {
                continue;
            };

            if self.link_holds(target, ring, sharing) {
                best = Some((target, sine));
            }
        }

        best
    }

    fn ring_into(&self, vertex: u32, ring: &mut Vec<u32>) {
        ring.clear();
        ring.extend(
            self.fans[vertex as usize]
                .iter()
                .flat_map(|&triangle| self.triangles[triangle as usize])
                .filter(|&other| other != vertex),
        );
        ring.sort_unstable();
        ring.dedup();
    }

    // The two neighbours along a border vertex's border, each with the number of triangles on the edge to it.
    // An edge is on the border if only one triangle holds it, or if the two that do are in different regions.
    fn border_neighbours(&self, fan: &[u32], ring: &[u32], regions: &Regions) -> Option<[(u32, usize); 2]> {
        let mut found = Vec::with_capacity(2);

        for &other in ring {
            let mut sharing = fan
                .iter()
                .filter(|&&triangle| self.triangles[triangle as usize].contains(&other));

            match (sharing.next(), sharing.next(), sharing.next()) {
                (Some(_), None, None) => found.push((other, 1)),
                (Some(&first), Some(&second), None) => {
                    if regions.of[first as usize] != regions.of[second as usize] {
                        found.push((other, 2));
                    }
                }
                _ => return None,
            }
        }

        match found.as_slice() {
            &[before, after] => Some([before, after]),
            _ => None,
        }
    }

    // If the two ends of the edge share any neighbour other than those across it,
    // collapsing the edge would join two triangles back to back into a non-manifold fold.
    //
    // The shared neighbours are counted from the target's fan as they are found, and the count
    // stops as soon as it passes `sharing`, since that is already a failure. Usually there are two.
    fn link_holds(&self, target: u32, ring: &[u32], sharing: usize) -> bool {
        let mut shared = [0u32; 3];
        let mut count = 0;

        for &triangle in &self.fans[target as usize] {
            for corner in self.triangles[triangle as usize] {
                if corner == target || ring.binary_search(&corner).is_err() || shared[..count].contains(&corner) {
                    continue;
                }

                if count == sharing {
                    return false;
                }

                shared[count] = corner;
                count += 1;
            }
        }

        count == sharing
    }

    // The triangles on the edge disappear, and each of the others has `vertex` replaced by
    // `target`. A collapse whose smallest angle is not above `floor` is refused as soon as
    // one triangle shows it, since the caller only wants a collapse better than that.
    fn collapse_sine(
        &self,
        vertex: u32,
        target: u32,
        fan: &[u32],
        regions: &Regions,
        cosine: f32,
        floor: f32,
    ) -> Option<f32> {
        let mut worst = f32::INFINITY;

        for &triangle in fan {
            let corners = self.triangles[triangle as usize];

            if corners.contains(&target) {
                continue;
            }

            let [a, b, c] = corners.map(|corner| {
                let corner = if corner == vertex { target } else { corner };

                self.positions[corner as usize]
            });

            let sine = smallest_angle_sine(a, b, c);
            let normal = regions.normals[regions.of[triangle as usize] as usize];

            if sine < self.minimum_sine || sine <= floor || (b - a).cross(c - a).normalised().dot(normal) < cosine {
                return None;
            }

            worst = worst.min(sine);
        }

        Some(worst)
    }

    fn apply(&mut self, vertex: u32, target: u32, fan: &[u32]) {
        for &triangle in fan {
            let corners = self.triangles[triangle as usize];

            if corners.contains(&target) {
                self.alive[triangle as usize] = false;

                for corner in corners.into_iter().filter(|&corner| corner != vertex) {
                    self.fans[corner as usize].retain(|&other| other != triangle);
                }
            } else {
                let corner = corner_of(corners, vertex).expect("a fan triangle holds its vertex");
                self.triangles[triangle as usize][corner] = target;
                self.fans[target as usize].push(triangle);
            }
        }

        self.fans[vertex as usize].clear();
    }

    // Each pass visits every edge of every triangle, and `try_flip` refuses an edge that no collapse reached.
    fn flip(&mut self, regions: &Regions, cosine: f32, sharp: &[u64]) {
        for _ in 0..MAXIMUM_FLIP_PASSES {
            let mut flipped = false;

            for triangle in 0..self.triangles.len() as u32 {
                for edge in 0..3 {
                    flipped |= self.try_flip(triangle, edge, regions, cosine, sharp);
                }
            }

            if !flipped {
                break;
            }
        }
    }

    // The edge from `a` to `b` is shared by the triangles `a, b, c` and `b, a, d`. Flipping it gives `a, d, c`
    // and `d, b, c`, which wind the same way. The flip is made if it raises the pair's smallest angle, and
    // only between two triangles of one region, at least one of them changed by a collapse, so a triangle that
    // no collapse reached keeps its corners. A sharp edge is never flipped, since nothing else would keep it.
    fn try_flip(&mut self, first: u32, edge: usize, regions: &Regions, cosine: f32, sharp: &[u64]) -> bool {
        if !self.alive[first as usize] {
            return false;
        }

        let corners = self.triangles[first as usize];
        let (a, b, c) = (corners[edge], corners[(edge + 1) % 3], corners[(edge + 2) % 3]);

        if sharp.binary_search(&edge_key(a, b)).is_ok() {
            return false;
        }

        let Some(&second) = self.fans[a as usize].iter().find(|&&triangle| {
            let other = self.triangles[triangle as usize];

            triangle != first && corner_of(other, b).is_some_and(|corner| other[(corner + 1) % 3] == a)
        }) else {
            return false;
        };

        let region = regions.of[first as usize];
        let changed = |triangle: u32| self.triangles[triangle as usize] != self.original[triangle as usize];

        if regions.of[second as usize] != region || !(changed(first) || changed(second)) {
            return false;
        }

        let other = self.triangles[second as usize];
        let d = other[(corner_of(other, a).expect("the second triangle holds the edge") + 1) % 3];

        if c == d
            || self.fans[c as usize]
                .iter()
                .any(|&triangle| self.triangles[triangle as usize].contains(&d))
        {
            return false;
        }

        let position = |vertex: u32| self.positions[vertex as usize];
        let before = smallest_angle_sine(position(a), position(b), position(c)).min(smallest_angle_sine(
            position(b),
            position(a),
            position(d),
        ));

        let normal = regions.normals[region as usize];
        let mut after = f32::INFINITY;

        for [x, y, z] in [[a, d, c], [d, b, c]] {
            let (x, y, z) = (position(x), position(y), position(z));

            if (y - x).cross(z - x).normalised().dot(normal) < cosine {
                return false;
            }

            after = after.min(smallest_angle_sine(x, y, z));
        }

        if after <= before + FLIP_MARGIN {
            return false;
        }

        self.triangles[first as usize] = [a, d, c];
        self.triangles[second as usize] = [d, b, c];
        self.fans[a as usize].retain(|&triangle| triangle != second);
        self.fans[b as usize].retain(|&triangle| triangle != first);
        self.fans[c as usize].push(second);
        self.fans[d as usize].push(first);

        true
    }
}

struct Corners<'a> {
    mesh: &'a PlanarMesh<'a>,
    fans: &'a Fans,
    regions: &'a Regions,
}

impl Corners<'_> {
    // The vertices are numbered in input order, so the output keeps the input's vertex order.
    fn assemble(&self, collapse: &Collapse) -> Decimated {
        let mut renumbered = vec![NONE; self.mesh.positions.len()];

        for (triangle, corners) in collapse.triangles.iter().enumerate() {
            if collapse.alive[triangle] {
                for &corner in corners {
                    renumbered[corner as usize] = 0;
                }
            }
        }

        let mut decimated = Decimated::default();

        for (vertex, number) in renumbered.iter_mut().enumerate() {
            if *number != NONE {
                *number = decimated.vertex_sources.len() as u32;
                decimated.vertex_sources.push(vertex as u32);
            }
        }

        for (triangle, corners) in collapse.triangles.iter().enumerate() {
            if !collapse.alive[triangle] {
                continue;
            }

            decimated
                .triangle_vertices
                .push(corners.map(|corner| renumbered[corner as usize]));
            decimated.triangle_sources.push(triangle as u32);

            // A triangle no collapse changed keeps its corners exactly, even inside a region.
            let changed = self.mesh.triangle_vertices[triangle] != *corners;

            for (corner, &vertex) in corners.iter().enumerate() {
                let original = self.mesh.triangle_loops[triangle][corner];

                if !changed {
                    decimated.corner_sources.push(original);
                    decimated
                        .corner_normals
                        .push(self.mesh.corner_normals[original as usize]);

                    continue;
                }

                let (source, normal) = self.merged_corner(self.regions.of[triangle], vertex);

                // A corner whose vertex no collapse replaced keeps its own loop, so its attributes are its own.
                let unchanged = self.mesh.triangle_vertices[triangle][corner] == vertex;
                decimated.corner_sources.push(if unchanged { original } else { source });
                decimated.corner_normals.push(normal);
            }
        }

        decimated
    }

    // A merged triangle's corner averages the normals of every original corner of its region at the same
    // vertex, so each triangle around that vertex gets the same normal, and the shading has no seam inside
    // the region. Its loop is the first of those corners, for the attributes that cannot be averaged.
    fn merged_corner(&self, region: u32, vertex: u32) -> (u32, Vec3) {
        let mut source = NONE;
        let mut normal = Vec3::ZERO;

        for &triangle in self.fans.of(vertex) {
            if self.regions.of[triangle as usize] != region {
                continue;
            }

            let corner = corner_of(self.mesh.triangle_vertices[triangle as usize], vertex)
                .expect("a fan triangle holds its vertex");
            let corner_loop = self.mesh.triangle_loops[triangle as usize][corner];

            if source == NONE {
                source = corner_loop;
            }

            normal = normal + self.mesh.corner_normals[corner_loop as usize];
        }

        (source, normal.normalised())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const UP: Vec3 = Vec3 { x: 0.0, y: 0.0, z: 1.0 };

    struct Grid {
        positions: Vec<Vec3>,
        triangle_vertices: Vec<[u32; 3]>,
        triangle_loops: Vec<[u32; 3]>,
        corner_normals: Vec<Vec3>,
        triangle_groups: Vec<i32>,
        sharp_edges: Vec<[u32; 2]>,
    }

    impl Grid {
        // A unit square of `cells` by `cells` quads, each split into two triangles, with every corner normal up.
        fn flat(cells: u32) -> Self {
            let side = cells + 1;
            let positions = (0..side * side)
                .map(|index| {
                    Vec3::new(
                        (index % side) as f32 / cells as f32,
                        (index / side) as f32 / cells as f32,
                        0.0,
                    )
                })
                .collect();

            let mut triangle_vertices = Vec::new();

            for row in 0..cells {
                for column in 0..cells {
                    let corner = row * side + column;
                    triangle_vertices.push([corner, corner + 1, corner + side + 1]);
                    triangle_vertices.push([corner, corner + side + 1, corner + side]);
                }
            }

            let count = triangle_vertices.len() as u32;

            Grid {
                positions,
                triangle_loops: (0..count)
                    .map(|index| [index * 3, index * 3 + 1, index * 3 + 2])
                    .collect(),
                corner_normals: vec![UP; count as usize * 3],
                triangle_groups: vec![0; count as usize],
                sharp_edges: Vec::new(),
                triangle_vertices,
            }
        }

        fn side(&self) -> u32 {
            (self.positions.len() as f32).sqrt() as u32
        }

        fn mesh(&self) -> PlanarMesh<'_> {
            PlanarMesh {
                positions: &self.positions,
                triangle_vertices: &self.triangle_vertices,
                triangle_loops: &self.triangle_loops,
                corner_normals: &self.corner_normals,
                triangle_groups: &self.triangle_groups,
                sharp_edges: &self.sharp_edges,
            }
        }

        fn decimate(&self, degrees: f32) -> Decimated {
            decimate(&self.mesh(), degrees.to_radians(), 0)
        }

        // Every corner normal at the vertices of the bottom row is set to `normal`.
        fn lean_bottom_row(&mut self, normal: Vec3) {
            for (triangle, vertices) in self.triangle_vertices.iter().enumerate() {
                for (corner, &vertex) in vertices.iter().enumerate() {
                    if vertex < self.side() {
                        self.corner_normals[self.triangle_loops[triangle][corner] as usize] = normal;
                    }
                }
            }
        }

        // The smallest angle, in degrees, of any triangle a collapse or a flip changed.
        fn smallest_merged_angle(&self, decimated: &Decimated) -> f32 {
            (0..decimated.triangle_vertices.len())
                .filter(|&triangle| self.is_changed(decimated, triangle))
                .map(|triangle| {
                    let [a, b, c] = decimated.triangle_vertices[triangle]
                        .map(|vertex| self.positions[decimated.vertex_sources[vertex as usize] as usize]);

                    smallest_angle_sine(a, b, c).asin().to_degrees()
                })
                .fold(90.0, f32::min)
        }

        fn is_changed(&self, decimated: &Decimated, triangle: usize) -> bool {
            let source = decimated.triangle_sources[triangle] as usize;
            let vertices =
                decimated.triangle_vertices[triangle].map(|vertex| decimated.vertex_sources[vertex as usize]);

            vertices != self.triangle_vertices[source]
        }

        // Each row of quads turns 4 degrees more than the last, so no two rows are within a degree of each other.
        fn curved(cells: u32) -> Self {
            let mut grid = Grid::flat(cells);

            for position in &mut grid.positions {
                let angle = position.y * cells as f32 * 4f32.to_radians();
                *position = Vec3::new(position.x, angle.sin(), 1.0 - angle.cos());
            }

            grid.shade_flat();

            grid
        }

        // Each corner takes its face's normal, as flat shading gives.
        fn shade_flat(&mut self) {
            for (triangle, vertices) in self.triangle_vertices.iter().enumerate() {
                let [a, b, c] = vertices.map(|vertex| self.positions[vertex as usize]);
                let normal = (b - a).cross(c - a).normalised();

                for &corner in &self.triangle_loops[triangle] {
                    self.corner_normals[corner as usize] = normal;
                }
            }
        }

        // Curved both ways, so no two triangles anywhere are within a degree of each other.
        fn bowl(cells: u32) -> Self {
            let mut grid = Grid::flat(cells);

            for position in &mut grid.positions {
                position.z = (position.x - 0.5).powi(2) + 2.0 * (position.y - 0.5).powi(2);
            }

            grid
        }

        // If every output triangle is on one side of the given row, nothing merged across it.
        fn assert_split_at_row(&self, decimated: &Decimated, row: u32) {
            let side = self.side();

            for triangle in &decimated.triangle_vertices {
                let rows = triangle.map(|vertex| decimated.vertex_sources[vertex as usize] / side);
                assert!(rows.iter().all(|&other| other <= row) || rows.iter().all(|&other| other >= row));
            }
        }
    }

    fn area(positions: &[Vec3], decimated: &Decimated) -> f32 {
        decimated
            .triangle_vertices
            .iter()
            .map(|triangle| {
                let [a, b, c] = triangle.map(|vertex| positions[decimated.vertex_sources[vertex as usize] as usize]);

                (b - a).cross(c - a).length() * 0.5
            })
            .sum()
    }

    // Every edge is shared by at most two triangles, and two that share one wind against each other across it.
    fn assert_manifold(decimated: &Decimated) {
        let mut directed: Vec<(u32, u32)> = decimated
            .triangle_vertices
            .iter()
            .flat_map(|triangle| (0..3).map(|edge| (triangle[edge], triangle[(edge + 1) % 3])))
            .collect();
        directed.sort_unstable();

        let length = directed.len();
        directed.dedup();
        assert_eq!(directed.len(), length, "a directed edge is used twice");
    }

    #[test]
    fn a_flat_grid_merges_into_triangles_no_thinner_than_the_minimum_angle() {
        let grid = Grid::flat(16);
        let decimated = grid.decimate(1.0);

        assert!(decimated.triangle_vertices.len() < grid.triangle_vertices.len() / 8);
        assert!(grid.smallest_merged_angle(&decimated) >= MINIMUM_ANGLE_DEGREES - 1e-3);
        assert!((area(&grid.positions, &decimated) - 1.0).abs() < 1e-5);
        assert_manifold(&decimated);
    }

    #[test]
    fn every_merged_triangle_keeps_its_winding() {
        let grid = Grid::flat(6);
        let decimated = grid.decimate(1.0);

        for triangle in &decimated.triangle_vertices {
            let [a, b, c] = triangle.map(|vertex| grid.positions[decimated.vertex_sources[vertex as usize] as usize]);
            assert!((b - a).cross(c - a).dot(UP) > 0.0);
        }
    }

    #[test]
    fn each_corner_names_a_loop_of_its_own_vertex() {
        let grid = Grid::flat(5);
        let decimated = grid.decimate(1.0);

        for (triangle, vertices) in decimated.triangle_vertices.iter().enumerate() {
            for (corner, &vertex) in vertices.iter().enumerate() {
                let source = decimated.corner_sources[triangle * 3 + corner];
                let position = grid
                    .triangle_loops
                    .iter()
                    .flatten()
                    .position(|&corner_loop| corner_loop == source)
                    .unwrap();

                assert_eq!(
                    grid.triangle_vertices[position / 3][position % 3],
                    decimated.vertex_sources[vertex as usize]
                );
            }
        }
    }

    #[test]
    fn a_sharp_edge_through_the_middle_is_kept() {
        let mut grid = Grid::flat(6);
        let side = grid.side();
        let row = 3 * side;
        grid.sharp_edges = (0..side - 1).map(|column| [row + column, row + column + 1]).collect();

        let decimated = grid.decimate(1.0);

        assert!(decimated.vertex_sources.contains(&row) && decimated.vertex_sources.contains(&(row + side - 1)));
        assert_eq!(decimated.vertex_sources.len(), 6);
        grid.assert_split_at_row(&decimated, 3);
        assert!((area(&grid.positions, &decimated) - 1.0).abs() < 1e-5);
        assert_manifold(&decimated);
    }

    #[test]
    fn a_sharp_edge_that_ends_inside_a_region_keeps_its_vertices_and_edges() {
        let mut grid = Grid::flat(6);
        let row = 3 * grid.side();
        grid.sharp_edges = (1..3).map(|column| [row + column, row + column + 1]).collect();

        let decimated = grid.decimate(1.0);

        for column in 1..4 {
            assert!(decimated.vertex_sources.contains(&(row + column)));
        }

        // Neither a collapse nor a flip may remove a sharp edge, so both are still edges of some triangle.
        for [first, second] in &grid.sharp_edges {
            let kept = decimated.triangle_vertices.iter().any(|triangle| {
                let sources = triangle.map(|vertex| decimated.vertex_sources[vertex as usize]);

                sources.contains(first) && sources.contains(second)
            });

            assert!(kept);
        }

        assert_manifold(&decimated);
    }

    #[test]
    fn triangles_of_two_groups_never_merge() {
        let mut grid = Grid::flat(6);
        let half = grid.triangle_vertices.len() / 2;

        for group in &mut grid.triangle_groups[half..] {
            *group = 1;
        }

        let decimated = grid.decimate(1.0);
        let side = grid.side();

        grid.assert_split_at_row(&decimated, 3);

        for (index, &source) in decimated.triangle_sources.iter().enumerate() {
            let rows =
                decimated.triangle_vertices[index].map(|vertex| decimated.vertex_sources[vertex as usize] / side);
            assert_eq!(rows.iter().all(|&row| row <= 3), (source as usize) < half);
        }
    }

    #[test]
    fn a_fold_sharper_than_the_angle_splits_the_regions() {
        let mut grid = Grid::flat(10);
        let side = grid.side();

        // Rows above the middle rise at 30 degrees, so the grid folds along the middle row.
        for (index, position) in grid.positions.iter_mut().enumerate() {
            let row = index as u32 / side;

            if row > 5 {
                position.z = (position.y - 0.5) * 30f32.to_radians().tan();
            }
        }

        grid.shade_flat();

        let decimated = grid.decimate(5.0);

        // The four corners, and the two ends of the fold.
        assert_eq!(decimated.vertex_sources.len(), 6);
        grid.assert_split_at_row(&decimated, 5);
        assert_manifold(&decimated);
    }

    #[test]
    fn rows_of_a_single_curve_merge_without_crossing_between_rows() {
        let grid = Grid::curved(8);
        let decimated = grid.decimate(1.0);

        for row in 0..=8 {
            grid.assert_split_at_row(&decimated, row);
        }

        assert!(decimated.triangle_vertices.len() < grid.triangle_vertices.len());
        assert!(grid.smallest_merged_angle(&decimated) >= MINIMUM_ANGLE_DEGREES - 1e-3);
        assert_manifold(&decimated);
    }

    #[test]
    fn a_surface_curved_both_ways_is_left_alone() {
        let grid = Grid::bowl(8);
        let decimated = grid.decimate(1.0);

        assert_eq!(decimated.triangle_vertices, grid.triangle_vertices);
        assert_eq!(decimated.vertex_sources.len(), grid.positions.len());
    }

    #[test]
    fn a_bump_in_the_middle_is_kept_and_the_plane_around_it_merges() {
        let mut grid = Grid::flat(10);
        let side = grid.side();
        let peak = 5 * side + 5;
        grid.positions[peak as usize].z = 0.2;

        let decimated = grid.decimate(1.0);

        for vertex in [peak, peak - 1, peak + 1, peak - side, peak + side] {
            assert!(decimated.vertex_sources.contains(&vertex));
        }

        assert!(decimated.triangle_vertices.len() < grid.triangle_vertices.len() / 5);
        assert_manifold(&decimated);
    }

    #[test]
    fn an_unmerged_triangle_keeps_its_corners_exactly() {
        let mut grid = Grid::bowl(8);
        grid.corner_normals[4] = Vec3::new(0.6, 0.0, 0.8);

        let decimated = grid.decimate(1.0);

        assert_eq!(
            decimated.corner_sources,
            (0..grid.corner_normals.len() as u32).collect::<Vec<_>>()
        );
        assert_eq!(decimated.corner_normals, grid.corner_normals);
    }

    #[test]
    fn a_normal_blended_across_a_crease_keeps_its_triangles_as_they_were() {
        let mut grid = Grid::flat(6);
        let tilted = Vec3::new(0.0, -std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2);

        // The bottom row's corner normals lean 45 degrees, as smooth shading
        // gives a vertex where a flat face meets an unmarked right angle.
        grid.lean_bottom_row(tilted);

        let decimated = grid.decimate(1.0);
        let mut kept = 0;

        for triangle in 0..decimated.triangle_vertices.len() {
            let normals = &decimated.corner_normals[triangle * 3..triangle * 3 + 3];

            if grid.is_changed(&decimated, triangle) {
                assert!(normals.iter().all(|normal| normal.dot(UP) > 0.9999));
            } else if normals.iter().any(|normal| normal.dot(tilted) > 0.9999) {
                kept += 1;
            }
        }

        // The bottom row's 12 triangles.
        assert_eq!(kept, 12);
        assert!(decimated.triangle_vertices.len() < grid.triangle_vertices.len() / 2);
    }

    #[test]
    fn a_lean_within_half_the_angle_is_copied_onto_merged_triangles() {
        let mut grid = Grid::flat(6);
        let lean = Vec3::new(0.0, -0.3f32.to_radians().sin(), 0.3f32.to_radians().cos());
        grid.lean_bottom_row(lean);

        let decimated = grid.decimate(1.0);

        let copied = (0..decimated.triangle_vertices.len()).any(|triangle| {
            grid.is_changed(&decimated, triangle)
                && decimated.corner_normals[triangle * 3..triangle * 3 + 3]
                    .iter()
                    .any(|normal| normal.dot(lean) > 0.9999)
        });

        assert!(copied);
    }

    #[test]
    fn a_lean_beyond_half_the_angle_keeps_its_triangles_and_the_margin_around_them() {
        let mut grid = Grid::flat(8);
        let lean = Vec3::new(0.0, -1.5f32.to_radians().sin(), 1.5f32.to_radians().cos());
        grid.lean_bottom_row(lean);

        let decimated = decimate(&grid.mesh(), 1f32.to_radians(), 2);

        // The bottom row of quads holds the leaning corners, and the two rows above it are the margin.
        let margin = 3 * 8 * 2;
        let kept: Vec<u32> = (0..decimated.triangle_vertices.len())
            .filter(|&triangle| !grid.is_changed(&decimated, triangle))
            .map(|triangle| decimated.triangle_sources[triangle])
            .collect();

        assert!((0..margin).all(|triangle| kept.contains(&triangle)));
        assert!(decimated.triangle_vertices.len() < grid.triangle_vertices.len() / 2);

        for triangle in 0..decimated.triangle_vertices.len() {
            if grid.is_changed(&decimated, triangle) {
                let normals = &decimated.corner_normals[triangle * 3..triangle * 3 + 3];
                assert!(normals.iter().all(|normal| *normal == UP));
            }
        }
    }

    #[test]
    fn an_empty_mesh_gives_an_empty_result() {
        let decimated = decimate(
            &PlanarMesh {
                positions: &[],
                triangle_vertices: &[],
                triangle_loops: &[],
                corner_normals: &[],
                triangle_groups: &[],
                sharp_edges: &[],
            },
            0.1,
            0,
        );

        assert!(decimated.triangle_vertices.is_empty() && decimated.vertex_sources.is_empty());
    }
}
