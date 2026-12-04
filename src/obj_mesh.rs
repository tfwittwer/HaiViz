//! Wavefront OBJ meshes, with their MTL materials and textures.
//!
//! An OBJ is one mesh, read whole and drawn whole: there is no level of
//! detail to stream, so it is uploaded once and drawn with the 3D Tiles mesh
//! shader, which already does what it needs (texture or vertex colours,
//! lighting, the height band).
//!
//! What is read: `v` (with the `x y z r g b` vertex-colour extension), `vt`,
//! `vn`, `f` (any polygon, fanned into triangles; negative indices), `mtllib`
//! and `usemtl`; in the MTL, `Kd`, `map_Kd` and `illum`. Lines and points
//! (`l`, `p`), groups and smoothing groups are ignored. A face's corners are
//! (position, uv, normal) triples, which GPUs cannot index separately, so
//! every distinct triple becomes a vertex of its own.
//!
//! Placement. A file whose header carries `# origin X Y Z` — as every OBJ
//! `haires` writes does, with `world = vertex + origin` — is moved there, so
//! it lands on RD/NAP clouds. Anything else is taken to be in the clouds'
//! CRS as it stands. OBJ has no up axis of its own; it is read z-up, as
//! survey software writes it, not y-up as some modelling tools do.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use glam::{DVec3, Vec3};
use miniquad::*;
use rayon::prelude::*;

use crate::gltf_load::{self, CpuImage, CpuMesh, CpuPrimitive};
use crate::raw_miniquad::ZClip;
use crate::tiles3d::{self, ColourSource, GpuTile, Lighting};

/// Which of an OBJ's two colourings is shown, when it has both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjColour {
    /// The texture where a material has one, vertex colours elsewhere.
    Texture,
    VertexColours,
}

/// An OBJ read from disk, before the viewer origin is known. Positions are
/// relative to `anchor`, small enough for `f32` wherever the mesh sits.
pub struct ObjDesc {
    pub path: PathBuf,
    anchor: DVec3,
    world_lo: DVec3,
    world_hi: DVec3,
    mesh: CpuMesh,
    /// The `# origin` the file's vertices are offset by.
    pub origin: Option<DVec3>,
    pub has_vertex_colours: bool,
}

impl ObjDesc {
    pub fn world_bounds(&self) -> (DVec3, DVec3) {
        (self.world_lo, self.world_hi)
    }
}

#[derive(Clone)]
struct Material {
    /// Diffuse colour; drawn only where there is no texture.
    kd: [f32; 3],
    map_kd: Option<PathBuf>,
    illum: Option<u32>,
}

impl Default for Material {
    fn default() -> Self {
        Material { kd: [1.0; 3], map_kd: None, illum: None }
    }
}

/// The faces drawn with one material: a corner is (position, uv, normal),
/// the last two `u32::MAX` when absent; every three are a triangle.
struct Group {
    material: Option<String>,
    corners: Vec<[u32; 3]>,
}

const NONE: u32 = u32::MAX;

fn floats<'a>(it: impl Iterator<Item = &'a str>) -> Result<Vec<f64>, String> {
    it.map(|t| t.parse::<f64>().map_err(|_| format!("not a number: {t:?}"))).collect()
}

/// An OBJ index (1-based, or negative counting back from the last one
/// defined so far) as 0-based.
fn resolve(tok: &str, defined: usize) -> Result<u32, String> {
    let i: i64 = tok.parse().map_err(|_| format!("bad index {tok:?}"))?;
    let r = match i {
        0 => return Err("index 0".into()),
        i if i > 0 => i - 1,
        i => defined as i64 + i,
    };
    if r < 0 || r >= u32::MAX as i64 {
        return Err(format!("index {i} out of range"));
    }
    Ok(r as u32)
}

/// One face corner: `v`, `v/vt`, `v/vt/vn` or `v//vn`.
fn corner(tok: &str, nv: usize, nt: usize, nn: usize) -> Result<[u32; 3], String> {
    let mut parts = tok.split('/');
    let v = resolve(parts.next().unwrap_or(""), nv)?;
    let t = match parts.next() {
        Some(s) if !s.is_empty() => resolve(s, nt)?,
        _ => NONE,
    };
    let n = match parts.next() {
        Some(s) if !s.is_empty() => resolve(s, nn)?,
        _ => NONE,
    };
    Ok([v, t, n])
}

/// The texture file an MTL `map_Kd` names, past any options. File names may
/// hold spaces, so the rest of the line is the name.
fn map_file<'a>(mut toks: impl Iterator<Item = &'a str>) -> Option<String> {
    let mut rest = Vec::new();
    while let Some(t) = toks.next() {
        if !rest.is_empty() || !t.starts_with('-') || t.parse::<f64>().is_ok() {
            rest.push(t);
            continue;
        }
        // An option and its arguments: -o / -s / -t take up to three
        // numbers, -mm two, every other one a single value.
        let n = match t {
            "-o" | "-s" | "-t" => 3,
            "-mm" => 2,
            _ => 1,
        };
        let mut taken = 0;
        while taken < n {
            let Some(a) = toks.next() else { break };
            taken += 1;
            if n == 3 && a.parse::<f64>().is_err() {
                // Fewer numbers than allowed: this is the file name.
                rest.push(a);
                break;
            }
        }
    }
    (!rest.is_empty()).then(|| rest.join(" "))
}

/// A texture path as written, as far as it can be found: relative to the
/// MTL, with Windows separators, or just its file name beside the MTL.
fn find_texture(dir: &Path, name: &str) -> PathBuf {
    let direct = dir.join(name);
    if direct.is_file() {
        return direct;
    }
    let unix = dir.join(name.replace('\\', "/"));
    if unix.is_file() {
        return unix;
    }
    match Path::new(&name.replace('\\', "/")).file_name() {
        Some(f) if dir.join(f).is_file() => dir.join(f),
        _ => direct,
    }
}

fn read_mtl(path: &Path, into: &mut HashMap<String, Material>) -> Result<(), String> {
    let text = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = String::from_utf8_lossy(&text);
    let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut current: Option<(String, Material)> = None;
    for line in text.lines() {
        let mut toks = line.split_ascii_whitespace();
        let Some(key) = toks.next() else { continue };
        if key == "newmtl" {
            if let Some((n, m)) = current.take() {
                into.insert(n, m);
            }
            current = Some((toks.collect::<Vec<_>>().join(" "), Material::default()));
            continue;
        }
        let Some((_, m)) = current.as_mut() else { continue };
        match key {
            "Kd" => {
                if let Ok(v) = floats(toks)
                    && v.len() >= 3
                {
                    m.kd = [v[0] as f32, v[1] as f32, v[2] as f32];
                }
            }
            "map_Kd" => m.map_kd = map_file(toks).map(|f| find_texture(&dir, &f)),
            "illum" => m.illum = toks.next().and_then(|t| t.parse().ok()),
            _ => {}
        }
    }
    if let Some((n, m)) = current.take() {
        into.insert(n, m);
    }
    Ok(())
}

fn decode_texture(path: &Path) -> Result<CpuImage, String> {
    let mut reader = image::ImageReader::open(path)
        .and_then(|r| r.with_guessed_format())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    // A 16k atlas is over the decoder's default allocation limit.
    reader.no_limits();
    let img = reader.decode().map_err(|e| format!("{}: {e}", path.display()))?.into_rgba8();
    let (width, height) = img.dimensions();
    let rgba = img.into_raw();
    let mips = gltf_load::box_mips(width, height, &rgba);
    Ok(CpuImage { width, height, rgba, repeat: false, mips })
}

/// Read an OBJ, its MTL and its textures. Blocking: a 400 k-triangle mesh
/// with 24 4096² JPEG pages takes a second or two, mostly in the JPEGs,
/// which decode in parallel.
pub fn read_obj(path: &Path) -> Result<ObjDesc, String> {
    let t0 = std::time::Instant::now();
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();

    let mut origin: Option<DVec3> = None;
    let mut pos: Vec<DVec3> = Vec::new();
    let mut col: Vec<[u8; 4]> = Vec::new();
    let mut any_colour = false;
    let mut uv: Vec<[f32; 2]> = Vec::new();
    let mut nrm: Vec<[f32; 3]> = Vec::new();
    let mut groups: Vec<Group> = vec![Group { material: None, corners: Vec::new() }];
    let mut group_of: HashMap<Option<String>, usize> = HashMap::from([(None, 0)]);
    let mut current = 0usize;
    let mut materials: HashMap<String, Material> = HashMap::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut skipped_lines = 0usize;
    let mut poly: Vec<[u32; 3]> = Vec::new();

    for (ln, raw) in bytes.split(|&b| b == b'\n').enumerate() {
        let line = String::from_utf8_lossy(raw);
        let mut toks = line.split_ascii_whitespace();
        let Some(key) = toks.next() else { continue };
        let at = |e: String| format!("{}:{}: {e}", path.display(), ln + 1);
        match key {
            "v" => {
                let v = floats(toks).map_err(at)?;
                if v.len() < 3 {
                    return Err(at("a vertex needs three coordinates".into()));
                }
                pos.push(DVec3::new(v[0], v[1], v[2]));
                // `x y z r g b`, the common extension; `x y z w` is a weight.
                col.push(if v.len() >= 6 {
                    any_colour = true;
                    let scale = if v[3..6].iter().any(|&c| c > 1.0) { 1.0 } else { 255.0 };
                    let q = |c: f64| (c * scale).round().clamp(0.0, 255.0) as u8;
                    [q(v[3]), q(v[4]), q(v[5]), 255]
                } else {
                    [255; 4]
                });
            }
            "vt" => {
                let v = floats(toks).map_err(at)?;
                // OBJ's v runs up from the image's bottom row; the texture is
                // uploaded top row first.
                uv.push([*v.first().unwrap_or(&0.0) as f32, 1.0 - *v.get(1).unwrap_or(&0.0) as f32]);
            }
            "vn" => {
                let v = floats(toks).map_err(at)?;
                if v.len() < 3 {
                    return Err(at("a normal needs three components".into()));
                }
                let n = Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32).normalize_or_zero();
                nrm.push(n.to_array());
            }
            "f" => {
                poly.clear();
                for t in toks {
                    poly.push(corner(t, pos.len(), uv.len(), nrm.len()).map_err(at)?);
                }
                if poly.len() < 3 {
                    return Err(at("a face needs three corners".into()));
                }
                let g = &mut groups[current].corners;
                for k in 1..poly.len() - 1 {
                    g.extend_from_slice(&[poly[0], poly[k], poly[k + 1]]);
                }
            }
            "usemtl" => {
                let name = Some(toks.collect::<Vec<_>>().join(" "));
                current = *group_of.entry(name.clone()).or_insert_with(|| {
                    groups.push(Group { material: name, corners: Vec::new() });
                    groups.len() - 1
                });
            }
            "mtllib" => {
                // Usually one file; names with spaces are rare enough that
                // the whole rest of the line is tried first.
                let rest = toks.collect::<Vec<_>>();
                let whole = dir.join(rest.join(" "));
                let files = if whole.is_file() { vec![whole] } else { rest.iter().map(|f| dir.join(f)).collect() };
                for f in files {
                    if let Err(e) = read_mtl(&f, &mut materials) {
                        warnings.push(format!("material library {e}"));
                    }
                }
            }
            "#" | "o" | "g" | "s" => {
                if key == "#" && origin.is_none() && toks.next() == Some("origin") {
                    let v: Vec<f64> = toks.take(3).map_while(|t| t.parse().ok()).collect();
                    if v.len() == 3 {
                        origin = Some(DVec3::new(v[0], v[1], v[2]));
                    }
                }
            }
            k if k.starts_with('#') => {}
            _ => skipped_lines += 1,
        }
    }
    if pos.is_empty() {
        return Err(format!("{}: no vertices", path.display()));
    }
    if skipped_lines > 0 {
        warnings.push(format!("{skipped_lines} lines not read (lines, points, curves or unknown keywords)"));
    }
    let parsed = t0.elapsed();

    // Bounds over every vertex, in the file's coordinates.
    let (lo, hi) = pos.iter().fold((DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)), |(a, b), p| (a.min(*p), b.max(*p)));
    let local = |p: DVec3| -> [f32; 3] { (p - lo).as_vec3().to_array() };

    // Normals for corners that have none: area-weighted, per position, so a
    // texture seam (where one position becomes several vertices) stays smooth.
    let needs_normals = groups.iter().any(|g| g.corners.iter().any(|c| c[2] == NONE || c[2] as usize >= nrm.len()));
    let smooth: Vec<[f32; 3]> = if needs_normals {
        let mut acc = vec![Vec3::ZERO; pos.len()];
        for g in &groups {
            for t in g.corners.chunks_exact(3) {
                let [a, b, c] = [t[0][0], t[1][0], t[2][0]].map(|i| i as usize);
                if a >= pos.len() || b >= pos.len() || c >= pos.len() {
                    continue;
                }
                let n = (pos[b] - pos[a]).cross(pos[c] - pos[a]).as_vec3();
                for i in [a, b, c] {
                    acc[i] += n;
                }
            }
        }
        acc.into_iter().map(|n| n.normalize_or_zero().to_array()).collect()
    } else {
        Vec::new()
    };

    // The textures the drawn materials use, each decoded once.
    let mut tex_paths: Vec<PathBuf> = Vec::new();
    let mut tex_of: HashMap<PathBuf, usize> = HashMap::new();
    let mut missing: Vec<String> = Vec::new();
    for g in groups.iter().filter(|g| !g.corners.is_empty()) {
        if let Some(name) = &g.material
            && !materials.contains_key(name)
        {
            missing.push(name.clone());
        }
        if let Some(p) = g.material.as_ref().and_then(|n| materials.get(n)).and_then(|m| m.map_kd.as_ref())
            && !tex_of.contains_key(p)
        {
            tex_of.insert(p.clone(), tex_paths.len());
            tex_paths.push(p.clone());
        }
    }
    if !missing.is_empty() {
        warnings.push(format!("{} materials not in the MTL, drawn plain: {}", missing.len(), missing.join(", ")));
    }
    let t1 = std::time::Instant::now();
    let decoded: Vec<Result<CpuImage, String>> = tex_paths.par_iter().map(|p| decode_texture(p)).collect();
    let decode_time = t1.elapsed();
    // Indices into `images` for the ones that decoded.
    let mut images: Vec<CpuImage> = Vec::new();
    let mut image_of: Vec<Option<usize>> = Vec::with_capacity(decoded.len());
    for d in decoded {
        match d {
            Ok(img) => {
                image_of.push(Some(images.len()));
                images.push(img);
            }
            Err(e) => {
                warnings.push(format!("texture not drawn: {e}"));
                image_of.push(None);
            }
        }
    }

    let mut primitives = Vec::new();
    let mut bad_corners = 0usize;
    for g in &groups {
        if g.corners.is_empty() {
            continue;
        }
        let mat = g.material.as_ref().and_then(|n| materials.get(n)).cloned().unwrap_or_default();
        let texture = mat.map_kd.as_ref().and_then(|p| image_of[tex_of[p]]);
        let mut p = CpuPrimitive {
            positions: Vec::new(),
            normals: Vec::new(),
            colors: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::with_capacity(g.corners.len()),
            base_color: if texture.is_some() { [1.0; 4] } else { [mat.kd[0], mat.kd[1], mat.kd[2], 1.0] },
            texture,
            // Texture and vertex colours carry baked light, as
            // photogrammetry's do; a plain mesh is lit to show its shape.
            unlit: texture.is_some() || any_colour || mat.illum == Some(0),
            has_normals: true,
            alpha_cutoff: None,
        };
        let mut vertex_of: HashMap<[u32; 3], u32> = HashMap::with_capacity(g.corners.len() / 2);
        let mut outside_unit = false;
        for tri in g.corners.chunks_exact(3) {
            if tri.iter().any(|c| c[0] as usize >= pos.len()) {
                bad_corners += 1;
                continue;
            }
            for &c in tri {
                let next = p.positions.len() as u32;
                let i = *vertex_of.entry(c).or_insert_with(|| {
                    let [v, t, n] = c.map(|i| i as usize);
                    p.positions.push(local(pos[v]));
                    p.colors.push(col[v]);
                    let st = uv.get(t).copied().unwrap_or([0.0, 0.0]);
                    outside_unit |= st.iter().any(|&x| !(-1e-4..=1.0001).contains(&x));
                    p.uvs.push(st);
                    p.normals.push(nrm.get(n).copied().unwrap_or_else(|| smooth[v]));
                    next
                });
                p.indices.push(i);
            }
        }
        if let Some(t) = texture {
            // MTL's default is to repeat; an atlas in [0, 1] is clamped so
            // its edges do not bleed into each other.
            images[t].repeat |= outside_unit;
        }
        if !p.indices.is_empty() {
            primitives.push(p);
        }
    }
    if bad_corners > 0 {
        warnings.push(format!("{bad_corners} faces refer to vertices that do not exist"));
    }
    let shift = origin.unwrap_or(DVec3::ZERO);
    let mesh = CpuMesh { primitives, points: Vec::new(), splats: Vec::new(), images, warnings };
    ::log::info!(
        "OBJ {}: {} vertices, {} triangles in {} materials, {} textures{}; parsed in {:.2} s, textures decoded in {:.2} s",
        path.display(),
        pos.len(),
        mesh.triangle_count(),
        mesh.primitives.len(),
        mesh.images.len(),
        match origin {
            Some(o) => format!(", origin {} {} {}", o.x, o.y, o.z),
            None => String::new(),
        },
        parsed.as_secs_f64(),
        decode_time.as_secs_f64()
    );
    for w in &mesh.warnings {
        ::log::warn!("{}: {w}", path.display());
    }
    Ok(ObjDesc {
        path: path.to_path_buf(),
        anchor: lo + shift,
        world_lo: lo + shift,
        world_hi: hi + shift,
        mesh,
        origin,
        has_vertex_colours: any_colour,
    })
}

/// An OBJ on the GPU.
pub struct ObjMesh {
    pub path: PathBuf,
    pub visible: bool,
    pub colour: ObjColour,
    pub origin: Option<DVec3>,
    pub has_vertex_colours: bool,
    pub has_texture: bool,
    pub triangles: usize,
    pub textures: usize,
    pub gpu_bytes: usize,
    pub warnings: Vec<String>,
    world_lo: DVec3,
    world_hi: DVec3,
    tile: GpuTile,
    pipeline: Pipeline,
    white: TextureId,
}

impl ObjMesh {
    pub fn attach(ctx: &mut dyn RenderingBackend, desc: ObjDesc, origin: [f64; 3]) -> ObjMesh {
        let ObjDesc { path, anchor, world_lo, world_hi, mut mesh, origin: file_origin, has_vertex_colours } = desc;
        // Into viewer space: the sum in f64, so a mesh far from the viewer
        // origin is moved without losing its millimetres.
        let d = anchor - DVec3::from(origin);
        for p in &mut mesh.primitives {
            for v in &mut p.positions {
                *v = [(v[0] as f64 + d.x) as f32, (v[1] as f64 + d.y) as f32, (v[2] as f64 + d.z) as f32];
            }
        }
        let warnings = std::mem::take(&mut mesh.warnings);
        let has_texture = mesh.primitives.iter().any(|p| p.texture.is_some());
        let textures = mesh.images.len();
        let white = ctx.new_texture_from_rgba8(1, 1, &[255, 255, 255, 255]);
        let t = std::time::Instant::now();
        let tile = GpuTile::upload(ctx, mesh, white);
        ::log::info!("OBJ {}: {:.0} MB uploaded in {:.2} s", path.display(), tile.bytes as f64 / (1 << 20) as f64, t.elapsed().as_secs_f64());
        ObjMesh {
            path,
            visible: true,
            colour: ObjColour::Texture,
            origin: file_origin,
            has_vertex_colours,
            has_texture,
            triangles: tile.triangles,
            textures,
            gpu_bytes: tile.bytes,
            warnings,
            world_lo,
            world_hi,
            tile,
            pipeline: tiles3d::mesh_pipeline(ctx),
            white,
        }
    }

    pub fn name(&self) -> String {
        // `mesh.obj` says little; its folder says which mesh it is.
        let file = self.path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        match self.path.parent().and_then(|p| p.file_name()) {
            Some(dir) => format!("{}/{}", dir.to_string_lossy(), file),
            None => file,
        }
    }

    pub fn world_bounds(&self) -> (DVec3, DVec3) {
        (self.world_lo, self.world_hi)
    }

    pub fn draw(&self, ctx: &mut dyn RenderingBackend, view_proj: &glam::Mat4, light_dir: Vec3, lighting: Lighting, z_clip: ZClip) {
        if !self.visible {
            return;
        }
        let source = match self.colour {
            ObjColour::Texture => ColourSource::Texture,
            ObjColour::VertexColours => ColourSource::Vertex,
        };
        ctx.apply_pipeline(&self.pipeline);
        tiles3d::draw_prims(ctx, &self.tile.prims, view_proj, light_dir, lighting, z_clip, source);
    }

    /// Point Info: how far along the viewer-space ray `o + t d` it first
    /// meets the mesh, inside the height band.
    pub fn pick(&self, o: Vec3, d: Vec3, z_clip: ZClip) -> Option<f32> {
        if !self.visible {
            return None;
        }
        self.tile.pick.iter().filter_map(|m| m.ray(o, d, z_clip)).min_by(f32::total_cmp)
    }

    pub fn unload(self, ctx: &mut dyn RenderingBackend) {
        self.tile.free(ctx);
        ctx.delete_texture(self.white);
        ctx.delete_pipeline(self.pipeline);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("haiviz-obj-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn origin_header_places_the_mesh_and_quads_are_fanned() {
        let d = scratch("origin");
        let p = d.join("m.obj");
        std::fs::write(
            &p,
            "# haires dmesh: test\n# origin 115594 489733 0 (world = vertex + origin)\n\
             v 0 0 1 1 0 0\nv 2 0 1 0 1 0\nv 2 3 1 0 0 1\nv 0 3 2 1 1 1\n\
             f 1 2 3 4\n",
        )
        .unwrap();
        let o = read_obj(&p).unwrap();
        assert_eq!(o.origin, Some(DVec3::new(115594.0, 489733.0, 0.0)));
        let (lo, hi) = o.world_bounds();
        assert_eq!(lo, DVec3::new(115594.0, 489733.0, 1.0));
        assert_eq!(hi, DVec3::new(115596.0, 489736.0, 2.0));
        assert!(o.has_vertex_colours);
        let prim = &o.mesh.primitives[0];
        assert_eq!(prim.indices, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(prim.colors[1], [0, 255, 0, 255]);
        // Relative to the box's low corner, not the file's zero.
        assert_eq!(prim.positions[3], [0.0, 3.0, 1.0]);
        // Vertex colours are baked light: drawn unlit as material.
        assert!(prim.unlit);
        // Computed normals: unit length, and up-ish for a quad that is
        // flat but for one raised corner.
        let n = Vec3::from(prim.normals[0]);
        assert!((n.length() - 1.0).abs() < 1e-5 && n.z.abs() > 0.9, "{n}");
        assert_eq!(prim.normals[1], [0.0, 0.0, 1.0]);
    }

    #[test]
    fn corners_split_where_uvs_differ_and_negative_indices_count_back() {
        let d = scratch("uv");
        let p = d.join("m.obj");
        std::fs::write(
            &p,
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n\
             vt 0 0\nvt 1 0\nvt 0 1\nvt 0.5 0.25\n\
             vn 0 0 1\n\
             f 1/1/1 2/2/1 3/3/1\n\
             f -2/-1 -3/2 -1/2\n\
             f 2//1 4//1 3//1\n",
        )
        .unwrap();
        let o = read_obj(&p).unwrap();
        assert!(o.origin.is_none());
        let prim = &o.mesh.primitives[0];
        assert_eq!(prim.indices.len(), 9);
        // (2, vt 2, vn 1) and (2, vt 2, none) are different corners.
        assert_eq!(prim.positions.len(), 9);
        // v flipped for a top-row-first texture.
        assert_eq!(prim.uvs[0], [0.0, 1.0]);
        assert_eq!(prim.uvs[3], [0.5, 0.75]);
        assert_eq!(prim.positions[3], [0.0, 1.0, 0.0]);
        assert!(!o.has_vertex_colours);
        // Nothing baked in: lit as material.
        assert!(!prim.unlit);
    }

    #[test]
    fn materials_group_faces_and_a_missing_texture_is_a_warning() {
        let d = scratch("mtl");
        std::fs::write(
            d.join("m.mtl"),
            "newmtl red\nKd 1 0 0\nillum 1\n\nnewmtl photo\nKd 0.8 0.8 0.8\nmap_Kd -s 1 1 1 tex dir\\page 0.jpg\n",
        )
        .unwrap();
        let p = d.join("m.obj");
        std::fs::write(
            &p,
            "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\n\
             usemtl red\nf 1 2 3\nusemtl photo\nf 1 3 2\nusemtl red\nf 3 2 1\nusemtl nowhere\nf 2 1 3\n",
        )
        .unwrap();
        let o = read_obj(&p).unwrap();
        let prims = &o.mesh.primitives;
        assert_eq!(prims.len(), 3);
        assert_eq!(prims[0].indices.len(), 6);
        assert_eq!(prims[0].base_color, [1.0, 0.0, 0.0, 1.0]);
        // No texture to draw: the photo material falls back to its Kd.
        assert!(prims[1].texture.is_none());
        assert_eq!(prims[1].base_color, [0.8, 0.8, 0.8, 1.0]);
        let w = o.mesh.warnings.join("\n");
        assert!(w.contains("nowhere"), "{w}");
        assert!(w.contains("page 0.jpg"), "{w}");
    }

    #[test]
    fn map_kd_options_are_skipped() {
        let f = |s: &str| map_file(s.split_ascii_whitespace());
        assert_eq!(f("mesh_00.jpg").as_deref(), Some("mesh_00.jpg"));
        assert_eq!(f("-clamp on -o 0.5 0.5 a b.png").as_deref(), Some("a b.png"));
        assert_eq!(f("-s 2 x.png").as_deref(), Some("x.png"));
        assert_eq!(f("-mm 0 1 -bm 0.5 y.jpg").as_deref(), Some("y.jpg"));
    }

    #[test]
    fn a_texture_beside_the_mtl_is_decoded() {
        let d = scratch("tex");
        image::RgbaImage::from_pixel(4, 2, image::Rgba([10, 20, 30, 255])).save(d.join("t.png")).unwrap();
        std::fs::write(d.join("m.mtl"), "newmtl a\nmap_Kd t.png\n").unwrap();
        let p = d.join("m.obj");
        std::fs::write(&p, "mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 2 0\nvt 0 1\nusemtl a\nf 1/1 2/2 3/3\n").unwrap();
        let o = read_obj(&p).unwrap();
        assert_eq!(o.mesh.images.len(), 1);
        assert_eq!((o.mesh.images[0].width, o.mesh.images[0].height), (4, 2));
        // A u of 2 asks for repeat.
        assert!(o.mesh.images[0].repeat);
        assert_eq!(o.mesh.primitives[0].texture, Some(0));
        assert!(o.mesh.primitives[0].unlit);
    }

    /// Against a real OBJ: `HAIVIZ_OBJ=/path/mesh.obj cargo test --release
    /// real_obj -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn real_obj_reads() {
        let Ok(p) = std::env::var("HAIVIZ_OBJ") else { return };
        let t = std::time::Instant::now();
        let o = read_obj(Path::new(&p)).unwrap();
        println!(
            "{} triangles, {} primitives, {} images, origin {:?}, bounds {:?}, warnings {:?}, in {:?}",
            o.mesh.triangle_count(),
            o.mesh.primitives.len(),
            o.mesh.images.len(),
            o.origin,
            o.world_bounds(),
            o.mesh.warnings,
            t.elapsed()
        );
        assert!(o.mesh.warnings.is_empty());
    }
}
