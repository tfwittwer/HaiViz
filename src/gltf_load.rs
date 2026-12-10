//! Decoding 3D Tiles content into triangle meshes and points, CPU side.
//!
//! Content is glTF 2.0 — binary (GLB) or JSON — as 3D Tiles 1.1 has it, or
//! one of the 1.0 formats tilesets in the wild still carry: `b3dm` (a GLB
//! behind a feature table that may hold `RTC_CENTER`), `pnts` (a point cloud
//! in a feature table) and `cmpt` (several tiles back to back). Points come
//! from `pnts` and from glTF `POINTS` primitives, 1.1's way of storing them.
//! Gaussian splats come from `KHR_gaussian_splatting` primitives, plain or
//! SPZ-compressed. Instanced (`i3dm`) content is refused with a reason rather
//! than drawn wrong.
//!
//! Everything a worker thread can do happens here: the vertices leave in
//! viewer space (world minus the session's viewer origin) as `f32`, already
//! through the whole transform chain, and textures leave decoded to RGBA8, so
//! all the main thread has left is the upload.
//!
//! The decoder is hand-rolled rather than the `gltf` crate: that crate
//! refuses a file whose `extensionsRequired` it does not know, which is most
//! tilesets (`KHR_mesh_quantization`, `CESIUM_RTC`, metadata extensions), and
//! reading accessors generically — any component type, normalised or not,
//! strided, sparse — is what makes quantised meshes work for free.

use std::path::{Path, PathBuf};

use glam::{DMat3, DMat4, DQuat, DVec3, Mat3, Quat, Vec3};
use serde_json::Value;

use crate::splats::{self, SplatSet, SplatTexels};

/// The fixed rotation 3D Tiles puts between glTF's y-up and the tileset's
/// z-up: glTF (x, y, z) lands at (x, −z, y).
pub const Y_UP_TO_Z_UP: DMat4 = DMat4::from_cols_array(&[
    1.0, 0.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, -1.0, 0.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
]);

pub struct CpuImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    /// Whether the sampler asks for repeat rather than clamp. Photogrammetry
    /// atlases clamp; a tiled façade texture repeats.
    pub repeat: bool,
    /// Mip levels 1, 2, … down to 1×1, made on the decoding thread; empty to
    /// have the GPU make them. NVIDIA's `glGenerateMipmap` takes 100–250 ms
    /// for a 4096² texture, all of it on the main thread.
    pub mips: Vec<Vec<u8>>,
}

/// The mip chain below an RGBA8 image, by 2×2 box filter, as
/// `glGenerateMipmap` makes it; an odd last row or column is folded into its
/// neighbour.
pub fn box_mips(width: u32, height: u32, rgba: &[u8]) -> Vec<Vec<u8>> {
    use rayon::prelude::*;
    let mut out: Vec<Vec<u8>> = Vec::new();
    let (mut w, mut h) = (width as usize, height as usize);
    while w > 1 || h > 1 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let prev: &[u8] = out.last().map(Vec::as_slice).unwrap_or(rgba);
        let mut next = vec![0u8; nw * nh * 4];
        next.par_chunks_mut(nw * 4).enumerate().for_each(|(y, row)| {
            let (y0, y1) = ((2 * y).min(h - 1), (2 * y + 1).min(h - 1));
            for x in 0..nw {
                let (x0, x1) = ((2 * x).min(w - 1), (2 * x + 1).min(w - 1));
                for c in 0..4 {
                    let at = |yy: usize, xx: usize| prev[(yy * w + xx) * 4 + c] as u32;
                    row[x * 4 + c] = ((at(y0, x0) + at(y0, x1) + at(y1, x0) + at(y1, x1) + 2) / 4) as u8;
                }
            }
        });
        out.push(next);
        (w, h) = (nw, nh);
    }
    out
}

pub struct CpuPrimitive {
    /// Viewer space.
    pub positions: Vec<[f32; 3]>,
    /// World space, unit length. Zero-filled when the primitive has none.
    pub normals: Vec<[f32; 3]>,
    /// sRGB. The material's factor is kept separately, in `base_color`.
    pub colors: Vec<[u8; 4]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    /// sRGB-encoded base colour factor, alpha linear.
    pub base_color: [f32; 4],
    /// Index into [`CpuMesh::images`].
    pub texture: Option<usize>,
    pub unlit: bool,
    pub has_normals: bool,
    /// `alphaMode: MASK` cut-off; `None` draws opaque.
    pub alpha_cutoff: Option<f32>,
}

/// A point cloud: one point per entry, drawn as haiviz draws its own points.
pub struct CpuPoints {
    /// Viewer space.
    pub positions: Vec<[f32; 3]>,
    /// sRGB; alpha is not drawn.
    pub colors: Vec<[u8; 4]>,
}

/// One tile's content. A tile may hold triangles, points, or — inside a
/// `cmpt` — both.
#[derive(Default)]
pub struct CpuMesh {
    pub primitives: Vec<CpuPrimitive>,
    pub points: Vec<CpuPoints>,
    /// Gaussian splats, viewer space, packed for the splat shader.
    pub splats: Vec<SplatTexels>,
    pub images: Vec<CpuImage>,
    /// Things that were dropped rather than drawn wrong — an undecodable
    /// texture, a line primitive. The tile still shows.
    pub warnings: Vec<String>,
}

impl CpuMesh {
    pub fn triangle_count(&self) -> usize {
        self.primitives.iter().map(|p| p.indices.len() / 3).sum()
    }

    pub fn point_count(&self) -> usize {
        self.points.iter().map(|p| p.positions.len()).sum()
    }

    pub fn splat_count(&self) -> usize {
        self.splats.iter().map(SplatTexels::len).sum()
    }

    /// Merge another tile's content in, keeping texture indices pointing at
    /// the right images.
    pub fn append(&mut self, mut other: CpuMesh) {
        let base = self.images.len();
        for p in &mut other.primitives {
            if let Some(t) = p.texture.as_mut() {
                *t += base;
            }
        }
        self.images.append(&mut other.images);
        self.primitives.append(&mut other.primitives);
        self.points.append(&mut other.points);
        self.splats.append(&mut other.splats);
        self.warnings.append(&mut other.warnings);
    }
}

/// glTF colours are linear light; the framebuffer is not. Applied once, on the
/// CPU, so the shader can multiply plain sRGB values.
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

/// Read one content file and turn it into meshes in viewer space.
///
/// `tile_to_world` is the tile's accumulated transform (including any ENU
/// frame the tileset was put in); `origin` the session's viewer origin.
pub fn load_content(path: &Path, tile_to_world: &DMat4, origin: [f64; 3]) -> Result<CpuMesh, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let base_dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
    decode_content(&bytes, &base_dir, tile_to_world, origin)
}

/// As [`load_content`], from bytes already read. `base_dir` resolves external
/// buffers and images of a JSON glTF.
pub fn decode_content(bytes: &[u8], base_dir: &Path, tile_to_world: &DMat4, origin: [f64; 3]) -> Result<CpuMesh, String> {
    if bytes.len() < 4 {
        return Err("content is empty".into());
    }
    match &bytes[0..4] {
        b"glTF" => decode_glb(bytes, base_dir, tile_to_world, DVec3::ZERO, origin),
        b"b3dm" => decode_b3dm(bytes, base_dir, tile_to_world, origin),
        b"cmpt" => decode_cmpt(bytes, base_dir, tile_to_world, origin),
        b"i3dm" => Err("instanced content (i3dm) is not supported".into()),
        b"pnts" => decode_pnts(bytes, tile_to_world, origin),
        _ => {
            let first = bytes.iter().find(|b| !b.is_ascii_whitespace()).copied();
            if first == Some(b'{') {
                let json: Value = serde_json::from_slice(bytes).map_err(|e| format!("glTF JSON: {e}"))?;
                Gltf::new(json, None, base_dir)?.to_mesh(tile_to_world, DVec3::ZERO, origin)
            } else {
                Err(format!("unknown content type (magic {:?})", String::from_utf8_lossy(&bytes[0..4])))
            }
        }
    }
}

fn u32_at(b: &[u8], o: usize) -> Result<u32, String> {
    b.get(o..o + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| "truncated header".to_string())
}

fn decode_glb(bytes: &[u8], base_dir: &Path, tile_to_world: &DMat4, rtc: DVec3, origin: [f64; 3]) -> Result<CpuMesh, String> {
    let version = u32_at(bytes, 4)?;
    if version != 2 {
        return Err(format!("glTF {version} is not supported, only 2.0"));
    }
    let total = (u32_at(bytes, 8)? as usize).min(bytes.len());
    let mut json: Option<Value> = None;
    let mut bin: Option<&[u8]> = None;
    let mut off = 12;
    while off + 8 <= total {
        let len = u32_at(bytes, off)? as usize;
        let kind = u32_at(bytes, off + 4)?;
        let data = bytes.get(off + 8..off + 8 + len).ok_or("GLB chunk runs past the end of the file")?;
        match kind {
            0x4E4F534A => json = Some(serde_json::from_slice(data).map_err(|e| format!("GLB JSON: {e}"))?),
            0x004E4942 => bin = Some(data),
            _ => {}
        }
        off += 8 + len;
    }
    let json = json.ok_or("GLB has no JSON chunk")?;
    Gltf::new(json, bin, base_dir)?.to_mesh(tile_to_world, rtc, origin)
}

fn decode_b3dm(bytes: &[u8], base_dir: &Path, tile_to_world: &DMat4, origin: [f64; 3]) -> Result<CpuMesh, String> {
    let ft_json = u32_at(bytes, 12)? as usize;
    let ft_bin = u32_at(bytes, 16)? as usize;
    let bt_json = u32_at(bytes, 20)? as usize;
    let bt_bin = u32_at(bytes, 24)? as usize;
    // The two legacy headers put batchLength where the table lengths are now.
    // Their tell is a "length" that is really the first bytes of JSON.
    if bt_json >= 570_425_344 || bt_bin >= 570_425_344 {
        return Err("legacy b3dm header is not supported".into());
    }
    let mut rtc = DVec3::ZERO;
    if ft_json > 0
        && let Some(s) = bytes.get(28..28 + ft_json)
        && let Ok(ft) = serde_json::from_slice::<Value>(s)
        && let Some(c) = ft.get("RTC_CENTER").and_then(Value::as_array)
        && c.len() == 3
    {
        rtc = DVec3::new(
            c[0].as_f64().unwrap_or(0.0),
            c[1].as_f64().unwrap_or(0.0),
            c[2].as_f64().unwrap_or(0.0),
        );
    }
    let glb_start = 28 + ft_json + ft_bin + bt_json + bt_bin;
    let glb = bytes.get(glb_start..).ok_or("b3dm has no glTF")?;
    if glb.len() < 4 || &glb[0..4] != b"glTF" {
        return Err("b3dm does not embed a binary glTF".into());
    }
    decode_glb(glb, base_dir, tile_to_world, rtc, origin)
}

/// A 1.0 point cloud. Positions are in the tile's own z-up frame — no glTF
/// axis swap — optionally relative to `RTC_CENTER`, and either plain floats or
/// 16-bit quantised over `QUANTIZED_VOLUME_OFFSET` / `_SCALE`. Colours are
/// sRGB, as viewers display them, and kept as they are. Normals and the batch
/// table are not read: points are drawn unlit.
fn decode_pnts(bytes: &[u8], tile_to_world: &DMat4, origin: [f64; 3]) -> Result<CpuMesh, String> {
    let ft_json = u32_at(bytes, 12)? as usize;
    let ft_bin = u32_at(bytes, 16)? as usize;
    let json = bytes.get(28..28 + ft_json).ok_or("pnts feature table runs past the end")?;
    let ft: Value = serde_json::from_slice(json).map_err(|e| format!("pnts feature table: {e}"))?;
    let bin = bytes
        .get(28 + ft_json..28 + ft_json + ft_bin)
        .ok_or("pnts feature table binary runs past the end")?;
    if ft.get("extensions").and_then(|e| e.get("3DTILES_draco_point_compression")).is_some() {
        return Err("3DTILES_draco_point_compression is not supported".into());
    }
    let n = ft.get("POINTS_LENGTH").and_then(Value::as_u64).ok_or("pnts without POINTS_LENGTH")? as usize;

    // A per-point semantic is `{"byteOffset": k}` into the binary body.
    let section = |key: &str, size: usize| -> Result<Option<&[u8]>, String> {
        let Some(v) = ft.get(key) else { return Ok(None) };
        let off = usize_of(v, "byteOffset").ok_or_else(|| format!("pnts {key} has no byteOffset"))?;
        bin.get(off..off + n * size)
            .map(Some)
            .ok_or_else(|| format!("pnts {key} runs past the feature table"))
    };
    let f32_at = |c: &[u8], k: usize| f32::from_le_bytes([c[k], c[k + 1], c[k + 2], c[k + 3]]) as f64;
    let u16_at = |c: &[u8], k: usize| u16::from_le_bytes([c[k], c[k + 1]]);

    let rtc = f64s::<3>(ft.get("RTC_CENTER")).map(DVec3::from).unwrap_or(DVec3::ZERO);
    let m = *tile_to_world * DMat4::from_translation(rtc);
    let o = DVec3::from(origin);
    let to_viewer = |p: DVec3| {
        let w = m.transform_point3(p) - o;
        [w.x as f32, w.y as f32, w.z as f32]
    };
    let positions: Vec<[f32; 3]> = if let Some(p) = section("POSITION", 12)? {
        p.chunks_exact(12).map(|c| to_viewer(DVec3::new(f32_at(c, 0), f32_at(c, 4), f32_at(c, 8)))).collect()
    } else if let Some(q) = section("POSITION_QUANTIZED", 6)? {
        let off = f64s::<3>(ft.get("QUANTIZED_VOLUME_OFFSET")).ok_or("pnts POSITION_QUANTIZED without QUANTIZED_VOLUME_OFFSET")?;
        let scale = f64s::<3>(ft.get("QUANTIZED_VOLUME_SCALE")).ok_or("pnts POSITION_QUANTIZED without QUANTIZED_VOLUME_SCALE")?;
        let (off, step) = (DVec3::from(off), DVec3::from(scale) / 65535.0);
        q.chunks_exact(6)
            .map(|c| to_viewer(off + DVec3::new(u16_at(c, 0) as f64, u16_at(c, 2) as f64, u16_at(c, 4) as f64) * step))
            .collect()
    } else {
        return Err("pnts without POSITION or POSITION_QUANTIZED".into());
    };

    let colors: Vec<[u8; 4]> = if let Some(c) = section("RGBA", 4)? {
        c.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect()
    } else if let Some(c) = section("RGB", 3)? {
        c.chunks_exact(3).map(|c| [c[0], c[1], c[2], 255]).collect()
    } else if let Some(c) = section("RGB565", 2)? {
        c.chunks_exact(2)
            .map(|c| {
                let v = u16_at(c, 0) as u32;
                let (r, g, b) = ((v >> 11) & 31, (v >> 5) & 63, v & 31);
                [(r * 255 / 31) as u8, (g * 255 / 63) as u8, (b * 255 / 31) as u8, 255]
            })
            .collect()
    } else if let Some(c) = f64s::<4>(ft.get("CONSTANT_RGBA")) {
        vec![[c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8]; n]
    } else {
        vec![[255; 4]; n]
    };

    let mut out = CpuMesh::default();
    if n > 0 {
        out.points.push(CpuPoints { positions, colors });
    }
    Ok(out)
}

fn decode_cmpt(bytes: &[u8], base_dir: &Path, tile_to_world: &DMat4, origin: [f64; 3]) -> Result<CpuMesh, String> {
    let n = u32_at(bytes, 12)? as usize;
    let mut out = CpuMesh::default();
    let mut off = 16;
    for _ in 0..n {
        let len = u32_at(bytes, off + 8)? as usize;
        let inner = bytes.get(off..off + len).ok_or("cmpt inner tile runs past the end")?;
        match decode_content(inner, base_dir, tile_to_world, origin) {
            Ok(m) => out.append(m),
            Err(e) => out.warnings.push(format!("cmpt inner tile skipped: {e}")),
        }
        off += len;
    }
    Ok(out)
}

/// Required extensions that change geometry in ways this decoder cannot
/// follow. Anything else required is either supported or only adds data.
const UNSUPPORTED_REQUIRED: &[&str] = &[
    "KHR_draco_mesh_compression",
    "EXT_meshopt_compression",
    "KHR_meshopt_compression",
    "EXT_mesh_gpu_instancing",
];

struct Gltf<'a> {
    json: Value,
    buffers: Vec<std::borrow::Cow<'a, [u8]>>,
    base_dir: PathBuf,
}

fn arr<'v>(v: &'v Value, key: &str) -> &'v [Value] {
    v.get(key).and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

fn usize_of(v: &Value, key: &str) -> Option<usize> {
    v.get(key).and_then(Value::as_u64).map(|x| x as usize)
}

fn f64s<const N: usize>(v: Option<&Value>) -> Option<[f64; N]> {
    let a = v?.as_array()?;
    if a.len() != N {
        return None;
    }
    let mut out = [0.0; N];
    for (o, x) in out.iter_mut().zip(a) {
        *o = x.as_f64()?;
    }
    Some(out)
}

fn decode_base64(s: &str) -> Result<Vec<u8>, String> {
    fn val(c: u8) -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a') as u32 + 26),
            b'0'..=b'9' => Some((c - b'0') as u32 + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    }
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut acc = 0u32;
    let mut bits = 0;
    for &c in s.as_bytes() {
        if c == b'=' || c.is_ascii_whitespace() {
            continue;
        }
        acc = (acc << 6) | val(c).ok_or("bad base64 in data URI")?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Ok(out)
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len()
            && let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Bytes behind a `uri`: an embedded `data:` URI or a file next to the glTF.
fn read_uri(uri: &str, base_dir: &Path) -> Result<Vec<u8>, String> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let comma = rest.find(',').ok_or("malformed data URI")?;
        if !rest[..comma].ends_with(";base64") {
            return Err("only base64 data URIs are supported".into());
        }
        return decode_base64(&rest[comma + 1..]);
    }
    let p = base_dir.join(percent_decode(uri));
    std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))
}

/// One accessor, read out as `f32`s, `ncomp` per element.
struct Attr {
    data: Vec<f32>,
    ncomp: usize,
}

/// Splats through the full transform: centres into viewer space, covariances
/// and the SH bands' vectors through its linear part.
fn splats_to_viewer(set: &SplatSet, full: &DMat4, origin: DVec3) -> SplatTexels {
    let l = DMat3::from_mat4(*full);
    let l = Mat3::from_cols(l.x_axis.as_vec3(), l.y_axis.as_vec3(), l.z_axis.as_vec3());
    let has_sh = set.sh.len() == set.rows.len();
    let mut out = SplatTexels::default();
    for (i, (p, v, c)) in set.rows.iter().enumerate() {
        let w = full.transform_point3(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)) - origin;
        let (w, v) = ([w.x as f32, w.y as f32, w.z as f32], splats::transform_covariance(&l, *v));
        if has_sh {
            out.push_sh(w, v, *c, &splats::sh1_through(&l, &set.sh[i]));
        } else {
            out.push(w, v, *c);
        }
    }
    if set.antialiased {
        out.set_antialiased();
    }
    out
}

/// A `POSITION` accessor through the full transform, into viewer space.
fn viewer_positions(pos: &Attr, full: &DMat4, origin: DVec3) -> Vec<[f32; 3]> {
    (0..pos.len())
        .map(|i| {
            let p = pos.get::<3>(i, [0.0; 3]);
            let w = full.transform_point3(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)) - origin;
            [w.x as f32, w.y as f32, w.z as f32]
        })
        .collect()
}

impl Attr {
    fn len(&self) -> usize {
        self.data.len() / self.ncomp.max(1)
    }
    fn get<const N: usize>(&self, i: usize, fill: [f32; N]) -> [f32; N] {
        let mut out = fill;
        let base = i * self.ncomp;
        for (k, o) in out.iter_mut().enumerate().take(self.ncomp) {
            *o = self.data[base + k];
        }
        out
    }
}

fn component_size(ct: u64) -> Result<usize, String> {
    match ct {
        5120 | 5121 => Ok(1),
        5122 | 5123 => Ok(2),
        5125 | 5126 => Ok(4),
        _ => Err(format!("unknown accessor componentType {ct}")),
    }
}

fn read_component(b: &[u8], ct: u64, normalized: bool) -> f32 {
    match ct {
        5120 => {
            let v = b[0] as i8 as f32;
            if normalized { (v / 127.0).max(-1.0) } else { v }
        }
        5121 => {
            let v = b[0] as f32;
            if normalized { v / 255.0 } else { v }
        }
        5122 => {
            let v = i16::from_le_bytes([b[0], b[1]]) as f32;
            if normalized { (v / 32767.0).max(-1.0) } else { v }
        }
        5123 => {
            let v = u16::from_le_bytes([b[0], b[1]]) as f32;
            if normalized { v / 65535.0 } else { v }
        }
        5125 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
        _ => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
    }
}

fn type_components(t: &str) -> Result<usize, String> {
    match t {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" => Ok(4),
        "MAT2" => Ok(4),
        "MAT3" => Ok(9),
        "MAT4" => Ok(16),
        _ => Err(format!("unknown accessor type {t}")),
    }
}

impl<'a> Gltf<'a> {
    fn new(json: Value, bin: Option<&'a [u8]>, base_dir: &Path) -> Result<Gltf<'a>, String> {
        for ext in arr(&json, "extensionsRequired") {
            if let Some(name) = ext.as_str()
                && UNSUPPORTED_REQUIRED.contains(&name)
            {
                return Err(format!("{name} is not supported"));
            }
        }
        let mut buffers = Vec::new();
        for (i, b) in arr(&json, "buffers").iter().enumerate() {
            match b.get("uri").and_then(Value::as_str) {
                Some(uri) => buffers.push(std::borrow::Cow::Owned(read_uri(uri, base_dir)?)),
                None if i == 0 => buffers.push(std::borrow::Cow::Borrowed(bin.ok_or("GLB buffer without a BIN chunk")?)),
                None => return Err(format!("buffer {i} has no uri")),
            }
        }
        Ok(Gltf { json, buffers, base_dir: base_dir.to_path_buf() })
    }

    fn view_bytes(&self, view_idx: usize) -> Result<(&[u8], Option<usize>), String> {
        let view = arr(&self.json, "bufferViews").get(view_idx).ok_or("bufferView out of range")?;
        if view.get("extensions").and_then(|e| e.get("EXT_meshopt_compression")).is_some()
            || view.get("extensions").and_then(|e| e.get("KHR_meshopt_compression")).is_some()
        {
            return Err("EXT_meshopt_compression is not supported".into());
        }
        let buf = usize_of(view, "buffer").ok_or("bufferView without buffer")?;
        let buf = self.buffers.get(buf).ok_or("buffer out of range")?;
        let off = usize_of(view, "byteOffset").unwrap_or(0);
        let len = usize_of(view, "byteLength").ok_or("bufferView without byteLength")?;
        let bytes = buf.get(off..off + len).ok_or("bufferView runs past its buffer")?;
        Ok((bytes, usize_of(view, "byteStride")))
    }

    fn accessor(&self, idx: usize) -> Result<Attr, String> {
        let acc = arr(&self.json, "accessors").get(idx).ok_or("accessor out of range")?;
        let ct = acc.get("componentType").and_then(Value::as_u64).ok_or("accessor without componentType")?;
        let csize = component_size(ct)?;
        let ncomp = type_components(acc.get("type").and_then(Value::as_str).unwrap_or(""))?;
        let count = usize_of(acc, "count").ok_or("accessor without count")?;
        let normalized = acc.get("normalized").and_then(Value::as_bool).unwrap_or(false);
        let mut data = vec![0.0f32; count * ncomp];
        if let Some(view_idx) = usize_of(acc, "bufferView") {
            let (bytes, stride) = self.view_bytes(view_idx)?;
            let off = usize_of(acc, "byteOffset").unwrap_or(0);
            let elem = csize * ncomp;
            let stride = stride.unwrap_or(elem).max(elem);
            if count > 0 && off + (count - 1) * stride + elem > bytes.len() {
                return Err("accessor runs past its bufferView".into());
            }
            for i in 0..count {
                let e = off + i * stride;
                for k in 0..ncomp {
                    data[i * ncomp + k] = read_component(&bytes[e + k * csize..], ct, normalized);
                }
            }
        }
        if let Some(sparse) = acc.get("sparse") {
            let n = usize_of(sparse, "count").ok_or("sparse accessor without count")?;
            let ind = sparse.get("indices").ok_or("sparse accessor without indices")?;
            let val = sparse.get("values").ok_or("sparse accessor without values")?;
            let ict = ind.get("componentType").and_then(Value::as_u64).ok_or("sparse indices without componentType")?;
            let isize = component_size(ict)?;
            let (ib, _) = self.view_bytes(usize_of(ind, "bufferView").ok_or("sparse indices without bufferView")?)?;
            let (vb, _) = self.view_bytes(usize_of(val, "bufferView").ok_or("sparse values without bufferView")?)?;
            let ioff = usize_of(ind, "byteOffset").unwrap_or(0);
            let voff = usize_of(val, "byteOffset").unwrap_or(0);
            if ioff + n * isize > ib.len() || voff + n * ncomp * csize > vb.len() {
                return Err("sparse accessor runs past its bufferView".into());
            }
            for s in 0..n {
                let target = read_component(&ib[ioff + s * isize..], ict, false) as usize;
                if target >= count {
                    return Err("sparse index out of range".into());
                }
                for k in 0..ncomp {
                    data[target * ncomp + k] = read_component(&vb[voff + (s * ncomp + k) * csize..], ct, normalized);
                }
            }
        }
        Ok(Attr { data, ncomp })
    }

    /// Indices read as integers. Through `accessor` they would pass through
    /// `f32`, which is exact only below 2²⁴.
    fn indices(&self, idx: usize) -> Result<Vec<u32>, String> {
        let acc = arr(&self.json, "accessors").get(idx).ok_or("index accessor out of range")?;
        let ct = acc.get("componentType").and_then(Value::as_u64).ok_or("accessor without componentType")?;
        let count = usize_of(acc, "count").ok_or("accessor without count")?;
        if acc.get("sparse").is_some() || usize_of(acc, "bufferView").is_none() {
            // Rare enough for the float path; sparse indices are unheard of.
            return Ok(self.accessor(idx)?.data.iter().map(|&v| v as u32).collect());
        }
        let csize = component_size(ct)?;
        let (bytes, stride) = self.view_bytes(usize_of(acc, "bufferView").unwrap())?;
        let off = usize_of(acc, "byteOffset").unwrap_or(0);
        let stride = stride.unwrap_or(csize).max(csize);
        if count > 0 && off + (count - 1) * stride + csize > bytes.len() {
            return Err("index accessor runs past its bufferView".into());
        }
        Ok((0..count)
            .map(|i| {
                let b = &bytes[off + i * stride..];
                match ct {
                    5121 => b[0] as u32,
                    5123 => u16::from_le_bytes([b[0], b[1]]) as u32,
                    _ => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                }
            })
            .collect())
    }

    fn node_local(node: &Value) -> DMat4 {
        if let Some(m) = f64s::<16>(node.get("matrix")) {
            return DMat4::from_cols_array(&m);
        }
        let t = f64s::<3>(node.get("translation")).unwrap_or([0.0; 3]);
        let r = f64s::<4>(node.get("rotation")).unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let s = f64s::<3>(node.get("scale")).unwrap_or([1.0; 3]);
        DMat4::from_scale_rotation_translation(
            DVec3::from(s),
            DQuat::from_xyzw(r[0], r[1], r[2], r[3]).normalize(),
            DVec3::from(t),
        )
    }

    /// `(mesh index, node-to-glTF-root matrix)` for every mesh instance in the
    /// default scene.
    fn mesh_instances(&self) -> Vec<(usize, DMat4)> {
        let nodes = arr(&self.json, "nodes");
        let scenes = arr(&self.json, "scenes");
        let scene = usize_of(&self.json, "scene").unwrap_or(0);
        let roots: Vec<usize> = match scenes.get(scene) {
            Some(s) => arr(s, "nodes").iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect(),
            None => {
                // No scene: every node that is nobody's child.
                let mut is_child = vec![false; nodes.len()];
                for n in nodes {
                    for c in arr(n, "children") {
                        if let Some(c) = c.as_u64().and_then(|c| is_child.get_mut(c as usize)) {
                            *c = true;
                        }
                    }
                }
                (0..nodes.len()).filter(|&i| !is_child[i]).collect()
            }
        };
        let mut out = Vec::new();
        let mut stack: Vec<(usize, DMat4, usize)> = roots.into_iter().map(|r| (r, DMat4::IDENTITY, 0)).collect();
        while let Some((i, parent, depth)) = stack.pop() {
            // A cycle is invalid glTF; the depth cap keeps it from hanging a worker.
            let Some(node) = nodes.get(i) else { continue };
            if depth > 64 {
                continue;
            }
            let m = parent * Self::node_local(node);
            if let Some(mesh) = usize_of(node, "mesh") {
                out.push((mesh, m));
            }
            for c in arr(node, "children") {
                if let Some(c) = c.as_u64() {
                    stack.push((c as usize, m, depth + 1));
                }
            }
        }
        out
    }

    fn decode_image(&self, image_idx: usize) -> Result<image::RgbaImage, String> {
        let img = arr(&self.json, "images").get(image_idx).ok_or("image out of range")?;
        let mime = img.get("mimeType").and_then(Value::as_str).unwrap_or("");
        if mime == "image/ktx2" {
            return Err("KTX2 / Basis textures are not supported".into());
        }
        let owned;
        let bytes: &[u8] = if let Some(v) = usize_of(img, "bufferView") {
            self.view_bytes(v)?.0
        } else if let Some(uri) = img.get("uri").and_then(Value::as_str) {
            owned = read_uri(uri, &self.base_dir)?;
            &owned
        } else {
            return Err("image has neither bufferView nor uri".into());
        };
        if bytes.starts_with(b"\xABKTX 20") {
            return Err("KTX2 / Basis textures are not supported".into());
        }
        image::load_from_memory(bytes).map(|i| i.to_rgba8()).map_err(|e| format!("texture: {e}"))
    }

    /// The image a texture draws from: plain `source`, or a WebP alternative
    /// the decoder can read when the plain one is missing.
    fn texture_source(tex: &Value) -> Option<usize> {
        usize_of(tex, "source").or_else(|| {
            tex.get("extensions")
                .and_then(|e| e.get("EXT_texture_webp"))
                .and_then(|w| usize_of(w, "source"))
        })
    }

    /// The splats of a `KHR_gaussian_splatting` primitive, in accessor space;
    /// `None` for any other primitive. SPZ-compressed under either name the
    /// extension has had, or plain accessors. With their first SH band where
    /// they have one (plain accessors: `SH_DEGREE_1_COEF_0..2`, not for a
    /// linear colour space, whose sum would need converting after the band),
    /// and whether they were trained antialiased (SPZ's flag; plain accessors
    /// cannot say).
    fn gaussian_splats(&self, prim: &Value) -> Result<Option<SplatSet>, String> {
        let prim_ext = prim.get("extensions");
        let gs = prim_ext.and_then(|e| e.get("KHR_gaussian_splatting"));
        let is_spz = |k: &str| k.starts_with("KHR_gaussian_splatting_compression_spz") || k == "KHR_spz_gaussian_splats_compression";
        let spz = [gs.and_then(|g| g.get("extensions")), prim_ext]
            .into_iter()
            .flatten()
            .filter_map(Value::as_object)
            .flat_map(|o| o.iter())
            .find(|(k, _)| is_spz(k))
            .map(|(_, v)| v);
        if let Some(spz) = spz {
            let view = usize_of(spz, "bufferView").ok_or("SPZ splats without a bufferView")?;
            return splats::decode_spz(self.view_bytes(view)?.0).map(Some);
        }
        let Some(gs) = gs else { return Ok(None) };
        let attrs = prim.get("attributes").ok_or("splat primitive without attributes")?;
        // The draft spelled the semantics `_SCALE`; the extension prefixes them.
        let attr = |name: &str| -> Result<Option<Attr>, String> {
            let idx = usize_of(attrs, &format!("KHR_gaussian_splatting:{name}")).or_else(|| usize_of(attrs, &format!("_{name}")));
            idx.map(|i| self.accessor(i)).transpose()
        };
        let pos = self.accessor(usize_of(attrs, "POSITION").ok_or("splat primitive without POSITION")?)?;
        let n = pos.len();
        let fits = |a: &Option<Attr>| a.as_ref().is_some_and(|a| a.len() == n);
        let scale = attr("SCALE")?;
        let rot = attr("ROTATION")?;
        if !fits(&scale) || !fits(&rot) {
            return Err("splat primitive without SCALE and ROTATION".into());
        }
        let (scale, rot) = (scale.unwrap(), rot.unwrap());
        let opacity = attr("OPACITY")?.filter(|a| a.len() == n);
        let dc = attr("SH_DEGREE_0_COEF_0")?.filter(|a| a.len() == n);
        let band = [attr("SH_DEGREE_1_COEF_0")?, attr("SH_DEGREE_1_COEF_1")?, attr("SH_DEGREE_1_COEF_2")?];
        let color = usize_of(attrs, "COLOR_0").map(|i| self.accessor(i)).transpose()?.filter(|a| a.len() == n);
        // Unnormalised bytes say 255 where they mean 1.
        let color_div = match &color {
            Some(c) if c.data.iter().any(|&v| v > 1.0) => 255.0,
            _ => 1.0,
        };
        // Scales are log-encoded in some writers and linear in others; only
        // a log scale can be negative, and real splats are mostly under 1 m.
        let log_scale = scale.data.iter().any(|&v| v < 0.0);
        let linear = gs.get("colorSpace").and_then(Value::as_str).is_some_and(|c| c.starts_with("lin"));
        let band = match band {
            [Some(a), Some(b), Some(c)] if dc.is_some() && !linear && [&a, &b, &c].iter().all(|x| x.len() == n) => Some([a, b, c]),
            _ => None,
        };
        let mut out = SplatSet::default();
        let rows = &mut out.rows;
        for i in 0..n {
            let c = color.as_ref().map(|c| c.get::<4>(i, [1.0; 4]).map(|v| v / color_div));
            let alpha = match (&opacity, c) {
                (Some(o), _) => o.get::<1>(i, [1.0])[0],
                (None, Some(c)) => c[3],
                _ => 1.0,
            };
            if alpha.is_nan() || alpha < 1.0 / 255.0 {
                continue;
            }
            let rgb = match (&dc, c) {
                (Some(d), _) => d.get::<3>(i, [0.0; 3]).map(|f| 0.5 + 0.282_094_8 * f),
                (None, Some(c)) => [c[0], c[1], c[2]],
                _ => [0.8; 3],
            };
            // Clamped at 0 only, as trainers do (splats.rs, `SplatRow`).
            let rgb = rgb.map(|v| if linear { linear_to_srgb(v) } else { v.max(0.0) });
            let s = Vec3::from(scale.get::<3>(i, [0.0; 3]));
            let s = if log_scale { s.exp() } else { s };
            let q = rot.get::<4>(i, [0.0, 0.0, 0.0, 1.0]);
            if let (Some(d), Some(b)) = (&dc, &band) {
                // b[j] holds coefficient j for r, g, b.
                let k = b.each_ref().map(|a| a.get::<3>(i, [0.0; 3]));
                out.sh.push(splats::sh1(d.get::<3>(i, [0.0; 3]), [0, 1, 2].map(|c| [k[0][c], k[1][c], k[2][c]])));
            }
            rows.push((
                pos.get::<3>(i, [0.0; 3]),
                splats::covariance(s, Quat::from_xyzw(q[0], q[1], q[2], q[3])),
                [rgb[0], rgb[1], rgb[2], alpha.clamp(0.0, 1.0)],
            ));
        }
        Ok(Some(out))
    }

    /// `COLOR_0` as sRGB bytes (glTF stores it linear), or white.
    fn colors(&self, attrs: &Value, n: usize) -> Result<Vec<[u8; 4]>, String> {
        Ok(match usize_of(attrs, "COLOR_0").map(|i| self.accessor(i)).transpose()? {
            Some(a) if a.len() == n => (0..n)
                .map(|i| {
                    let c = a.get::<4>(i, [1.0; 4]);
                    [
                        (linear_to_srgb(c[0]) * 255.0 + 0.5) as u8,
                        (linear_to_srgb(c[1]) * 255.0 + 0.5) as u8,
                        (linear_to_srgb(c[2]) * 255.0 + 0.5) as u8,
                        (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ]
                })
                .collect(),
            _ => vec![[255; 4]; n],
        })
    }

    fn to_mesh(&self, tile_to_world: &DMat4, rtc: DVec3, origin: [f64; 3]) -> Result<CpuMesh, String> {
        let mut out = CpuMesh::default();
        // CESIUM_RTC is the glTF-side spelling of b3dm's RTC_CENTER.
        let rtc = match f64s::<3>(self.json.get("extensions").and_then(|e| e.get("CESIUM_RTC")).and_then(|r| r.get("center"))) {
            Some(c) => rtc + DVec3::from(c),
            None => rtc,
        };
        let to_tile = *tile_to_world * DMat4::from_translation(rtc) * Y_UP_TO_Z_UP;
        let origin = DVec3::from(origin);

        let materials = arr(&self.json, "materials");
        let textures = arr(&self.json, "textures");
        let samplers = arr(&self.json, "samplers");
        let meshes = arr(&self.json, "meshes");
        // glTF image index -> index in out.images, decoded on first use.
        let mut image_slot: std::collections::HashMap<usize, Option<usize>> = Default::default();

        for (mesh_idx, node_m) in self.mesh_instances() {
            let Some(mesh) = meshes.get(mesh_idx) else { continue };
            let full = to_tile * node_m;
            let lin = DMat3::from_mat4(full);
            let normal_m = lin.inverse().transpose();

            for prim in arr(mesh, "primitives") {
                if prim.get("extensions").and_then(|e| e.get("KHR_draco_mesh_compression")).is_some() {
                    return Err("KHR_draco_mesh_compression is not supported".into());
                }
                if let Some(set) = self.gaussian_splats(prim)? {
                    out.splats.push(splats_to_viewer(&set, &full, origin));
                    continue;
                }
                // 0 is POINTS; 4, 5 and 6 are triangles, strips and fans.
                let mode = usize_of(prim, "mode").unwrap_or(4);
                if mode != 0 && !(4..=6).contains(&mode) {
                    out.warnings.push(format!("primitive mode {mode} (lines) skipped"));
                    continue;
                }
                let attrs = prim.get("attributes").ok_or("primitive without attributes")?;
                let Some(pos_idx) = usize_of(attrs, "POSITION") else { continue };
                let pos = self.accessor(pos_idx)?;
                let n = pos.len();
                if n == 0 {
                    continue;
                }

                let material = usize_of(prim, "material").and_then(|m| materials.get(m));
                let pbr = material.and_then(|m| m.get("pbrMetallicRoughness"));
                let factor = f64s::<4>(pbr.and_then(|p| p.get("baseColorFactor"))).unwrap_or([1.0; 4]);
                let base_color = [
                    linear_to_srgb(factor[0] as f32),
                    linear_to_srgb(factor[1] as f32),
                    linear_to_srgb(factor[2] as f32),
                    factor[3] as f32,
                ];
                let unlit = material
                    .and_then(|m| m.get("extensions"))
                    .and_then(|e| e.get("KHR_materials_unlit"))
                    .is_some();
                let alpha_cutoff = match material.and_then(|m| m.get("alphaMode")).and_then(Value::as_str) {
                    Some("MASK") => Some(material.and_then(|m| m.get("alphaCutoff")).and_then(Value::as_f64).unwrap_or(0.5) as f32),
                    _ => None,
                };

                if mode == 0 {
                    // A point cloud, 1.1 style: no normals, no texture. The
                    // material's factor tints the points as it would a mesh;
                    // indices, if any, pick which vertices are points.
                    let positions = viewer_positions(&pos, &full, origin);
                    let mut colors = self.colors(attrs, n)?;
                    if base_color[..3] != [1.0; 3] {
                        for c in &mut colors {
                            for k in 0..3 {
                                c[k] = (c[k] as f32 * base_color[k] + 0.5) as u8;
                            }
                        }
                    }
                    let (positions, colors) = match usize_of(prim, "indices") {
                        Some(i) => {
                            let sel = self.indices(i)?;
                            if sel.iter().any(|&k| k as usize >= n) {
                                return Err("index out of range of the vertices".into());
                            }
                            (
                                sel.iter().map(|&k| positions[k as usize]).collect(),
                                sel.iter().map(|&k| colors[k as usize]).collect(),
                            )
                        }
                        None => (positions, colors),
                    };
                    out.points.push(CpuPoints { positions, colors });
                    continue;
                }

                // Base colour texture, with its texCoord set and transform.
                let tex_info = pbr.and_then(|p| p.get("baseColorTexture"));
                let mut texture = None;
                let mut uv_set = 0;
                let mut uv_xform: Option<glam::DMat3> = None;
                if let Some(info) = tex_info {
                    uv_set = usize_of(info, "texCoord").unwrap_or(0);
                    if let Some(tt) = info.get("extensions").and_then(|e| e.get("KHR_texture_transform")) {
                        let o = f64s::<2>(tt.get("offset")).unwrap_or([0.0; 2]);
                        let s = f64s::<2>(tt.get("scale")).unwrap_or([1.0; 2]);
                        let r = tt.get("rotation").and_then(Value::as_f64).unwrap_or(0.0);
                        if let Some(t) = usize_of(tt, "texCoord") {
                            uv_set = t;
                        }
                        let (sr, cr) = r.sin_cos();
                        // T · R · S, the order the extension specifies.
                        let t_m = glam::DMat3::from_cols(DVec3::X, DVec3::Y, DVec3::new(o[0], o[1], 1.0));
                        let r_m = glam::DMat3::from_cols(DVec3::new(cr, -sr, 0.0), DVec3::new(sr, cr, 0.0), DVec3::Z);
                        let s_m = glam::DMat3::from_diagonal(DVec3::new(s[0], s[1], 1.0));
                        uv_xform = Some(t_m * r_m * s_m);
                    }
                    if let Some(tex) = usize_of(info, "index").and_then(|t| textures.get(t))
                        && let Some(src) = Self::texture_source(tex)
                    {
                        let slot = match image_slot.get(&src) {
                            Some(s) => *s,
                            None => {
                                let s = match self.decode_image(src) {
                                    Ok(img) => {
                                        let sampler = usize_of(tex, "sampler").and_then(|s| samplers.get(s));
                                        let wrap = |k: &str| sampler.and_then(|s| s.get(k)).and_then(Value::as_u64).unwrap_or(10497);
                                        let repeat = wrap("wrapS") != 33071 || wrap("wrapT") != 33071;
                                        out.images.push(CpuImage { width: img.width(), height: img.height(), rgba: img.into_raw(), repeat, mips: Vec::new() });
                                        Some(out.images.len() - 1)
                                    }
                                    Err(e) => {
                                        out.warnings.push(e);
                                        None
                                    }
                                };
                                image_slot.insert(src, s);
                                s
                            }
                        };
                        texture = slot;
                    }
                }

                let positions = viewer_positions(&pos, &full, origin);

                let normals_attr = usize_of(attrs, "NORMAL").map(|i| self.accessor(i)).transpose()?;
                let has_normals = normals_attr.as_ref().is_some_and(|a| a.len() == n);
                let normals = match normals_attr.filter(|a| a.len() == n) {
                    Some(a) => (0..n)
                        .map(|i| {
                            let v = a.get::<3>(i, [0.0, 0.0, 1.0]);
                            let w = (normal_m * DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64)).normalize_or_zero();
                            [w.x as f32, w.y as f32, w.z as f32]
                        })
                        .collect(),
                    None => vec![[0.0; 3]; n],
                };

                let colors = self.colors(attrs, n)?;

                let uvs = match (texture, usize_of(attrs, &format!("TEXCOORD_{uv_set}"))) {
                    (Some(_), Some(i)) => {
                        let a = self.accessor(i)?;
                        if a.len() == n {
                            (0..n)
                                .map(|i| {
                                    let t = a.get::<2>(i, [0.0; 2]);
                                    match uv_xform {
                                        Some(m) => {
                                            let v = m * DVec3::new(t[0] as f64, t[1] as f64, 1.0);
                                            [v.x as f32, v.y as f32]
                                        }
                                        None => t,
                                    }
                                })
                                .collect()
                        } else {
                            vec![[0.0; 2]; n]
                        }
                    }
                    _ => vec![[0.0; 2]; n],
                };
                // A texture with no coordinates to read it by is dropped
                // rather than smeared from one corner texel.
                let texture = texture.filter(|_| usize_of(attrs, &format!("TEXCOORD_{uv_set}")).is_some());

                let raw = match usize_of(prim, "indices") {
                    Some(i) => self.indices(i)?,
                    None => (0..n as u32).collect(),
                };
                if raw.iter().any(|&i| i as usize >= n) {
                    return Err("index out of range of the vertices".into());
                }
                let indices = match mode {
                    4 => {
                        let mut v = raw;
                        v.truncate(v.len() / 3 * 3);
                        v
                    }
                    5 => {
                        let mut v = Vec::with_capacity(raw.len().saturating_sub(2) * 3);
                        for k in 2..raw.len() {
                            if k % 2 == 0 {
                                v.extend_from_slice(&[raw[k - 2], raw[k - 1], raw[k]]);
                            } else {
                                v.extend_from_slice(&[raw[k - 1], raw[k - 2], raw[k]]);
                            }
                        }
                        v
                    }
                    _ => {
                        let mut v = Vec::with_capacity(raw.len().saturating_sub(2) * 3);
                        for k in 2..raw.len() {
                            v.extend_from_slice(&[raw[0], raw[k - 1], raw[k]]);
                        }
                        v
                    }
                };
                if indices.is_empty() {
                    continue;
                }

                out.primitives.push(CpuPrimitive {
                    positions,
                    normals,
                    colors,
                    uvs,
                    indices,
                    base_color,
                    texture,
                    unlit,
                    has_normals,
                    alpha_cutoff,
                });
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A one-triangle GLB, laid out by hand: positions f32, colours
    /// normalised u16 (as `haires amesh` writes them), u16 indices.
    /// `prim_extra` is spliced into the primitive, `extra_json` into the root.
    fn triangle_glb(prim_extra: &str, extra_json: &str) -> Vec<u8> {
        let mut bin = Vec::new();
        for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, -3.0]] {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        for _ in 0..3 {
            for c in [65535u16, 0, 0, 65535] {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        for i in [0u16, 1, 2, 0] {
            bin.extend_from_slice(&i.to_le_bytes()); // padded to 4
        }
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
            "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"COLOR_0":1}},"indices":2,"material":0{prim_extra}}}]}}],
            "materials":[{{"extensions":{{"KHR_materials_unlit":{{}}}}}}],
            "accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},
                         {{"bufferView":1,"componentType":5123,"normalized":true,"count":3,"type":"VEC4"}},
                         {{"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}}],
            "bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":36,"byteLength":24}},
                           {{"buffer":0,"byteOffset":60,"byteLength":6}}],
            "buffers":[{{"byteLength":{}}}]{extra_json}}}"#,
            bin.len()
        );
        let mut json = json.into_bytes();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&((12 + 8 + json.len() + 8 + bin.len()) as u32).to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        out.extend_from_slice(&json);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E4942u32.to_le_bytes());
        out.extend_from_slice(&bin);
        out
    }

    #[test]
    fn glb_turns_y_up_into_z_up_and_applies_transform_and_origin() {
        let glb = triangle_glb("", "");
        let t = DMat4::from_translation(DVec3::new(1000.0, 2000.0, 10.0));
        let m = decode_content(&glb, Path::new("."), &t, [1000.0, 2000.0, 0.0]).unwrap();
        assert_eq!(m.primitives.len(), 1);
        let p = &m.primitives[0];
        // glTF (0, 2, -3) is (0, 3, 2) z-up, then +10 in z.
        assert_eq!(p.positions[2], [0.0, 3.0, 12.0]);
        assert_eq!(p.positions[1], [1.0, 0.0, 10.0]);
        assert_eq!(p.indices, vec![0, 1, 2]);
        assert!(p.unlit);
        assert_eq!(p.colors[0], [255, 0, 0, 255]);
    }

    #[test]
    fn b3dm_rtc_center_is_added_in_the_tile_frame() {
        let glb = triangle_glb("", "");
        let ft = br#"{"BATCH_LENGTH":0,"RTC_CENTER":[5.0,6.0,7.0]}"#;
        let mut ftj = ft.to_vec();
        while (28 + ftj.len()) % 8 != 0 {
            ftj.push(b' ');
        }
        let mut b = Vec::new();
        b.extend_from_slice(b"b3dm");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&((28 + ftj.len() + glb.len()) as u32).to_le_bytes());
        b.extend_from_slice(&(ftj.len() as u32).to_le_bytes());
        b.extend_from_slice(&[0u8; 12]);
        b.extend_from_slice(&ftj);
        b.extend_from_slice(&glb);
        let m = decode_content(&b, Path::new("."), &DMat4::IDENTITY, [0.0; 3]).unwrap();
        assert_eq!(m.primitives[0].positions[0], [5.0, 6.0, 7.0]);
    }

    #[test]
    fn draco_is_refused_with_its_name() {
        let glb = triangle_glb("", r#","extensionsRequired":["KHR_draco_mesh_compression"]"#);
        let e = decode_content(&glb, Path::new("."), &DMat4::IDENTITY, [0.0; 3]).err().unwrap();
        assert!(e.contains("draco"), "{e}");
    }

    #[test]
    fn gltf_points_primitives_become_points() {
        let glb = triangle_glb(r#","mode":0"#, "");
        let m = decode_content(&glb, Path::new("."), &DMat4::IDENTITY, [0.0; 3]).unwrap();
        assert!(m.primitives.is_empty());
        assert_eq!(m.point_count(), 3);
        assert_eq!(m.points[0].positions[2], [0.0, 3.0, 2.0]);
        assert_eq!(m.points[0].colors[1], [255, 0, 0, 255]);
    }

    /// A `pnts` tile around a feature table, laid out as the spec pads it.
    fn pnts(ft: &str, body: &[u8]) -> Vec<u8> {
        let mut ftj = ft.as_bytes().to_vec();
        while (28 + ftj.len()) % 8 != 0 {
            ftj.push(b' ');
        }
        let mut b = Vec::new();
        b.extend_from_slice(b"pnts");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&((28 + ftj.len() + body.len()) as u32).to_le_bytes());
        b.extend_from_slice(&(ftj.len() as u32).to_le_bytes());
        b.extend_from_slice(&(body.len() as u32).to_le_bytes());
        b.extend_from_slice(&[0u8; 8]);
        b.extend_from_slice(&ftj);
        b.extend_from_slice(body);
        b
    }

    #[test]
    fn pnts_quantised_positions_land_in_the_tile_frame_without_an_axis_swap() {
        let mut body = Vec::new();
        for q in [[0u16, 0, 0], [65535, 0, 65535]] {
            for c in q {
                body.extend_from_slice(&c.to_le_bytes());
            }
        }
        body.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        let ft = r#"{"POINTS_LENGTH":2,"RTC_CENTER":[1,2,3],"QUANTIZED_VOLUME_OFFSET":[-10,-20,5],
            "QUANTIZED_VOLUME_SCALE":[100,50,10],"POSITION_QUANTIZED":{"byteOffset":0},"RGB":{"byteOffset":12}}"#;
        let t = DMat4::from_translation(DVec3::new(185735.0, 428319.0, 0.0));
        let m = decode_content(&pnts(ft, &body), Path::new("."), &t, [185000.0, 428000.0, 0.0]).unwrap();
        assert!(m.primitives.is_empty());
        let p = &m.points[0];
        assert_eq!(p.positions, vec![[726.0, 301.0, 8.0], [826.0, 301.0, 18.0]]);
        assert_eq!(p.colors, vec![[10, 20, 30, 255], [40, 50, 60, 255]]);
    }

    #[test]
    fn pnts_float_positions_and_packed_or_constant_colours() {
        let mut body = Vec::new();
        for c in [1.5f32, 2.5, 3.5] {
            body.extend_from_slice(&c.to_le_bytes());
        }
        body.extend_from_slice(&0xF800u16.to_le_bytes());
        let ft = r#"{"POINTS_LENGTH":1,"POSITION":{"byteOffset":0},"RGB565":{"byteOffset":12}}"#;
        let m = decode_content(&pnts(ft, &body), Path::new("."), &DMat4::IDENTITY, [0.0; 3]).unwrap();
        assert_eq!(m.points[0].positions, vec![[1.5, 2.5, 3.5]]);
        assert_eq!(m.points[0].colors, vec![[255, 0, 0, 255]]);

        let ft = r#"{"POINTS_LENGTH":1,"POSITION":{"byteOffset":0},"CONSTANT_RGBA":[0,128,255,255]}"#;
        let m = decode_content(&pnts(ft, &body[..12]), Path::new("."), &DMat4::IDENTITY, [0.0; 3]).unwrap();
        assert_eq!(m.points[0].colors, vec![[0, 128, 255, 255]]);
    }

    #[test]
    fn pnts_that_lie_about_their_length_or_use_draco_are_refused() {
        let ft = r#"{"POINTS_LENGTH":5,"POSITION":{"byteOffset":0}}"#;
        let e = decode_content(&pnts(ft, &[0u8; 12]), Path::new("."), &DMat4::IDENTITY, [0.0; 3]).err().unwrap();
        assert!(e.contains("runs past"), "{e}");
        let ft = r#"{"POINTS_LENGTH":1,"POSITION":{"byteOffset":0},
            "extensions":{"3DTILES_draco_point_compression":{"properties":{"POSITION":0},"byteOffset":0,"byteLength":12}}}"#;
        let e = decode_content(&pnts(ft, &[0u8; 12]), Path::new("."), &DMat4::IDENTITY, [0.0; 3]).err().unwrap();
        assert!(e.contains("draco"), "{e}");
    }

    /// A one-primitive GLB with the given JSON fragments and binary chunk.
    fn glb(json: &str, bin: &[u8]) -> Vec<u8> {
        let mut json = json.as_bytes().to_vec();
        while json.len() % 4 != 0 {
            json.push(b' ');
        }
        let mut bin = bin.to_vec();
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&((12 + 8 + json.len() + 8 + bin.len()) as u32).to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
        out.extend_from_slice(&json);
        out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        out.extend_from_slice(&0x004E4942u32.to_le_bytes());
        out.extend_from_slice(&bin);
        out
    }

    #[test]
    fn spz_splat_primitives_land_in_viewer_space() {
        // As `haires splat-tiles` writes them: z-up data under a node that
        // turns it y-up, which the tile's y-up-to-z-up undoes.
        let ident = (3u32 << 30).to_le_bytes().to_vec();
        let blob = crate::splats::tests::spz(3, &[([4096, 8192, 12288], 255, [128; 3], [160, 144, 128], ident)]);
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],
            "nodes":[{{"matrix":[1,0,0,0,0,0,-1,0,0,1,0,0,0,0,0,1],"mesh":0}}],
            "meshes":[{{"primitives":[{{"mode":0,"attributes":{{"POSITION":0,"KHR_gaussian_splatting:SCALE":1,"KHR_gaussian_splatting:ROTATION":2}},
              "extensions":{{"KHR_gaussian_splatting":{{"extensions":{{"KHR_gaussian_splatting_compression_spz_2":{{"bufferView":0}}}}}}}}}}]}}],
            "accessors":[{{"componentType":5126,"count":1,"type":"VEC3"}},{{"componentType":5126,"count":1,"type":"VEC3"}},
                         {{"componentType":5126,"count":1,"type":"VEC4"}}],
            "bufferViews":[{{"buffer":0,"byteLength":{}}}],"buffers":[{{"byteLength":{}}}],
            "extensionsRequired":["KHR_gaussian_splatting","KHR_gaussian_splatting_compression_spz_2"]}}"#,
            blob.len(),
            blob.len()
        );
        let t = DMat4::from_translation(DVec3::new(191000.0, 443000.0, 20.0));
        let m = decode_content(&glb(&json, &blob), Path::new("."), &t, [191000.0, 443000.0, 0.0]).unwrap();
        assert!(m.points.is_empty() && m.primitives.is_empty());
        assert_eq!(m.splat_count(), 1);
        let t0 = m.splats[0].t0[0];
        assert_eq!([t0[0], t0[1], t0[2]], [1.0, 2.0, 23.0]);
        // Scales 1, e⁻¹, e⁻²: the z variance stays on z through both turns.
        let (t1, t2) = (m.splats[0].t1[0], m.splats[0].t2[0]);
        assert!((t1[0] - 1.0).abs() < 1e-5 && (t2[0] - (-2.0f32).exp()).abs() < 1e-5 && (t2[2] - (-4.0f32).exp()).abs() < 1e-5);
    }

    #[test]
    fn plain_splat_accessors_bring_their_first_sh_band_into_viewer_space() {
        // One splat with DC (0.1, −0.2, 0.3) and its first band, y-up: the
        // colour seen along a direction in the glTF's frame is the colour
        // the viewer shows looking along its z-up image.
        let band: [[f32; 3]; 3] = [[0.2, -0.1, 0.05], [-0.3, 0.25, 0.0], [0.15, 0.1, -0.2]]; // [coef][channel]
        let mut floats: Vec<f32> = vec![1.0, 2.0, 3.0, 0.0, -1.0, -2.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.1, -0.2, 0.3];
        floats.extend(band.iter().flatten());
        let bin: Vec<u8> = floats.iter().flat_map(|v| v.to_le_bytes()).collect();
        let json = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
            "meshes":[{"primitives":[{"mode":0,"attributes":{"POSITION":0,"KHR_gaussian_splatting:SCALE":1,
              "KHR_gaussian_splatting:ROTATION":2,"KHR_gaussian_splatting:OPACITY":3,"KHR_gaussian_splatting:SH_DEGREE_0_COEF_0":4,
              "KHR_gaussian_splatting:SH_DEGREE_1_COEF_0":5,"KHR_gaussian_splatting:SH_DEGREE_1_COEF_1":6,
              "KHR_gaussian_splatting:SH_DEGREE_1_COEF_2":7},"extensions":{"KHR_gaussian_splatting":{}}}]}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":1,"type":"VEC3"},
                         {"bufferView":0,"byteOffset":12,"componentType":5126,"count":1,"type":"VEC3"},
                         {"bufferView":0,"byteOffset":24,"componentType":5126,"count":1,"type":"VEC4"},
                         {"bufferView":0,"byteOffset":40,"componentType":5126,"count":1,"type":"SCALAR"},
                         {"bufferView":0,"byteOffset":44,"componentType":5126,"count":1,"type":"VEC3"},
                         {"bufferView":0,"byteOffset":56,"componentType":5126,"count":1,"type":"VEC3"},
                         {"bufferView":0,"byteOffset":68,"componentType":5126,"count":1,"type":"VEC3"},
                         {"bufferView":0,"byteOffset":80,"componentType":5126,"count":1,"type":"VEC3"}],
            "bufferViews":[{"buffer":0,"byteLength":92}],"buffers":[{"byteLength":92}]}"#;
        let m = decode_content(&glb(json, &bin), Path::new("."), &DMat4::IDENTITY, [0.0; 3]).unwrap();
        let s = &m.splats[0];
        assert!(s.has_sh() && s.t2[0][3] as u32 & 3 == 2);
        // The DC colour without the band, clamped at 0 only.
        assert!(s.colour(0).iter().zip([0.5 + 0.282_094_8 * 0.1, 0.5 - 0.282_094_8 * 0.2, 0.5 + 0.282_094_8 * 0.3]).all(|(a, b)| (a - b).abs() < 0.5 / 1024.0));
        let sh = [s.sh[0][0], s.sh[1][0], s.sh[2][0]];
        let (c0, c1) = (0.282_094_8f32, 0.488_602_5f32);
        let dc = [0.1f32, -0.2, 0.3];
        for d in [[0.0, 0.0, 1.0], [0.6, 0.0, 0.8], [0.0, -1.0, 0.0], [0.48, 0.6, -0.64]] {
            let d = Vec3::from(d);
            let want = [0, 1, 2].map(|c| (0.5 + c0 * dc[c] - c1 * d.y * band[0][c] + c1 * d.z * band[1][c] - c1 * d.x * band[2][c]).max(0.0));
            // y-up (x, y, z) is z-up (x, −z, y).
            let got = splats::sh1_colour(&sh, Vec3::new(d.x, -d.z, d.y));
            assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-5), "{d}: {got:?} {want:?}");
        }
    }

    #[test]
    fn plain_splat_primitives_read_their_accessors() {
        let mut bin = Vec::new();
        let floats: [&[f32]; 4] = [&[1.0, 2.0, 3.0], &[0.0, -1.0, -2.0], &[0.0, 0.0, 0.0, 1.0], &[0.5]];
        for f in floats {
            for v in f {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        }
        let json = r#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
            "meshes":[{"primitives":[{"mode":0,"attributes":{"POSITION":0,"KHR_gaussian_splatting:SCALE":1,
              "KHR_gaussian_splatting:ROTATION":2,"KHR_gaussian_splatting:OPACITY":3},"extensions":{"KHR_gaussian_splatting":{}}}]}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":1,"type":"VEC3"},
                         {"bufferView":0,"byteOffset":12,"componentType":5126,"count":1,"type":"VEC3"},
                         {"bufferView":0,"byteOffset":24,"componentType":5126,"count":1,"type":"VEC4"},
                         {"bufferView":0,"byteOffset":40,"componentType":5126,"count":1,"type":"SCALAR"}],
            "bufferViews":[{"buffer":0,"byteLength":44}],"buffers":[{"byteLength":44}]}"#;
        let m = decode_content(&glb(json, &bin), Path::new("."), &DMat4::IDENTITY, [0.0; 3]).unwrap();
        assert_eq!(m.splat_count(), 1);
        // y-up (1, 2, 3) is z-up (1, −3, 2); log scales (0, −1, −2) likewise.
        let s = &m.splats[0];
        assert_eq!([s.t0[0][0], s.t0[0][1], s.t0[0][2]], [1.0, -3.0, 2.0]);
        assert!((s.t1[0][0] - 1.0).abs() < 1e-5 && (s.t2[0][0] - (-4.0f32).exp()).abs() < 1e-5 && (s.t2[0][2] - (-2.0f32).exp()).abs() < 1e-5);
        assert!((s.t1[0][3] - 0.5).abs() < 0.01);
    }

    #[test]
    fn linear_colours_are_encoded_for_display() {
        assert_eq!((linear_to_srgb(0.2159) * 255.0).round() as u8, 128);
        assert!((linear_to_srgb(1.0) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn box_mips_halve_down_to_one_texel_and_average() {
        // 5 × 2: levels 2 × 1 and 1 × 1; the odd column is dropped.
        let mut rgba = Vec::new();
        for v in [0u8, 40, 100, 200, 255, 0, 40, 100, 200, 255] {
            rgba.extend_from_slice(&[v, v, v, 255]);
        }
        let m = box_mips(5, 2, &rgba);
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].len(), 2 * 4);
        assert_eq!(&m[0][0..4], &[20, 20, 20, 255]);
        assert_eq!(&m[0][4..8], &[150, 150, 150, 255]);
        assert_eq!(&m[1][..], &[85, 85, 85, 255]);
        assert!(box_mips(1, 1, &[1, 2, 3, 4]).is_empty());
        // A tall image keeps halving its height after the width is 1.
        let tall = box_mips(1, 8, &[7; 32]);
        assert_eq!(tall.iter().map(Vec::len).collect::<Vec<_>>(), vec![16, 8, 4]);
    }

    #[test]
    fn base64_round_trip() {
        assert_eq!(decode_base64("aGFpdml6").unwrap(), b"haiviz");
        assert_eq!(decode_base64("aGFpdg==").unwrap(), b"haiv");
    }
}
