//! Gaussian splats, from the PLY layout 3DGS trainers write (Inria, Brush,
//! gsplat, nerfstudio): position, log-scale, rotation quaternion, logit
//! opacity and spherical-harmonic colour per vertex.
//!
//! Rendering is the usual: each splat is a screen-space ellipse from its 3D
//! covariance, alpha-blended back to front. Two things make it cheaper here
//! than in a perspective viewer.
//!
//! - **The projection is exact.** Under an orthographic camera the projection
//!   is affine, so the 2D covariance is J Σ Jᵀ with J the camera's linear
//!   part — no per-splat Jacobian approximation.
//! - **The sort depends only on the view direction.** Depth along a fixed
//!   direction does not change when the camera pans or zooms, so only
//!   rotation re-sorts. That runs on a worker thread; the order on screen
//!   lags a rotation by a frame or two, which shows as nothing at all.
//!
//! Splat data lives in float textures, fetched in the vertex shader by an
//! index that is the only per-instance attribute. A re-sort then uploads 4
//! bytes per splat, not the 50 the splat itself takes.
//!
//! Colour: the SH DC term and, where the splats have it, the first band
//! (degree 1) seen along the view direction, which under an orthographic
//! camera is the same for every splat (one uniform). Higher bands are read
//! past. Trainers put part of the shading and contrast into that band: drawn
//! without it, a model trained with SH degree 1 looks softer and blotchy (the
//! K2 substation, 2026-12-10: 6–10 grey levels off on average, 11% less local
//! contrast). Each splat's band is three half-float texels (r, g, b: the DC
//! colour unclamped and the band as a vector, see [`Sh1`]).
//!
//! Splats trained antialiased (Mip-Splatting's 2-D filter: Brush's `mip`
//! render mode, which its PLY comment `SplatRenderMode: mip` names, or SPZ's
//! antialiased flag) are drawn as they were trained: a 0.1 px² blur instead
//! of 0.3, and each splat's opacity scaled by √(det Σ / det(Σ + blur)), so a
//! splat smaller than a pixel adds what it covers, not a whole pixel. Drawn
//! the classic way they lose 2.5–3 dB at the training views (Gouwebrug,
//! 2026-12-06); classic splats drawn antialiased lose as much.
//!
//! The same renderer draws splats streamed from 3D Tiles: [`SplatAtlas`]
//! keeps every resident tile's splats in one set of textures, so a single
//! sort and a single draw cover all the tiles on screen and nothing seams
//! where two tiles meet. Tiles carry SPZ-compressed splats
//! ([`decode_spz`]) or plain glTF accessors.
//!
//! Georeferencing: a `scene.json` with `origin_rd` (and optionally
//! `horizontal_scale`) beside the PLY or up to three folders above it — the
//! file the haires splat pipeline trains from — places the splats in RD/NAP,
//! by `local = diag(s, s, 1) · (RD − origin)`. Without one the PLY's
//! coordinates are taken as world coordinates.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

use glam::{DVec3, Mat3, Quat, Vec3};
use miniquad::*;
use rayon::prelude::*;

use crate::raw_miniquad::ClipBox;

/// Width of the data textures. A power of two, so the index → texel
/// arithmetic in the shader is exact in `float`.
const TEX_W: usize = 4096;
const SH_C0: f32 = 0.282_094_8;
const SH_C1: f32 = 0.488_602_5;

/// One splat's colour with its first spherical-harmonic band, per channel
/// (r, g, b): the DC colour 0.5 + C0 · f_dc, not clamped, and C1 times the
/// band's three coefficients as a vector `v`, so that the colour seen looking
/// along the unit direction `d` (camera to splat) is `base + d · v`, clamped
/// to 0..1 (3DGS's `0.5 + C0 f_dc − C1 y k0 + C1 z k1 − C1 x k2`). The
/// vector is in the frame of the splats' centres: the file's, then viewer
/// space ([`sh1_through`]).
pub type Sh1 = [[f32; 4]; 3];

/// [`Sh1`] from the DC coefficients and the first band's, `k[c]` channel c's
/// three (m = −1, 0, 1, the order 3DGS trainers store them in).
pub fn sh1(dc: [f32; 3], k: [[f32; 3]; 3]) -> Sh1 {
    [0, 1, 2].map(|c| [0.5 + SH_C0 * dc[c], -SH_C1 * k[c][2], -SH_C1 * k[c][0], SH_C1 * k[c][1]])
}

/// The band's vectors carried through a linear map `l` from the splats'
/// frame: a direction `d` there is `l⁻¹ d'` normalised, so `v` becomes
/// `|det l|^⅓ · l⁻ᵀ v` (exact for a rotation with a uniform scale; the RD
/// scale's few 10⁻⁴ of anisotropy are left out).
pub fn sh1_through(l: &Mat3, sh: &Sh1) -> Sh1 {
    let det = l.determinant();
    if det == 0.0 || !det.is_finite() {
        return *sh;
    }
    let m = l.inverse().transpose() * det.abs().cbrt();
    sh.map(|t| {
        let v = m * Vec3::new(t[1], t[2], t[3]);
        [t[0], v.x, v.y, v.z]
    })
}

/// [`Sh1`]'s colour seen along `d` (unit), clamped, as the shader computes it.
#[cfg(test)]
pub fn sh1_colour(sh: &Sh1, d: Vec3) -> [f32; 3] {
    sh.map(|t| (t[0] + d.dot(Vec3::new(t[1], t[2], t[3]))).max(0.0))
}

/// Flags in the low two bits of [`SplatTexels::t2`]'s fourth component:
/// trained antialiased.
const FLAG_AA: u32 = 1;
/// Has a first SH band in [`SplatTexels::sh`].
const FLAG_SH: u32 = 2;
/// Colour channels in the texels: 12 bits each, steps of 1/1024 from 0 to
/// just under 4. Trainers clamp a splat's colour at 0 only; the over-bright
/// ones (above 1, 59 % of a Brush drone model's) add up to the light ballast
/// and gravel they were trained on.
const COLOUR_STEP: f32 = 1024.0;
const COLOUR_MAX: u32 = 4095;

#[derive(Clone, Debug, PartialEq)]
pub struct Georef {
    pub offset: [f64; 3],
    pub horizontal_scale: f64,
    /// The file it came from; `None` means the PLY's own coordinates.
    pub source: Option<PathBuf>,
}

impl Georef {
    pub const IDENTITY: Georef = Georef { offset: [0.0; 3], horizontal_scale: 1.0, source: None };

    pub fn to_world(&self, p: [f32; 3]) -> DVec3 {
        let s = self.horizontal_scale;
        DVec3::new(
            p[0] as f64 / s + self.offset[0],
            p[1] as f64 / s + self.offset[1],
            p[2] as f64 + self.offset[2],
        )
    }

    /// Look for a `scene.json` with `origin_rd` beside `ply` or above it.
    pub fn find(ply: &Path) -> Georef {
        let mut dir = ply.parent();
        for _ in 0..4 {
            let Some(d) = dir else { break };
            let p = d.join("scene.json");
            if let Some(g) = std::fs::read(&p)
                .ok()
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .and_then(|j| Georef::from_scene_json(&j, &p))
            {
                return g;
            }
            dir = d.parent();
        }
        Georef::IDENTITY
    }

    fn from_scene_json(j: &serde_json::Value, path: &Path) -> Option<Georef> {
        let o = j.get("origin_rd")?.as_array()?;
        if o.len() < 2 {
            return None;
        }
        let z = o.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let s = j.get("horizontal_scale").and_then(|v| v.as_f64()).filter(|s| *s > 0.0).unwrap_or(1.0);
        Some(Georef { offset: [o[0].as_f64()?, o[1].as_f64()?, z], horizontal_scale: s, source: Some(path.to_path_buf()) })
    }
}

/// Splats as read from the file, in its own frame.
pub struct SplatFile {
    pub path: PathBuf,
    pub local: Vec<[f32; 3]>,
    /// Upper triangle of the 3D covariance: xx, xy, xz, yy, yz, zz.
    pub cov: Vec<[f32; 6]>,
    /// Colour and alpha as [`SplatRow`]'s.
    pub rgba: Vec<[f32; 4]>,
    /// The first SH band, one per splat; empty when the PLY has none.
    pub sh: Vec<Sh1>,
    /// Splats skipped as fully transparent.
    pub dropped: usize,
    pub georef: Georef,
    /// Trained antialiased: the PLY's comment `SplatRenderMode: mip`.
    pub antialiased: bool,
}

#[derive(Clone, Copy)]
enum PlyType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl PlyType {
    fn parse(s: &str) -> Option<PlyType> {
        Some(match s {
            "char" | "int8" => PlyType::I8,
            "uchar" | "uint8" => PlyType::U8,
            "short" | "int16" => PlyType::I16,
            "ushort" | "uint16" => PlyType::U16,
            "int" | "int32" => PlyType::I32,
            "uint" | "uint32" => PlyType::U32,
            "float" | "float32" => PlyType::F32,
            "double" | "float64" => PlyType::F64,
            _ => return None,
        })
    }
    fn size(self) -> usize {
        match self {
            PlyType::I8 | PlyType::U8 => 1,
            PlyType::I16 | PlyType::U16 => 2,
            PlyType::I32 | PlyType::U32 | PlyType::F32 => 4,
            PlyType::F64 => 8,
        }
    }
    fn read(self, b: &[u8]) -> f32 {
        match self {
            PlyType::I8 => b[0] as i8 as f32,
            PlyType::U8 => b[0] as f32,
            PlyType::I16 => i16::from_le_bytes([b[0], b[1]]) as f32,
            PlyType::U16 => u16::from_le_bytes([b[0], b[1]]) as f32,
            PlyType::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            PlyType::U32 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            PlyType::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            PlyType::F64 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32,
        }
    }
}

struct PlyElement {
    name: String,
    count: usize,
    /// (name, type, byte offset in the record)
    props: Vec<(String, PlyType, usize)>,
    stride: usize,
    has_list: bool,
}

impl PlyElement {
    fn prop(&self, name: &str) -> Option<(PlyType, usize)> {
        self.props.iter().find(|p| p.0 == name).map(|p| (p.1, p.2))
    }
}

/// Whether a PLY is Gaussian splats rather than an ordinary point cloud or
/// mesh — what decides which loader a dropped `.ply` goes to.
pub fn is_splat_ply(path: &Path) -> bool {
    let Ok(f) = std::fs::File::open(path) else { return false };
    let mut r = BufReader::new(f);
    match read_header(&mut r) {
        Ok((elements, _)) => elements
            .iter()
            .any(|e| e.name == "vertex" && e.prop("scale_0").is_some() && e.prop("rot_0").is_some() && e.prop("opacity").is_some()),
        Err(_) => false,
    }
}

/// The elements and the comment lines (without `comment `).
fn read_header(r: &mut impl BufRead) -> Result<(Vec<PlyElement>, Vec<String>), String> {
    let mut line = String::new();
    let next = |r: &mut dyn BufRead, line: &mut String| -> Result<(), String> {
        line.clear();
        let n = r.read_line(line).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("PLY header ends early".into());
        }
        Ok(())
    };
    next(r, &mut line)?;
    if line.trim() != "ply" {
        return Err("not a PLY file".into());
    }
    let mut elements: Vec<PlyElement> = Vec::new();
    let mut comments = Vec::new();
    let mut binary_le = false;
    loop {
        next(r, &mut line)?;
        let mut w = line.split_whitespace();
        match w.next() {
            Some("format") => {
                let f = w.next().unwrap_or("");
                if f != "binary_little_endian" {
                    return Err(format!("PLY format {f} is not supported, only binary_little_endian"));
                }
                binary_le = true;
            }
            Some("element") => {
                let name = w.next().unwrap_or("").to_string();
                let count = w.next().and_then(|c| c.parse().ok()).ok_or("bad PLY element line")?;
                elements.push(PlyElement { name, count, props: Vec::new(), stride: 0, has_list: false });
            }
            Some("property") => {
                let e = elements.last_mut().ok_or("PLY property before any element")?;
                let t = w.next().unwrap_or("");
                if t == "list" {
                    e.has_list = true;
                    continue;
                }
                let ty = PlyType::parse(t).ok_or_else(|| format!("unknown PLY type {t}"))?;
                let name = w.next().unwrap_or("").to_string();
                e.props.push((name, ty, e.stride));
                e.stride += ty.size();
            }
            Some("comment") => comments.push(line.trim_end()["comment".len()..].trim().to_string()),
            Some("end_header") => break,
            _ => {}
        }
    }
    if !binary_le {
        return Err("PLY has no format line".into());
    }
    Ok((elements, comments))
}

/// One splat: centre, covariance (xx, xy, xz, yy, yz, zz) and colour: red,
/// green and blue as trainers have them (sRGB, at least 0, not clamped at 1:
/// 0.5 + C0·DC), alpha linear in 0..1.
pub type SplatRow = ([f32; 3], [f32; 6], [f32; 4]);

/// Σ = (R S)(R S)ᵀ, as its upper triangle. `scale` is linear, not log.
pub fn covariance(scale: Vec3, q: Quat) -> [f32; 6] {
    let q = if q.length_squared() > 0.0 { q.normalize() } else { Quat::IDENTITY };
    let m = Mat3::from_quat(q) * Mat3::from_diagonal(scale);
    let c = m * m.transpose();
    [c.x_axis.x, c.y_axis.x, c.z_axis.x, c.y_axis.y, c.z_axis.y, c.z_axis.z]
}

/// `L Σ Lᵀ`: a covariance carried through a linear map.
pub fn transform_covariance(l: &Mat3, v: [f32; 6]) -> [f32; 6] {
    let s = Mat3::from_cols(Vec3::new(v[0], v[1], v[2]), Vec3::new(v[1], v[3], v[4]), Vec3::new(v[2], v[4], v[5]));
    let c = *l * s * l.transpose();
    [c.x_axis.x, c.y_axis.x, c.z_axis.x, c.y_axis.y, c.z_axis.y, c.z_axis.z]
}

/// Splats in the layout the shader reads: three texels each, and three more
/// for the first SH band.
/// `t0` = centre (viewer space) and red and green, 12 bits each, packed as
/// r·4096 + g; `t1` = xx, xy, xz, alpha; `t2` = yy, yz, zz, and blue and the
/// flags as b·4 + flags, the flags 1 for a splat trained antialiased (0
/// classic) plus 2 for one with an SH band. A channel's 12 bits are its colour
/// in steps of 1/1024 (`COLOUR_STEP`), so 1 is exact and colours up to 4 fit. `sh` =
/// the band per channel ([`Sh1`], viewer space): empty when no splat has one,
/// else one per splat (zeros where the flag is off).
#[derive(Default)]
pub struct SplatTexels {
    pub t0: Vec<[f32; 4]>,
    pub t1: Vec<[f32; 4]>,
    pub t2: Vec<[f32; 4]>,
    pub sh: [Vec<[f32; 4]>; 3],
}

impl SplatTexels {
    pub fn len(&self) -> usize {
        self.t0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.t0.is_empty()
    }
    /// Whether any splat has an SH band.
    pub fn has_sh(&self) -> bool {
        !self.sh[0].is_empty()
    }
    pub fn push(&mut self, center: [f32; 3], v: [f32; 6], rgba: [f32; 4]) {
        let [r, g, b] = [rgba[0], rgba[1], rgba[2]].map(|c| ((c.max(0.0) * COLOUR_STEP).round() as u32).min(COLOUR_MAX));
        self.t0.push([center[0], center[1], center[2], (r * 4096 + g) as f32]);
        self.t1.push([v[0], v[1], v[2], rgba[3]]);
        self.t2.push([v[3], v[4], v[5], (b * 4) as f32]);
        if self.has_sh() {
            for c in &mut self.sh {
                c.push([0.0; 4]);
            }
        }
    }
    /// [`push`](Self::push) with the splat's first SH band (viewer space);
    /// `rgba` is still its DC colour, for the band's absence.
    pub fn push_sh(&mut self, center: [f32; 3], v: [f32; 6], rgba: [f32; 4], sh: &Sh1) {
        let i = self.t0.len();
        self.push(center, v, rgba);
        // The first band: zeros for the splats before it.
        for (c, t) in self.sh.iter_mut().zip(sh) {
            c.resize(i + 1, [0.0; 4]);
            c[i] = *t;
        }
        self.t2[i][3] = with_flag(self.t2[i][3], FLAG_SH);
    }
    /// Mark every splat as trained antialiased.
    pub fn set_antialiased(&mut self) {
        for t in &mut self.t2 {
            t[3] = with_flag(t[3], FLAG_AA);
        }
    }
    pub fn append(&mut self, mut other: SplatTexels) {
        if self.has_sh() != other.has_sh() {
            let (n, m) = (self.len(), other.len());
            for c in &mut self.sh {
                c.resize(n, [0.0; 4]);
            }
            for c in &mut other.sh {
                c.resize(m, [0.0; 4]);
            }
        }
        self.t0.append(&mut other.t0);
        self.t1.append(&mut other.t1);
        self.t2.append(&mut other.t2);
        for (a, b) in self.sh.iter_mut().zip(&mut other.sh) {
            a.append(b);
        }
    }

    /// Splat `i`'s colour as the texels hold it (without its band).
    #[cfg(test)]
    pub fn colour(&self, i: usize) -> [f32; 3] {
        let (rg, b) = (self.t0[i][3] as u32, self.t2[i][3] as u32 >> 2);
        [rg >> 12, rg & 4095, b].map(|q| q as f32 / COLOUR_STEP)
    }
}

/// The flags of a `t2` texel's fourth component.
fn flags(w: f32) -> u32 {
    w as u32 & 3
}

/// A `t2` texel's fourth component with `flag` set, its colour kept.
fn with_flag(w: f32, flag: u32) -> f32 {
    (w as u32 | flag) as f32
}

/// Decoded splats in their file's frame: one row each, their first SH band
/// (empty when they have none) and whether they were trained antialiased.
#[derive(Default)]
pub struct SplatSet {
    pub rows: Vec<SplatRow>,
    pub sh: Vec<Sh1>,
    pub antialiased: bool,
}

/// Decode an SPZ blob (Niantic's compressed splats, gzipped), as
/// `KHR_gaussian_splatting_compression_spz` embeds it, into the file's own
/// frame — the glTF accessor space, with no axis change. Versions 2 and 3;
/// the first spherical-harmonic band is kept, higher ones skipped, like the
/// PLY's. Also whether the splats were trained antialiased (the header's flag
/// 0x1).
pub fn decode_spz(gz: &[u8]) -> Result<SplatSet, String> {
    let mut raw = Vec::new();
    flate2::read::GzDecoder::new(gz).read_to_end(&mut raw).map_err(|e| format!("SPZ: {e}"))?;
    if raw.len() < 16 || raw[0..4] != 0x5053_474e_u32.to_le_bytes() {
        return Err("SPZ: not an SPZ stream".into());
    }
    let version = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let n = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    let (sh_degree, frac, antialiased) = (raw[12], raw[13], raw[14] & 1 != 0);
    if !(2..=3).contains(&version) {
        return Err(format!("SPZ version {version} is not supported (2 and 3 are)"));
    }
    let rot_size = if version == 2 { 3 } else { 4 };
    let sh_dim = match sh_degree {
        0 => 0,
        1 => 3,
        2 => 8,
        3 => 15,
        d => return Err(format!("SPZ: spherical-harmonic degree {d}")),
    };
    let need = 16 + n * (9 + 1 + 3 + 3 + rot_size + sh_dim * 3);
    if raw.len() < need {
        return Err(format!("SPZ: {} bytes for {n} splats, {need} needed", raw.len()));
    }
    let pos = &raw[16..16 + 9 * n];
    let alpha = &raw[16 + 9 * n..16 + 10 * n];
    let color = &raw[16 + 10 * n..16 + 13 * n];
    let scale = &raw[16 + 13 * n..16 + 16 * n];
    let rot = &raw[16 + 16 * n..16 + (16 + rot_size) * n];
    // Per splat its coefficients, each r, g, b (the channel the inner axis),
    // as bytes (x − 128) / 128.
    let shb = &raw[16 + (16 + rot_size) * n..16 + (16 + rot_size + 3 * sh_dim) * n];
    let step = 1.0 / (1u32 << frac) as f32;
    let decoded: Vec<(SplatRow, Option<Sh1>)> = (0..n)
        .into_par_iter()
        .filter_map(|i| {
            let a = alpha[i];
            if a == 0 {
                return None;
            }
            let p = [0, 1, 2].map(|k| {
                let b = &pos[9 * i + 3 * k..];
                // 24-bit two's complement, sign-extended through the top byte.
                (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 * step
            });
            let s = Vec3::new(
                (scale[3 * i] as f32 / 16.0 - 10.0).exp(),
                (scale[3 * i + 1] as f32 / 16.0 - 10.0).exp(),
                (scale[3 * i + 2] as f32 / 16.0 - 10.0).exp(),
            );
            let q = if version == 2 {
                let r = &rot[3 * i..3 * i + 3];
                let v = Vec3::new(r[0] as f32, r[1] as f32, r[2] as f32) / 127.5 - Vec3::ONE;
                Quat::from_xyzw(v.x, v.y, v.z, (1.0 - v.length_squared()).max(0.0).sqrt())
            } else {
                // Smallest three: 2 bits name the largest component, the
                // others are 9 bits of magnitude over 1/√2 and a sign bit.
                let r = &rot[4 * i..4 * i + 4];
                let mut comp = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
                let largest = (comp >> 30) as usize;
                let mut q = [0f32; 4];
                let mut sum = 0.0;
                for k in (0..4).rev() {
                    if k == largest {
                        continue;
                    }
                    let mag = (comp & 511) as f32 / 511.0 * std::f32::consts::FRAC_1_SQRT_2;
                    q[k] = if (comp >> 9) & 1 == 1 { -mag } else { mag };
                    sum += q[k] * q[k];
                    comp >>= 10;
                }
                q[largest] = (1.0 - sum).max(0.0).sqrt();
                Quat::from_xyzw(q[0], q[1], q[2], q[3])
            };
            // Colour is the DC coefficient over a fixed range: f = (c − ½)/0.15.
            let dc = [0, 1, 2].map(|k| (color[3 * i + k] as f32 / 255.0 - 0.5) / 0.15);
            let rgb = dc.map(|f| (0.5 + SH_C0 * f).max(0.0));
            let sh = (sh_dim > 0).then(|| {
                let b = &shb[3 * sh_dim * i..];
                let k = |j: usize, c: usize| (b[3 * j + c] as f32 - 128.0) / 128.0;
                sh1(dc, [0, 1, 2].map(|c| [k(0, c), k(1, c), k(2, c)]))
            });
            Some(((p, covariance(s, q), [rgb[0], rgb[1], rgb[2], a as f32 / 255.0]), sh))
        })
        .collect();
    let mut out = SplatSet { antialiased, ..Default::default() };
    for (row, sh) in decoded {
        out.rows.push(row);
        out.sh.extend(sh);
    }
    Ok(out)
}

pub fn read_ply(path: &Path) -> Result<SplatFile, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut r = BufReader::with_capacity(1 << 22, f);
    let (elements, comments) = read_header(&mut r)?;
    let antialiased = comments.iter().any(|c| c == "SplatRenderMode: mip");
    if elements.iter().any(|e| e.name == "chunk") {
        return Err("compressed PLY (SuperSplat) is not supported yet — export an uncompressed PLY".into());
    }
    // Elements before the vertices are skipped; only fixed-size ones can be.
    for e in &elements {
        if e.name == "vertex" {
            break;
        }
        if e.has_list {
            return Err(format!("PLY element {} before the vertices has list properties", e.name));
        }
        std::io::copy(&mut (&mut r).take((e.count * e.stride) as u64), &mut std::io::sink()).map_err(|e| e.to_string())?;
    }
    let v = elements.iter().find(|e| e.name == "vertex").ok_or("PLY has no vertex element")?;
    if v.has_list {
        return Err("PLY vertices have list properties".into());
    }
    let need = |n: &str| v.prop(n).ok_or_else(|| format!("not a Gaussian-splat PLY: no {n} property"));
    let pos = [need("x")?, need("y")?, need("z")?];
    let scale = [need("scale_0")?, need("scale_1")?, need("scale_2")?];
    let rot = [need("rot_0")?, need("rot_1")?, need("rot_2")?, need("rot_3")?];
    let opacity = need("opacity")?;
    // DC colour; plain 8-bit colour as a fallback some exporters write.
    let dc = match (v.prop("f_dc_0"), v.prop("f_dc_1"), v.prop("f_dc_2")) {
        (Some(a), Some(b), Some(c)) => Some([a, b, c]),
        _ => None,
    };
    let rgb8 = match (v.prop("red"), v.prop("green"), v.prop("blue")) {
        (Some(a), Some(b), Some(c)) => Some([a, b, c]),
        _ => None,
    };
    // The first SH band: f_rest_ is channel-major (Inria's layout, which
    // Brush and gsplat write too), K coefficients per channel, the band's
    // three first.
    let n_rest = (0..).take_while(|i| v.prop(&format!("f_rest_{i}")).is_some()).count();
    let rest: Option<[[(PlyType, usize); 3]; 3]> = match dc {
        Some(_) if n_rest >= 9 && n_rest % 3 == 0 => {
            let k = n_rest / 3;
            Some([0, 1, 2].map(|c| [0, 1, 2].map(|j| v.prop(&format!("f_rest_{}", c * k + j)).unwrap())))
        }
        _ => None,
    };

    let mut local = Vec::with_capacity(v.count);
    let mut cov = Vec::with_capacity(v.count);
    let mut rgba = Vec::with_capacity(v.count);
    let mut sh = Vec::with_capacity(if rest.is_some() { v.count } else { 0 });
    let mut dropped = 0;
    const BATCH: usize = 1 << 16;
    let mut buf = vec![0u8; BATCH * v.stride];
    let mut left = v.count;
    while left > 0 {
        let n = left.min(BATCH);
        let bytes = &mut buf[..n * v.stride];
        r.read_exact(bytes).map_err(|e| format!("{}: {e} (file shorter than its header says)", path.display()))?;
        let rows: Vec<Option<(SplatRow, Option<Sh1>)>> = bytes
            .par_chunks_exact(v.stride)
            .map(|rec| {
                let g = |(t, o): (PlyType, usize)| t.read(&rec[o..]);
                let alpha = 1.0 / (1.0 + (-g(opacity)).exp());
                // NaN opacity is dropped along with the transparent.
                if alpha.is_nan() || alpha < 1.0 / 255.0 {
                    return None;
                }
                let p = [g(pos[0]), g(pos[1]), g(pos[2])];
                if !p.iter().all(|c| c.is_finite()) {
                    return None;
                }
                let s = Vec3::new(g(scale[0]).exp(), g(scale[1]).exp(), g(scale[2]).exp());
                let q = Quat::from_xyzw(g(rot[1]), g(rot[2]), g(rot[3]), g(rot[0]));
                let rgb = match (dc, rgb8) {
                    (Some(dc), _) => [0, 1, 2].map(|k| (0.5 + SH_C0 * g(dc[k])).max(0.0)),
                    (None, Some(c8)) => [0, 1, 2].map(|k| g(c8[k]).clamp(0.0, 255.0) / 255.0),
                    _ => [200.0 / 255.0; 3],
                };
                let band = dc.zip(rest).map(|(dc, k)| sh1(dc.map(g), k.map(|c| c.map(g))));
                Some(((p, covariance(s, q), [rgb[0], rgb[1], rgb[2], alpha]), band))
            })
            .collect();
        for row in rows {
            match row {
                Some(((p, c, col), band)) => {
                    local.push(p);
                    cov.push(c);
                    rgba.push(col);
                    sh.extend(band);
                }
                None => dropped += 1,
            }
        }
        left -= n;
    }
    if local.is_empty() {
        return Err("the PLY has no visible splats".into());
    }
    Ok(SplatFile { path: path.to_path_buf(), local, cov, rgba, sh, dropped, georef: Georef::find(path), antialiased })
}

impl SplatFile {
    /// World box of the bulk of the splats, 0.5th to 99.5th percentile per
    /// axis. Trainers leave a haze of floaters kilometres out; framing on the
    /// full extent would shrink the scene to a dot.
    pub fn core_bounds(&self) -> (DVec3, DVec3) {
        let mut lo = [0f32; 3];
        let mut hi = [0f32; 3];
        let n = self.local.len();
        let (a, b) = (n / 200, (n - 1) - n / 200);
        for k in 0..3 {
            let mut v: Vec<f32> = self.local.iter().map(|p| p[k]).collect();
            lo[k] = *v.select_nth_unstable_by(a, f32::total_cmp).1;
            hi[k] = *v.select_nth_unstable_by(b, f32::total_cmp).1;
        }
        (self.georef.to_world(lo), self.georef.to_world(hi))
    }
}

/// An RGBA32F texture, made by miniquad (which owns and frees it) and
/// allocated through raw GL, since miniquad offers only half floats.
/// Positions in half float would be centimetres off a few tens of metres out.
/// Its contents are undefined until [`upload_texels`] fills them.
fn float_texture(ctx: &mut dyn RenderingBackend, w: usize, h: usize) -> TextureId {
    let tex = ctx.new_texture(
        TextureAccess::Static,
        TextureSource::Empty,
        TextureParams {
            format: TextureFormat::RGBA16F,
            wrap: TextureWrap::Clamp,
            min_filter: FilterMode::Nearest,
            mag_filter: FilterMode::Nearest,
            mipmap_filter: MipmapFilterMode::None,
            width: w as u32,
            height: h as u32,
            ..Default::default()
        },
    );
    with_raw_texture(ctx, tex, |_| unsafe {
        use miniquad::gl::*;
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F as GLint, w as GLint, h as GLint, 0, GL_RGBA, GL_FLOAT, std::ptr::null());
    });
    tex
}

/// An RGBA16F texture for the SH bands: half floats hold a colour and its
/// band to a few 10⁻⁴, and take half the memory. Filled from `f32`s like the
/// others ([`upload_texels`]: GL converts).
fn half_texture(ctx: &mut dyn RenderingBackend, w: usize, h: usize) -> TextureId {
    ctx.new_texture(
        TextureAccess::Static,
        TextureSource::Empty,
        TextureParams {
            format: TextureFormat::RGBA16F,
            wrap: TextureWrap::Clamp,
            min_filter: FilterMode::Nearest,
            mag_filter: FilterMode::Nearest,
            mipmap_filter: MipmapFilterMode::None,
            width: w as u32,
            height: h as u32,
            ..Default::default()
        },
    )
}

/// Run raw GL with `tex` bound, then put the binding back exactly as found:
/// miniquad caches it and would otherwise skip a bind it believes is already
/// in place.
pub(crate) fn with_raw_texture(ctx: &mut dyn RenderingBackend, tex: TextureId, f: impl FnOnce(u32)) {
    const GL_TEXTURE_BINDING_2D: u32 = 0x8069;
    // Irrefutable where miniquad is built without Metal.
    #[allow(irrefutable_let_patterns)]
    if let RawId::OpenGl(id) = unsafe { ctx.texture_raw_id(tex) } {
        unsafe {
            use miniquad::gl::*;
            let mut prev: GLint = 0;
            glGetIntegerv(GL_TEXTURE_BINDING_2D, &mut prev);
            glBindTexture(GL_TEXTURE_2D, id);
            f(id);
            glBindTexture(GL_TEXTURE_2D, prev as GLuint);
        }
    }
}

/// Write texels `start..start + data.len()` of a `TEX_W`-wide float texture:
/// a partial first row, whole rows, a partial last row.
fn upload_texels(ctx: &mut dyn RenderingBackend, tex: TextureId, start: usize, data: &[[f32; 4]]) {
    with_raw_texture(ctx, tex, |_| {
        let mut i = 0;
        while i < data.len() {
            let (row, col) = ((start + i) / TEX_W, (start + i) % TEX_W);
            let (w, h) = if col == 0 && data.len() - i >= TEX_W {
                (TEX_W, (data.len() - i) / TEX_W)
            } else {
                ((TEX_W - col).min(data.len() - i), 1)
            };
            unsafe {
                use miniquad::gl::*;
                glTexSubImage2D(
                    GL_TEXTURE_2D,
                    0,
                    col as GLint,
                    row as GLint,
                    w as GLint,
                    h as GLint,
                    GL_RGBA,
                    GL_FLOAT,
                    data[i..].as_ptr() as *const _,
                );
            }
            i += w * h;
        }
    });
}

/// Back-to-front order along `front`, as the `float` indices the shader
/// reads. Keys pack the depth's sortable bits above the index, so one
/// parallel `u64` sort does it.
/// The splats a viewer-space ray `o + t d` (`d` unit length) passes close
/// enough to show through, appended as `(t, alpha)`: `t` where the splat is
/// densest along the ray, alpha what it adds to the pixel there.
///
/// Under an orthographic camera the screen-space Gaussian the shader draws is
/// exactly the 3D one's minimum Mahalanobis distance along the ray, so this
/// is what was drawn, cut-offs included. The shader's blur (0.3 px², 0.1 for
/// antialiased splats) is added as 0.3 (0.1) mpp² to the 3D covariance: an
/// isotropic term projects onto the screen unchanged. An antialiased splat's
/// opacity is scaled as the shader scales it, by the ratio of the determinants
/// of its screen covariance without and with the blur. `crop` is the box
/// centres must lie in, when one applies.
pub fn ray_candidates(tex: &SplatTexels, o: Vec3, d: Vec3, mpp: f32, clip: ClipBox, crop: Option<(Vec3, Vec3)>, out: &mut Vec<(f32, f32)>) {
    // The screen's axes, for the screen covariance of antialiased splats.
    let u = d.any_orthonormal_vector();
    let v = d.cross(u);
    let found: Vec<(f32, f32)> = (0..tex.len())
        .into_par_iter()
        .filter_map(|i| {
            let [cx, cy, cz, _] = tex.t0[i];
            let mu = Vec3::new(cx, cy, cz);
            if !clip.contains(mu.to_array()) || crop.is_some_and(|(lo, hi)| mu.cmplt(lo).any() || mu.cmpgt(hi).any()) {
                return None;
            }
            // From the ray's closest point to the centre: |p|² − (p·d)² would
            // cancel away the centimetres a few hundred metres out in f32.
            let tc = (mu - o).dot(d);
            let q = o + d * tc - mu;
            let ([xx, xy, xz, alpha], [yy, yz, zz, fl]) = (tex.t1[i], tex.t2[i]);
            let aa = flags(fl) & FLAG_AA != 0;
            let blur = if aa { 0.1 } else { 0.3 } * mpp * mpp;
            let alpha = if aa {
                let s = Mat3::from_cols(Vec3::new(xx, xy, xz), Vec3::new(xy, yy, yz), Vec3::new(xz, yz, zz));
                let (su, sv) = (s * u, s * v);
                let (a, b, c) = (u.dot(su), u.dot(sv), v.dot(sv));
                alpha * ((a * c - b * b).max(0.0) / ((a + blur) * (c + blur) - b * b)).sqrt()
            } else {
                alpha
            };
            let (xx, yy, zz) = (xx + blur, yy + blur, zz + blur);
            // Beyond three sigma of the widest axis, nothing is drawn.
            if q.length_squared() > 9.0 * (xx + yy + zz) {
                return None;
            }
            let cov = Mat3::from_cols(Vec3::new(xx, xy, xz), Vec3::new(xy, yy, yz), Vec3::new(xz, yz, zz));
            if cov.determinant() <= 0.0 {
                return None;
            }
            let inv = cov.inverse();
            let (ad, aq) = (inv * d, inv * q);
            let dad = d.dot(ad);
            if dad <= 0.0 || !dad.is_finite() {
                return None;
            }
            let qad = q.dot(ad);
            let m2 = q.dot(aq) - qad * qad / dad;
            if m2 > 9.0 {
                return None;
            }
            let a = alpha * (-0.5 * m2.max(0.0)).exp();
            (a >= 1.0 / 255.0).then_some((tc - qad / dad, a))
        })
        .collect();
    out.extend(found);
}

/// Where the splats along a ray reach half opacity together, front to back:
/// the median depth 3DGS work takes as a splat scene's surface. `None` when
/// they never do — the pixel is more background than splat.
pub fn median_depth(cands: &mut [(f32, f32)]) -> Option<f32> {
    cands.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut through = 1.0f32;
    for &(t, a) in cands.iter() {
        through *= 1.0 - a;
        if through <= 0.5 {
            return Some(t);
        }
    }
    None
}

fn sort_order(centers: &[[f32; 3]], front: [f32; 3]) -> Vec<f32> {
    let f = Vec3::from(front);
    let mut keys: Vec<u64> = centers
        .par_iter()
        .enumerate()
        .map(|(i, c)| {
            // Farthest first: ascending in −depth.
            let d = -Vec3::from(*c).dot(f);
            let b = d.to_bits();
            let ord = if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 };
            ((ord as u64) << 32) | i as u64
        })
        .collect();
    keys.par_sort_unstable();
    keys.par_iter().map(|k| (*k & 0xFFFF_FFFF) as f32).collect()
}

/// [`sort_order`] over several tiles' splats at once, each at its own base
/// in the atlas.
fn sort_segments(segs: &[(Arc<SplatTexels>, usize)], front: [f32; 3]) -> Vec<f32> {
    let f = Vec3::from(front);
    let mut keys: Vec<u64> = Vec::with_capacity(segs.iter().map(|(t, _)| t.len()).sum());
    for (t, base) in segs {
        keys.par_extend(t.t0.par_iter().enumerate().map(|(i, c)| {
            let d = -Vec3::new(c[0], c[1], c[2]).dot(f);
            let b = d.to_bits();
            let ord = if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 };
            ((ord as u64) << 32) | (base + i) as u64
        }));
    }
    keys.par_sort_unstable();
    keys.par_iter().map(|k| (*k & 0xFFFF_FFFF) as f32).collect()
}

/// The most rows the atlas grows to: 4096 × 4096 splats is where a `float`
/// index stops being exact (2²⁴).
const ATLAS_MAX_ROWS: usize = 4096;

/// Free runs of atlas slots, `(start, len)`, sorted by start and merged.
#[derive(Default)]
struct Slots {
    free: Vec<(usize, usize)>,
}

impl Slots {
    /// First fit.
    fn alloc(&mut self, n: usize) -> Option<usize> {
        let k = self.free.iter().position(|&(_, len)| len >= n)?;
        let (start, len) = self.free[k];
        if len == n {
            self.free.remove(k);
        } else {
            self.free[k] = (start + n, len - n);
        }
        Some(start)
    }

    fn free(&mut self, start: usize, n: usize) {
        if n == 0 {
            return;
        }
        let k = self.free.partition_point(|&(s, _)| s < start);
        self.free.insert(k, (start, n));
        // Merge with the neighbours it touches.
        if k + 1 < self.free.len() && self.free[k].0 + self.free[k].1 == self.free[k + 1].0 {
            self.free[k].1 += self.free[k + 1].1;
            self.free.remove(k + 1);
        }
        if k > 0 && self.free[k - 1].0 + self.free[k - 1].1 == self.free[k].0 {
            self.free[k - 1].1 += self.free[k].1;
            self.free.remove(k);
        }
    }
}

struct SortReq {
    front: [f32; 3],
    /// Tile ids, sorted, that the order covers.
    sel: Vec<usize>,
    segs: Vec<(Arc<SplatTexels>, usize)>,
}

struct SortRes {
    order: Vec<f32>,
    front: [f32; 3],
    sel: Vec<usize>,
}

/// Splats streamed from tiles, in one set of textures with one draw order.
///
/// Every resident tile owns a run of texel slots; a sort over the tiles on
/// screen produces one order for one instanced draw, so splats blend in the
/// right order across tile borders. The textures grow by doubling (re-filled
/// from the tiles' CPU copies) up to [`ATLAS_MAX_ROWS`].
///
/// The order on screen refers to slots, so a tile it covers must keep its
/// slot until a newer order no longer does: [`SplatAtlas::protects`] tells
/// eviction which tiles those are.
pub struct SplatAtlas {
    textures: Option<[TextureId; 3]>,
    /// The SH bands' textures, made when the first tile with bands arrives.
    sh_textures: Option<[TextureId; 3]>,
    /// Bound in their place until then.
    no_sh: TextureId,
    rows: usize,
    slots: Slots,
    quad: BufferId,
    quad_idx: BufferId,
    order: Option<(BufferId, usize)>,
    pipeline: Pipeline,
    sort_tx: Option<mpsc::Sender<SortReq>>,
    sort_rx: mpsc::Receiver<SortRes>,
    /// What the order on screen covers, and how many splats it draws.
    shown_sel: Vec<usize>,
    shown_count: usize,
    shown_front: [f32; 3],
    pending_sel: Option<Vec<usize>>,
}

impl SplatAtlas {
    pub fn new(ctx: &mut dyn RenderingBackend) -> SplatAtlas {
        let corners: [[f32; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        let quad = ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Immutable, BufferSource::slice(&corners));
        let quad_idx = ctx.new_buffer(BufferType::IndexBuffer, BufferUsage::Immutable, BufferSource::slice(&[0u16, 1, 2, 0, 2, 3]));
        let (sort_tx, req_rx) = mpsc::channel::<SortReq>();
        let (res_tx, sort_rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("tile-splat-sort".into())
            .spawn(move || {
                while let Ok(mut r) = req_rx.recv() {
                    while let Ok(newer) = req_rx.try_recv() {
                        r = newer;
                    }
                    let order = sort_segments(&r.segs, r.front);
                    if res_tx.send(SortRes { order, front: r.front, sel: r.sel }).is_err() {
                        break;
                    }
                }
            })
            .expect("cannot spawn the splat sort thread");
        SplatAtlas {
            textures: None,
            sh_textures: None,
            no_sh: half_texture(ctx, 1, 1),
            rows: 0,
            slots: Slots::default(),
            quad,
            quad_idx,
            order: None,
            pipeline: splat_pipeline(ctx),
            sort_tx: Some(sort_tx),
            sort_rx,
            shown_sel: Vec::new(),
            shown_count: 0,
            shown_front: [0.0; 3],
            pending_sel: None,
        }
    }

    /// Splats drawn by the order on screen.
    pub fn shown(&self) -> usize {
        self.shown_count
    }

    /// `n` slots, first fit. `None` when no run is long enough: grow, or
    /// evict.
    pub fn alloc(&mut self, n: usize) -> Option<usize> {
        self.slots.alloc(n)
    }

    pub fn free(&mut self, start: usize, n: usize) {
        self.slots.free(start, n);
    }

    /// Double the textures (at least enough for `n` more splats), refilling
    /// what is resident at the same slots. False at the size limit.
    pub fn grow(&mut self, ctx: &mut dyn RenderingBackend, n: usize, resident: &[(usize, Arc<SplatTexels>)]) -> bool {
        let old_cap = self.rows * TEX_W;
        let mut rows = (self.rows * 2).max(64);
        while rows * TEX_W < old_cap + n && rows < ATLAS_MAX_ROWS {
            rows *= 2;
        }
        let rows = rows.min(ATLAS_MAX_ROWS);
        if rows <= self.rows {
            return false;
        }
        let textures = [0, 1, 2].map(|_| float_texture(ctx, TEX_W, rows));
        for (start, t) in resident {
            for (k, data) in [&t.t0, &t.t1, &t.t2].into_iter().enumerate() {
                upload_texels(ctx, textures[k], *start, data);
            }
        }
        if let Some(old) = self.textures.replace(textures) {
            for t in old {
                ctx.delete_texture(t);
            }
        }
        if let Some(old) = self.sh_textures.take() {
            let sh = [0, 1, 2].map(|_| half_texture(ctx, TEX_W, rows));
            for (start, t) in resident.iter().filter(|(_, t)| t.has_sh()) {
                for (k, data) in t.sh.iter().enumerate() {
                    upload_texels(ctx, sh[k], *start, data);
                }
            }
            for t in old {
                ctx.delete_texture(t);
            }
            self.sh_textures = Some(sh);
        }
        self.rows = rows;
        self.free(old_cap, rows * TEX_W - old_cap);
        true
    }

    pub fn upload(&mut self, ctx: &mut dyn RenderingBackend, start: usize, t: &SplatTexels) {
        let Some(tex) = self.textures else { return };
        for (k, data) in [&t.t0, &t.t1, &t.t2].into_iter().enumerate() {
            upload_texels(ctx, tex[k], start, data);
        }
        if t.has_sh() {
            // No tile before this one had bands: nothing to fill in but its.
            let rows = self.rows;
            let sh = *self.sh_textures.get_or_insert_with(|| [0, 1, 2].map(|_| half_texture(ctx, TEX_W, rows)));
            for (k, data) in t.sh.iter().enumerate() {
                upload_texels(ctx, sh[k], start, data);
            }
        }
    }

    /// Whether the order on screen, or the one being sorted, covers tile `i`.
    pub fn protects(&self, i: usize) -> bool {
        self.shown_sel.binary_search(&i).is_ok() || self.pending_sel.as_ref().is_some_and(|p| p.binary_search(&i).is_ok())
    }

    /// Take a finished sort; ask for another when the tiles on screen have
    /// changed or the view has turned. `sel` is `(tile, slot, splats)`.
    pub fn update(&mut self, ctx: &mut dyn RenderingBackend, front: Vec3, sel: &[(usize, usize, Arc<SplatTexels>)]) {
        let mut latest = None;
        while let Ok(r) = self.sort_rx.try_recv() {
            latest = Some(r);
        }
        if let Some(r) = latest {
            let n = r.order.len();
            if self.order.is_none_or(|(_, cap)| cap < n) {
                if let Some((b, _)) = self.order.take() {
                    ctx.delete_buffer(b);
                }
                let cap = n.next_power_of_two().max(1024);
                self.order = Some((ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Stream, BufferSource::empty::<f32>(cap)), cap));
            }
            if n > 0
                && let Some((b, _)) = self.order
            {
                ctx.buffer_update(b, BufferSource::slice(&r.order));
            }
            self.shown_count = n;
            self.shown_sel = r.sel;
            self.shown_front = r.front;
            self.pending_sel = None;
        }
        if self.pending_sel.is_some() {
            return;
        }
        let mut ids: Vec<usize> = sel.iter().map(|s| s.0).collect();
        ids.sort_unstable();
        // About a tenth of a degree.
        let turned = Vec3::from(self.shown_front).dot(front) < 0.999_998;
        if (ids != self.shown_sel || turned)
            && let Some(tx) = &self.sort_tx
        {
            let segs = sel.iter().map(|(_, start, t)| (t.clone(), *start)).collect();
            if tx.send(SortReq { front: front.to_array(), sel: ids.clone(), segs }).is_ok() {
                self.pending_sel = Some(ids);
            }
        }
    }

    /// `front`: the view direction in viewer space (unit), for the SH bands.
    pub fn draw(&self, ctx: &mut dyn RenderingBackend, view_proj: &glam::Mat4, viewport: (f32, f32), clip: ClipBox, front: Vec3) {
        let (Some(textures), Some((order, _))) = (self.textures, self.order) else { return };
        if self.shown_count == 0 {
            return;
        }
        let sh = self.sh_textures.unwrap_or([self.no_sh; 3]);
        ctx.apply_pipeline(&self.pipeline);
        ctx.apply_bindings(&Bindings {
            vertex_buffers: vec![self.quad, order],
            index_buffer: self.quad_idx,
            images: textures.into_iter().chain(sh).collect(),
        });
        ctx.apply_uniforms(UniformsSource::table(&splat_shader::Uniforms {
            mvp: *view_proj,
            viewport: [viewport.0, viewport.1],
            tex_size: [TEX_W as f32, self.rows as f32],
            clip: clip.uniforms(),
            crop_lo: [-1.0e9; 3],
            crop_hi: [1.0e9; 3],
            view_dir: front.to_array(),
            sh_on: 1.0,
        }));
        // As in `SplatCloud::draw`.
        unsafe { miniquad::gl::glDepthMask(miniquad::gl::GL_FALSE as _) };
        ctx.draw(0, 6, self.shown_count as i32);
        unsafe { miniquad::gl::glDepthMask(miniquad::gl::GL_TRUE as _) };
    }

    pub fn unload(mut self, ctx: &mut dyn RenderingBackend) {
        self.sort_tx = None;
        for t in self.textures.into_iter().chain(self.sh_textures).flatten() {
            ctx.delete_texture(t);
        }
        ctx.delete_texture(self.no_sh);
        if let Some((b, _)) = self.order {
            ctx.delete_buffer(b);
        }
        ctx.delete_buffer(self.quad);
        ctx.delete_buffer(self.quad_idx);
        ctx.delete_pipeline(self.pipeline);
    }
}

pub struct SplatCloud {
    pub path: PathBuf,
    pub visible: bool,
    pub count: usize,
    pub dropped: usize,
    pub georef: Georef,
    /// Trained antialiased, and drawn so.
    pub antialiased: bool,
    /// The splats have a first SH band (view-dependent colour).
    pub sh: bool,
    /// Draw it (with `sh`); off shows the DC colour alone.
    pub view_colour: bool,
    /// Hide splats centred outside the scene's box; see `crop_box`.
    pub crop: bool,
    world_lo: DVec3,
    world_hi: DVec3,
    /// Viewer-space box splats must be centred in while `crop` is on.
    crop_lo: Vec3,
    crop_hi: Vec3,
    textures: [TextureId; 3],
    /// The SH bands' textures; one 1 × 1 texture three times without bands.
    sh_textures: [TextureId; 3],
    tex_h: usize,
    quad: BufferId,
    quad_idx: BufferId,
    order: BufferId,
    pipeline: Pipeline,
    sort_tx: Option<mpsc::Sender<[f32; 3]>>,
    sort_rx: mpsc::Receiver<(Vec<f32>, [f32; 3])>,
    sorted_for: [f32; 3],
    sort_pending: bool,
    /// The splats again, for Point Info: 48 bytes each.
    texels: SplatTexels,
}

impl SplatCloud {
    pub fn attach(ctx: &mut dyn RenderingBackend, file: SplatFile, origin: [f64; 3], front: Vec3) -> SplatCloud {
        let (world_lo, world_hi) = file.core_bounds();
        let n = file.local.len();
        let o = DVec3::from(origin);
        // Trainers surround the scene with large, faint background splats.
        // A perspective viewer sits inside that shell and sees it as sky;
        // under an orthographic camera every one of them along the line of
        // sight lands in front of the scene. The crop box is the core box
        // grown by a tenth of its horizontal size on every side — upwards
        // too, so roofs and trees above the 99.5th height percentile stay.
        let ext = world_hi - world_lo;
        let margin = DVec3::splat(0.1 * ext.x.max(ext.y));
        let (crop_lo, crop_hi) = ((world_lo - margin - o).as_vec3(), (world_hi + margin - o).as_vec3());
        let g = &file.georef;
        let centers: Vec<[f32; 3]> = file
            .local
            .par_iter()
            .map(|p| {
                let w = g.to_world(*p) - o;
                [w.x as f32, w.y as f32, w.z as f32]
            })
            .collect();

        let tex_h = n.div_ceil(TEX_W);
        let mut texels = SplatTexels::default();
        // The horizontal scale shrinks x and y on the way to world; the
        // covariance follows as D Σ Dᵀ.
        let s = g.horizontal_scale as f32;
        let (sxx, sxz) = (1.0 / (s * s), 1.0 / s);
        // Directions too: the band's vectors through D = diag(1/s, 1/s, 1).
        let to_world = Mat3::from_diagonal(Vec3::new(1.0 / s, 1.0 / s, 1.0));
        let has_sh = file.sh.len() == n;
        for (i, ((c, v), col)) in centers.iter().zip(&file.cov).zip(&file.rgba).enumerate() {
            let v = [v[0] * sxx, v[1] * sxx, v[2] * sxz, v[3] * sxx, v[4] * sxz, v[5]];
            if has_sh {
                texels.push_sh(*c, v, *col, &sh1_through(&to_world, &file.sh[i]));
            } else {
                texels.push(*c, v, *col);
            }
        }
        if file.antialiased {
            texels.set_antialiased();
        }
        let textures = [&texels.t0, &texels.t1, &texels.t2].map(|t| {
            let tex = float_texture(ctx, TEX_W, tex_h);
            upload_texels(ctx, tex, 0, t);
            tex
        });
        let sh_textures = if has_sh {
            let sh = std::mem::take(&mut texels.sh);
            sh.map(|t| {
                let tex = half_texture(ctx, TEX_W, tex_h);
                upload_texels(ctx, tex, 0, &t);
                tex
            })
        } else {
            [half_texture(ctx, 1, 1); 3]
        };

        let corners: [[f32; 2]; 4] = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        let quad = ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Immutable, BufferSource::slice(&corners));
        let quad_idx = ctx.new_buffer(BufferType::IndexBuffer, BufferUsage::Immutable, BufferSource::slice(&[0u16, 1, 2, 0, 2, 3]));
        let first = sort_order(&centers, front.to_array());
        let order = ctx.new_buffer(BufferType::VertexBuffer, BufferUsage::Dynamic, BufferSource::slice(&first));

        let centers = Arc::new(centers);
        let (sort_tx, req_rx) = mpsc::channel::<[f32; 3]>();
        let (res_tx, sort_rx) = mpsc::channel();
        {
            let centers = centers.clone();
            std::thread::Builder::new()
                .name("splat-sort".into())
                .spawn(move || {
                    while let Ok(mut f) = req_rx.recv() {
                        // Only the latest direction matters.
                        while let Ok(newer) = req_rx.try_recv() {
                            f = newer;
                        }
                        if res_tx.send((sort_order(&centers, f), f)).is_err() {
                            break;
                        }
                    }
                })
                .expect("cannot spawn the splat sort thread");
        }

        ::log::info!(
            "{} splats from {} ({} transparent ones skipped){}",
            n,
            file.path.display(),
            file.dropped,
            match &g.source {
                Some(p) => format!(", placed by {}", p.display()),
                None => String::new(),
            }
        );

        SplatCloud {
            path: file.path,
            visible: true,
            count: n,
            dropped: file.dropped,
            georef: file.georef,
            antialiased: file.antialiased,
            sh: has_sh,
            view_colour: true,
            crop: true,
            world_lo,
            world_hi,
            crop_lo,
            crop_hi,
            textures,
            sh_textures,
            tex_h,
            quad,
            quad_idx,
            order,
            pipeline: splat_pipeline(ctx),
            sort_tx: Some(sort_tx),
            sort_rx,
            sorted_for: front.to_array(),
            sort_pending: false,
            texels,
        }
    }


    /// Point Info: how far along the viewer-space ray `o + t d` these splats
    /// reach half opacity, as drawn (crop, clip box); see [`median_depth`].
    pub fn pick(&self, o: Vec3, d: Vec3, mpp: f32, clip: ClipBox) -> Option<f32> {
        if !self.visible {
            return None;
        }
        let mut cands = Vec::new();
        ray_candidates(&self.texels, o, d, mpp, clip, self.crop.then_some((self.crop_lo, self.crop_hi)), &mut cands);
        median_depth(&mut cands)
    }

    pub fn name(&self) -> String {
        self.path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
    }

    /// World box of the bulk of the splats; see [`SplatFile::core_bounds`].
    pub fn world_bounds(&self) -> (DVec3, DVec3) {
        (self.world_lo, self.world_hi)
    }

    /// Take a finished sort, and ask for another if the view has turned.
    pub fn update(&mut self, ctx: &mut dyn RenderingBackend, front: Vec3) {
        let mut latest = None;
        while let Ok(r) = self.sort_rx.try_recv() {
            latest = Some(r);
        }
        if let Some((order, f)) = latest {
            ctx.buffer_update(self.order, BufferSource::slice(&order));
            self.sorted_for = f;
            self.sort_pending = false;
        }
        if !self.visible || self.sort_pending {
            return;
        }
        // About a tenth of a degree.
        if Vec3::from(self.sorted_for).dot(front) < 0.999_998
            && let Some(tx) = &self.sort_tx
            && tx.send(front.to_array()).is_ok()
        {
            self.sort_pending = true;
        }
    }

    /// `viewport` is the view's size in physical pixels, `front` the view
    /// direction in viewer space (unit), for the SH bands.
    pub fn draw(&self, ctx: &mut dyn RenderingBackend, view_proj: &glam::Mat4, viewport: (f32, f32), clip: ClipBox, front: Vec3) {
        if !self.visible {
            return;
        }
        ctx.apply_pipeline(&self.pipeline);
        ctx.apply_bindings(&Bindings {
            vertex_buffers: vec![self.quad, self.order],
            index_buffer: self.quad_idx,
            images: self.textures.into_iter().chain(self.sh_textures).collect(),
        });
        ctx.apply_uniforms(UniformsSource::table(&splat_shader::Uniforms {
            mvp: *view_proj,
            viewport: [viewport.0, viewport.1],
            tex_size: [TEX_W as f32, self.tex_h as f32],
            clip: clip.uniforms(),
            crop_lo: if self.crop { self.crop_lo.to_array() } else { [-1.0e9; 3] },
            crop_hi: if self.crop { self.crop_hi.to_array() } else { [1.0e9; 3] },
            view_dir: front.to_array(),
            sh_on: if self.view_colour { 1.0 } else { 0.0 },
        }));
        // Test depth, do not write it; see `splat_pipeline`. Put back
        // straight after: with the mask off, the next frame's depth clear
        // would silently do nothing.
        unsafe { miniquad::gl::glDepthMask(miniquad::gl::GL_FALSE as _) };
        ctx.draw(0, 6, self.count as i32);
        unsafe { miniquad::gl::glDepthMask(miniquad::gl::GL_TRUE as _) };
    }

    pub fn unload(mut self, ctx: &mut dyn RenderingBackend) {
        self.sort_tx = None;
        for t in self.textures {
            ctx.delete_texture(t);
        }
        // Without bands the three are one texture.
        let n = if self.sh { 3 } else { 1 };
        for t in &self.sh_textures[..n] {
            ctx.delete_texture(*t);
        }
        ctx.delete_buffer(self.quad);
        ctx.delete_buffer(self.quad_idx);
        ctx.delete_buffer(self.order);
        ctx.delete_pipeline(self.pipeline);
    }
}

fn splat_pipeline(ctx: &mut dyn RenderingBackend) -> Pipeline {
    let shader = ctx
        .new_shader(ShaderSource::Glsl { vertex: splat_shader::VERTEX, fragment: splat_shader::FRAGMENT }, splat_shader::meta())
        .expect("splat shader");
    ctx.new_pipeline(
        &[BufferLayout::default(), BufferLayout { step_func: VertexStep::PerInstance, ..Default::default() }],
        &[
            VertexAttribute::with_buffer("corner", VertexFormat::Float2, 0),
            VertexAttribute::with_buffer("splat_idx", VertexFormat::Float1, 1),
        ],
        shader,
        PipelineParams {
            primitive_type: PrimitiveType::Triangles,
            // Hidden behind points and meshes, but never hiding each other:
            // the sort and the blend do that. So depth is tested and not
            // written — but miniquad turns the depth *test* off along with
            // the write for a pipeline that does not write, so this one says
            // it writes and `draw` masks the writes off around the draw call.
            depth_test: Comparison::LessOrEqual,
            depth_write: true,
            cull_face: CullFace::Nothing,
            // Premultiplied colour (see the fragment shader).
            color_blend: Some(BlendState::new(Equation::Add, BlendFactor::One, BlendFactor::OneMinusValue(BlendValue::SourceAlpha))),
            // Leave the framebuffer's alpha alone.
            alpha_blend: Some(BlendState::new(Equation::Add, BlendFactor::Zero, BlendFactor::One)),
            ..Default::default()
        },
    )
}

mod splat_shader {
    use miniquad::*;

    pub const VERTEX: &str = concat!("#version 100\n", crate::clip_glsl!(), r#"
        attribute vec2 corner;
        attribute float splat_idx;

        uniform sampler2D tex_center;
        uniform sampler2D tex_cov_a;
        uniform sampler2D tex_cov_b;
        uniform sampler2D tex_sh_r;
        uniform sampler2D tex_sh_g;
        uniform sampler2D tex_sh_b;
        uniform mat4 mvp;
        uniform vec2 viewport;
        uniform vec2 tex_size;
        uniform vec3 crop_lo;
        uniform vec3 crop_hi;
        uniform vec3 view_dir;
        uniform float sh_on;

        varying mediump vec4 v_color;
        varying mediump vec2 v_pos;

        void main() {
            v_color = vec4(0.0);
            v_pos = vec2(0.0);
            highp float row = floor((splat_idx + 0.5) / tex_size.x);
            highp float col = splat_idx - row * tex_size.x;
            highp vec2 uv = vec2((col + 0.5) / tex_size.x, (row + 0.5) / tex_size.y);
            highp vec4 t0 = texture2D(tex_center, uv);
            if (outside_clip(t0.xyz)
                || any(lessThan(t0.xyz, crop_lo)) || any(greaterThan(t0.xyz, crop_hi))) {
                gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
                return;
            }
            highp vec4 t1 = texture2D(tex_cov_a, uv);
            highp vec4 t2 = texture2D(tex_cov_b, uv);
            highp vec4 clip = mvp * vec4(t0.xyz, 1.0);

            // Orthographic, so the screen covariance is exactly J S J^T, J
            // the first two rows of the camera's linear part, in pixels.
            highp vec3 jx = vec3(mvp[0][0], mvp[1][0], mvp[2][0]) * (0.5 * viewport.x);
            highp vec3 jy = vec3(mvp[0][1], mvp[1][1], mvp[2][1]) * (0.5 * viewport.y);
            highp mat3 S = mat3(t1.x, t1.y, t1.z,
                                t1.y, t2.x, t2.y,
                                t1.z, t2.y, t2.z);
            highp vec3 sy = S * jy;
            // 0.3 px^2: the low-pass every 3DGS renderer adds, so a splat
            // never falls between pixels. Splats trained antialiased (t2.w 1)
            // get 0.1 px^2 and their opacity scaled by how much it widened
            // them (Mip-Splatting's 2-D filter), as Brush's mip draws them.
            // t2.w holds blue * 4 + flags: 1 antialiased, 2 an SH band.
            highp float fl = mod(t2.w, 4.0);
            bool aa = mod(fl, 2.0) > 0.5;
            highp float blur = aa ? 0.1 : 0.3;
            highp float a0 = dot(jx, S * jx);
            highp float b = dot(jx, sy);
            highp float d0 = dot(jy, sy);
            highp float a = a0 + blur;
            highp float d = d0 + blur;
            highp float comp = aa ? sqrt(max(a0 * d0 - b * b, 0.0) / (a * d - b * b)) : 1.0;
            highp float mid = 0.5 * (a + d);
            highp float rad = length(vec2(0.5 * (a - d), b));
            highp float l1 = mid + rad;
            highp float l2 = max(mid - rad, 0.1);
            // Eigenvector of the larger eigenvalue, from whichever of the two
            // textbook forms is better conditioned.
            highp vec2 va = vec2(b, l1 - a);
            highp vec2 vb = vec2(l1 - d, b);
            highp vec2 e1 = dot(va, va) > dot(vb, vb) ? va : vb;
            e1 = dot(e1, e1) > 1e-20 ? normalize(e1) : vec2(1.0, 0.0);
            highp vec2 e2 = vec2(-e1.y, e1.x);
            // Three sigma, capped so a splat filling the screen when zoomed
            // right in cannot cost the frame.
            highp float r1 = min(3.0 * sqrt(l1), 2048.0);
            highp float r2 = min(3.0 * sqrt(l2), 2048.0);
            if (abs(clip.x) > 1.0 + 2.0 * r1 / viewport.x || abs(clip.y) > 1.0 + 2.0 * r1 / viewport.y) {
                gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
                return;
            }
            highp vec2 off = (corner.x * r1) * e1 + (corner.y * r2) * e2;
            gl_Position = vec4(clip.xy + off * 2.0 / viewport, clip.z, 1.0);
            v_pos = corner * 3.0;

            if (fl > 1.5 && sh_on > 0.5) {
                // The DC colour and the first SH band seen along the view
                // direction, one for every splat under an orthographic camera.
                highp vec4 sr = texture2D(tex_sh_r, uv);
                highp vec4 sg = texture2D(tex_sh_g, uv);
                highp vec4 sb = texture2D(tex_sh_b, uv);
                highp vec3 rgb = vec3(sr.x + dot(view_dir, sr.yzw), sg.x + dot(view_dir, sg.yzw), sb.x + dot(view_dir, sb.yzw));
                // Clamped at 0 only, as trainers do: see FRAGMENT.
                v_color = vec4(max(rgb, 0.0), t1.w * comp);
                return;
            }
            // Red and green packed as r * 4096 + g, blue in t2.w above the
            // flags, 12 bits each in steps of 1/1024: exact in a float.
            highp float cr = floor(t0.w / 4096.0);
            highp float cg = t0.w - cr * 4096.0;
            highp float cb = floor(t2.w / 4.0);
            v_color = vec4(vec3(cr, cg, cb) / 1024.0, t1.w * comp);
        }"#);

    pub const FRAGMENT: &str = r#"#version 100
        precision mediump float;
        varying mediump vec4 v_color;
        varying mediump vec2 v_pos;

        void main() {
            float r2 = dot(v_pos, v_pos);
            if (r2 > 9.0) discard;
            float a = v_color.a * exp(-0.5 * r2);
            if (a < 1.0 / 255.0) discard;
            // Premultiplied, so a colour above 1 keeps what it adds: an 8-bit
            // target clamps what a fragment writes, and colour times alpha
            // stays under 1 where the colour alone does not. Trainers blend
            // such colours unclamped, and drawn clamped a drone model came
            // out 18 grey levels darker than they render it.
            gl_FragColor = vec4(v_color.rgb * a, a);
        }"#;

    pub fn meta() -> ShaderMeta {
        ShaderMeta {
            images: ["tex_center", "tex_cov_a", "tex_cov_b", "tex_sh_r", "tex_sh_g", "tex_sh_b"].map(String::from).to_vec(),
            uniforms: UniformBlockLayout {
                uniforms: [
                    UniformDesc::new("mvp", UniformType::Mat4),
                    UniformDesc::new("viewport", UniformType::Float2),
                    UniformDesc::new("tex_size", UniformType::Float2),
                ].into_iter()
                    .chain(crate::raw_miniquad::clip_uniform_descs())
                    .chain([
                        UniformDesc::new("crop_lo", UniformType::Float3),
                        UniformDesc::new("crop_hi", UniformType::Float3),
                        UniformDesc::new("view_dir", UniformType::Float3),
                        UniformDesc::new("sh_on", UniformType::Float1),
                    ])
                    .collect(),
            },
        }
    }

    #[repr(C)]
    pub struct Uniforms {
        pub mvp: glam::Mat4,
        pub viewport: [f32; 2],
        pub tex_size: [f32; 2],
        pub clip: crate::raw_miniquad::ClipUniforms,
        pub crop_lo: [f32; 3],
        pub crop_hi: [f32; 3],
        pub view_dir: [f32; 3],
        pub sh_on: f32,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn write_ply(path: &Path, rows: &[[f32; 14]]) {
        write_ply_commented(path, rows, "test");
    }

    fn write_ply_commented(path: &Path, rows: &[[f32; 14]], comment: &str) {
        let names = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity", "rot_0", "rot_1", "rot_2", "rot_3", "f_dc_0", "f_dc_1", "f_dc_2"];
        let mut h = format!("ply\nformat binary_little_endian 1.0\ncomment {comment}\nelement vertex {}\n", rows.len());
        for n in names {
            h += &format!("property float {n}\n");
        }
        h += "end_header\n";
        let mut b = h.into_bytes();
        for r in rows {
            for v in r {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(path, b).unwrap();
    }

    fn scratch(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("haiviz-splats-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn splat_attributes_are_activated() {
        let d = scratch("attrs");
        let p = d.join("s.ply");
        // Scale e^0 = 1 along x, e^-2 elsewhere, rotated 90° about z: the long
        // axis ends up along y. Opacity logit 0 is alpha one half.
        let h = std::f32::consts::FRAC_1_SQRT_2;
        write_ply(&p, &[
            [1.0, 2.0, 3.0, 0.0, -2.0, -2.0, 0.0, h, 0.0, 0.0, h, 0.0, 1.0, -10.0],
            // Fully transparent: dropped.
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -20.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]);
        assert!(is_splat_ply(&p));
        let f = read_ply(&p).unwrap();
        assert_eq!(f.local, vec![[1.0, 2.0, 3.0]]);
        assert_eq!(f.dropped, 1);
        let c = f.cov[0];
        assert!((c[3] - 1.0).abs() < 1e-5, "yy {c:?}");
        assert!((c[0] - (-4.0f32).exp()).abs() < 1e-5, "xx {c:?}");
        assert!(c[1].abs() < 1e-5);
        assert_eq!(f.rgba[0][3], 0.5);
        assert_eq!(f.rgba[0][0], 0.5); // 0.5 + C0·0
        assert_eq!(f.rgba[0][2], 0.0); // clamped at 0
        assert_eq!(f.georef, Georef::IDENTITY);
        assert!(!f.antialiased);
    }

    #[test]
    fn brush_mip_plys_are_antialiased() {
        let d = scratch("mip");
        let p = d.join("s.ply");
        let row = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        write_ply_commented(&p, &[row], "SplatRenderMode: mip");
        assert!(read_ply(&p).unwrap().antialiased);
        write_ply_commented(&p, &[row], "SplatRenderMode: default");
        assert!(!read_ply(&p).unwrap().antialiased);
    }

    #[test]
    fn scene_json_above_the_ply_places_it_in_rd() {
        let d = scratch("georef");
        let run = d.join("runs/brush");
        std::fs::create_dir_all(&run).unwrap();
        std::fs::write(d.join("scene.json"), r#"{"origin_rd":[149730.0,464777.0,0.0],"horizontal_scale":2.0}"#).unwrap();
        let g = Georef::find(&run.join("export.ply"));
        assert_eq!(g.offset, [149730.0, 464777.0, 0.0]);
        assert_eq!(g.to_world([10.0, -4.0, 12.0]), DVec3::new(149735.0, 464775.0, 12.0));
    }

    /// Against a real PLY: `HAIVIZ_SPLATS=/path/export.ply cargo test
    /// --release real_splats -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn real_splats_read_and_sort() {
        let Ok(p) = std::env::var("HAIVIZ_SPLATS") else { return };
        let t = std::time::Instant::now();
        let f = read_ply(Path::new(&p)).unwrap();
        println!("{} splats ({} dropped, {} with an SH band) read in {:?}, georef {:?}", f.local.len(), f.dropped, f.sh.len(), t.elapsed(), f.georef);
        let t = std::time::Instant::now();
        let (lo, hi) = f.core_bounds();
        println!("core bounds {lo} .. {hi} in {:?}", t.elapsed());
        let t = std::time::Instant::now();
        let order = sort_order(&f.local, [0.3, 0.2, -0.93]);
        println!("sorted in {:?}", t.elapsed());
        assert_eq!(order.len(), f.local.len());
    }

    fn one(center: [f32; 3], cov: [f32; 6], alpha: u8) -> SplatTexels {
        let mut t = SplatTexels::default();
        t.push(center, cov, [1.0, 1.0, 1.0, alpha as f32 / 255.0]);
        t
    }

    const DOWN: Vec3 = Vec3::new(0.0, 0.0, -1.0);
    const ROUND: [f32; 6] = [0.01, 0.0, 0.0, 0.01, 0.0, 0.01];

    #[test]
    fn a_ray_meets_opaque_splats_at_their_centre_and_faint_ones_not_at_all() {
        let mut c = Vec::new();
        ray_candidates(&one([0.0, 0.0, 0.0], ROUND, 255), Vec3::new(0.0, 0.0, 10.0), DOWN, 0.001, ClipBox::OPEN, None, &mut c);
        assert_eq!(c.len(), 1);
        assert!((c[0].0 - 10.0).abs() < 1e-5 && c[0].1 > 0.99, "{c:?}");
        assert!((median_depth(&mut c).unwrap() - 10.0).abs() < 1e-5);
        // One sigma off the axis: dimmer by exp(-1/2), same depth.
        let mut c = Vec::new();
        ray_candidates(&one([0.1, 0.0, 0.0], ROUND, 255), Vec3::new(0.0, 0.0, 10.0), DOWN, 0.001, ClipBox::OPEN, None, &mut c);
        assert!((c[0].1 - (-0.5f32).exp()).abs() < 1e-3, "{c:?}");
        // Beyond three sigma nothing is drawn, so nothing is met.
        let mut c = Vec::new();
        ray_candidates(&one([0.35, 0.0, 0.0], ROUND, 255), Vec3::new(0.0, 0.0, 10.0), DOWN, 0.001, ClipBox::OPEN, None, &mut c);
        assert!(c.is_empty());
        // Cut by the height band, or cropped.
        ray_candidates(&one([0.0, 0.0, 0.0], ROUND, 255), Vec3::new(0.0, 0.0, 10.0), DOWN, 0.001, ClipBox::band(1.0, 2.0), None, &mut c);
        let crop = Some((Vec3::splat(1.0), Vec3::splat(2.0)));
        ray_candidates(&one([0.0, 0.0, 0.0], ROUND, 255), Vec3::new(0.0, 0.0, 10.0), DOWN, 0.001, ClipBox::OPEN, crop, &mut c);
        assert!(c.is_empty());
    }

    #[test]
    fn antialiased_splats_keep_what_they_cover() {
        // σ 0.1 m at 1 m a pixel: 0.01 px² on screen. Classic, the blur makes
        // it 0.31 px² at full opacity; antialiased 0.11 px² at √(0.01² /
        // 0.11²) of it, as the shader draws it.
        let o = Vec3::new(0.0, 0.0, 10.0);
        let mut c = Vec::new();
        ray_candidates(&one([0.0, 0.0, 0.0], ROUND, 255), o, DOWN, 1.0, ClipBox::OPEN, None, &mut c);
        assert!((c[0].1 - 1.0).abs() < 1e-6, "{c:?}");
        let mut t = one([0.0, 0.0, 0.0], ROUND, 255);
        t.set_antialiased();
        let mut c = Vec::new();
        ray_candidates(&t, o, DOWN, 1.0, ClipBox::OPEN, None, &mut c);
        assert!((c[0].1 - 0.01 / 0.11).abs() < 1e-5 && (c[0].0 - 10.0).abs() < 1e-5, "{c:?}");
        // Many pixels wide, it hardly changes; seen from the side the same.
        let mut c = Vec::new();
        ray_candidates(&t, o, DOWN, 0.001, ClipBox::OPEN, None, &mut c);
        assert!(c[0].1 > 0.999, "{c:?}");
        let flat = [0.01, 0.0, 0.0, 0.01, 0.0, 0.0001];
        let mut t = one([0.0, 0.0, 0.0], flat, 255);
        t.set_antialiased();
        let mut c = Vec::new();
        ray_candidates(&t, Vec3::new(-10.0, 0.0, 0.0), Vec3::X, 0.1, ClipBox::OPEN, None, &mut c);
        // Screen variances 0.01 / 0.01 = 1 px² and 0.0001 / 0.01 = 0.01 px².
        let want = (1.0f32 * 0.01 / (1.1 * 0.11)).sqrt();
        assert!((c[0].1 - want).abs() < 1e-4, "{c:?} {want}");
    }

    #[test]
    fn the_surface_is_where_the_splats_reach_half_opacity() {
        let mut t = one([0.0, 0.0, 0.0], ROUND, 102);
        t.append(one([0.0, 0.0, -1.0], ROUND, 102));
        let o = Vec3::new(0.0, 0.0, 10.0);
        let mut c = Vec::new();
        ray_candidates(&t, o, DOWN, 0.001, ClipBox::OPEN, None, &mut c);
        // 0.4 lets 0.6 through, the second 0.36: half is passed at the second.
        assert!((median_depth(&mut c).unwrap() - 11.0).abs() < 1e-4);
        let mut c = Vec::new();
        ray_candidates(&one([0.0, 0.0, 0.0], ROUND, 102), o, DOWN, 0.001, ClipBox::OPEN, None, &mut c);
        assert_eq!(median_depth(&mut c), None);
    }

    #[test]
    fn a_flat_splat_is_met_where_the_ray_crosses_its_plane() {
        // A 1 m disc, 1 mm thick, in the plane z = x; looked at from above at
        // x = 0.3, it is met at z = 0.3, not at its centre's height.
        let (thin, s) = (1.0e-6f32, 0.5f32);
        let cov = [s + s * thin, 0.0, s - s * thin, 1.0, 0.0, s + s * thin];
        let mut c = Vec::new();
        ray_candidates(&one([0.0, 0.0, 0.0], cov, 255), Vec3::new(0.3, 0.0, 10.0), DOWN, 0.0001, ClipBox::OPEN, None, &mut c);
        let t = median_depth(&mut c).unwrap();
        assert!((t - 9.7).abs() < 1e-3, "{t}");
        // Centred far down the ray from where it starts, in f32.
        let far = Vec3::new(400.0, 300.0, 0.0);
        let mut c = Vec::new();
        ray_candidates(&one(far.to_array(), cov, 255), far + Vec3::new(0.3, 0.0, 10.0), DOWN, 0.0001, ClipBox::OPEN, None, &mut c);
        let t = median_depth(&mut c).unwrap();
        assert!((t - 9.7).abs() < 2e-3, "{t}");
    }

    #[test]
    fn sort_is_back_to_front() {
        let c = [[0.0, 0.0, 5.0], [0.0, 0.0, -3.0], [0.0, 0.0, 1.0]];
        // Looking down: the lowest splat is farthest and drawn first.
        assert_eq!(sort_order(&c, [0.0, 0.0, -1.0]), vec![1.0, 2.0, 0.0]);
        assert_eq!(sort_order(&c, [0.0, 0.0, 1.0]), vec![0.0, 2.0, 1.0]);
    }

    /// A splat as (fixed-point position, alpha, colour, log-scale and
    /// rotation bytes).
    pub(crate) type SpzRow = ([i32; 3], u8, [u8; 3], [u8; 3], Vec<u8>);

    /// An SPZ stream, gzipped, for splats given as [`SpzRow`]s.
    pub(crate) fn spz(version: u32, rows: &[SpzRow]) -> Vec<u8> {
        spz_flagged(version, 0, rows)
    }

    /// The same with the header's flags byte set (0x1: antialiased).
    pub(crate) fn spz_flagged(version: u32, flags: u8, rows: &[SpzRow]) -> Vec<u8> {
        spz_sh(version, flags, 0, rows, &[])
    }

    /// The same with spherical harmonics of `degree`, `sh` the bytes of each
    /// row (coefficients, each r, g, b).
    pub(crate) fn spz_sh(version: u32, flags: u8, degree: u8, rows: &[SpzRow], sh: &[Vec<u8>]) -> Vec<u8> {
        use std::io::Write;
        let n = rows.len();
        let mut raw = Vec::new();
        raw.extend_from_slice(&0x5053_474e_u32.to_le_bytes());
        raw.extend_from_slice(&version.to_le_bytes());
        raw.extend_from_slice(&(n as u32).to_le_bytes());
        raw.extend_from_slice(&[degree, 12, flags, 0]);
        for r in rows {
            for v in r.0 {
                raw.extend_from_slice(&v.to_le_bytes()[..3]);
            }
        }
        rows.iter().for_each(|r| raw.push(r.1));
        rows.iter().for_each(|r| raw.extend_from_slice(&r.2));
        rows.iter().for_each(|r| raw.extend_from_slice(&r.3));
        rows.iter().for_each(|r| raw.extend_from_slice(&r.4));
        sh.iter().for_each(|b| raw.extend_from_slice(b));
        let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        gz.write_all(&raw).unwrap();
        gz.finish().unwrap()
    }

    #[test]
    fn spz_v3_positions_colours_scales_and_rotations() {
        // Scale byte 160 is log-scale 0 (1 m), 144 is −1. The rotation word
        // names w largest with x, y, z zero: identity. 224 is colour 1.0.
        let ident = (3u32 << 30).to_le_bytes().to_vec();
        // 90° about z: w = z = 1/√2, w largest, z at full 9-bit magnitude.
        let quarter = ((3u32 << 30) | 511).to_le_bytes().to_vec();
        let rows = vec![
            ([4096, -8192, 2048], 255, [224, 128, 0], [160, 144, 144], ident.clone()),
            ([0, 0, 0], 128, [128, 128, 128], [160, 144, 144], quarter),
            ([0, 0, 0], 0, [128, 128, 128], [160, 160, 160], ident),
        ];
        let SplatSet { rows: out, sh, antialiased } = decode_spz(&spz(3, &rows)).unwrap();
        assert!(!antialiased && sh.is_empty());
        assert!(decode_spz(&spz_flagged(3, 1, &rows)).unwrap().antialiased);
        assert_eq!(out.len(), 2, "the transparent one is dropped");
        let (p, c, col) = out[0];
        assert_eq!(p, [1.0, -2.0, 0.5]);
        assert!((c[0] - 1.0).abs() < 1e-5 && (c[3] - (-2.0f32).exp()).abs() < 1e-5 && c[1].abs() < 1e-6);
        assert_eq!(col[3], 1.0);
        assert!(col[0] > 0.98 && (0.49..=0.51).contains(&col[1]) && col[2] < 0.06, "{col:?}");
        // Turned a quarter about z, x and y trade variances.
        let (_, c, _) = out[1];
        assert!((c[0] - (-2.0f32).exp()).abs() < 1e-3 && (c[3] - 1.0).abs() < 1e-3, "{c:?}");
    }

    #[test]
    fn spz_v2_rotations_are_xyz_with_w_derived() {
        let rows = vec![([0, 0, 0], 255, [128; 3], [160, 144, 144], vec![128, 128, 128])];
        let out = decode_spz(&spz(2, &rows)).unwrap().rows;
        let c = out[0].1;
        assert!((c[0] - 1.0).abs() < 1e-3 && (c[3] - (-2.0f32).exp()).abs() < 1e-3, "{c:?}");
        let e = decode_spz(&spz(4, &rows)).err().unwrap();
        assert!(e.contains("version 4"), "{e}");
    }

    #[test]
    fn atlas_slots_are_reused_and_merged() {
        let mut s = Slots::default();
        s.free(0, 100);
        assert_eq!(s.alloc(30), Some(0));
        assert_eq!(s.alloc(30), Some(30));
        assert_eq!(s.alloc(50), None);
        s.free(0, 30);
        s.free(30, 30);
        assert_eq!(s.free, vec![(0, 100)]);
        assert_eq!(s.alloc(100), Some(0));
    }

    #[test]
    fn plain_point_cloud_ply_is_not_a_splat() {
        let d = scratch("plain");
        let p = d.join("pc.ply");
        std::fs::write(&p, b"ply\nformat binary_little_endian 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n").unwrap();
        assert!(!is_splat_ply(&p));
    }

    /// 3DGS's colour of a degree-1 splat seen along `d`: the reference.
    fn trainer_colour(dc: [f32; 3], k: [[f32; 3]; 3], d: Vec3) -> [f32; 3] {
        [0, 1, 2].map(|c| (0.5 + SH_C0 * dc[c] - SH_C1 * d.y * k[c][0] + SH_C1 * d.z * k[c][1] - SH_C1 * d.x * k[c][2]).max(0.0))
    }

    fn directions() -> Vec<Vec3> {
        let mut v = vec![Vec3::X, Vec3::Y, Vec3::Z, -Vec3::X, -Vec3::Y, -Vec3::Z];
        v.extend([[0.3, -0.5, 0.8], [-0.7, 0.2, -0.1], [0.1, 0.9, 0.4]].map(|a| Vec3::from(a).normalize()));
        v
    }

    fn close(a: [f32; 3], b: [f32; 3], tol: f32) -> bool {
        a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= tol)
    }

    /// A splat PLY whose rows have `n_rest` f_rest_ values after the 14 of
    /// `write_ply`.
    fn write_ply_rest(path: &Path, rows: &[Vec<f32>], n_rest: usize) {
        let mut names: Vec<String> = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity", "rot_0", "rot_1", "rot_2", "rot_3", "f_dc_0", "f_dc_1", "f_dc_2"]
            .map(String::from)
            .to_vec();
        names.extend((0..n_rest).map(|i| format!("f_rest_{i}")));
        let mut h = format!("ply\nformat binary_little_endian 1.0\nelement vertex {}\n", rows.len());
        for n in &names {
            h += &format!("property float {n}\n");
        }
        h += "end_header\n";
        let mut b = h.into_bytes();
        for r in rows {
            assert_eq!(r.len(), names.len());
            for v in r {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn the_first_sh_band_is_read_and_seen_as_trainers_see_it() {
        let d = scratch("sh");
        let p = d.join("s.ply");
        let dc = [0.3, -0.2, 2.5];
        // Degree 1 (9 f_rest) and degree 3 (45): channel-major, the band's
        // three first in each channel's run.
        for n_rest in [9, 45] {
            let k = n_rest / 3;
            let rest: Vec<f32> = (0..n_rest).map(|i| if i % 2 == 0 { 0.05 } else { -0.07 } * (1 + i % 7) as f32).collect();
            let mut row = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, dc[0], dc[1], dc[2]];
            row.extend(&rest);
            write_ply_rest(&p, &[row], n_rest);
            let f = read_ply(&p).unwrap();
            assert_eq!(f.sh.len(), 1, "{n_rest}");
            let band = [0, 1, 2].map(|c| [0, 1, 2].map(|j| rest[c * k + j]));
            for dir in directions() {
                let (got, want) = (sh1_colour(&f.sh[0], dir), trainer_colour(dc, band, dir));
                assert!(close(got, want, 1e-6), "{n_rest} {dir}: {got:?} {want:?}");
            }
            // The DC colour stays the fallback, as trainers have it: blue is
            // 0.5 + C0·2.5, above 1 and not clamped.
            assert_eq!(f.rgba[0][2], 0.5 + SH_C0 * 2.5);
        }
        // Without f_rest, no band.
        write_ply(&p, &[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.3]]);
        assert!(read_ply(&p).unwrap().sh.is_empty());
    }

    #[test]
    fn sh_bands_turn_with_the_splats() {
        // A turn and a scale of 2: the colour seen along a direction in the
        // file's frame is the colour seen along its image.
        let l = Mat3::from_quat(Quat::from_euler(glam::EulerRot::ZXY, 0.7, -0.4, 1.9)) * 2.0;
        let band = [[0.2, -0.4, 0.1], [0.0, 0.3, -0.25], [-0.15, 0.05, 0.35]];
        let sh = sh1([0.1, -0.3, 0.2], band);
        let turned = sh1_through(&l, &sh);
        for d in directions() {
            let (a, b) = (sh1_colour(&sh, d), sh1_colour(&turned, (l * d).normalize()));
            assert!(close(a, b, 1e-5), "{d}: {a:?} {b:?}");
        }
    }

    #[test]
    fn spz_keeps_the_first_band() {
        let ident = (3u32 << 30).to_le_bytes().to_vec();
        let row = ([0, 0, 0], 255, [128, 160, 96], [160, 144, 144], ident);
        // Degree 1 and 2 (8 coefficients a channel: the band is the first 3).
        for degree in [1u8, 2] {
            let dim = if degree == 1 { 3 } else { 8 };
            let bytes: Vec<u8> = (0..3 * dim).map(|i| (100 + 7 * i) as u8).collect();
            let set = decode_spz(&spz_sh(3, 0, degree, std::slice::from_ref(&row), std::slice::from_ref(&bytes))).unwrap();
            assert_eq!(set.sh.len(), 1);
            let dc = [128u8, 160, 96].map(|c| (c as f32 / 255.0 - 0.5) / 0.15);
            let band = [0, 1, 2].map(|c| [0, 1, 2].map(|j| (bytes[3 * j + c] as f32 - 128.0) / 128.0));
            for d in directions() {
                let (got, want) = (sh1_colour(&set.sh[0], d), trainer_colour(dc, band, d));
                assert!(close(got, want, 1e-6), "degree {degree} {d}: {got:?} {want:?}");
            }
        }
    }

    #[test]
    fn colours_above_one_are_kept_as_trainers_have_them() {
        // Brush leaves most of a drone model's splats brighter than 1: light
        // gravel is many faint over-bright splats. Only negatives are cut.
        let mut t = SplatTexels::default();
        for (k, c) in [[0.0, 1.0, 1.25], [2.0, 3.5, 0.5 / 1024.0], [-0.3, 4.2, f32::NAN], [1.0 / 3.0, 0.999, 255.0 / 1024.0]].into_iter().enumerate() {
            t.push([k as f32; 3], ROUND, [c[0], c[1], c[2], 0.25]);
        }
        t.set_antialiased();
        assert_eq!(t.colour(0), [0.0, 1.0, 1.25]);
        assert_eq!(t.colour(1), [2.0, 3.5, 1.0 / 1024.0]);
        // Below 0 is 0, above the 12 bits the largest step, NaN 0.
        assert_eq!(t.colour(2), [0.0, 4095.0 / 1024.0, 0.0]);
        assert!(close(t.colour(3), [1.0 / 3.0, 0.999, 255.0 / 1024.0], 0.5 / 1024.0));
        assert!(t.t1.iter().all(|t| t[3] == 0.25) && t.t2.iter().all(|t| flags(t[3]) == FLAG_AA));
        // Every packed value is an integer a float holds exactly.
        assert!(t.t0.iter().chain(&t.t2).all(|v| v[3] == v[3].trunc() && v[3] < (1 << 24) as f32));
        // From a PLY: the DC colour as is, above 1 too.
        let p = scratch("bright").join("a.ply");
        write_ply(&p, &[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 5.0, -2.0, 0.0]]);
        let f = read_ply(&p).unwrap();
        assert_eq!(&f.rgba[0][..3], &[0.5 + SH_C0 * 5.0, 0.0, 0.5]);
    }

    #[test]
    fn texels_with_and_without_bands_share_one_layout() {
        let sh = sh1([0.0; 3], [[0.1; 3]; 3]);
        let mut a = one([0.0; 3], ROUND, 255);
        let mut b = SplatTexels::default();
        b.push_sh([1.0, 0.0, 0.0], ROUND, [0.1, 0.2, 0.3, 1.0], &sh);
        b.push([2.0, 0.0, 0.0], ROUND, [0.1, 0.2, 0.3, 1.0]);
        a.append(b);
        a.set_antialiased();
        assert_eq!(a.len(), 3);
        assert!(a.sh.iter().all(|c| c.len() == 3));
        assert_eq!(a.t2.iter().map(|t| flags(t[3])).collect::<Vec<_>>(), [1, 3, 1]);
        // The flags leave the colours alone.
        assert_eq!(a.colour(0), [1.0; 3]);
        assert!([1, 2].iter().all(|&i| close(a.colour(i), [0.1, 0.2, 0.3], 0.5 / 1024.0)), "{:?}", a.colour(1));
        assert_eq!([a.sh[0][0], a.sh[0][1], a.sh[0][2]], [[0.0; 4], sh[0], [0.0; 4]]);
        // Point Info reads the antialiased bit alone.
        let mut c = Vec::new();
        let mut t = SplatTexels::default();
        t.push_sh([0.0; 3], ROUND, [1.0; 4], &sh);
        t.set_antialiased();
        ray_candidates(&t, Vec3::new(0.0, 0.0, 10.0), DOWN, 1.0, ClipBox::OPEN, None, &mut c);
        let mut c2 = Vec::new();
        ray_candidates(&one([0.0; 3], ROUND, 255).tap_aa(), Vec3::new(0.0, 0.0, 10.0), DOWN, 1.0, ClipBox::OPEN, None, &mut c2);
        assert_eq!(c, c2);
    }

    trait TapAa {
        fn tap_aa(self) -> Self;
    }
    impl TapAa for SplatTexels {
        fn tap_aa(mut self) -> Self {
            self.set_antialiased();
            self
        }
    }
}
