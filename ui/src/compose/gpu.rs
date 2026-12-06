//! The program's own drawing, in egui's pass and in egui's order: the universe's cells under
//! everything, the sparks over them, and the slots' numbers where the chrome left them
//! (ui/spec.html, How it is built and held: the toolkit; Light; Scale and antialiasing). What they
//! draw is in [`Resources`], which the frame's thread (or a test) fills with [`Resources::upload`]
//! and [`Resources::encode`] before each render.
//!
//! A frame is lit in two steps. A compute pass goes over the frame's cells (or, zoomed out, its
//! blocks): it reads each one's state from wherever the frame is (on the device through
//! [`ghl::frame_wgsl`], or sent from the host), compares it with the state the same cell had in
//! the frame drawn before, and keeps how long ago it changed; it sums the frame's light for the
//! mean limit and gives off sparks. Then the fragment shader draws each pixel: its cell's colour
//! from the rule's palette in linear light, raised by the afterglow while the cell glows, the
//! mean of the cells it covers where a pixel stands for many or for a fraction of one, the lattice
//! between large cells, and the whole held under the mean limit and the peak.

use std::{
  collections::HashMap,
  sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc, Mutex,
  },
};

use egui::{PaintCallbackInfo, Rect};
use egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor};
use ghl::live::{Frame, Pixels};

use super::chrome::{Face, SlotPlace};
use crate::app::{
  light::{IconUpload, LightStats, Lighting, LIT},
  scene::{Dynamic, Slot},
  view::Placed,
};

/// How the target wants its colours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
  /// linear light, the target encodes (an `*Srgb` format) or keeps it (scRGB, `Rgba16Float`)
  Linear,
  /// sRGB-encoded values written as they are (a plain `Unorm` target)
  Gamma,
}

impl Encoding {
  pub fn of(format: wgpu::TextureFormat) -> Encoding {
    if format.is_srgb() || matches!(format, wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgba32Float) {
      Encoding::Linear
    } else {
      Encoding::Gamma
    }
  }
}

/// What one frame draws: the session's frame and how it lies on the viewport, the palette, how it
/// is lit, the slots' texts.
#[derive(Clone)]
pub struct Live {
  pub frame: Arc<Frame>,
  pub placed: Placed,
  /// the rule's colours, sRGB
  pub palette: Arc<Vec<[u8; 4]>>,
  pub light: Lighting,
  /// the rule's icons at the size the cells are drawn, where they are drawn
  pub icons: Option<Arc<IconUpload>>,
  pub dynamic: Dynamic,
}

/// The sparks kept at once: a ring, the oldest written over.
const SPARKS: u64 = 16384;
/// The most of a zoomed-out frame sent to the device in one draw: on this machine a copy goes at
/// some 5 GB/s (`examples/uploadbench.rs`), so some 0.4 ms of the frame's 2.
pub const PART: u64 = 2 << 20;

/// Let go of a frame: where this is its last holder and `later` is given, it is dropped on the
/// thread at the other end (the platform's). A zoomed-out frame is tens of megabytes, and giving
/// them back to the system takes a thread a millisecond or more, which the frame's thread does
/// not have.
pub fn let_go(f: Arc<Frame>, later: Option<&mpsc::Sender<Arc<Frame>>>) {
  if let (1, Some(tx)) = (Arc::strong_count(&f), later) {
    let _ = tx.send(f);
  }
}

/// A zoomed-out frame too large to send in one draw, as the runs of words it is sent as: its
/// live counts, then (with colours) their mean colours.
fn sent_in_parts(f: &Frame) -> Option<[&[u32]; 2]> {
  if f.gpu.is_some() {
    return None;
  }
  match &f.pixels {
    Pixels::Counts(c) if c.len() as u64 * 4 > PART => Some([c.as_slice(), &[]]),
    Pixels::Colours { live, mean } if (live.len() + mean.len()) as u64 * 4 > PART => Some([live.as_slice(), mean.as_slice()]),
    _ => None,
  }
}

/// Sparks given off a frame at most: the chance a changed cell gives one off is cut to it.
const SPARK_BUDGET: f32 = 600.0;
/// A spark's life, in seconds.
const SPARK_LIFE: f32 = 0.5;

/// What every shader of the cells reads: one uniform.
const P_WGSL: &str = r#"
struct P {
  mode: u32, w: u32, h: u32, encode: u32,
  px0: f32, py0: f32, cell: f32, paper: f32,
  level: u32, flags: u32, sx: i32, sy: i32,
  pw: u32, ph: u32, ncard: u32, frame: u32,
  dt: f32, fall: f32, peak: f32, gain: f32,
  limit: f32, vw: f32, vh: f32, spark_p: f32,
  paper_nits: f32, dpx: f32, dpy: f32, now: f32,
  gx: i32, gy: i32, life: f32, pad: f32,
  line: vec4f,
  // where the frame before's cells and this frame's begin in the history; where a zoomed-out
  // frame's colours begin in the host's buffer
  ob: u32, nb: u32, dfall: u32, cn: u32,
  // the blend's cells and generations; the icons' side; the rule's states
  nblend: u32, bgen: u32, isize: u32, states: u32,
}
"#;

/// How a cell is lit, for the shaders that read the palette. A cell's history is one word: its
/// state (zoomed out, its block's share of live cells in 65,536ths) in the low sixteen bits, how
/// far it has fallen back since it changed in the twelve above (4,095: all the way), and how much
/// of it changed in the top four (a block's share as a power of two: 15 is all of it).
const COMMON_WGSL: &str = r#"
const LIT: f32 = __LIT__;

// how bright a cell that changed still is, 1 in the frame it changed, 0 after the fall
fn fall_of(e: u32) -> f32 {
  let t = 1.0 - f32((e >> 16u) & 0xfffu) / 4095.0;
  return t * t;
}

// how much of the cell or block changed
fn amount_of(e: u32) -> f32 {
  let a = e >> 28u;
  if (p.mode >= 2u) { return select(exp2(f32(a) - 15.0), 0.0, a == 0u); }
  return f32(a) / 15.0;
}

// as bright as a cell glows: five times its light at paper white, or until its strongest
// primary reaches the peak, all three raised by one factor
fn lit_of(w: vec3f) -> vec3f {
  let m = max(w.r, max(w.g, w.b));
  if (m <= 0.0) { return w; }
  return w * clamp(p.peak / m, 1.0, LIT);
}

// the light of a cell of state `x` (or a block of `x` live cells, of colour `m`: the mean of its
// live cells' colours, or the first state's) with history `e`, in multiples of paper white
fn light_of(x: u32, m: vec3f, e: u32) -> vec3f {
  let glow = (p.flags & 1u) != 0u;
  let two = (p.flags & 32u) != 0u;
  if (p.mode >= 2u) {
    let base = m * min(f32(x) / pow(4.0, f32(p.level)) * p.gain, 1.0);
    if (!glow || (pal[1].a < 0.5 && pal[0].a < 0.5)) { return base; }
    let w = select(m, vec3f(1.0), two);
    return base + min(amount_of(e) * p.gain, 1.0) * max(lit_of(w) - m, vec3f(0.0)) * fall_of(e);
  }
  let s = x & 255u;
  let c = pal[s].rgb;
  if (!glow || pal[s].a < 0.5) { return c; }
  let w = select(c, vec3f(1.0), two);
  return c + (lit_of(w) - c) * fall_of(e) * amount_of(e);
}

"#;

/// A light in one word, as the compute pass keeps a cell's for the fragment shader: nine bits a
/// primary and an exponent they share (a two-hundredth of the strongest primary at the worst).
const LIGHT_WORD_WGSL: &str = r#"
fn pack9e5(c: vec3f) -> u32 {
  let m = max(c.r, max(c.g, c.b));
  if (m < 1e-6) { return 0u; }
  let e = clamp(floor(log2(m)) + 1.0, -15.0, 16.0);
  let s = exp2(e - 9.0);
  let q = min(round(max(c, vec3f(0.0)) / s), vec3f(511.0));
  return u32(q.r) | (u32(q.g) << 9u) | (u32(q.b) << 18u) | (u32(e + 15.0) << 27u);
}
fn unpack9e5(v: u32) -> vec3f {
  let s = exp2(f32(v >> 27u) - 15.0 - 9.0);
  return vec3f(f32(v & 511u), f32((v >> 9u) & 511u), f32((v >> 18u) & 511u)) * s;
}
"#;

/// A colour in linear light, in multiples of paper white, as the target wants it.
const OUT_WGSL: &str = r#"
fn out(c: vec3f) -> vec4f {
  if (p.encode == 0u) { return vec4f(c * p.paper, 1.); }
  // to sRGB, clipped at paper white
  let x = clamp(c, vec3f(0.), vec3f(1.));
  let lo = x * 12.92;
  let hi = 1.055 * pow(x, vec3f(1. / 2.4)) - 0.055;
  return vec4f(select(hi, lo, x <= vec3f(0.0031308)), 1.);
}
"#;

/// A frame on the device, its states gathered into the host's buffer for the compute pass, four
/// a word, each row padded to a whole number of words. A workgroup takes a tile of 8 rows by 32
/// cells, as the fragment shader's quads used to: neighbours walk the same nodes of the tree.
const GATHER_WGSL: &str = r#"
@group(1) @binding(0) var<uniform> p: P;
@group(1) @binding(1) var<storage, read_write> host: array<u32>;
@compute @workgroup_size(8, 8)
fn gather(@builtin(global_invocation_id) g: vec3u) {
  let words = (p.w + 3u) / 4u;
  if (g.x >= words || g.y >= p.h) { return; }
  var word = 0u;
  for (var b = 0u; b < 4u; b++) {
    let i = g.x * 4u + b;
    if (i < p.w) { word |= (ghl_state(i32(i), i32(g.y)) & 0xffu) << (b * 8u); }
  }
  host[g.y * words + g.x] = word;
}
"#;

/// The compute pass: each cell's state against the frame before, the frame's light, sparks.
const UPDATE_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> pal: array<vec4f, 256>;
@group(0) @binding(2) var<storage, read> host: array<u32>;
@group(0) @binding(3) var<storage, read_write> hist: array<u32>;
// light, changed and area are this frame's; most is the largest share of the viewport that
// changed in a frame since the stats were last read, in 65,536ths
struct Stats { light: atomic<u32>, changed: atomic<u32>, area: atomic<u32>, spawned: atomic<u32>, scale: f32, mean: f32, head: atomic<u32>, most: atomic<u32> }
struct Spark { a: vec4f, b: vec4f }
struct Shared { st: Stats, sparks: array<Spark> }
@group(0) @binding(4) var<storage, read_write> sh: Shared;
// each cell's light, as the fragment shader reads it, in a word
@group(0) @binding(5) var<storage, read_write> lights: array<u32>;
// the blend: a changed cell's index and its count, two words each
@group(0) @binding(6) var<storage, read> blend: array<u32>;
const N_SPARKS: u32 = __SPARKS__u;

// the state of a cell, four a word (cut on the host, row after row; gathered on the device, each
// row padded to whole words), or the count of a block, one a word
fn value_at(i: u32, j: u32) -> u32 {
  if (p.mode >= 2u) { return host[j * p.w + i]; }
  let k = select(j * p.w + i, j * ((p.w + 3u) & ~3u) + i, p.mode == 0u);
  return (host[k >> 2u] >> ((k & 3u) * 8u)) & 0xffu;
}

// the pixels of the viewport the cell covers
fn area_of(i: u32, j: u32) -> f32 {
  let x0 = max(p.px0 + f32(i) * p.cell, 0.0);
  let x1 = min(p.px0 + f32(i + 1u) * p.cell, p.vw);
  let y0 = max(p.py0 + f32(j) * p.cell, 0.0);
  let y1 = min(p.py0 + f32(j + 1u) * p.cell, p.vh);
  return max(x1 - x0, 0.0) * max(y1 - y0, 0.0);
}

fn hash(x: u32) -> u32 {
  var h = x * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  return (h >> 22u) ^ h;
}
fn rnd(a: u32, b: u32, c: u32) -> f32 { return f32(hash(a ^ hash(b ^ hash(c))) & 0xffffffu) / 16777216.0; }

// the workgroup's sums, a tree of them (atomics in the workgroup took DirectX 12's device down)
var<workgroup> red: array<vec3f, 256>;

@compute @workgroup_size(16, 16)
fn update(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  // the cell's light times its pixels, the pixels that changed, the pixels
  var acc = vec3f(0.0);
  if (g.x < p.w && g.y < p.h) {
    let i = g.x;
    let j = g.y;
    let v = value_at(i, j);
    // a block's share of live cells in 65,536ths: what is compared from frame to frame
    let v16 = select(v & 0xffffu, u32(round(min(f32(v) / pow(4.0, f32(p.level)), 1.0) * 65535.0)), p.mode >= 2u);
    let pi = i32(i) + p.sx;
    let pj = i32(j) + p.sy;
    let fresh = (p.flags & 2u) != 0u || pi < 0 || pj < 0 || u32(pi) >= p.pw || u32(pj) >= p.ph;
    var fall = 4095u;
    var amount = 0u;
    var changed = false;
    if (!fresh) {
      let o = hist[p.ob + u32(pj) * p.pw + u32(pi)];
      fall = min(((o >> 16u) & 0xfffu) + p.dfall, 4095u);
      amount = o >> 28u;
      let was = o & 0xffffu;
      if (was != v16) {
        changed = true;
        fall = 0u;
        // a block's share that changed, as a power of two
        let d = abs(f32(v16) - f32(was)) / 65535.0;
        amount = select(15u, u32(clamp(15.0 + floor(log2(d)), 1.0, 15.0)), p.mode >= 2u);
      }
    }
    let e = v16 | (fall << 16u) | (amount << 28u);
    hist[p.nb + j * p.w + i] = e;
    let a = area_of(i, j);
    // a block's colour: the mean of its live cells' (a rule of many states), else the first state's
    let m = select(pal[1].rgb, unpack9e5(host[p.cn + j * p.w + i]), p.mode == 3u);
    let l = light_of(v, m, e);
    // lit once, here: the fragment shader reads it (a cell lit there several times over took
    // DirectX 12's device down)
    lights[j * p.w + i] = pack9e5(l);
    // its light, its pixels where it is lit (half way and more to its glow), its pixels
    acc = vec3f(dot(l, vec3f(0.2126, 0.7152, 0.0722)) * a, select(0.0, a, fall_of(e) * amount_of(e) > 0.5 && (p.flags & 1u) != 0u), a);
    if (changed && (p.flags & 16u) != 0u && a > 0.0) {
      let s = select(v & 255u, 1u, p.mode >= 2u);
      if ((pal[s].a > 0.5 || p.mode >= 2u) && rnd(i, j, p.frame) < p.spark_p) {
        let k = atomicAdd(&sh.st.head, 1u) % N_SPARKS;
        atomicAdd(&sh.st.spawned, 1u);
        let ang = rnd(j, i, p.frame + 7u) * 6.2831853;
        let speed = 40.0 + 80.0 * rnd(i + 3u, j, p.frame);
        var w = select(pal[s].rgb, vec3f(1.0), (p.flags & 32u) != 0u);
        if (max(w.r, max(w.g, w.b)) <= 0.0) { w = vec3f(1.0); }
        sh.sparks[k].a = vec4f(p.px0 + (f32(i) + 0.5) * p.cell, p.py0 + (f32(j) + 0.5) * p.cell, cos(ang) * speed, sin(ang) * speed);
        sh.sparks[k].b = vec4f(lit_of(w), p.now);
      }
    }
  }
  // the frame's sums, a frame in eight: the mean limit and the guard against flashing are read
  // from them, and the scale they give holds until the next
  if ((p.flags & 256u) == 0u) { return; }
  red[li] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s) { red[li] += red[li + s]; }
    workgroupBarrier();
  }
  if (li == 0u) {
    atomicAdd(&sh.st.light, u32(red[0].x * 16.0));
    atomicAdd(&sh.st.changed, u32(red[0].y));
    atomicAdd(&sh.st.area, u32(red[0].z));
  }
}

// the mean limit: a frame whose mean passes it is scaled as a whole
@compute @workgroup_size(1)
fn finish() {
  let area = max(f32(atomicLoad(&sh.st.area)), 1.0);
  let mean = f32(atomicLoad(&sh.st.light)) / 16.0 / area;
  sh.st.mean = mean;
  sh.st.scale = select(1.0, p.limit / mean, mean > p.limit);
  atomicMax(&sh.st.most, u32(f32(atomicLoad(&sh.st.changed)) / area * 65535.0));
}

// the blend: a cell that changed within the frame's generations shows the states it held, each by
// the square root of its share, and glows as it would
@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= p.nblend) { return; }
  let k = blend[g.x * 2u];
  let val = blend[g.x * 2u + 1u];
  if (k >= p.w * p.h) { return; }
  let e = hist[p.nb + k];
  let s = e & 255u;
  let own = pal[s].rgb;
  var base: vec3f;
  if ((p.flags & 32u) != 0u) {
    // two states: live a share of the generations, the ground the rest
    let l = sqrt(f32(min(val, p.bgen)));
    let d = sqrt(f32(p.bgen - min(val, p.bgen)));
    base = (pal[1].rgb * l + pal[0].rgb * d) / max(l + d, 1e-6);
  } else {
    base = unpack9e5(val);
  }
  // and glows as a cell that changed does (written out here: DirectX 12 drew this pass black
  // with the lighting function called in it)
  var extra = vec3f(0.0);
  if ((p.flags & 1u) != 0u && pal[s].a > 0.5) {
    let w = select(own, vec3f(1.0), (p.flags & 32u) != 0u);
    extra = (lit_of(w) - own) * fall_of(e) * amount_of(e);
  }
  lights[k] = pack9e5(max(base + extra, vec3f(0.0)));
}

// the sparks drift, slow down, and move with the view
@compute @workgroup_size(64)
fn drift(@builtin(global_invocation_id) g: vec3u) {
  let k = g.x;
  if (k >= N_SPARKS) { return; }
  var s = sh.sparks[k];
  if (p.now - s.b.w > p.life) { return; }
  s.a.x += s.a.z * p.dt + p.dpx;
  s.a.y += s.a.w * p.dt + p.dpy;
  let slow = max(1.0 - 2.0 * p.dt, 0.0);
  s.a.z *= slow;
  s.a.w *= slow;
  sh.sparks[k] = s;
}
"#;

/// The cells, a pixel at a time.
const CELLS_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> pal: array<vec4f, 256>;
@group(0) @binding(2) var<storage, read> lights: array<u32>;
@group(0) @binding(3) var<storage, read> st: array<f32, 8>;
@group(0) @binding(4) var<storage, read> card: array<vec4f>;
// the icons, a square of isize pixels a state, RGBA a word; the cells' states (in the history)
@group(0) @binding(5) var<storage, read> icons: array<u32>;
@group(0) @binding(6) var<storage, read> hist: array<u32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let x = f32((i << 1u) & 2u);
  let y = f32(i & 2u);
  return vec4f(x * 2. - 1., 1. - y * 2., 0., 1.);
}

// a cell's light as the compute pass kept it
fn entry_light(i: i32, j: i32) -> vec3f {
  if (i < 0 || j < 0 || u32(i) >= p.w || u32(j) >= p.h) { return select(pal[0].rgb, vec3f(0.), p.mode >= 2u); }
  return unpack9e5(lights[u32(j) * p.w + u32(i)]);
}

// the test card: its patches at the nits they name, past the peak and the mean limit
fn card_at(q: vec2f) -> vec4f {
  var v = 0.0;
  for (var k = 0u; k < p.ncard; k++) {
    let r = card[k * 2u];
    if (q.x >= r.x && q.y >= r.y && q.x < r.x + r.z && q.y < r.y + r.w) { v = card[k * 2u + 1u].x / p.paper_nits; }
  }
  return out(vec3f(v));
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  if ((p.flags & 8u) != 0u) { return card_at(pos.xy); }
  // nothing uploaded yet
  if (!(p.cell > 0.0) || p.w == 0u) { return out(vec3f(0.)); }
  var l: vec3f;
  if (p.cell >= 1.0 && fract(p.cell) == 0.0) {
    // whole pixels a cell: each pixel has its one cell
    let i = i32(floor((pos.x - p.px0) / p.cell));
    let j = i32(floor((pos.y - p.py0) / p.cell));
    l = entry_light(i, j);
    if ((p.flags & 512u) != 0u && p.cell >= 16.0 && i >= 0 && j >= 0 && u32(i) < p.w && u32(j) < p.h) {
      // the state's icon, over the ground, as Golly draws it; lit as the cell is
      let s = hist[p.nb + u32(j) * p.w + u32(i)] & 255u;
      if (s != 0u && s < p.states) {
        let n = p.isize;
        // the pixel's place among the cell's whole pixels (the first is the first whose middle is in
        // the cell), to the icon's pixels
        let lx = floor(pos.x) - ceil(p.px0 + f32(i) * p.cell - 0.5);
        let ly = floor(pos.y) - ceil(p.py0 + f32(j) * p.cell - 0.5);
        let tx = min(u32(max(lx, 0.0) * f32(n) / p.cell), n - 1u);
        let ty = min(u32(max(ly, 0.0) * f32(n) / p.cell), n - 1u);
        let t = icons[(s * n + ty) * n + tx];
        let rgba = vec4f(f32(t & 255u), f32((t >> 8u) & 255u), f32((t >> 16u) & 255u), f32(t >> 24u)) / 255.0;
        let own = pal[s].rgb;
        let y = vec3f(0.2126, 0.7152, 0.0722);
        let k = dot(l, y) / max(dot(own, y), 1e-6);
        var c = own;
        if ((p.flags & 1024u) != 0u) {
          c = select(pow((rgba.rgb + 0.055) / 1.055, vec3f(2.4)), rgba.rgb / 12.92, rgba.rgb <= vec3f(0.04045));
        }
        l = mix(pal[0].rgb, c * k, rgba.a);
      }
    }
    if ((p.flags & 4u) != 0u && p.cell >= 8.0) {
      // the lattice on the first pixel of a cell, mixed in so that no pixel of a cell is lost
      let lx = pos.x - (p.px0 + f32(i) * p.cell);
      let ly = pos.y - (p.py0 + f32(j) * p.cell);
      if (lx < 1.0 || ly < 1.0) {
        let heavy = (lx < 1.0 && (p.gx + i) % 10 == 0) || (ly < 1.0 && (p.gy + j) % 10 == 0);
        l = mix(l, p.line.rgb, select(0.22, 0.45, heavy));
      }
    }
  } else {
    // a pixel that stands for a fraction of a cell or of a block, or for several: the mean of
    // what it covers, by area
    let a = (pos.x - 0.5 - p.px0) / p.cell;
    let b = (pos.x + 0.5 - p.px0) / p.cell;
    let c = (pos.y - 0.5 - p.py0) / p.cell;
    let d = (pos.y + 0.5 - p.py0) / p.cell;
    // a pixel covers at most three entries a side (a block is at least 0.7 pixels): each of
    // the nine is weighed by how much of it the pixel covers
    let i0 = floor(a);
    let j0 = floor(c);
    let wx = clamp(vec3f(min(b, i0 + 1.0) - a, min(b, i0 + 2.0) - (i0 + 1.0), b - (i0 + 2.0)), vec3f(0.0), vec3f(1.0));
    let wy = clamp(vec3f(min(d, j0 + 1.0) - c, min(d, j0 + 2.0) - (j0 + 1.0), d - (j0 + 2.0)), vec3f(0.0), vec3f(1.0));
    let ix = i32(i0);
    let jy = i32(j0);
    let sum = (entry_light(ix, jy) * wx.x + entry_light(ix + 1, jy) * wx.y + entry_light(ix + 2, jy) * wx.z) * wy.x
      + (entry_light(ix, jy + 1) * wx.x + entry_light(ix + 1, jy + 1) * wx.y + entry_light(ix + 2, jy + 1) * wx.z) * wy.y
      + (entry_light(ix, jy + 2) * wx.x + entry_light(ix + 1, jy + 2) * wx.y + entry_light(ix + 2, jy + 2) * wx.z) * wy.z;
    l = sum / ((b - a) * (d - c));
  }
  // the mean limit, on the mean as last summed: a limit set now is in force now
  if (st[5] > p.limit) { l *= p.limit / st[5]; }
  let m = max(l.r, max(l.g, l.b));
  if (m > p.peak) { l *= p.peak / m; }
  return out(l);
}
"#;

/// The sparks, over the cells.
const SPARKS_WGSL: &str = r#"
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> pal: array<vec4f, 256>;
struct Spark { a: vec4f, b: vec4f }
struct Shared { st: array<vec4f, 2>, sparks: array<Spark> }
@group(0) @binding(2) var<storage, read> sh: Shared;
struct O { @builtin(position) pos: vec4f, @location(0) c: vec3f };

@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) k: u32) -> O {
  let s = sh.sparks[k];
  var o: O;
  let age = p.now - s.b.w;
  if (age < 0.0 || age > p.life || s.b.w <= 0.0) {
    o.pos = vec4f(2., 2., 0., 1.);
    o.c = vec3f(0.);
    return o;
  }
  let corner = array<vec2f, 6>(vec2f(0., 0.), vec2f(1., 0.), vec2f(0., 1.), vec2f(1., 0.), vec2f(1., 1.), vec2f(0., 1.))[vi];
  let q = s.a.xy + (corner * 2.0 - 1.0) * 1.5;
  o.pos = vec4f(q.x / p.vw * 2. - 1., 1. - q.y / p.vh * 2., 0., 1.);
  let f = 1.0 - age / p.life;
  o.c = s.b.rgb * f * f;
  return o;
}

@fragment fn fs(i: O) -> @location(0) vec4f {
  let c = out(i.c);
  return vec4f(c.rgb, 0.);
}
"#;

const TEXT_WGSL: &str = r#"
struct S { size: vec2f, paper: f32, encode: f32 };
@group(0) @binding(0) var<uniform> screen: S;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
struct O { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) color: vec4f };
@vertex fn vs(@builtin(vertex_index) i: u32, @location(0) rect: vec4f, @location(1) uvr: vec4f, @location(2) color: vec4f) -> O {
  let c = array<vec2f, 6>(vec2f(0., 0.), vec2f(1., 0.), vec2f(0., 1.), vec2f(1., 0.), vec2f(1., 1.), vec2f(0., 1.))[i];
  let q = rect.xy + c * rect.zw;
  var o: O;
  o.pos = vec4f(q.x / screen.size.x * 2. - 1., 1. - q.y / screen.size.y * 2., 0., 1.);
  o.uv = mix(uvr.xy, uvr.zw, c);
  o.color = color;
  return o;
}
fn lin1(c: f32) -> f32 { return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045); }
// as egui's own shader blends text: the sRGB colour times the coverage, premultiplied
@fragment fn fs(i: O) -> @location(0) vec4f {
  let a = textureSample(atlas, samp, i.uv).a * i.color.a;
  let g = i.color.rgb * a;
  if (screen.encode > 0.5) { return vec4f(g, a); }
  return vec4f(vec3f(lin1(g.r), lin1(g.g), lin1(g.b)) * screen.paper, a);
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Quad {
  rect: [f32; 4],
  uv: [f32; 4],
  color: [f32; 4],
}

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
  // SAFETY: `T` is a #[repr(C)] struct of f32 or a plain number with no padding, and the slice
  // is borrowed for the returned lifetime
  unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn srgb_to_linear(u: u8) -> f32 {
  let c = u as f32 / 255.0;
  if c <= 0.04045 {
    c / 12.92
  } else {
    ((c + 0.055) / 1.055).powf(2.4)
  }
}

/// The uniform of the cells' shaders, as [`COMMON_WGSL`] lays it out: 40 words.
#[derive(Clone, Copy)]
struct Params {
  w: [u32; 44],
}

impl Default for Params {
  fn default() -> Self {
    Params { w: [0; 44] }
  }
}

impl Params {
  fn u(&mut self, i: usize, v: u32) {
    self.w[i] = v;
  }
  fn i(&mut self, i: usize, v: i32) {
    self.w[i] = v as u32;
  }
  fn f(&mut self, i: usize, v: f32) {
    self.w[i] = v.to_bits();
  }
}

fn layout_entry(binding: u32, stages: wgpu::ShaderStages, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
  wgpu::BindGroupLayoutEntry { binding, visibility: stages, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None }
}

fn ro() -> wgpu::BufferBindingType {
  wgpu::BufferBindingType::Storage { read_only: true }
}

fn rw() -> wgpu::BufferBindingType {
  wgpu::BufferBindingType::Storage { read_only: false }
}

/// The frame drawn before, as the compute pass needs it to compare.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Last {
  x: i64,
  y: i64,
  w: u32,
  h: u32,
  level: u32,
  mode: u32,
  epoch: u64,
  px0: f64,
  py0: f64,
  cell: f64,
  now: f64,
}

/// The passes' times on the GPU, in a timing run: timestamps 0 and 1 the gather, 2 and 3 the
/// light, 4 and 5 egui's pass (the cells and the chrome), 6 and 7 the last pass.
pub struct Timing {
  pub set: wgpu::QuerySet,
  resolve: wgpu::Buffer,
  read: wgpu::Buffer,
  ready: Arc<AtomicBool>,
  busy: bool,
  period: f32,
  /// a frame's times, ms: the gather, the light, egui's pass, the last pass
  pub samples: Vec<[f32; 4]>,
  frames: u64,
}

impl Timing {
  pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Timing {
    let set = device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("pass times"), ty: wgpu::QueryType::Timestamp, count: 8 });
    let resolve = device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("pass times"),
      size: 64,
      usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
      mapped_at_creation: false,
    });
    let read = device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("pass times"),
      size: 64,
      usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
      mapped_at_creation: false,
    });
    Timing { set, resolve, read, ready: Arc::new(AtomicBool::new(false)), busy: false, period: queue.get_timestamp_period(), samples: Vec::new(), frames: 0 }
  }

  /// The frame's timestamps resolved; a frame in sixteen read back.
  pub fn resolve(&mut self, enc: &mut wgpu::CommandEncoder) -> bool {
    self.frames += 1;
    if self.busy && self.ready.load(Ordering::Acquire) {
      if let Ok(view) = self.read.slice(..).get_mapped_range() {
        let t: Vec<u64> = view.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect();
        let d = |a: usize| if t[a + 1] > t[a] { (t[a + 1] - t[a]) as f32 * self.period / 1e6 } else { 0.0 };
        self.samples.push([d(0), d(2), d(4), d(6)]);
      }
      self.read.unmap();
      self.ready.store(false, Ordering::Release);
      self.busy = false;
    }
    enc.resolve_query_set(&self.set, 0..8, &self.resolve, 0);
    if !self.busy && self.frames.is_multiple_of(16) {
      enc.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, 64);
      self.busy = true;
      return true;
    }
    false
  }

  /// After the submit of a frame that copied its times out.
  pub fn map(&self) {
    let r = self.ready.clone();
    self.read.slice(..).map_async(wgpu::MapMode::Read, move |x| r.store(x.is_ok(), Ordering::Release));
  }
}

/// Everything the program draws with, kept in egui's callback resources.
pub struct Resources {
  encoding: Encoding,
  /// the target is of half floats: paper white is the value the levels give it, else 1
  float: bool,
  paper: f32,
  // the compute pass: a frame on the device gathered, then each cell against the frame before
  gather: wgpu::ComputePipeline,
  update: wgpu::ComputePipeline,
  scatter: wgpu::ComputePipeline,
  finish: wgpu::ComputePipeline,
  drift: wgpu::ComputePipeline,
  frame_layout: wgpu::BindGroupLayout,
  gather_layout: wgpu::BindGroupLayout,
  compute_layout: wgpu::BindGroupLayout,
  frame0: Option<wgpu::BindGroup>,
  // the cells and the sparks
  cells: wgpu::RenderPipeline,
  cells_layout: wgpu::BindGroupLayout,
  sparks_pipe: wgpu::RenderPipeline,
  sparks_layout: wgpu::BindGroupLayout,
  params: wgpu::Buffer,
  palette: wgpu::Buffer,
  host: wgpu::Buffer,
  /// each cell's state and how long ago it changed, in two halves: the frame before's, and this
  /// one's
  hist: wgpu::Buffer,
  /// which half this frame writes
  flip: usize,
  /// each cell's light this frame
  lights: wgpu::Buffer,
  /// the frame's stats, then the ring of sparks
  stats: wgpu::Buffer,
  card: wgpu::Buffer,
  /// the blend's changed cells and their counts, and how many this frame
  blend: wgpu::Buffer,
  nblend: u32,
  /// the icons as last sent, and which
  icons: wgpu::Buffer,
  icons_key: String,
  gather_group: Option<wgpu::BindGroup>,
  compute_group: Option<wgpu::BindGroup>,
  cells_group: Option<wgpu::BindGroup>,
  sparks_group: Option<wgpu::BindGroup>,
  /// the dispatch this frame needs, in workgroups (none: nothing to do)
  pending: Option<(u32, u32, u32)>,
  last: Option<Last>,
  frames: u32,
  /// the stats read back: buffers to copy into, which are mapped, and the newest read
  readback: Vec<(wgpu::Buffer, Arc<AtomicBool>, bool)>,
  next_readback: usize,
  /// the read buffer the commands just recorded copy into, to be mapped once they are submitted
  to_map: Option<usize>,
  latest: Arc<Mutex<Option<LightStats>>>,
  /// stats read since the frame's thread last took them
  fresh: Option<LightStats>,
  /// the palette as last written, in linear light, whether each state glows in the fourth place
  last_palette: Vec<f32>,
  /// the frame drawn: kept until the next, so that its buffers are not written meanwhile
  held: Option<Arc<Frame>>,
  /// a zoomed-out frame too large to send in one draw, sent a part a draw into `host_back`
  /// while the frame before is drawn, and how many of its bytes are sent
  host_back: wgpu::Buffer,
  staged: Option<(Arc<Frame>, u64, u32)>,
  /// the part of the staged frame this draw sends, and the belt it goes through: its chunks are
  /// used again once the device has copied from them, so a part allocates nothing
  due: Option<(Arc<Frame>, u64, u64)>,
  /// the draws the newest frame takes to send: 1, or more for a zoomed-out frame too large for
  /// one (the engine is asked for frames no faster than they are shown)
  pub parts: u32,
  /// where frames the renderer lets go of are dropped (`let_go`); none: here
  pub let_go: Option<mpsc::Sender<Arc<Frame>>>,
  belt: wgpu::util::StagingBelt,
  /// the share of live cells in the densest block of the frame drawn, for the gain: found once a
  /// frame, as it is sent (none for a frame of cells)
  pub densest: Option<f64>,
  /// the bytes of `host_back` to copy into `host` before this draw's passes: the staged frame
  /// is all there
  copy_back: Option<u64>,
  /// paint the sparks
  sparks_on: bool,
  /// in a timing run: the passes' times on the GPU
  pub timing: Option<Timing>,
  text: wgpu::RenderPipeline,
  text_layout: wgpu::BindGroupLayout,
  text_uniform: wgpu::Buffer,
  sampler: wgpu::Sampler,
  atlas: Option<(wgpu::BindGroup, [f32; 2])>,
  quads: wgpu::Buffer,
  quad_cap: usize,
  ranges: HashMap<Slot, std::ops::Range<u32>>,
  /// how the last build placed the slots, and its faces
  pub slots: Vec<SlotPlace>,
  pub faces: Vec<Face>,
}

impl Resources {
  pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, paper: f32) -> Resources {
    let common = format!("{P_WGSL}\n{}", COMMON_WGSL.replace("__LIT__", &format!("{LIT:.1}")));
    let cs = wgpu::ShaderStages::COMPUTE;
    let fs = wgpu::ShaderStages::FRAGMENT;
    let vfs = wgpu::ShaderStages::VERTEX_FRAGMENT;
    let uniform = wgpu::BufferBindingType::Uniform;
    // the compute pass: the frame (group 0) and ours (group 1)
    let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("ghl frame"), entries: &ghl::gpu::frames::GpuFrame::layout_entries(cs) });
    let gather_layout =
      device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("gather"), entries: &[layout_entry(0, cs, uniform), layout_entry(1, cs, rw())] });
    let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: Some("light"),
      entries: &[
        layout_entry(0, cs, uniform),
        layout_entry(1, cs, ro()),
        layout_entry(2, cs, ro()),
        layout_entry(3, cs, rw()),
        layout_entry(4, cs, rw()),
        layout_entry(5, cs, rw()),
        layout_entry(6, cs, ro()),
      ],
    });
    let compute = |label: &str, src: String, layouts: &[Option<&wgpu::BindGroupLayout>], entries: &[&str]| -> Vec<wgpu::ComputePipeline> {
      let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(src.into()) });
      let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: layouts, immediate_size: 0 });
      entries
        .iter()
        .map(|e| {
          device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(e),
            layout: Some(&pl),
            module: &module,
            entry_point: Some(e),
            compilation_options: Default::default(),
            cache: None,
          })
        })
        .collect()
    };
    let gather = compute("gather", format!("{}\n{P_WGSL}\n{GATHER_WGSL}", ghl::frame_wgsl(0)), &[Some(&frame_layout), Some(&gather_layout)], &["gather"]).remove(0);
    let mut v = compute(
      "light",
      format!("{common}\n{LIGHT_WORD_WGSL}\n{}", UPDATE_WGSL.replace("__SPARKS__", &SPARKS.to_string())),
      &[Some(&compute_layout)],
      &["update", "finish", "drift", "scatter"],
    );
    let (scatter, drift, finish, update) = (v.remove(3), v.remove(2), v.remove(1), v.remove(0));

    let cells_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: Some("cells"),
      entries: &[
        layout_entry(0, vfs, uniform),
        layout_entry(1, fs, ro()),
        layout_entry(2, fs, ro()),
        layout_entry(3, fs, ro()),
        layout_entry(4, fs, ro()),
        layout_entry(5, fs, ro()),
        layout_entry(6, fs, ro()),
      ],
    });
    let src = format!("{P_WGSL}\n{LIGHT_WORD_WGSL}\n{OUT_WGSL}\n{CELLS_WGSL}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("cells"), source: wgpu::ShaderSource::Wgsl(src.into()) });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("cells"), bind_group_layouts: &[Some(&cells_layout)], immediate_size: 0 });
    let target = [Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })];
    let cells = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
      label: Some("cells"),
      layout: Some(&pl),
      vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
      primitive: wgpu::PrimitiveState::default(),
      depth_stencil: None,
      multisample: Default::default(),
      fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &target }),
      multiview_mask: None,
      cache: None,
    });

    let sparks_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: Some("sparks"),
      entries: &[layout_entry(0, vfs, uniform), layout_entry(1, fs, ro()), layout_entry(2, wgpu::ShaderStages::VERTEX, ro())],
    });
    let src = format!("{P_WGSL}\n{OUT_WGSL}\n{SPARKS_WGSL}");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("sparks"), source: wgpu::ShaderSource::Wgsl(src.into()) });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("sparks"), bind_group_layouts: &[Some(&sparks_layout)], immediate_size: 0 });
    let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
    let target = [Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState { color: add, alpha: add }), write_mask: wgpu::ColorWrites::COLOR })];
    let sparks_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
      label: Some("sparks"),
      layout: Some(&pl),
      vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
      primitive: wgpu::PrimitiveState::default(),
      depth_stencil: None,
      multisample: Default::default(),
      fragment: Some(wgpu::FragmentState { module: &module, entry_point: Some("fs"), compilation_options: Default::default(), targets: &target }),
      multiview_mask: None,
      cache: None,
    });

    let storage = |label: &str, size: u64, extra: wgpu::BufferUsages| {
      device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
        mapped_at_creation: false,
      })
    };
    let none = wgpu::BufferUsages::empty();
    let params = device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("cells params"),
      size: std::mem::size_of::<Params>() as u64,
      usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    let palette = storage("palette", 256 * 16, none);
    let host = storage("host cells", 4 * 1024 * 1024, none);
    let hist = storage("cells' history", 16 * 1024 * 1024, none);
    let lights = storage("cells' light", 16 * 1024 * 1024, none);
    let stats = storage("light stats and sparks", 32 + SPARKS * 32, wgpu::BufferUsages::COPY_SRC);
    let card = storage("test card", 64 * 32, none);
    let blend = storage("blend", 64 * 1024, none);
    let icons = storage("icons", 16, none);
    let readback = (0..3)
      .map(|_| {
        (
          device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("light stats read"),
            size: 32,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
          }),
          Arc::new(AtomicBool::new(false)),
          false,
        )
      })
      .collect();

    let tmodule = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("slots"), source: wgpu::ShaderSource::Wgsl(TEXT_WGSL.into()) });
    let text_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: Some("slots"),
      entries: &[
        layout_entry(0, vfs, uniform),
        wgpu::BindGroupLayoutEntry {
          binding: 1,
          visibility: fs,
          ty: wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable: true }, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
          count: None,
        },
        wgpu::BindGroupLayoutEntry { binding: 2, visibility: fs, ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None },
      ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("slots"), bind_group_layouts: &[Some(&text_layout)], immediate_size: 0 });
    let ttarget = [Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })];
    let text = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
      label: Some("slots"),
      layout: Some(&pl),
      vertex: wgpu::VertexState {
        module: &tmodule,
        entry_point: Some("vs"),
        compilation_options: Default::default(),
        buffers: &[Some(wgpu::VertexBufferLayout {
          array_stride: std::mem::size_of::<Quad>() as u64,
          step_mode: wgpu::VertexStepMode::Instance,
          attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4, 2 => Float32x4],
        })],
      },
      primitive: wgpu::PrimitiveState::default(),
      depth_stencil: None,
      multisample: Default::default(),
      fragment: Some(wgpu::FragmentState { module: &tmodule, entry_point: Some("fs"), compilation_options: Default::default(), targets: &ttarget }),
      multiview_mask: None,
      cache: None,
    });
    let text_uniform = device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("slots"),
      size: 16,
      usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor { mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
    let quad_cap = 4096;
    let quads = device.create_buffer(&wgpu::BufferDescriptor {
      label: Some("slot glyphs"),
      size: (quad_cap * std::mem::size_of::<Quad>()) as u64,
      usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
      mapped_at_creation: false,
    });
    let mut r = Resources {
      encoding: Encoding::of(format),
      float: matches!(format, wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgba32Float),
      paper,
      gather,
      update,
      scatter,
      finish,
      drift,
      frame_layout,
      gather_layout,
      compute_layout,
      frame0: None,
      cells,
      cells_layout,
      sparks_pipe,
      sparks_layout,
      params,
      palette,
      host,
      hist,
      flip: 0,
      lights,
      stats,
      card,
      blend,
      nblend: 0,
      icons,
      icons_key: String::new(),
      gather_group: None,
      compute_group: None,
      cells_group: None,
      sparks_group: None,
      pending: None,
      last: None,
      frames: 0,
      readback,
      next_readback: 0,
      to_map: None,
      latest: Arc::new(Mutex::new(None)),
      fresh: None,
      last_palette: Vec::new(),
      held: None,
      host_back: device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("host counts, a part a draw"),
        size: 4,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
      }),
      staged: None,
      due: None,
      parts: 1,
      let_go: None,
      belt: wgpu::util::StagingBelt::new(device.clone(), PART),
      densest: None,
      copy_back: None,
      sparks_on: false,
      timing: None,
      text,
      text_layout,
      text_uniform,
      sampler,
      atlas: None,
      quads,
      quad_cap,
      ranges: HashMap::new(),
      slots: Vec::new(),
      faces: Vec::new(),
    };
    r.make_groups(device);
    r
  }

  /// The bind groups of the buffers as they are now: one a direction of the history's ping-pong.
  fn make_groups(&mut self, device: &wgpu::Device) {
    fn e(b: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
      wgpu::BindGroupEntry { binding: b, resource: buf.as_entire_binding() }
    }
    self.gather_group =
      Some(device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("gather"), layout: &self.gather_layout, entries: &[e(0, &self.params), e(1, &self.host)] }));
    self.compute_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: Some("light"),
      layout: &self.compute_layout,
      entries: &[e(0, &self.params), e(1, &self.palette), e(2, &self.host), e(3, &self.hist), e(4, &self.stats), e(5, &self.lights), e(6, &self.blend)],
    }));
    self.cells_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: Some("cells"),
      layout: &self.cells_layout,
      entries: &[e(0, &self.params), e(1, &self.palette), e(2, &self.lights), e(3, &self.stats), e(4, &self.card), e(5, &self.icons), e(6, &self.hist)],
    }));
    self.sparks_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: Some("sparks"),
      layout: &self.sparks_layout,
      entries: &[e(0, &self.params), e(1, &self.palette), e(2, &self.stats)],
    }));
  }

  pub fn set_paper(&mut self, paper: f32) {
    self.paper = paper;
  }

  /// egui's font atlas, bound again whenever egui makes it anew.
  pub fn bind_atlas(&mut self, device: &wgpu::Device, renderer: &egui_wgpu::Renderer) {
    let Some(t) = renderer.texture(&egui::TextureId::default()).and_then(|t| t.texture.as_ref()) else { return };
    let view = t.create_view(&Default::default());
    let size = [t.width() as f32, t.height() as f32];
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: Some("slots"),
      layout: &self.text_layout,
      entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: self.text_uniform.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
      ],
    });
    self.atlas = Some((group, size));
  }

  /// This frame's cells, light and numbers, into the buffers: `size` the target in pixels, `ppp`
  /// pixels a point. The compute pass is recorded by [`Resources::encode`].
  pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, live: &Live, size: [u32; 2], ppp: f32) {
    let (Some(f), sent) = self.frame_to_draw(device, &live.frame) else {
      // the first frame is still being sent: nothing to draw yet
      self.pending = None;
      self.write_slots(queue, &live.dynamic, size, ppp);
      return;
    };
    let f = &f;
    // a frame already on the device is not sent again: a paused universe, or the engine slower
    // than the display
    let fresh = !sent && !self.held.as_ref().is_some_and(|h| Arc::ptr_eq(h, f));
    if fresh {
      self.densest = crate::app::light::densest(f);
    }
    let v = f.view;
    let lt = &live.light;
    let (mode, w, h) = match (&f.gpu, &f.pixels) {
      (Some(g), _) => {
        self.frame0 = Some(g.bind_group(device, &self.frame_layout));
        let (w, h) = ((g.rect.w as u32).min(v.w), (g.rect.h as u32).min(v.h));
        // room for its states, gathered a word a cell
        self.grow_host(device, w.div_ceil(4) as u64 * 4 * h as u64);
        (0u32, w, h)
      }
      (None, Pixels::Cells(c)) if !c.is_empty() => {
        self.frame0 = None;
        if fresh {
          let mut b = c.clone();
          b.resize(c.len().div_ceil(4) * 4, 0);
          self.write_host(device, queue, &b);
        }
        (1, v.w, v.h)
      }
      (None, Pixels::Counts(c)) if !c.is_empty() => {
        self.frame0 = None;
        if fresh {
          self.write_host(device, queue, bytes(c));
        }
        (2, v.w, v.h)
      }
      (None, Pixels::Colours { live, mean }) if !live.is_empty() => {
        // the live cells of each block, then their mean colour
        self.frame0 = None;
        if fresh {
          self.grow_host(device, (live.len() + mean.len()) as u64 * 4);
          queue.write_buffer(&self.host, 0, bytes(live));
          queue.write_buffer(&self.host, live.len() as u64 * 4, bytes(mean));
        }
        (3, v.w, v.h)
      }
      _ => {
        self.frame0 = None;
        (1, 0, 0)
      }
    };
    if let Some(old) = self.held.replace(f.clone()) {
      let_go(old, self.let_go.as_ref());
    }
    let p = &live.placed;
    // the frame's view may lag the placed one by a frame: draw the frame where its own view lies
    let (dx, dy) = ((v.x as i128 - p.view.x as i128) as f64, (v.y as i128 - p.view.y as i128) as f64);
    let same_level = v.level == p.view.level;
    let (px0, py0) = if same_level { (p.px0 + dx * p.cell_px, p.py0 + dy * p.cell_px) } else { (p.px0, p.py0) };
    let cell = p.cell_px;

    // the history: grown to twice the frame's cells, compared with the frame before where it can be
    // a word a cell, in two halves
    let need = (w as u64 * h as u64 * 4).max(4);
    if 2 * need > self.hist.size() {
      let cap = (2 * need).next_power_of_two();
      self.hist = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cells' history"),
        size: cap,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
      });
      self.lights = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cells' light"),
        size: cap / 2,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
      });
      self.last = None;
      self.make_groups(device);
    }
    let half = (self.hist.size() / 8) as u32;
    let now = lt.now;
    let (sx, sy, reset, pw, ph, dt, dpx, dpy) = match self.last {
      Some(l) if l.level == v.level && l.mode.min(1) == mode.min(1) && l.mode / 2 == mode / 2 && l.epoch == lt.epoch && (l.cell - cell).abs() < 1e-9 => {
        let (sx, sy) = (v.x as i128 - l.x as i128, v.y as i128 - l.y as i128);
        let far = sx.abs() > i32::MAX as i128 / 2 || sy.abs() > i32::MAX as i128 / 2;
        let dt = (now - l.now).clamp(0.0, 1.0) as f32;
        // where the cell that was at the old corner is now, in pixels
        let dpx = (px0 - sx as f64 * cell - l.px0) as f32;
        let dpy = (py0 - sy as f64 * cell - l.py0) as f32;
        (sx.clamp(-1 << 30, 1 << 30) as i32, sy.clamp(-1 << 30, 1 << 30) as i32, far, l.w, l.h, dt, dpx, dpy)
      }
      _ => (0, 0, true, 0, 0, 0.0, 0.0, 0.0),
    };
    self.last = Some(Last { x: v.x, y: v.y, w, h, level: v.level, mode, epoch: lt.epoch, px0, py0, cell, now });
    self.flip ^= 1;
    self.frames = self.frames.wrapping_add(1);

    let l = &lt.levels;
    let paper = if self.float { l.paper_value() } else { 1.0 };
    self.paper = paper;
    let enc = if self.encoding == Encoding::Linear { 0u32 } else { 1 };
    // whole pixels a cell, or a block a pixel: else the fragment shader filters the cells' light
    let fine = !(cell >= 1.0 && cell.fract() == 0.0);
    // the frame's light and what is lit are summed a frame in eight, the first among them
    let sums = self.frames % 8 == 1;
    let flags = (l.afterglow as u32)
      | ((reset as u32) << 1)
      | ((lt.grid as u32) << 2)
      | ((l.card as u32) << 3)
      | ((l.sparks as u32) << 4)
      | ((lt.two as u32) << 5)
      | ((l.hdr as u32) << 6)
      | ((fine as u32) << 7)
      | ((sums as u32) << 8);
    let line = super::theme::Ink::line();
    let mut q = Params::default();
    q.u(0, mode);
    q.u(1, w);
    q.u(2, h);
    q.u(3, enc);
    q.f(4, px0 as f32);
    q.f(5, py0 as f32);
    q.f(6, cell as f32);
    q.f(7, paper);
    q.u(8, v.level);
    q.u(9, flags);
    q.i(10, sx);
    q.i(11, sy);
    q.u(12, pw);
    q.u(13, ph);
    q.u(14, lt.card.len().min(32) as u32);
    q.u(15, self.frames);
    q.f(16, dt);
    q.f(17, l.fall);
    q.f(18, l.peak_ratio());
    q.f(19, lt.gain);
    q.f(20, l.mean / l.paper);
    q.f(21, size[0] as f32);
    q.f(22, size[1] as f32);
    // the chance a changed cell gives off a spark, from how many changed in the frame before
    let changed = self.stats().map_or(0.0, |s| s.changed * size[0] as f32 * size[1] as f32 / (cell * cell).max(1e-6) as f32);
    q.f(23, if changed > SPARK_BUDGET { SPARK_BUDGET / changed } else { 1.0 });
    q.f(24, l.paper);
    q.f(25, dpx);
    q.f(26, dpy);
    q.f(27, now as f32);
    q.i(28, v.x.rem_euclid(10) as i32);
    q.i(29, v.y.rem_euclid(10) as i32);
    q.f(30, SPARK_LIFE);
    q.f(32, srgb_to_linear(line.r()));
    q.f(33, srgb_to_linear(line.g()));
    q.f(34, srgb_to_linear(line.b()));
    q.f(35, 1.0);
    // the half written this frame, and the other
    q.u(36, if self.flip == 0 { half } else { 0 });
    q.u(37, if self.flip == 0 { 0 } else { half });
    // how far a cell falls back in this frame, in 4,095ths of the fall
    q.u(38, ((dt / l.fall.max(0.001)) * 4095.0).ceil().min(4095.0) as u32);
    q.u(39, w * h);
    // the blend: the cells that changed within the frame's generations, on plain cells
    self.nblend = 0;
    if let (Some(Ok(b)), 1) = (&f.blend, mode) {
      let words: Vec<u32> = match &b.counts {
        ghl::blend::BlendCells::Live(c) => b.changed.iter().zip(c).flat_map(|(&k, &n)| [k, n as u32]).collect(),
        ghl::blend::BlendCells::Lifted(c) => b.changed.iter().zip(c).flat_map(|(&k, &n)| [k, n]).collect(),
      };
      if !words.is_empty() {
        let need = (words.len() * 4) as u64;
        if need > self.blend.size() {
          self.blend = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("blend"),
            size: need.next_power_of_two(),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
          });
          self.make_groups(device);
        }
        queue.write_buffer(&self.blend, 0, bytes(&words));
        self.nblend = (words.len() / 2) as u32;
      }
      q.u(41, b.generations);
    }
    q.u(40, self.nblend);
    // the icons, sent again where the rule or their size changed
    let mut icons = 0u32;
    if let Some(ic) = &live.icons {
      if ic.key != self.icons_key {
        let words: Vec<u32> = ic.pixels.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let need = (words.len() * 4) as u64;
        if need > self.icons.size() {
          self.icons = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("icons"),
            size: need.next_power_of_two(),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
          });
          self.make_groups(device);
        }
        queue.write_buffer(&self.icons, 0, bytes(&words));
        self.icons_key = ic.key.clone();
      }
      q.u(42, ic.size);
      icons = (1 << 9) | ((ic.multicolour as u32) << 10);
    }
    q.u(9, flags | icons);
    q.u(43, live.palette.len().min(256) as u32);
    queue.write_buffer(&self.params, 0, bytes(&q.w));
    // the palette, where it changed
    let pal: Vec<f32> = (0..256)
      .flat_map(|s| {
        let c = live.palette.get(s).copied().unwrap_or([0, 0, 0, 255]);
        let glows = lt.glows.get(s).copied().unwrap_or(true);
        [srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2]), if glows { 1.0 } else { 0.0 }]
      })
      .collect();
    if pal != self.last_palette {
      queue.write_buffer(&self.palette, 0, bytes(&pal));
      self.last_palette = pal;
    }
    if !lt.card.is_empty() {
      let c: Vec<f32> = lt.card.iter().take(32).flat_map(|p| [p.rect[0], p.rect[1], p.rect[2], p.rect[3], p.nits, 0.0, 0.0, 0.0]).collect();
      queue.write_buffer(&self.card, 0, bytes(&c));
    }
    self.sparks_on = l.sparks;
    self.pending = (w > 0 && h > 0).then(|| (w.div_ceil(16), h.div_ceil(16), w.div_ceil(4).div_ceil(8)));
    self.write_slots(queue, &live.dynamic, size, ppp);
  }

  fn grow_host(&mut self, device: &wgpu::Device, size: u64) {
    if size > self.host.size() {
      self.host = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("host cells"),
        size: size.next_power_of_two(),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
      });
      self.make_groups(device);
    }
  }

  fn write_host(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, b: &[u8]) {
    self.grow_host(device, b.len() as u64);
    queue.write_buffer(&self.host, 0, b);
  }

  /// The frame this draw shows, and whether it was sent a part a draw (it is in `host` once
  /// `copy_back` is done). The newest, unless it is a zoomed-out frame too large to send in
  /// one draw: such a frame is sent `PART` bytes a draw while the frame before is drawn, and
  /// shown once it is all there; frames that come meanwhile are passed over.
  fn frame_to_draw(&mut self, device: &wgpu::Device, newest: &Arc<Frame>) -> (Option<Arc<Frame>>, bool) {
    self.parts = sent_in_parts(newest).map_or(1, |s| ((s[0].len() + s[1].len()) as u64 * 4).div_ceil(PART) as u32);
    if sent_in_parts(newest).is_none() {
      // a frame sent whole takes the place of one being sent
      if let Some((f, ..)) = self.staged.take() {
        let_go(f, self.let_go.as_ref());
      }
      return (Some(newest.clone()), false);
    }
    if self.staged.is_none() && !self.held.as_ref().is_some_and(|h| Arc::ptr_eq(h, newest)) {
      self.staged = Some((newest.clone(), 0, 0));
    }
    let Some((frame, done, mut most)) = self.staged.clone() else {
      return (Some(newest.clone()), false);
    };
    let Some(segs) = sent_in_parts(&frame) else { unreachable!("a staged frame is sent in parts") };
    let total = (segs[0].len() + segs[1].len()) as u64 * 4;
    if total > self.host_back.size() {
      self.host_back = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("host counts, a part a draw"),
        size: total.next_power_of_two(),
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
      });
    }
    // the next part, sent as the passes are recorded; the live counts come first, and their
    // largest in it is kept for the gain
    let end = (done + PART).min(total);
    let live_end = segs[0].len() as u64 * 4;
    if done < live_end {
      let words = &segs[0][(done / 4) as usize..(end.min(live_end) / 4) as usize];
      most = most.max(words.iter().copied().max().unwrap_or(0));
    }
    self.due = Some((frame.clone(), done, end));
    if end < total {
      self.staged = Some((frame, end, most));
      // the frame before, meanwhile; before any, nothing
      return (self.held.clone(), true);
    }
    self.staged = None;
    self.grow_host(device, total);
    self.copy_back = Some(total);
    self.densest = (frame.view.level > 0).then(|| most as f64 / (4f64).powi(frame.view.level.min(60) as i32));
    (Some(frame), true)
  }

  /// The compute pass of the frame last uploaded, into `enc`, once: each cell against the frame
  /// before, the light summed, the sparks moved and given off, and the stats copied out to be
  /// read.
  pub fn encode(&mut self, enc: &mut wgpu::CommandEncoder) {
    // this draw's part of a frame sent a part a draw, from the frame into the belt
    if let Some((f, from, to)) = self.due.take() {
      if let Some(segs) = sent_in_parts(&f) {
        let mut at = 0u64;
        for seg in segs {
          let (a, b) = (at, at + seg.len() as u64 * 4);
          let (lo, hi) = (from.max(a), to.min(b));
          if let Some(size) = wgpu::BufferSize::new(hi.saturating_sub(lo)) {
            let mut view = self.belt.write_buffer(enc, &self.host_back, lo, size);
            view.copy_from_slice(bytes(&seg[((lo - a) / 4) as usize..((hi - a) / 4) as usize]));
          }
          at = b;
        }
      }
      self.belt.finish();
    }
    // a frame sent a part a draw, all there: into the cells' buffer before the passes read it
    if let Some(n) = self.copy_back.take() {
      enc.copy_buffer_to_buffer(&self.host_back, 0, &self.host, 0, n);
    }
    let Some((gx, gy, words)) = self.pending.take() else { return };
    let h8 = (gy * 16).div_ceil(8);
    let (Some(group), Some(gather)) = (&self.compute_group, &self.gather_group) else { return };
    // the stats of this frame start from nothing; the largest change and the ring of sparks go on
    let sums = self.frames % 8 == 1;
    if sums {
      enc.clear_buffer(&self.stats, 0, Some(16));
    }
    // in a timing run, each pass's time on the GPU: the gather, the rest
    let ts =
      |b: u32| self.timing.as_ref().map(|t| wgpu::ComputePassTimestampWrites { query_set: &t.set, beginning_of_pass_write_index: Some(b), end_of_pass_write_index: Some(b + 1) });
    if let Some(f) = &self.frame0 {
      let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("gather"), timestamp_writes: ts(0) });
      pass.set_pipeline(&self.gather);
      pass.set_bind_group(0, f, &[]);
      pass.set_bind_group(1, gather, &[]);
      pass.dispatch_workgroups(words, h8, 1);
    }
    {
      let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("light"), timestamp_writes: ts(2) });
      pass.set_bind_group(0, group, &[]);
      if self.sparks_on {
        pass.set_pipeline(&self.drift);
        pass.dispatch_workgroups((SPARKS as u32).div_ceil(64), 1, 1);
      }
      pass.set_pipeline(&self.update);
      pass.dispatch_workgroups(gx, gy, 1);
      if self.nblend > 0 {
        pass.set_pipeline(&self.scatter);
        pass.dispatch_workgroups(self.nblend.div_ceil(64), 1, 1);
      }
      if sums {
        pass.set_pipeline(&self.finish);
        pass.dispatch_workgroups(1, 1, 1);
      }
    }
    // the stats out, into a buffer that is not being read, a frame in eight
    if self.frames % 8 != 1 {
      return;
    }
    let n = self.readback.len();
    for k in 0..n {
      let i = (self.next_readback + k) % n;
      let (buf, ready, busy) = &mut self.readback[i];
      if *busy && ready.load(Ordering::Acquire) {
        // read before it is used again
        if let Ok(view) = buf.slice(..).get_mapped_range() {
          let w: Vec<u32> = view.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
          let area = (w[2] as f32).max(1.0);
          let _ = area;
          let s = LightStats { changed: w[7] as f32 / 65535.0, mean: f32::from_bits(w[5]), scale: f32::from_bits(w[4]) };
          *self.latest.lock().expect("lock poisoned") = Some(s);
          self.fresh = Some(s);
        }
        buf.unmap();
        ready.store(false, Ordering::Release);
        *busy = false;
      }
      if !*busy {
        enc.copy_buffer_to_buffer(&self.stats, 0, buf, 0, 32);
        // the largest change is read: it starts again
        enc.clear_buffer(&self.stats, 28, Some(4));
        *busy = true;
        self.next_readback = (i + 1) % n;
        self.to_map = Some(i);
        break;
      }
    }
  }

  /// After the frame's commands are submitted: the stats just copied out are mapped, to be read
  /// at a later frame.
  pub fn after_submit(&mut self) {
    self.belt.recall();
    let Some(i) = self.to_map.take() else { return };
    let (buf, ready, _) = &self.readback[i];
    let ready = ready.clone();
    buf.slice(..).map_async(wgpu::MapMode::Read, move |r| ready.store(r.is_ok(), Ordering::Release));
  }

  /// The cells the last frame drew blended (for tests).
  pub fn blended(&self) -> u32 {
    self.nblend
  }

  /// The stats read back since this was last asked, once.
  pub fn take_stats(&mut self) -> Option<LightStats> {
    self.fresh.take()
  }

  /// The newest stats read back.
  pub fn stats(&self) -> Option<LightStats> {
    *self.latest.lock().expect("lock poisoned")
  }

  /// The slots' texts as glyph quads from egui's atlas, a range of them a slot.
  fn write_slots(&mut self, queue: &wgpu::Queue, d: &Dynamic, size: [u32; 2], ppp: f32) {
    self.ranges.clear();
    let Some((_, [aw, ah])) = self.atlas else { return };
    let mut q: Vec<Quad> = Vec::new();
    for s in &self.slots {
      let Some(text) = d.get(s.slot) else { continue };
      let Some(face) = self.faces.get(s.face as usize) else { continue };
      let small = self.faces.get(1).unwrap_or(face);
      let start = q.len() as u32;
      let c = s.color.to_srgba_unmultiplied();
      let color = [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, c[3] as f32 / 255.0];
      // the text's width, raised digits in the smaller face, to place it at the slot's right
      let width: f32 = {
        let mut raised = false;
        text
          .chars()
          .filter_map(|ch| {
            if ch == '^' {
              raised = true;
              return None;
            }
            if raised && !ch.is_ascii_digit() {
              raised = false;
            }
            let f = if raised { small } else { face };
            f.glyph(ch).map(|g| g.advance)
          })
          .sum()
      };
      let mut x = if s.align == egui::Align::Max { (s.rect.max.x - width).max(s.rect.min.x) } else { s.rect.min.x };
      let top = s.rect.min.y + face.baseline;
      let mut raised = false;
      for ch in text.chars() {
        if ch == '^' {
          raised = true;
          continue;
        }
        if raised && !ch.is_ascii_digit() {
          raised = false;
        }
        let (f, lift) = if raised && !std::ptr::eq(small, face) {
          (small, face.height * 0.35)
        } else if raised {
          (face, face.height * 0.35)
        } else {
          (face, 0.0)
        };
        let Some(g) = f.glyph(ch).or_else(|| f.glyph('?')) else { continue };
        if x + g.advance > s.rect.max.x + 0.5 {
          break;
        }
        if g.uv_max[0] > g.uv_min[0] && q.len() < self.quad_cap {
          let (px, py) = (((x + g.offset.x) * ppp).round(), ((top - lift + g.offset.y) * ppp).round());
          let (gw, gh) = ((g.uv_max[0] - g.uv_min[0]) as f32, (g.uv_max[1] - g.uv_min[1]) as f32);
          q.push(Quad { rect: [px, py, gw, gh], uv: [g.uv_min[0] as f32 / aw, g.uv_min[1] as f32 / ah, g.uv_max[0] as f32 / aw, g.uv_max[1] as f32 / ah], color });
        }
        x += g.advance;
      }
      self.ranges.insert(s.slot, start..q.len() as u32);
    }
    let enc = if self.encoding == Encoding::Linear { 0.0 } else { 1.0 };
    queue.write_buffer(&self.text_uniform, 0, bytes(&[size[0] as f32, size[1] as f32, self.paper, enc]));
    if !q.is_empty() {
      queue.write_buffer(&self.quads, 0, bytes(&q));
    }
  }

  /// The texts of the slots as they would be drawn, for tests: where each slot is and what it
  /// says.
  pub fn slot_texts(&self, d: &Dynamic) -> Vec<(Slot, Rect, String)> {
    self.slots.iter().filter_map(|s| d.get(s.slot).map(|t| (s.slot, s.rect, t.to_string()))).collect()
  }
}

/// The universe, under everything: its compute pass (where the frame's thread has not recorded
/// it yet), its cells, its sparks.
pub struct CellsCallback;

impl CallbackTrait for CellsCallback {
  fn prepare(&self, _: &wgpu::Device, _: &wgpu::Queue, _: &ScreenDescriptor, enc: &mut wgpu::CommandEncoder, res: &mut CallbackResources) -> Vec<wgpu::CommandBuffer> {
    if let Some(r) = res.get_mut::<Resources>() {
      r.encode(enc);
    }
    Vec::new()
  }

  fn paint(&self, info: PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, res: &CallbackResources) {
    let Some(r) = res.get::<Resources>() else { return };
    r.draw(pass, info.screen_size_px);
  }
}

impl Resources {
  /// The cells and the sparks into `pass`, over a target of `size` pixels.
  pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, size: [u32; 2]) {
    let Some(group) = &self.cells_group else { return };
    // the whole target: the fragment shader takes framebuffer coordinates
    pass.set_viewport(0.0, 0.0, size[0] as f32, size[1] as f32, 0.0, 1.0);
    pass.set_pipeline(&self.cells);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
    if self.sparks_on {
      if let Some(g) = &self.sparks_group {
        pass.set_pipeline(&self.sparks_pipe);
        pass.set_bind_group(0, g, &[]);
        pass.draw(0..6, 0..SPARKS as u32);
      }
    }
  }
}

/// A slot's number, where the chrome left room for it.
pub struct SlotCallback {
  pub slot: Slot,
}

impl CallbackTrait for SlotCallback {
  fn paint(&self, info: PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, res: &CallbackResources) {
    let Some(r) = res.get::<Resources>() else { return };
    let (Some((group, _)), Some(range)) = (&r.atlas, r.ranges.get(&self.slot)) else { return };
    if range.is_empty() {
      return;
    }
    let vp = info.screen_size_px;
    pass.set_viewport(0.0, 0.0, vp[0] as f32, vp[1] as f32, 0.0, 1.0);
    pass.set_pipeline(&r.text);
    pass.set_bind_group(0, group, &[]);
    pass.set_vertex_buffer(0, r.quads.slice(..));
    pass.draw(0..6, range.clone());
  }
}
