//! WGSL kernels, generated from the rule before compilation, as the harness does: what depends on
//! the rule (its network, table or tree, the bit-planes, the generations per dispatch, the tile
//! shape) is substituted into the source, so changing the rule is a new shader module.
//!
//! Dense grids are stored as groups of `B` `u32` words per 32 cells (`B` = the rule's bit-planes),
//! word k of a group holding bit k of the states of its 32 cells (bit i = cell i). Rows of `ww`
//! groups, `h` rows, with a ring of zero groups and rows around the cells; the ring stays zero.

use std::fmt::Write as _;

use crate::{
  rule::{Pos, Rule, RuleTree},
  sched::KernelClass,
};

/// The rule as WGSL: `fn rule9(gen: u32, c, n, ne, e, se, s, sw, w, nw: array<u32, B>) -> array<u32, B>`.
#[derive(Clone, Debug)]
pub struct RuleSource {
  pub planes: u32,
  /// the positions the step reads
  pub positions: Vec<Pos>,
  pub step: String,
  /// a third storage binding: the table (bytes packed four per word) or the tree
  pub extra: Option<Vec<u32>>,
  pub class: KernelClass,
  pub name: String,
}

fn zero(b: u32) -> String {
  format!("array<u32, {b}>({})", vec!["0u"; b as usize].join(", "))
}

/// The WGSL of a rule's step on 32 cells at once.
pub fn rule_source(rule: &Rule) -> RuleSource {
  let b = rule.planes();
  let all = "gen: u32, c: array<u32, B>, n: array<u32, B>, ne: array<u32, B>, e: array<u32, B>, se: array<u32, B>, s: array<u32, B>, sw: array<u32, B>, w: array<u32, B>, nw: array<u32, B>".replace('B', &b.to_string());
  // the network where it outran the LUT or tree kernel (a Life-like rule's own, or its adder tree);
  // a rule whose generations alternate (B0 without Smax) has only its networks to tell them apart
  if let Some(net) = rule.gpu_network() {
    let mut positions = net.positions();
    let mut src = net.wgsl("rule_even", &positions);
    let args = |ps: &[Pos]| ps.iter().map(|p| p.name()).collect::<Vec<_>>().join(", ");
    let body = if rule.alternates() {
      let odd = rule.for_generation(1).gpu_network().expect("the odd rule of a Life-like rule has a network");
      let po = odd.positions();
      src += &odd.wgsl("rule_odd", &po);
      for p in &po {
        if !positions.contains(p) {
          positions.push(*p);
        }
      }
      format!("  if ((gen & 1u) == 0u) {{ return rule_even({}); }}\n  return rule_odd({});\n", args(&net.positions()), args(&po))
    } else {
      format!("  return rule_even({});\n", args(&positions))
    };
    src += &format!("fn rule9({all}) -> array<u32, {b}> {{\n{body}}}\n");
    let class = if rule.life_like_masks().is_some() { KernelClass::LifeLike } else { KernelClass::Circuit };
    let name = match class {
      KernelClass::LifeLike => "adder tree".to_string(),
      _ => format!("circuit ({} gates)", net.gates().len()),
    };
    return RuleSource { planes: b, positions, step: src, extra: None, class, name };
  }
  let nbhd = rule.neighbourhood();
  let fields = nbhd.fields();
  // the state of cell `i` at position `p`: bit k of it is bit i of plane k
  let state = |p: Pos| -> String { (0..b).map(|k| format!("(((({}[{k}] >> i) & 1u) << {k}u))", p.name())).collect::<Vec<_>>().join(" | ") };
  let scatter = |v: &str| -> String { (0..b).map(|k| format!("    o[{k}] |= (({v} >> {k}u) & 1u) << i;\n")).collect::<String>() };
  if let Some(table) = rule.gpu_table() {
    let mut words = vec![0u32; table.len().div_ceil(4)];
    for (i, &v) in table.iter().enumerate() {
      words[i / 4] |= (v as u32) << ((i % 4) * 8);
    }
    let mut idx = String::new();
    for (f, &p) in fields.iter().enumerate() {
      let _ = write!(idx, "    idx |= ({}) << {}u;\n", state(p), f as u32 * b);
    }
    let step = format!(
      "fn lut_get(i: u32) -> u32 {{ return (extra[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu; }}\nfn rule9({all}) -> array<u32, {b}> {{\n  var o = {z};\n  for (var i = 0u; i < 32u; i++) {{\n    var idx = 0u;\n{idx}    let v = lut_get(idx);\n{sc}  }}\n  return o;\n}}\n",
      z = zero(b),
      sc = scatter("v")
    );
    return RuleSource { planes: b, positions: fields.to_vec(), step, extra: Some(words), class: KernelClass::Lut, name: "LUT".into() };
  }
  let tree: &RuleTree = rule.tree().expect("a rule has a table or a tree");
  let order = RuleTree::order(tree.neighbours());
  let mut walk = String::new();
  for &p in order {
    let _ = write!(walk, "    node = extra[node * {st}u + ({})];\n", state(p), st = tree.states());
  }
  let step = format!(
    "fn rule9({all}) -> array<u32, {b}> {{\n  var o = {z};\n  for (var i = 0u; i < 32u; i++) {{\n    var node = {root}u;\n{walk}{sc}  }}\n  return o;\n}}\n",
    z = zero(b),
    root = tree.root(),
    sc = scatter("node")
  );
  RuleSource { planes: b, positions: nbhd.fields().to_vec(), step, extra: Some(tree.data().to_vec()), class: KernelClass::Tree, name: "rule tree".into() }
}

const HEAD: &str = "struct P { ww: u32, h: u32, gen: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
";

fn extra_binding(r: &RuleSource) -> &'static str {
  if r.extra.is_some() {
    "@group(0) @binding(3) var<storage, read> extra: array<u32>;\n"
  } else {
    ""
  }
}

/// `arr(name, base)`: `array<u32, B>(name[base + 0u], ...)`.
fn arr(b: u32, name: &str, base: &str) -> String {
  format!("array<u32, {b}>({})", (0..b).map(|k| format!("{name}[{base} + {k}u]")).collect::<Vec<_>>().join(", "))
}

/// The east and west neighbour words: cell i's east neighbour is cell i + 1.
fn shifts(b: u32) -> String {
  let e = (0..b).map(|k| format!("(c[{k}] >> 1u) | (r[{k}] << 31u)")).collect::<Vec<_>>().join(", ");
  let w = (0..b).map(|k| format!("(c[{k}] << 1u) | (l[{k}] >> 31u)")).collect::<Vec<_>>().join(", ");
  format!("fn east(c: array<u32, {b}>, r: array<u32, {b}>) -> array<u32, {b}> {{ return array<u32, {b}>({e}); }}\nfn west(c: array<u32, {b}>, l: array<u32, {b}>) -> array<u32, {b}> {{ return array<u32, {b}>({w}); }}\n")
}

/// Which neighbour words a step needs: up row, down row, left and right groups.
struct Needs {
  up: bool,
  down: bool,
  left: bool,
  right: bool,
  ul: bool,
  ur: bool,
  dl: bool,
  dr: bool,
}

fn needs(ps: &[Pos]) -> Needs {
  let has = |p: Pos| ps.contains(&p);
  Needs {
    up: has(Pos::N) || has(Pos::NE) || has(Pos::NW),
    down: has(Pos::S) || has(Pos::SE) || has(Pos::SW),
    left: has(Pos::W),
    right: has(Pos::E),
    ul: has(Pos::NW),
    ur: has(Pos::NE),
    dl: has(Pos::SW),
    dr: has(Pos::SE),
  }
}

/// The nine arguments of `rule9` from the loaded words, zero where the step reads nothing.
fn nine_args(b: u32, ps: &[Pos]) -> String {
  let z = zero(b);
  let a = |p: Pos, expr: String| if ps.contains(&p) { expr } else { z.clone() };
  [
    a(Pos::C, "c".into()),
    a(Pos::N, "u".into()),
    a(Pos::NE, "east(u, ur)".into()),
    a(Pos::E, "east(c, r)".into()),
    a(Pos::SE, "east(d, dr)".into()),
    a(Pos::S, "d".into()),
    a(Pos::SW, "west(d, dl)".into()),
    a(Pos::W, "west(c, l)".into()),
    a(Pos::NW, "west(u, ul)".into()),
  ]
  .join(", ")
}

/// The plain kernel: one invocation per group of 32 cells, 8×8 workgroups, ping-pong buffers.
pub fn plain(r: &RuleSource) -> String {
  let b = r.planes;
  let nd = needs(&r.positions);
  let z = zero(b);
  let ld = |name: &str, cond: bool, idx: &str| if cond { format!("  let {name} = ld({idx});\n") } else { format!("  let {name} = {z};\n") };
  let mut s = String::from(HEAD);
  s += extra_binding(r);
  s += &r.step;
  s += &shifts(b);
  s += &format!("fn ld(i: u32) -> array<u32, {b}> {{ let b = i * {b}u; return {}; }}\n", arr(b, "src", "b"));
  s += "@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {\n  let x = id.x + 1u;\n  let y = id.y + 1u;\n  if (x >= p.ww - 1u || y >= p.h - 1u) { return; }\n  let i = y * p.ww + x;\n  let c = ld(i);\n";
  s += &ld("u", nd.up, "i - p.ww");
  s += &ld("d", nd.down, "i + p.ww");
  s += &ld("l", nd.left || nd.ul || nd.dl, "i - 1u");
  s += &ld("r", nd.right || nd.ur || nd.dr, "i + 1u");
  s += &ld("ul", nd.ul, "i - p.ww - 1u");
  s += &ld("ur", nd.ur, "i - p.ww + 1u");
  s += &ld("dl", nd.dl, "i + p.ww - 1u");
  s += &ld("dr", nd.dr, "i + p.ww + 1u");
  s += &format!("  let o = rule9(p.gen, {});\n  let ob = i * {b}u;\n", nine_args(b, &r.positions));
  for k in 0..b {
    let _ = writeln!(s, "  dst[ob + {k}u] = o[{k}];");
  }
  s += "}\n";
  s
}

/// The shared-tile kernel: a workgroup loads a tile of `tw` groups by `th` rows with a halo of one
/// group and `k` rows into workgroup memory, advances it `k` generations there, and writes the tile
/// once. Bus traffic per generation falls by `k`; the halo costs circuit evaluations.
pub fn shared_tile(r: &RuleSource, tw: u32, th: u32, k: u32) -> String {
  let b = r.planes;
  let (ew, eh) = (tw + 2, th + 2 * k);
  let n = ew * eh * b;
  let stride = ew * b;
  let nd = needs(&r.positions);
  let z = zero(b);
  let mut s = String::from(HEAD);
  s += extra_binding(r);
  s += &r.step;
  s += &shifts(b);
  let _ = write!(
    s,
    "var<workgroup> sa: array<u32, {n}>;
var<workgroup> sb: array<u32, {n}>;
@compute @workgroup_size({ew}, {eh}) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
  let lx = lid.x;
  let ly = lid.y;
  let gx = i32(wid.x * {tw}u + lx);
  let gy = i32(wid.y * {th}u + ly) + 1 - {k};
  let inside = gx >= 1 && gx < i32(p.ww) - 1 && gy >= 1 && gy < i32(p.h) - 1;
  let gi = (u32(max(gy, 0)) * p.ww + u32(max(gx, 0))) * {b}u;
  let li = (ly * {ew}u + lx) * {b}u;
  var v = {z};
  if (inside) {{ v = {src}; }}
",
    src = arr(b, "src", "gi")
  );
  for kk in 0..b {
    let _ = writeln!(s, "  sa[li + {kk}u] = v[{kk}];");
  }
  s += "  workgroupBarrier();\n";
  for g in 1..=k {
    let (from, to) = if g % 2 == 1 { ("sa", "sb") } else { ("sb", "sa") };
    let ld = |name: &str, cond: bool, base: String| if cond { format!("      let {name} = {};\n", arr(b, from, &base)) } else { format!("      let {name} = {z};\n") };
    let side = |name: &str, cond: bool, base: String, guard: &str| {
      if cond {
        format!("      var {name} = {z};\n      if ({guard}) {{ {name} = {}; }}\n", arr(b, from, &base))
      } else {
        format!("      let {name} = {z};\n")
      }
    };
    let _ = write!(s, "  {{\n    var o = {z};\n    if (inside && ly >= {g}u && ly + {g}u < {eh}u) {{\n      let c = {};\n", arr(b, from, "li"));
    s += &ld("u", nd.up, format!("li - {stride}u"));
    s += &ld("d", nd.down, format!("li + {stride}u"));
    s += &side("l", nd.left || nd.ul || nd.dl, format!("li - {b}u"), "lx > 0u");
    s += &side("r", nd.right || nd.ur || nd.dr, format!("li + {b}u"), &format!("lx + 1u < {ew}u"));
    s += &side("ul", nd.ul, format!("li - {stride}u - {b}u"), "lx > 0u");
    s += &side("ur", nd.ur, format!("li - {stride}u + {b}u"), &format!("lx + 1u < {ew}u"));
    s += &side("dl", nd.dl, format!("li + {stride}u - {b}u"), "lx > 0u");
    s += &side("dr", nd.dr, format!("li + {stride}u + {b}u"), &format!("lx + 1u < {ew}u"));
    let _ = writeln!(s, "      o = rule9(p.gen + {}u, {});\n    }}", g - 1, nine_args(b, &r.positions));
    for kk in 0..b {
      let _ = writeln!(s, "    {to}[li + {kk}u] = o[{kk}];");
    }
    s += "  }\n  workgroupBarrier();\n";
  }
  let fin = if k % 2 == 1 { "sb" } else { "sa" };
  let _ = writeln!(s, "  if (inside && lx >= 1u && lx <= {tw}u && ly >= {k}u && ly < {last}u) {{", last = th + k);
  for kk in 0..b {
    let _ = writeln!(s, "    dst[gi + {kk}u] = {fin}[li + {kk}u];");
  }
  s += "  }\n}\n";
  s
}

/// The scan before a dispatch of the active-tile kernel over a list (`mode` 1): one invocation per
/// tile of the rectangle `nx` by `ny` at `ox`, `oy` reads the nine flags the active-tile kernel
/// would. A tile to be stepped is appended to `list`, and the counts of the indirect dispatch that
/// follows are raised to cover it (record `slot` of `args`: workgroups across, at most 1024, rows
/// of them, a one that the host wrote, and the tiles listed); any other tile has its flag carried
/// over, as the active-tile kernel does for a tile it skips.
pub fn scan_tiles() -> String {
  "struct P { ww: u32, h: u32, gen: u32, force: u32, ox: u32, oy: u32, ntx: u32, nty: u32, nx: u32, ny: u32, mode: u32, slot: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> fin: array<u32>;
@group(0) @binding(2) var<storage, read_write> fout: array<u32>;
@group(0) @binding(3) var<storage, read_write> list: array<u32>;
@group(0) @binding(4) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> acc: array<atomic<u32>>;
fn flag(x: i32, y: i32) -> u32 {
  if (x < 0 || y < 0 || x >= i32(p.ntx) || y >= i32(p.nty)) { return 0u; }
  return fin[u32(y) * p.ntx + u32(x)];
}
ACTIVE_FN@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= p.nx || id.y >= p.ny) { return; }
  let tx = i32(id.x + p.ox);
  let ty = i32(id.y + p.oy);
  let fi = u32(ty) * p.ntx + u32(tx);
  let own = flag(tx, ty);
  if ((p.force | wakes(tx, ty, own)) == 0u) {
    fout[fi] = own & 2u;
    note(u32(tx), u32(ty), own & 2u);
    return;
  }
  let s = p.slot * 4u;
  let idx = atomicAdd(&args[s + 3u], 1u);
  list[idx] = fi;
  atomicMax(&args[s], min(idx + 1u, 1024u));
  atomicMax(&args[s + 1u], idx / 1024u + 1u);
}
"
  .replace("ACTIVE_FN", &format!("{ACTIVE_FN}{NOTE_FN}"))
}

/// What a tile's flag adds to the epoch's record `acc`: the box of the tiles with a flag (first
/// and one past the last, each way), and the tiles that changed and that hold a live cell, summed
/// over the dispatches. The host reads these eight words at the end of an epoch instead of every
/// tile's flags.
const NOTE_FN: &str = "fn note(tx: u32, ty: u32, f: u32) {
  if (f == 0u) { return; }
  atomicMin(&acc[0], tx);
  atomicMin(&acc[1], ty);
  atomicMax(&acc[2], tx + 1u);
  atomicMax(&acc[3], ty + 1u);
  if ((f & 1u) != 0u) { atomicAdd(&acc[4], 1u); }
  if ((f & 2u) != 0u) { atomicAdd(&acc[5], 1u); }
}
";

/// Whether a tile is stepped, from the flags of the dispatch before (`flag`): it changed, or a
/// neighbour changed in the strip of `k` cells along the edge they share (both strips, for a
/// neighbour at a corner). Bits of a flag: 0 the tile changed, 1 it holds a live cell, 2 to 5 a
/// change in its top, bottom, left and right strip.
const ACTIVE_FN: &str = "fn wakes(tx: i32, ty: i32, own: u32) -> u32 {
  let n = flag(tx, ty - 1);
  let s = flag(tx, ty + 1);
  let w = flag(tx - 1, ty);
  let e = flag(tx + 1, ty);
  let nw = flag(tx - 1, ty - 1);
  let ne = flag(tx + 1, ty - 1);
  let sw = flag(tx - 1, ty + 1);
  let se = flag(tx + 1, ty + 1);
  return (own | (n >> 3u) | (s >> 2u) | (w >> 5u) | (e >> 4u) | ((nw >> 3u) & (nw >> 5u)) | ((ne >> 3u) & (ne >> 4u)) | ((sw >> 2u) & (sw >> 5u)) | ((se >> 2u) & (se >> 4u))) & 1u;
}
";

/// The scatter of base tiles into an empty dense grid: one invocation per row of a plane of a
/// tile ORs the row's bits into the grid word it lands in (tiles of up to 32 cells on a multiple
/// of their side never straddle two words, and several share one). `words` holds the tiles'
/// bit-planes one after another as the tile store does; `pos` per tile its group, the shift
/// within the group and its first row of the grid. Dispatched two-dimensionally, 64 invocations a
/// workgroup and `across` workgroups across (as many as the device takes).
pub fn scatter_tiles() -> String {
  "struct Q { n: u32, side: u32, wpp: u32, planes: u32, ww: u32, rows_per_word: u32, mask: u32, across: u32 };
@group(0) @binding(0) var<uniform> q: Q;
@group(0) @binding(1) var<storage, read> words: array<u32>;
@group(0) @binding(2) var<storage, read> pos: array<u32>;
@group(0) @binding(3) var<storage, read_write> grid: array<atomic<u32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.y * q.across * 64u + id.x;
  let per_tile = q.planes * q.side;
  let t = i / per_tile;
  if (t >= q.n) { return; }
  let r = i % per_tile;
  let k = r / q.side;
  let yy = r % q.side;
  let w = words[(t * q.planes + k) * q.wpp + yy / q.rows_per_word];
  let bits = (w >> ((yy % q.rows_per_word) * q.side)) & q.mask;
  if (bits == 0u) { return; }
  let g = pos[t * 3u];
  let shift = pos[t * 3u + 1u];
  let y = pos[t * 3u + 2u] + yy;
  atomicOr(&grid[(y * q.ww + g) * q.planes + k], bits << shift);
}
"
  .to_string()
}

/// The gather of a dense grid's live blocks: one invocation per block of 64×64 cells (two groups
/// by 64 rows) of `nbx` by `nby` blocks from group `g0`, row `r0` of the interior (either may lie
/// before it, by a block's part: what lies outside the interior reads as dead). A block with a
/// live cell takes the next slot of `head` (word 0 counts the blocks that asked for one, the
/// words after it hold the blocks' numbers) and, if the slot is within `cap`, copies its words to
/// `out`: 64 rows of two groups of `planes` words. What the host reads back is then as large as
/// the live content, not as the box around it.
pub fn gather_blocks() -> String {
  "struct Q { ww: u32, planes: u32, nbx: u32, nby: u32, cap: u32, across: u32, g0: u32, r0: u32, gmax: u32, rmax: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> q: Q;
@group(0) @binding(1) var<storage, read> grid: array<u32>;
@group(0) @binding(2) var<storage, read_write> head: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.y * q.across * 64u + id.x;
  if (i >= q.nbx * q.nby) { return; }
  let g = bitcast<i32>(q.g0) + 2 * i32(i % q.nbx);
  let r = bitcast<i32>(q.r0) + 64 * i32(i / q.nbx);
  var any = 0u;
  for (var y = 0; y < 64; y = y + 1) {
    let rr = r + y;
    if (rr < 0 || rr >= i32(q.rmax)) { continue; }
    for (var x = 0; x < 2; x = x + 1) {
      let gg = g + x;
      if (gg < 0 || gg >= i32(q.gmax)) { continue; }
      let at = (u32(rr + 1) * q.ww + u32(gg + 1)) * q.planes;
      for (var k = 0u; k < q.planes; k = k + 1u) { any |= grid[at + k]; }
    }
  }
  if (any == 0u) { return; }
  let slot = atomicAdd(&head[0], 1u);
  if (slot >= q.cap) { return; }
  atomicStore(&head[1u + slot], i);
  let base = slot * 128u * q.planes;
  for (var y = 0; y < 64; y = y + 1) {
    let rr = r + y;
    for (var x = 0; x < 2; x = x + 1) {
      let gg = g + x;
      let to = base + u32(y * 2 + x) * q.planes;
      if (rr < 0 || rr >= i32(q.rmax) || gg < 0 || gg >= i32(q.gmax)) {
        for (var k = 0u; k < q.planes; k = k + 1u) { out[to + k] = 0u; }
      } else {
        let at = (u32(rr + 1) * q.ww + u32(gg + 1)) * q.planes;
        for (var k = 0u; k < q.planes; k = k + 1u) { out[to + k] = grid[at + k]; }
      }
    }
  }
}
"
  .to_string()
}

/// The plain kernel over a rectangle of `nx` groups by `ny` rows at group `ox`, row `oy` of the
/// interior: one generation of the light cone of a universe whose every tile is active, where the
/// active-tile kernel's halo would cost more than its skipping saves.
pub fn plain_region(r: &RuleSource) -> String {
  let s = plain(r);
  let s = s.replacen("struct P { ww: u32, h: u32, gen: u32, pad: u32 };", "struct P { ww: u32, h: u32, gen: u32, pad: u32, ox: u32, oy: u32, nx: u32, ny: u32 };", 1);
  let old = "  let x = id.x + 1u;\n  let y = id.y + 1u;\n";
  assert!(s.contains(old), "the plain kernel's opening");
  s.replacen(old, "  if (id.x >= p.nx || id.y >= p.ny) { return; }\n  let x = id.x + 1u + p.ox;\n  let y = id.y + 1u + p.oy;\n", 1)
}

/// The active-tile kernel: the shared tile with activity. A workgroup steps one tile of `tw`
/// groups by `th` rows through `k` generations in workgroup memory, and reports in a flag word
/// whether the tile's cells differ from `k` generations before (bit 0) and whether any is live
/// (bit 1). A tile whose own flag and whose eight neighbours' flags of the dispatch before show no
/// change is not stepped: its cells and all that reaches them within `k` generations repeat with
/// period `k`, so the buffer written two dispatches ago already holds what the step would write.
/// The flags lie in two buffers that alternate with the cells'. `force` steps every tile (the
/// flags say nothing after an upload or a step by another kernel).
///
/// Two ways to dispatch it. `mode` 0: over a rectangle of `nx` by `ny` tiles at `ox`, `oy` in the
/// grid of `ntx` by `nty`, every workgroup testing its own tile's activity. `mode` 1: over the
/// list of active tiles that [`scan_tiles`] wrote just before, by an indirect dispatch 1024
/// workgroups wide whose counts the scan left in `args` (record `slot`): no workgroup is launched
/// for a tile that is not stepped.
///
/// `quiet`: the rule keeps an empty neighbourhood empty at both parities, so a warp whose words
/// are all zero skips the rule.
pub fn active_tile(r: &RuleSource, tw: u32, th: u32, k: u32, quiet: bool) -> String {
  let b = r.planes;
  let (ew, eh) = (tw + 2, th + 2 * k);
  let n = ew * eh * b;
  let stride = ew * b;
  let nd = needs(&r.positions);
  let z = zero(b);
  let mut s = String::from(
    "struct P { ww: u32, h: u32, gen: u32, force: u32, ox: u32, oy: u32, ntx: u32, nty: u32, nx: u32, ny: u32, mode: u32, slot: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<storage, read> fin: array<u32>;
@group(0) @binding(4) var<storage, read_write> fout: array<u32>;
@group(0) @binding(5) var<storage, read> list: array<u32>;
@group(0) @binding(6) var<storage, read> args: array<u32>;
@group(0) @binding(7) var<storage, read_write> acc: array<atomic<u32>>;
",
  );
  if r.extra.is_some() {
    s += "@group(0) @binding(8) var<storage, read> extra: array<u32>;\n";
  }
  s += &r.step;
  s += &shifts(b);
  let _ = write!(
    s,
    "var<workgroup> sa: array<u32, {n}>;
var<workgroup> sb: array<u32, {n}>;
var<workgroup> chg: atomic<u32>;
fn flag(x: i32, y: i32) -> u32 {{
  if (x < 0 || y < 0 || x >= i32(p.ntx) || y >= i32(p.nty)) {{ return 0u; }}
  return fin[u32(y) * p.ntx + u32(x)];
}}
{ACTIVE_FN}{NOTE_FN}@compute @workgroup_size({ew}, {eh}) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {{
  let lx = lid.x;
  let ly = lid.y;
  let first = lx == 0u && ly == 0u;
  var tx = 0;
  var ty = 0;
  var fi = 0u;
  if (p.mode == 1u) {{
    let idx = wid.y * 1024u + wid.x;
    if (idx >= args[p.slot * 4u + 3u]) {{ return; }}
    fi = list[idx];
    tx = i32(fi % p.ntx);
    ty = i32(fi / p.ntx);
  }} else {{
    tx = i32(wid.x + p.ox);
    ty = i32(wid.y + p.oy);
    if (tx >= i32(p.ntx) || ty >= i32(p.nty)) {{ return; }}
    fi = u32(ty) * p.ntx + u32(tx);
    let own = flag(tx, ty);
    if ((p.force | wakes(tx, ty, own)) == 0u) {{
      if (first) {{
        fout[fi] = own & 2u;
        note(u32(tx), u32(ty), own & 2u);
      }}
      return;
    }}
  }}
  let gx = tx * {tw} + i32(lx);
  let gy = ty * {th} + i32(ly) + 1 - {k};
  let inside = gx >= 1 && gx < i32(p.ww) - 1 && gy >= 1 && gy < i32(p.h) - 1;
  let gi = (u32(max(gy, 0)) * p.ww + u32(max(gx, 0))) * {b}u;
  let li = (ly * {ew}u + lx) * {b}u;
  var v = {z};
  if (inside) {{ v = {src}; }}
  if (first) {{ atomicStore(&chg, 0u); }}
",
    src = arr(b, "src", "gi")
  );
  for kk in 0..b {
    let _ = writeln!(s, "  sa[li + {kk}u] = v[{kk}];");
  }
  s += "  workgroupBarrier();\n";
  for g in 1..=k {
    let (from, to) = if g % 2 == 1 { ("sa", "sb") } else { ("sb", "sa") };
    let ld = |name: &str, cond: bool, base: String| if cond { format!("      let {name} = {};\n", arr(b, from, &base)) } else { format!("      let {name} = {z};\n") };
    let side = |name: &str, cond: bool, base: String, guard: &str| {
      if cond {
        format!("      var {name} = {z};\n      if ({guard}) {{ {name} = {}; }}\n", arr(b, from, &base))
      } else {
        format!("      let {name} = {z};\n")
      }
    };
    let _ = write!(s, "  {{\n    var o = {z};\n    if (inside && ly >= {g}u && ly + {g}u < {eh}u) {{\n      let c = {};\n", arr(b, from, "li"));
    s += &ld("u", nd.up, format!("li - {stride}u"));
    s += &ld("d", nd.down, format!("li + {stride}u"));
    s += &side("l", nd.left || nd.ul || nd.dl, format!("li - {b}u"), "lx > 0u");
    s += &side("r", nd.right || nd.ur || nd.dr, format!("li + {b}u"), &format!("lx + 1u < {ew}u"));
    s += &side("ul", nd.ul, format!("li - {stride}u - {b}u"), "lx > 0u");
    s += &side("ur", nd.ur, format!("li - {stride}u + {b}u"), &format!("lx + 1u < {ew}u"));
    s += &side("dl", nd.dl, format!("li + {stride}u - {b}u"), "lx > 0u");
    s += &side("dr", nd.dr, format!("li + {stride}u + {b}u"), &format!("lx + 1u < {ew}u"));
    // nothing comes of nothing: where a warp's words are all empty the rule is not evaluated
    let loaded: Vec<&str> = [("c", true), ("u", nd.up), ("d", nd.down), ("l", nd.left || nd.ul || nd.dl), ("r", nd.right || nd.ur || nd.dr), ("ul", nd.ul), ("ur", nd.ur), ("dl", nd.dl), ("dr", nd.dr)].into_iter().filter(|x| x.1).map(|x| x.0).collect();
    let any = loaded.iter().flat_map(|n| (0..b).map(move |kk| format!("{n}[{kk}]"))).collect::<Vec<_>>().join(" | ");
    if quiet {
      let _ = writeln!(s, "      if (({any}) != 0u) {{ o = rule9(p.gen + {}u, {}); }}\n    }}", g - 1, nine_args(b, &r.positions));
    } else {
      let _ = writeln!(s, "      o = rule9(p.gen + {}u, {});\n    }}", g - 1, nine_args(b, &r.positions));
    }
    for kk in 0..b {
      let _ = writeln!(s, "    {to}[li + {kk}u] = o[{kk}];");
    }
    s += "  }\n  workgroupBarrier();\n";
  }
  let fin = if k % 2 == 1 { "sb" } else { "sa" };
  let _ = writeln!(s, "  if (inside && lx >= 1u && lx <= {tw}u && ly >= {k}u && ly < {last}u) {{\n    var d = 0u;\n    var l = 0u;", last = th + k);
  for kk in 0..b {
    let _ = writeln!(s, "    let n{kk} = {fin}[li + {kk}u];\n    dst[gi + {kk}u] = n{kk};\n    d |= n{kk} ^ v[{kk}];\n    l |= n{kk};");
  }
  // the flag: a change, a live cell, and a change in the strips of `k` cells along each edge
  let low = if k >= 32 { u32::MAX } else { (1u32 << k) - 1 };
  let high = if k >= 32 { u32::MAX } else { !((1u32 << (32 - k)) - 1) };
  let _ = write!(
    s,
    "    var f = 0u;
    if (d != 0u) {{
      f |= 1u;
      if (ly < {top}u) {{ f |= 4u; }}
      if (ly >= {th}u) {{ f |= 8u; }}
      if (lx == 1u && (d & {low}u) != 0u) {{ f |= 16u; }}
      if (lx == {tw}u && (d & {high}u) != 0u) {{ f |= 32u; }}
    }}
    if (l != 0u) {{ f |= 2u; }}
    if (f != 0u) {{ atomicOr(&chg, f); }}
  }}
  workgroupBarrier();
  if (first) {{
    let fl = atomicLoad(&chg);
    fout[fi] = fl;
    note(u32(tx), u32(ty), fl);
  }}
}}
",
    top = 2 * k
  );
  s
}

/// Per interior row: live cells, the first live cell's column and one past the last
/// (`0xFFFFFFFF, 0` for an empty row), three words per row.
/// The bounding box of a dense grid's live cells, reduced on the GPU into four words (first column
/// and first row, one past the last of each; the host sets them to the empty box first), so that
/// the host reads 16 bytes, not a word per row.
pub fn bound(b: u32) -> String {
  let or = (0..b).map(|k| format!("src[g + {k}u]")).collect::<Vec<_>>().join(" | ");
  format!(
    "struct P {{ ww: u32, h: u32, gen: u32, pad: u32 }};
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<atomic<u32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
  let y = id.x + 1u;
  if (y >= p.h - 1u) {{ return; }}
  var first = 0xFFFFFFFFu;
  var last = 0u;
  for (var x = 1u; x < p.ww - 1u; x++) {{
    let g = (y * p.ww + x) * {b}u;
    let v = {or};
    if (v != 0u) {{
      first = min(first, (x - 1u) * 32u + firstTrailingBit(v));
      last = max(last, (x - 1u) * 32u + firstLeadingBit(v) + 1u);
    }}
  }}
  if (last > 0u) {{
    atomicMin(&out[0], first);
    atomicMin(&out[1], y - 1u);
    atomicMax(&out[2], last);
    atomicMax(&out[3], y);
  }}
}}
"
  )
}

pub fn census(b: u32) -> String {
  let or = (0..b).map(|k| format!("src[g + {k}u]")).collect::<Vec<_>>().join(" | ");
  format!(
    "struct P {{ ww: u32, h: u32, gen: u32, pad: u32 }};
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
  let y = id.x + 1u;
  if (y >= p.h - 1u) {{ return; }}
  var pop = 0u;
  var first = 0xFFFFFFFFu;
  var last = 0u;
  for (var x = 1u; x < p.ww - 1u; x++) {{
    let g = (y * p.ww + x) * {b}u;
    let v = {or};
    if (v != 0u) {{
      pop += countOneBits(v);
      first = min(first, (x - 1u) * 32u + firstTrailingBit(v));
      last = max(last, (x - 1u) * 32u + firstLeadingBit(v) + 1u);
    }}
  }}
  out[(y - 1u) * 3u] = pop;
  out[(y - 1u) * 3u + 1u] = first;
  out[(y - 1u) * 3u + 2u] = last;
}}
"
  )
}

/// Copy a grid into a larger one, its interior shifted by `(ox, oy)` groups and rows.
pub fn blit(b: u32) -> String {
  format!(
    "struct Q {{ ww_s: u32, h_s: u32, ww_d: u32, h_d: u32, ox: u32, oy: u32, pad0: u32, pad1: u32 }};
@group(0) @binding(0) var<uniform> q: Q;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
  let x = id.x;
  let y = id.y;
  if (x >= q.ww_d || y >= q.h_d) {{ return; }}
  let sx = i32(x) - i32(q.ox);
  let sy = i32(y) - i32(q.oy);
  let inside = sx >= 1 && sy >= 1 && sx < i32(q.ww_s) - 1 && sy < i32(q.h_s) - 1;
  for (var k = 0u; k < {b}u; k++) {{
    var v = 0u;
    if (inside) {{ v = src[(u32(sy) * q.ww_s + u32(sx)) * {b}u + k]; }}
    dst[(y * q.ww_d + x) * {b}u + k] = v;
  }}
}}
"
  )
}

/// An empty kernel, for the latency calibration.
pub const NOP: &str = "@group(0) @binding(0) var<storage, read_write> d: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x == 0xFFFFFFFFu) { d[0] = 1u; }
}
";
