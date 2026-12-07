//! The canonical 32-state rules of the von Neumann family on the von Neumann neighbourhood:
//!
//! * **Hutton32**: Tim Hutton's `Hutton32.table` (Golly's rule table repository), which Golly's
//!   built-in Hutton32 computes as well;
//! * **Hutton32b**: `Hutton32b.rule` of the Hutton32-Computer repository: a 3×3 XNOR gate and two
//!   added rule sets;
//! * **Nobili32**: Renato Nobili's rule, `Nobili32.table` of Golly's rule table repository, which
//!   Golly's built-in Nobili32 computes as well;
//! * **JvN29**: John von Neumann's original 29-state rule, `JvN29.table` of Golly's rule table
//!   repository (made from Golly's built-in JvN29 by `make-ruletable.cpp`).
//!
//! The files are embedded (`generated/`). The tables of the first two are built from the transition
//! function below, a transliteration of the harness's `rule.rs`, which equals both files on all
//! 2^25 neighbourhoods; a test parses the embedded files with the `@TABLE` loader and compares.
//! The tables of Nobili32 and JvN29 are built from their files. Every rule carries a gate network
//! that `ruletable2netlist` made and checked on every neighbourhood: 317 gates for Hutton32b (its
//! hand-made 367-gate circuit, optimised), 342 for Hutton32, 176 for Nobili32 and 128 for
//! JvN29 (compiled from the tables); a test checks each again. `generated/emit.py` turns the netlists into the Rust of
//! `generated/circuits_generic.rs`, which the host's kernels compile.
//!
//! A rule file whose table is one of the four gets the circuit as well ([`embedded_network`]). So
//! does the file of any other table whose network is embedded (`generated/tables/`, 33 tables of
//! Golly's rule files, each network proven equal to its table by `ruletable2netlist`): it is found by
//! the text of the `@TABLE` section ([`table_network`]) and interpreted gate by gate.

use std::sync::{Arc, OnceLock};

use super::{network::Use, split_sections, Inner, Inversion, Looks, Network, NetworkKind, Neighbourhood, Rule, Source};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Variant {
  Hutton32,
  Hutton32b,
}

/// The embedded canonical files.
pub const HUTTON32_TABLE: &str = include_str!("generated/Hutton32.table");
pub const HUTTON32B_RULE: &str = include_str!("generated/Hutton32b.rule");
pub const HUTTON32B_NETLIST: &str = include_str!("generated/hutton32b.netlist");
pub const HUTTON32_NETLIST: &str = include_str!("generated/hutton32.netlist");
pub const NOBILI32_TABLE: &str = include_str!("generated/Nobili32.table");
pub const NOBILI32_NETLIST: &str = include_str!("generated/nobili32.netlist");
pub const JVN29_TABLE: &str = include_str!("generated/JvN29.table");
pub const JVN29_NETLIST: &str = include_str!("generated/jvn29.netlist");

/// The colours of the archived application (and of Hutton32b.rule's `@COLORS`).
pub const HUTTON32_COLORS: [[u8; 3]; 32] = [
  [0, 0, 0], [255, 0, 0], [255, 125, 0], [255, 150, 25], [255, 175, 50], [255, 200, 75], [255, 225, 100],
  [255, 250, 125], [251, 255, 0], [89, 89, 255], [106, 106, 255], [122, 122, 255], [139, 139, 255],
  [27, 176, 27], [36, 200, 36], [73, 255, 73], [106, 255, 106], [235, 36, 36], [255, 56, 56], [255, 73, 73],
  [255, 89, 89], [185, 56, 255], [191, 73, 255], [197, 89, 255], [203, 106, 255], [0, 255, 128],
  [255, 128, 64], [255, 255, 128], [33, 215, 215], [27, 176, 176], [24, 156, 156], [21, 137, 137],
];

/// The rule, built once per process.
pub fn rule(v: Variant) -> Rule {
  static H32: OnceLock<Rule> = OnceLock::new();
  static H32B: OnceLock<Rule> = OnceLock::new();
  let cell = match v {
    Variant::Hutton32 => &H32,
    Variant::Hutton32b => &H32B,
  };
  cell
    .get_or_init(|| {
      let network = match v {
        Variant::Hutton32 => Some(Arc::new(Network::parse(HUTTON32_NETLIST).expect("embedded netlist").with_kind(NetworkKind::Hutton32))),
        Variant::Hutton32b => Some(Arc::new(Network::parse(HUTTON32B_NETLIST).expect("embedded netlist").with_kind(NetworkKind::Hutton32b))),
      };
      Rule(Arc::new(Inner {
        name: match v {
          Variant::Hutton32 => "Hutton32".into(),
          Variant::Hutton32b => "Hutton32b".into(),
        },
        nbhd: Neighbourhood::VonNeumann,
        states: 32,
        bits: 5,
        table: Some(build_table(v)),
        tree: None,
        life_like: None,
        network,
        odd: None,
        inversion: Inversion::Never,
        palette: HUTTON32_COLORS.to_vec(),
        // the two share their states: Hutton32b.rule's icons draw both
        looks: Looks::from_sections(&split_sections(HUTTON32B_RULE, "rule"), 32, &HUTTON32_COLORS),
        forced: [None; 2],
        source: Source::Canonical,
      }))
    })
    .clone()
}

/// Nobili32, built once per process from the embedded table, with its circuit.
pub fn nobili32() -> Rule {
  static R: OnceLock<Rule> = OnceLock::new();
  R.get_or_init(|| from_file("Nobili32", NOBILI32_TABLE, NOBILI32_NETLIST, NetworkKind::Nobili32)).clone()
}

/// JvN29, built once per process from the embedded table, with its circuit.
pub fn jvn29() -> Rule {
  static R: OnceLock<Rule> = OnceLock::new();
  R.get_or_init(|| from_file("JvN29", JVN29_TABLE, JVN29_NETLIST, NetworkKind::JvN29)).clone()
}

/// A canonical rule from its embedded table file and netlist.
fn from_file(name: &str, table: &str, netlist: &str, kind: NetworkKind) -> Rule {
  let sections = super::split_sections(table, "table");
  let body = &sections.iter().find(|s| s.0 == "@TABLE").expect("a table").1;
  let t = super::table::parse(body).expect("embedded table");
  let mut r = super::table::build_rule(name, &t, None).expect("embedded table");
  let net = Network::parse(netlist).expect("embedded netlist").with_kind(kind);
  let inner = Arc::get_mut(&mut r.0).expect("a new rule");
  inner.network = Some(Arc::new(net));
  inner.source = Source::Canonical;
  r
}

/// A hash of a rule's table, to recognise the canonical ones.
pub(crate) fn table_hash(t: &[u8]) -> u64 {
  let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ t.len() as u64;
  let mut chunks = t.chunks_exact(8);
  for c in &mut chunks {
    h = (h ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(29);
  }
  for &b in chunks.remainder() {
    h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
  }
  h ^ (h >> 32)
}

/// [`table_hash`] of the canonical tables (a test builds the tables and compares).
pub(crate) const HUTTON32_HASH: u64 = 0x15c4_4916_5324_fd2c;
pub(crate) const HUTTON32B_HASH: u64 = 0x52cc_fc5e_b7e4_d639;
pub(crate) const NOBILI32_HASH: u64 = 0x68da_f915_2dce_c29a;
pub(crate) const JVN29_HASH: u64 = 0xd6c9_4927_d657_ab30;

/// The embedded circuit of the canonical rule that `table` (32 or 29 states, von Neumann) is, if
/// any: a rule loaded from a copy of one of the canonical files runs on the compiled circuit, not
/// cell by cell through its table.
pub(crate) fn embedded_network(nbhd: Neighbourhood, states: u32, table: &[u8]) -> Option<Arc<Network>> {
  if nbhd != Neighbourhood::VonNeumann || !(states == 32 || states == 29) {
    return None;
  }
  let canonical = match (states, table_hash(table)) {
    (32, HUTTON32_HASH) => rule(Variant::Hutton32),
    (32, HUTTON32B_HASH) => rule(Variant::Hutton32b),
    (32, NOBILI32_HASH) => nobili32(),
    (29, JVN29_HASH) => jvn29(),
    _ => return None,
  };
  // the hash decides; where assertions are on the tables are compared as well
  debug_assert!(canonical.0.table.as_deref() == Some(table));
  canonical.0.network.clone()
}

/// The key of a `@TABLE` section's text, by which [`table_network`] finds a table's network: FNV-1a
/// (64 bits) over its lines with comments cut off, surrounding white space trimmed, runs of white
/// space made one space and empty lines dropped, joined by `\n` (`generated/emit_tables.py` computes
/// the same).
pub(crate) fn table_key(body: &str) -> u64 {
  let mut h = 0xCBF2_9CE4_8422_2325u64;
  let mut first = true;
  for line in body.lines() {
    let line = line.split('#').next().unwrap_or("").trim();
    if line.is_empty() {
      continue;
    }
    if !first {
      h = (h ^ b'\n' as u64).wrapping_mul(0x100_0000_01B3);
    }
    first = false;
    let mut space = false;
    for &b in line.as_bytes() {
      if b.is_ascii_whitespace() {
        space = true;
        continue;
      }
      if space {
        h = (h ^ b' ' as u64).wrapping_mul(0x100_0000_01B3);
        space = false;
      }
      h = (h ^ b as u64).wrapping_mul(0x100_0000_01B3);
    }
  }
  h
}

/// What an embedded network is keyed by: the section of a rule file, the first `@TABLE` or
/// `@TREE` (the one Golly runs), or the B and S sets of a Life-like rule on the Moore
/// neighbourhood.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Keyed {
  Table,
  Tree,
  /// key: `birth | survive << 16`
  Life,
}

/// An embedded network of a rule table or tree ([`super::tables::TABLE_CIRCUITS`]), and the
/// platforms it was measured to outrun the rule's lookups on.
pub(crate) struct Embedded {
  pub(crate) name: &'static str,
  pub(crate) keyed: Keyed,
  /// [`table_key`] of the section
  pub(crate) key: u64,
  pub(crate) netlist: &'static str,
  /// what computes the rule on the CPU: the network (compiled, on 8×8 base tiles and up and the
  /// tiles of plain cells), the adder tree (Life-like rules) or the lookups
  pub(crate) cpu: Use,
  /// on the GPU: the network or the adder tree compiled into its kernels, or the LUT or tree kernel
  pub(crate) gpu: Use,
  /// the measurement behind `cpu` and `gpu` (empty: none)
  pub(crate) cpu_why: &'static str,
  pub(crate) gpu_why: &'static str,
}

/// A reason of the index, `None` where it has none.
fn reason(why: &'static str) -> Option<&'static str> {
  (!why.is_empty()).then_some(why)
}

/// The measured reasons of a rule whose network is not an embedded one (the canonical circuits,
/// the adder trees of Life-like rules), by the rule's name.
pub(crate) fn measured_reasons(name: &str) -> (Option<&'static str>, Option<&'static str>) {
  super::tables::MEASURED.iter().find(|m| m.0 == name).map_or((None, None), |m| (reason(m.1), reason(m.2)))
}

/// The embedded network of a rule table or tree other than the canonical four
/// ([`super::tables`]: the networks `ruletable2netlist` made and proved equal to the tables of
/// Golly's rule files), found by the [`table_key`] of the rule file's first `@TABLE` or `@TREE`
/// section, `keyed`, and run on the platforms measured for it. Before it is used it is compared with
/// `rule` itself on random neighbourhoods; a network that differs, or has the wrong number of
/// planes, is not used.
pub(crate) fn table_network(keyed: Keyed, body: &str, rule: &Rule) -> Option<Arc<Network>> {
  let key = table_key(body);
  let (i, e) = super::tables::TABLE_CIRCUITS.iter().enumerate().find(|(_, e)| e.key == key && e.keyed == keyed)?;
  embedded(i, e, rule)
}

/// The embedded network of the Life-like rule `rule` on the Moore neighbourhood (`birth`, `survive`:
/// its B and S sets, B0 converted as Golly does), where one was measured to outrun its adder tree
/// or LUT on a platform, with what computes the rule on each.
pub(crate) fn life_network(birth: u16, survive: u16, rule: &Rule) -> Option<Arc<Network>> {
  let key = birth as u64 | (survive as u64) << 16;
  let (i, e) = super::tables::TABLE_CIRCUITS.iter().enumerate().find(|(_, e)| e.key == key && e.keyed == Keyed::Life)?;
  embedded(i, e, rule)
}

/// Entry `i` of the index as `rule`'s network, compared with the rule first.
fn embedded(i: usize, e: &Embedded, rule: &Rule) -> Option<Arc<Network>> {
  let net = Network::parse(e.netlist).ok()?.with_kind(super::NetworkKind::Embedded(i as u16)).with_uses([e.cpu, e.gpu]).with_reasons(reason(e.cpu_why), reason(e.gpu_why));
  if net.bits() != rule.planes() || !agrees(&net, rule, 64) {
    debug_assert!(false, "the embedded network of {} differs from {}", e.name, rule.name());
    return None;
  }
  Some(Arc::new(net))
}

/// Whether `net` computes `rule` on `words` × 64 random neighbourhoods of valid states.
pub(crate) fn agrees(net: &Network, rule: &Rule, words: usize) -> bool {
  let fields = rule.neighbourhood().fields();
  let states = rule.states() as u64;
  let mut seed = 0x2545_F491_4F6C_DD1Du64;
  let mut rnd = move || {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    seed
  };
  let mut scratch = Vec::new();
  let mut out = vec![0u64; net.bits() as usize];
  let mut cells = vec![vec![0u8; fields.len()]; 64];
  for _ in 0..words {
    for lane in cells.iter_mut() {
      for c in lane.iter_mut() {
        *c = (rnd() % states) as u8;
      }
    }
    let input = |p: super::Pos, b: u32| -> u64 {
      let Some(f) = fields.iter().position(|&q| q == p) else { return 0 };
      cells.iter().enumerate().fold(0u64, |w, (i, lane)| w | ((((lane[f] >> b) & 1) as u64) << i))
    };
    net.eval64(&input, &mut scratch, &mut out);
    for (i, lane) in cells.iter().enumerate() {
      let got = out.iter().enumerate().fold(0u32, |s, (k, w)| s | (((w >> i) & 1) as u32) << k);
      if got != rule.next(lane) as u32 {
        return false;
      }
    }
  }
  true
}

#[inline] fn is_ots(c: u32) -> bool { (9..=16).contains(&c) }
#[inline] fn is_sts(c: u32) -> bool { (17..=24).contains(&c) }
#[inline] fn is_ts(c: u32) -> bool { is_ots(c) || is_sts(c) }
#[inline] fn is_sensitized(c: u32) -> bool { (1..=8).contains(&c) }
#[inline] fn is_east(c: u32) -> bool { c == 9 || c == 13 || c == 17 || c == 21 }
#[inline] fn is_north(c: u32) -> bool { c == 10 || c == 14 || c == 18 || c == 22 }
#[inline] fn is_west(c: u32) -> bool { c == 11 || c == 15 || c == 19 || c == 23 }
#[inline] fn is_south(c: u32) -> bool { c == 12 || c == 16 || c == 20 || c == 24 }
#[inline] fn is_excited(c: u32) -> bool { (13..=16).contains(&c) || (21..=24).contains(&c) }
#[inline] fn dir(c: u32) -> u32 { c.wrapping_sub(9) % 4 }

#[inline]
fn output(c: u32, n: u32, s: u32, e: u32, w: u32) -> u32 {
  if is_east(c) { e } else if is_north(c) { n } else if is_west(c) { w } else if is_south(c) { s } else { 0 }
}
#[inline]
fn input(n: u32, s: u32, e: u32, w: u32) -> u32 {
  if is_east(w) && is_excited(w) { w }
  else if is_north(s) && is_excited(s) { s }
  else if is_west(e) && is_excited(e) { e }
  else if is_south(n) && is_excited(n) { n }
  else { 0 }
}
#[inline]
fn output_will_become_ots(c: u32, n: u32, s: u32, e: u32, w: u32) -> bool {
  let o = output(c, n, s, e, w);
  o == 8 || (o == 4 && is_excited(c)) || (o == 5 && !is_excited(c))
}
#[inline]
fn output_will_become_confluent(c: u32, n: u32, s: u32, e: u32, w: u32) -> bool {
  output(c, n, s, e, w) == 7 && is_excited(c)
}
#[inline]
fn output_will_become_sensitized(c: u32, n: u32, s: u32, e: u32, w: u32) -> bool {
  let out = output(c, n, s, e, w);
  (out == 0 && is_excited(c)) || out == 1 || out == 2 || out == 3 || (out == 4 && !is_ots(c))
}
#[inline]
fn excited_ots_to_us(c: u32, n: u32, s: u32, e: u32, w: u32) -> bool {
  ((n == 16 || n == 27 || n == 28 || n == 30 || n == 31) && !(c == 14 || c == 10))
    || ((s == 14 || s == 27 || s == 28 || s == 30 || s == 31) && !(c == 16 || c == 12))
    || ((e == 15 || e == 27 || e == 28 || e == 29 || e == 31) && !(c == 13 || c == 9))
    || ((w == 13 || w == 27 || w == 28 || w == 29 || w == 31) && !(c == 15 || c == 11))
}
#[inline]
fn excited_ots_arrow_to_us(c: u32, n: u32, s: u32, e: u32, w: u32) -> bool {
  (n == 16 && !(c == 14 || c == 10)) || (s == 14 && !(c == 16 || c == 12)) || (e == 15 && !(c == 13 || c == 9)) || (w == 13 && !(c == 15 || c == 11))
}
#[inline]
fn ots_arrow_to_us(n: u32, s: u32, e: u32, w: u32) -> bool {
  (is_ots(n) && is_south(n)) || (is_ots(s) && is_north(s)) || (is_ots(e) && is_west(e)) || (is_ots(w) && is_east(w))
}
#[inline]
fn excited_sts_to_us(c: u32, n: u32, s: u32, e: u32, w: u32) -> bool {
  ((n == 24 || n == 27 || n == 28 || n == 30 || n == 31) && !(c == 22 || c == 18))
    || ((s == 22 || s == 27 || s == 28 || s == 30 || s == 31) && !(c == 24 || c == 20))
    || ((e == 23 || e == 27 || e == 28 || e == 29 || e == 31) && !(c == 21 || c == 17))
    || ((w == 21 || w == 27 || w == 28 || w == 29 || w == 31) && !(c == 23 || c == 19))
}
#[inline]
fn excited_sts_arrow_to_us(c: u32, n: u32, s: u32, e: u32, w: u32) -> bool {
  (n == 24 && !(c == 22 || c == 18)) || (s == 22 && !(c == 24 || c == 20)) || (e == 23 && !(c == 21 || c == 17)) || (w == 21 && !(c == 23 || c == 19))
}
#[inline]
fn all_inputs_on(n: u32, s: u32, e: u32, w: u32) -> bool {
  !(n == 12 || s == 10 || e == 11 || w == 9) && (n == 16 || s == 14 || e == 15 || w == 13)
}
#[inline]
fn is_crossing(n: u32, s: u32, e: u32, w: u32) -> bool {
  let n_inputs = is_south(n) as u32 + is_east(w) as u32 + is_west(e) as u32 + is_north(s) as u32;
  let n_outputs = (is_ts(n) && !is_south(n)) as u32 + (is_ts(w) && !is_east(w)) as u32 + (is_ts(e) && !is_west(e)) as u32 + (is_ts(s) && !is_north(s)) as u32;
  n_inputs == 2 && n_outputs == 2
}
#[inline]
fn xnor_crossing(n: u32, s: u32, e: u32, w: u32) -> bool {
  let vertical = is_ots(n) && is_ots(s);
  let horizontal = is_ots(w) && is_ots(e);
  (vertical && is_south(n) && is_north(s) && (is_west(w) || is_north(w) || is_south(w)) && (is_east(e) || is_north(e) || is_south(e)))
    || (horizontal && is_east(w) && is_west(e) && (is_north(n) || is_west(n) || is_east(n)) && (is_south(s) || is_west(s) || is_east(s)))
}
#[inline]
fn xnor_output(n: u32, s: u32, e: u32, w: u32) -> bool {
  (e == 11 && w == 9) || (e == 15 && w == 13) || (n == 12 && s == 10) || (n == 16 && s == 14)
}
#[inline]
fn quiesce(c: u32) -> u32 {
  if is_excited(c) { c - 4 } else if (26..=31).contains(&c) { 25 } else { c }
}

/// The transition function of the canonical rule files, `(c, n, s, e, w) -> c'`.
pub fn transition(v: Variant, c: u32, n: u32, s: u32, e: u32, w: u32) -> u32 {
  let b = v == Variant::Hutton32b;
  let rot = |x: u32, k: u32, base: u32| -> u32 { (x.wrapping_sub(9).wrapping_add(k) % 4) + base };
  let fwd = |x: u32| -> u32 { 9 + dir(x) };
  let no_input = input(n, s, e, w) == 0;
  let conf_on = |n: u32, s: u32, e: u32, w: u32| all_inputs_on(n, s, e, w) || (b && xnor_crossing(n, s, e, w) && xnor_output(n, s, e, w));

  if is_ots(c) {
    if excited_sts_arrow_to_us(c, n, s, e, w) {
      0
    } else if excited_ots_to_us(c, n, s, e, w) {
      let o = output(c, n, s, e, w);
      if output_will_become_ots(c, n, s, e, w) || (is_sts(o) && !is_excited(o)) {
        0
      } else if output_will_become_confluent(c, n, s, e, w) {
        1
      } else {
        quiesce(c) + 4
      }
    } else if output_will_become_confluent(c, n, s, e, w) {
      0
    } else if is_excited(c) && output_will_become_sensitized(c, n, s, e, w) {
      quiesce(c) + 12
    } else {
      quiesce(c)
    }
  } else if is_sts(c) {
    let out = output(c, n, s, e, w);
    if is_excited(c) && is_sensitized(out) && ots_arrow_to_us(n, s, e, w) {
      if output_will_become_sensitized(c, n, s, e, w) {
        if excited_ots_arrow_to_us(c, n, s, e, w) { c.wrapping_sub(8) } else { c }
      } else if excited_ots_arrow_to_us(c, n, s, e, w) {
        0
      } else {
        quiesce(c).wrapping_sub(8)
      }
    } else if is_excited(c) && out == 0 {
      let stay = if b { excited_sts_to_us(c, n, s, e, w) } else { excited_sts_arrow_to_us(c, n, s, e, w) };
      if stay { c } else { quiesce(c) }
    } else if excited_ots_arrow_to_us(c, n, s, e, w) {
      0
    } else if excited_sts_to_us(c, n, s, e, w) {
      quiesce(c) + 4
    } else {
      quiesce(c)
    }
  } else if c == 0 {
    if excited_ots_arrow_to_us(c, n, s, e, w) {
      1
    } else if excited_sts_arrow_to_us(c, n, s, e, w) {
      quiesce(input(n, s, e, w)).wrapping_sub(8)
    } else {
      c
    }
  } else if c == 1 {
    if !excited_ots_arrow_to_us(c, n, s, e, w) { 2 } else { 3 }
  } else if c == 2 {
    if !excited_ots_arrow_to_us(c, n, s, e, w) { 4 } else { 5 }
  } else if c == 3 {
    if !excited_ots_arrow_to_us(c, n, s, e, w) { 6 } else { 7 }
  } else if c == 4 {
    if !excited_ots_arrow_to_us(c, n, s, e, w) { 8 } else { rot(quiesce(input(n, s, e, w)), 2, 9) }
  } else if c == 5 {
    if !excited_ots_arrow_to_us(c, n, s, e, w) {
      if no_input { 7 } else { rot(quiesce(input(n, s, e, w)), 3, 9) }
    } else {
      quiesce(input(n, s, e, w)).wrapping_add(8)
    }
  } else if c == 6 {
    if !excited_ots_arrow_to_us(c, n, s, e, w) { rot(quiesce(input(n, s, e, w)), 1, 17) } else { rot(quiesce(input(n, s, e, w)), 2, 17) }
  } else if c == 7 {
    if !excited_ots_arrow_to_us(c, n, s, e, w) {
      if no_input { 15 } else { rot(quiesce(input(n, s, e, w)), 3, 17) }
    } else {
      25
    }
  } else if c == 8 {
    if !excited_ots_arrow_to_us(c, n, s, e, w) {
      if no_input { 8 } else { fwd(input(n, s, e, w)) }
    } else {
      fwd(input(n, s, e, w).wrapping_add(1))
    }
  } else if c == 25 {
    if excited_sts_arrow_to_us(c, n, s, e, w) {
      0
    } else if b && xnor_crossing(n, s, e, w) {
      if xnor_output(n, s, e, w) { 26 } else { 25 }
    } else if is_crossing(n, s, e, w) {
      if (n == 16 || s == 14) && (e == 15 || w == 13) {
        31
      } else if n == 16 || s == 14 {
        30
      } else if e == 15 || w == 13 {
        29
      } else {
        25
      }
    } else if all_inputs_on(n, s, e, w) {
      26
    } else {
      25
    }
  } else if c == 26 {
    if excited_sts_arrow_to_us(c, n, s, e, w) { 0 } else if conf_on(n, s, e, w) { 28 } else { 27 }
  } else if c == 27 {
    if excited_sts_arrow_to_us(c, n, s, e, w) { 0 } else if conf_on(n, s, e, w) { 26 } else { 25 }
  } else if c == 28 {
    if excited_sts_arrow_to_us(c, n, s, e, w) { 0 } else if conf_on(n, s, e, w) { 28 } else { 27 }
  } else if c == 29 || c == 30 || c == 31 {
    if excited_sts_arrow_to_us(c, n, s, e, w) {
      0
    } else if b && (n == 0 || s == 0 || e == 0 || w == 0) {
      25
    } else if (n == 16 || s == 14) && (e == 15 || w == 13) {
      31
    } else if n == 16 || s == 14 {
      30
    } else if e == 15 || w == 13 {
      29
    } else {
      25
    }
  } else {
    c
  }
}

/// The 2^25-entry table in the index layout `w | s << 5 | e << 10 | n << 15 | c << 20`.
pub fn build_table(v: Variant) -> Vec<u8> {
  let mut lut = vec![0u8; 1 << 25];
  // rows of 32 entries share (c, n, s, e): split the work over the available threads
  let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(16);
  let chunk = lut.len() / threads;
  std::thread::scope(|sc| {
    for (t, part) in lut.chunks_mut(chunk).enumerate() {
      sc.spawn(move || {
        let base = t * chunk;
        for (j, out) in part.iter_mut().enumerate() {
          let i = (base + j) as u32;
          let (w, s, e, n, c) = (i & 31, (i >> 5) & 31, (i >> 10) & 31, (i >> 15) & 31, (i >> 20) & 31);
          let r = transition(v, c, n, s, e, w);
          debug_assert!(r < 32);
          *out = r as u8;
        }
      });
    }
  });
  lut
}
