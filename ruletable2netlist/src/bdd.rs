//! Exact checks where the neighbourhoods are too many to enumerate: the table and a network as
//! reduced ordered binary decision diagrams (BDDs) over the bits of the cells, with complemented
//! edges. Two functions are equal if and only if their diagrams are the same node, so one
//! comparison proves a network equal to the table on every neighbourhood of the rule; where they
//! differ, the diagram of the neighbourhoods that show it yields counterexamples, drawn uniformly
//! at random from all of them.
//!
//! The optimiser works against a sample of the neighbourhoods and may make a network that is
//! right on the sample and wrong elsewhere. A [`Prover`] built once from the table checks each of
//! its results exactly; the counterexamples of a failed proof join the sample.

use crate::check::{Nb, Rng, Space};
use crate::net::{node, FxMap, Kind, Lit, Net};
use ca_rule::table::{Case, Out, StateSet};

/// A node and whether it is complemented: `2 * node + complement`. Node 0 is the constant true.
pub type Ref = u32;
pub const ONE: Ref = 0;
pub const ZERO: Ref = 1;

#[derive(Clone, Copy)]
struct Node {
  level: u32,
  lo: Ref,
  /// never complemented, which makes the diagrams canonical
  hi: Ref,
}

const AND: u32 = 1;
const XOR: u32 = 2;

#[derive(Clone, Copy, Default)]
struct Entry {
  op: u32,
  a: Ref,
  b: Ref,
  r: Ref,
}

/// A store of diagrams over `levels` variables, level 0 on top.
pub struct Bdd {
  nodes: Vec<Node>,
  /// open addressing over the nodes, 0 for an empty slot
  table: Vec<u32>,
  /// results of operations, overwritten on collision
  cache: Vec<Entry>,
  limit: usize,
  /// the nodes reached the limit: every result from then on is meaningless
  pub full: bool,
  levels: usize,
}

fn mix(a: u32, b: u32, c: u32) -> usize {
  let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b as u64;
  h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ c as u64;
  h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
  (h ^ (h >> 31)) as usize
}

impl Bdd {
  pub fn new(levels: usize, limit: usize) -> Bdd {
    Bdd { nodes: vec![Node { level: levels as u32, lo: ONE, hi: ONE }], table: vec![0; 1 << 16], cache: vec![Entry::default(); 1 << 16], limit, full: false, levels }
  }

  pub fn len(&self) -> usize {
    self.nodes.len()
  }

  fn level(&self, f: Ref) -> u32 {
    self.nodes[(f >> 1) as usize].level
  }

  fn mk(&mut self, level: u32, lo: Ref, hi: Ref) -> Ref {
    if lo == hi {
      return lo;
    }
    if hi & 1 == 1 {
      return self.mk(level, lo ^ 1, hi ^ 1) ^ 1;
    }
    let m = self.table.len() - 1;
    let mut i = mix(level, lo, hi) & m;
    loop {
      let n = self.table[i];
      if n == 0 {
        break;
      }
      let x = self.nodes[n as usize];
      if x.level == level && x.lo == lo && x.hi == hi {
        return n << 1;
      }
      i = (i + 1) & m;
    }
    if self.nodes.len() >= self.limit {
      self.full = true;
      return ZERO;
    }
    let n = self.nodes.len() as u32;
    self.nodes.push(Node { level, lo, hi });
    self.table[i] = n;
    if self.nodes.len() * 2 > self.table.len() {
      self.rehash(self.table.len() * 2);
    }
    n << 1
  }

  fn rehash(&mut self, size: usize) {
    self.table = vec![0; size];
    let m = size - 1;
    for n in 1..self.nodes.len() {
      let x = self.nodes[n];
      let mut i = mix(x.level, x.lo, x.hi) & m;
      while self.table[i] != 0 {
        i = (i + 1) & m;
      }
      self.table[i] = n as u32;
    }
    // the cache grows with the store, up to 64 MB
    let want = (size / 2).clamp(1 << 16, 1 << 22);
    if want > self.cache.len() {
      self.cache = vec![Entry::default(); want];
    }
  }

  /// Drop every node made after the first `len`, and the cache that may name them.
  pub fn truncate(&mut self, len: usize) {
    self.nodes.truncate(len);
    self.full = false;
    let size = self.table.len();
    self.rehash(size);
    self.cache.fill(Entry::default());
  }

  fn cached(&self, op: u32, a: Ref, b: Ref) -> Option<Ref> {
    let e = self.cache[mix(op, a, b) & (self.cache.len() - 1)];
    (e.op == op && e.a == a && e.b == b).then_some(e.r)
  }

  fn remember(&mut self, op: u32, a: Ref, b: Ref, r: Ref) {
    if !self.full {
      let i = mix(op, a, b) & (self.cache.len() - 1);
      self.cache[i] = Entry { op, a, b, r };
    }
  }

  /// The variable at `level`.
  pub fn var(&mut self, level: usize) -> Ref {
    self.mk(level as u32, ZERO, ONE)
  }

  fn cofactors(&self, f: Ref, top: u32) -> (Ref, Ref) {
    let x = self.nodes[(f >> 1) as usize];
    if x.level != top {
      (f, f)
    } else {
      let c = f & 1;
      (x.lo ^ c, x.hi ^ c)
    }
  }

  pub fn and(&mut self, f: Ref, g: Ref) -> Ref {
    if f == ZERO || g == ZERO || f == g ^ 1 {
      return ZERO;
    }
    if f == ONE || f == g {
      return g;
    }
    if g == ONE {
      return f;
    }
    if self.full {
      return ZERO;
    }
    let (f, g) = if f < g { (f, g) } else { (g, f) };
    if let Some(r) = self.cached(AND, f, g) {
      return r;
    }
    let top = self.level(f).min(self.level(g));
    let (f0, f1) = self.cofactors(f, top);
    let (g0, g1) = self.cofactors(g, top);
    let lo = self.and(f0, g0);
    let hi = self.and(f1, g1);
    let r = self.mk(top, lo, hi);
    self.remember(AND, f, g, r);
    r
  }

  pub fn or(&mut self, f: Ref, g: Ref) -> Ref {
    self.and(f ^ 1, g ^ 1) ^ 1
  }

  pub fn xor(&mut self, f: Ref, g: Ref) -> Ref {
    if f == g {
      return ZERO;
    }
    if f == g ^ 1 {
      return ONE;
    }
    if f == ZERO {
      return g;
    }
    if g == ZERO {
      return f;
    }
    if f == ONE {
      return g ^ 1;
    }
    if g == ONE {
      return f ^ 1;
    }
    if self.full {
      return ZERO;
    }
    // complements move to the result
    let c = (f ^ g) & 1;
    let (f, g) = (f & !1, g & !1);
    let (f, g) = if f < g { (f, g) } else { (g, f) };
    if let Some(r) = self.cached(XOR, f, g) {
      return r ^ c;
    }
    let top = self.level(f).min(self.level(g));
    let (f0, f1) = self.cofactors(f, top);
    let (g0, g1) = self.cofactors(g, top);
    let lo = self.xor(f0, g0);
    let hi = self.xor(f1, g1);
    let r = self.mk(top, lo, hi);
    self.remember(XOR, f, g, r);
    r ^ c
  }

  /// The shares of all assignments that make `f` true and false. Both are kept, each the mean of
  /// its children's, so that neither loses its precision when it is tiny.
  fn shares(&self, f: Ref, memo: &mut [(f64, f64)]) -> (f64, f64) {
    let n = (f >> 1) as usize;
    let (p, q) = if n == 0 {
      (1.0, 0.0)
    } else if !memo[n].0.is_nan() {
      memo[n]
    } else {
      let x = self.nodes[n];
      let (a, b) = (self.shares(x.lo, memo), self.shares(x.hi, memo));
      let r = ((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0);
      memo[n] = r;
      r
    };
    if f & 1 == 1 {
      (q, p)
    } else {
      (p, q)
    }
  }

  /// An assignment (a value per level) that makes `f` true, drawn uniformly from all of them.
  /// `memo` has an entry per node, NaN where not yet known.
  fn pick(&self, f: Ref, rng: &mut Rng, memo: &mut [(f64, f64)]) -> Option<Vec<bool>> {
    if f == ZERO {
      return None;
    }
    // the levels a path skips are free
    let mut bits: Vec<bool> = (0..self.levels).map(|_| rng.next() & 1 == 1).collect();
    let mut cur = f;
    while cur >> 1 != 0 {
      let x = self.nodes[(cur >> 1) as usize];
      let c = cur & 1;
      let (lo, hi) = (x.lo ^ c, x.hi ^ c);
      let (pl, ph) = (self.shares(lo, memo).0, self.shares(hi, memo).0);
      let u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
      let take_hi = if pl + ph > 0.0 { u * (pl + ph) < ph } else { hi != ZERO };
      bits[x.level as usize] = take_hi;
      cur = if take_hi { hi } else { lo };
    }
    (cur == ONE).then_some(bits)
  }
}

/// What a proof found.
#[derive(Debug)]
pub enum Proof {
  /// equal to the table on every neighbourhood of the rule
  Equal,
  /// neighbourhoods on which the two differ, drawn at random from all such
  Differs(Vec<Nb>),
  /// the diagrams outgrew the store: no answer
  Unknown,
}

/// The table as diagrams, one per bit of the next state, kept from one proof to the next.
pub struct Prover {
  space: Space,
  bdd: Bdd,
  /// the level of input `c * bits + b`, bit b of cell c
  level: Vec<usize>,
  spec: Vec<Ref>,
  /// the assignments that encode states of the rule in every cell (the others are free)
  valid: Ref,
  /// the nodes of the table's diagrams
  base: usize,
  rng: Rng,
  /// cells from the top of the order down
  pub order: Vec<usize>,
}

impl Prover {
  /// The diagrams of the table, or none if they do not fit `limit` nodes in any of the orders
  /// tried: the centre on top, or at the bottom.
  pub fn new(space: Space, cases: &[Case], limit: usize, seed: u64) -> Option<Prover> {
    let k = space.k;
    let orders: [Vec<usize>; 2] = [(0..k).collect(), (1..k).chain([0]).collect()];
    orders.iter().find_map(|cells| Prover::with_order(space, cases, limit, cells, seed))
  }

  fn with_order(space: Space, cases: &[Case], limit: usize, cells: &[usize], seed: u64) -> Option<Prover> {
    let (n, k, bits) = (space.n, space.k, space.bits);
    let mut level = vec![0usize; space.inputs()];
    for (pos, &c) in cells.iter().enumerate() {
      for b in 0..bits {
        // the high bit of a cell on top
        level[c * bits + b] = pos * bits + (bits - 1 - b);
      }
    }
    let mut bdd = Bdd::new(space.inputs(), limit);
    let x: Vec<Ref> = (0..space.inputs()).map(|i| bdd.var(level[i])).collect();
    let is = |bdd: &mut Bdd, c: usize, v: usize| -> Ref {
      let mut r = ONE;
      for b in 0..bits {
        let l = x[c * bits + b];
        r = bdd.and(r, if v >> b & 1 == 1 { l } else { l ^ 1 });
      }
      r
    };
    let mut valid = ONE;
    for c in 0..k {
      let mut any = ZERO;
      for v in 0..n {
        let m = is(&mut bdd, c, v);
        any = bdd.or(any, m);
      }
      valid = bdd.and(valid, any);
    }
    // a cell in a set of states: what it is on codes of no state does not matter, so a set and
    // its complement among the states give the same diagram up to complement
    let mut sets: FxMap<(usize, [u64; 4]), Ref> = FxMap::default();
    let mut inset = |bdd: &mut Bdd, c: usize, s: &StateSet| -> Ref {
      let mut key = [0u64; 4];
      let mut count = 0;
      for v in (0..n).filter(|&v| s.contains(v as u8)) {
        key[v >> 6] |= 1 << (v & 63);
        count += 1;
      }
      if count == n {
        return ONE;
      }
      if count == 0 {
        return ZERO;
      }
      if let Some(&r) = sets.get(&(c, key)) {
        return r;
      }
      let flip = count * 2 > n;
      let mut r = ZERO;
      for v in (0..n).filter(|&v| (key[v >> 6] >> (v & 63) & 1 == 1) != flip) {
        let m = is(bdd, c, v);
        r = bdd.or(r, m);
      }
      let r = if flip { r ^ 1 } else { r };
      sets.insert((c, key), r);
      r
    };
    // the first case that matches decides; with none the centre keeps its state
    let mut spec: Vec<Ref> = (0..bits).map(|b| x[b]).collect();
    for case in cases.iter().rev() {
      let mut m = ONE;
      for c in 0..k {
        let s = inset(&mut bdd, c, &case.sets[c]);
        m = bdd.and(m, s);
        if m == ZERO {
          break;
        }
      }
      for g in &case.eq {
        for &j in &g[1..] {
          for b in 0..bits {
            let e = bdd.xor(x[g[0] * bits + b], x[j * bits + b]) ^ 1;
            m = bdd.and(m, e);
          }
        }
      }
      if m == ZERO {
        continue;
      }
      for (b, f) in spec.iter_mut().enumerate() {
        *f = match case.out {
          Out::Const(v) if v >> b & 1 == 1 => bdd.or(m, *f),
          Out::Const(_) => bdd.and(m ^ 1, *f),
          Out::Copy(i) => {
            let t = bdd.and(m, x[i * bits + b]);
            let e = bdd.and(m ^ 1, *f);
            bdd.or(t, e)
          }
        };
      }
      if bdd.full {
        return None;
      }
    }
    if bdd.full {
      return None;
    }
    let base = bdd.len();
    Some(Prover { space, bdd, level, spec, valid, base, rng: Rng(seed ^ 0xb0dd), order: cells.to_vec() })
  }

  /// Nodes of the table's diagrams.
  pub fn nodes(&self) -> usize {
    self.base
  }

  /// Compare `net` with the table on every neighbourhood; where they differ, return up to `want`
  /// distinct neighbourhoods that show it.
  pub fn prove(&mut self, net: &Net, want: usize) -> Proof {
    let bits = self.space.bits;
    assert_eq!(net.inputs, self.space.inputs());
    assert_eq!(net.outputs.len(), bits);
    let bdd = &mut self.bdd;
    let live = net.live();
    let mut val: Vec<Ref> = Vec::with_capacity(net.len());
    // node 0 of a network is the constant false
    val.push(ZERO);
    for i in 0..net.inputs {
      val.push(bdd.var(self.level[i]));
    }
    let lit = |val: &[Ref], l: Lit| val[node(l)] ^ (l & 1);
    for i in net.inputs + 1..net.len() {
      if !live[i] || bdd.full {
        val.push(ZERO);
        continue;
      }
      let g = net.nodes[i];
      let (a, b) = (lit(&val, g.a), lit(&val, g.b));
      val.push(match g.kind {
        Kind::And => bdd.and(a, b),
        Kind::Xor => bdd.xor(a, b),
        _ => unreachable!(),
      });
    }
    let mut diff = ZERO;
    for (b, &o) in net.outputs.iter().enumerate() {
      let d = bdd.xor(lit(&val, o), self.spec[b]);
      diff = bdd.or(diff, d);
    }
    diff = bdd.and(diff, self.valid);
    let out = if bdd.full {
      Proof::Unknown
    } else if diff == ZERO {
      Proof::Equal
    } else {
      let mut memo = vec![(f64::NAN, f64::NAN); bdd.len()];
      let mut pts: Vec<Nb> = Vec::new();
      for _ in 0..want * 4 {
        if pts.len() >= want {
          break;
        }
        let Some(a) = bdd.pick(diff, &mut self.rng, &mut memo) else { break };
        let mut p = [0u8; 9];
        for (c, v) in p.iter_mut().enumerate().take(self.space.k) {
          *v = (0..bits).map(|b| (a[self.level[c * bits + b]] as u8) << b).sum();
        }
        if !pts.contains(&p) {
          pts.push(p);
        }
      }
      Proof::Differs(pts)
    };
    bdd.truncate(self.base);
    out
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use ca_rule::Table;

  #[test]
  fn canonical_forms() {
    let mut b = Bdd::new(3, 1 << 20);
    let (x, y, z) = (b.var(0), b.var(1), b.var(2));
    // De Morgan, distribution and XOR as AND/OR give the same nodes
    let l = b.and(x, y);
    let l = b.or(l, z);
    let r1 = b.or(x, z);
    let r2 = b.or(y, z);
    let r = b.and(r1, r2);
    assert_eq!(l, r);
    let a = b.xor(x, y);
    let p = b.and(x, y ^ 1);
    let q = b.and(x ^ 1, y);
    assert_eq!(a, b.or(p, q));
    assert_eq!(b.xor(a, a), ZERO);
    assert_eq!(b.xor(a, a ^ 1), ONE);
  }

  #[test]
  fn the_table_and_its_counterexamples() {
    let t = Table::parse("t", "n_states:3\nneighborhood:vonNeumann\nsymmetries:rotate4\nvar a={0,1,2}\nvar b={0,1,2}\nvar c={0,1,2}\nvar d={0,1,2}\n0,1,0,0,0,1\n1,0,0,0,0,2\n2,a,b,c,d,0\n").unwrap();
    let cases = t.cases().unwrap();
    let space = Space { n: 3, k: 5, bits: 2 };
    let interp = ca_rule::Interp::new(&cases, 3, 5);
    let mut p = Prover::new(space, &cases, 1 << 20, 1).unwrap();
    // the network as built is equal; one with an output bit stuck at 0 is not, and every
    // counterexample shows it
    let built = crate::build::build(&t, &[cases.clone()], crate::Style::Flat).unwrap().net;
    assert!(matches!(p.prove(&built, 8), Proof::Equal));
    let mut broken = built.clone();
    broken.outputs[1] = crate::net::FALSE;
    let Proof::Differs(pts) = p.prove(&broken, 8) else { panic!("not refuted") };
    assert!(!pts.is_empty());
    let mut scratch = vec![0u64; interp.words()];
    for q in &pts {
      assert!(q[..5].iter().all(|&v| v < 3));
      assert_eq!(interp.next(&q[..5], &mut scratch) >> 1 & 1, 1, "{q:?} shows no difference");
    }
    // the store is back to the table's diagrams
    assert!(matches!(p.prove(&built, 8), Proof::Equal));
  }
}
