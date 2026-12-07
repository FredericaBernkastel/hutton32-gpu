//! The order of a netlist's gates.
//!
//! A netlist is run as straight-line code, one operation per gate in the netlist's order, on
//! words that hold one bit of many cells. A value that is still to be read occupies a register,
//! and a machine has few: 16 for AVX2. Where more values are live than there are registers, some
//! go to memory and come back, and the code takes longer per gate. The order of the gates decides
//! how many values are live at a time, and it is free but for one rule: a gate comes after the
//! gates it reads. [`schedule`] looks for an order that needs few moves to and from memory on a
//! machine with a given number of registers. The gates stay what they were, so the function does;
//! [`same_function`] proves that of any two netlists.
//!
//! What is counted ([`Pressure`]): a gate's value is live from the gate that makes it to the last
//! gate that reads it, an output to the end (the outputs are written after the last gate). The
//! inputs need no register: they stay in the array they come in, and a gate reads them from there
//! as a memory operand, which costs a load and no store. The moves are those of the allocation
//! that needs the fewest reloads for the order: when no register is free, the value whose next
//! reader is furthest away goes to memory (once: later it is only dropped), and a reader that
//! finds its value in memory brings it back.

use crate::bdd::{self, Bdd};
use crate::check::Rng;
use ca_rule::{Gate, Netlist, Op, Signal};
use std::collections::HashMap;

/// What an order of the gates costs on a machine with some number of registers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pressure {
  /// the most values live at once
  pub peak: usize,
  /// values written to memory because no register was free
  pub spills: usize,
  /// reads that found their value in memory
  pub reloads: usize,
  /// the sum, over the gates, of the values live at each
  pub lifetime: usize,
}

const NONE: u32 = u32::MAX;

/// The values of a netlist (inputs first, then gates) and who reads them.
struct Dag {
  inputs: usize,
  gates: usize,
  /// the values a gate reads (`NONE` for a constant or no operand)
  ops: Vec<[u32; 2]>,
  /// the gates (by index) that read a value, each once
  users: Vec<Vec<u32>>,
  output: Vec<bool>,
  /// whether a value needs a register: a gate's, not an input's
  tracked: Vec<bool>,
}

impl Dag {
  fn new(nl: &Netlist) -> Dag {
    let (ni, ng) = (nl.inputs.len(), nl.gates.len());
    let value = |s: Signal| match s {
      Signal::Input(i) => i as u32,
      Signal::Gate(g) => ni as u32 + g,
      _ => NONE,
    };
    let mut users = vec![Vec::new(); ni + ng];
    let mut ops = Vec::with_capacity(ng);
    for (g, x) in nl.gates.iter().enumerate() {
      let a = value(x.a);
      let b = if x.op == Op::Not { NONE } else { value(x.b) };
      let b = if b == a { NONE } else { b };
      for v in [a, b] {
        if v != NONE {
          users[v as usize].push(g as u32);
        }
      }
      ops.push([a, b]);
    }
    let mut output = vec![false; ni + ng];
    for &o in &nl.outputs {
      let v = value(o);
      if v != NONE {
        output[v as usize] = true;
      }
    }
    let tracked = (0..ni + ng).map(|v| v >= ni).collect();
    Dag { inputs: ni, gates: ng, ops, users, output, tracked }
  }

  /// The first reader of `v` after position `t`: its position; `gates` for an output that no
  /// later gate reads (live to the end); `NONE` if nothing reads it any more.
  fn next_use(&self, v: u32, t: u32, pos: &[u32]) -> u32 {
    let mut next = NONE;
    for &u in &self.users[v as usize] {
      let p = pos[u as usize];
      if p > t && p < next {
        next = p;
      }
    }
    if next == NONE && self.output[v as usize] {
      next = self.gates as u32;
    }
    next
  }

  /// The cost of the order `ord` (`pos` its inverse) with `registers` registers.
  fn pressure(&self, ord: &[u32], pos: &[u32], registers: usize, scratch: &mut Scratch) -> Pressure {
    let n = self.gates;
    let nv = self.inputs + n;
    let s = scratch;
    s.delta.clear();
    s.delta.resize(n + 2, 0);
    s.place.clear();
    s.place.resize(nv, NONE);
    s.stored.clear();
    s.stored.resize(nv, false);
    s.regs.clear();
    let mut p = Pressure::default();
    // lifetimes: from the making (an input's first reader) to the last reader, or the end
    for v in 0..nv {
      if !self.tracked[v] || (self.users[v].is_empty() && !self.output[v]) {
        continue;
      }
      let mut last = 0u32;
      for &u in &self.users[v] {
        last = last.max(pos[u as usize]);
      }
      let start = pos[v - self.inputs];
      let end = if self.output[v] { n as u32 } else { last };
      if end > start {
        s.delta[start as usize] += 1;
        s.delta[end as usize] -= 1;
        p.lifetime += (end - start) as usize;
      }
    }
    let mut live = 0i32;
    for t in 0..=n {
      live += s.delta[t];
      p.peak = p.peak.max(live as usize);
    }
    // registers: the value whose next reader is furthest goes to memory
    for (t, &g) in ord.iter().enumerate() {
      let t = t as u32;
      let o = self.ops[g as usize];
      for (k, &v) in o.iter().enumerate() {
        if v == NONE || !self.tracked[v as usize] {
          continue;
        }
        if s.place[v as usize] == NONE {
          // it comes back from memory
          p.reloads += 1;
          let keep = if k == 1 { o[0] } else { NONE };
          s.take(self, v, t, keep, registers, pos, &mut p);
        }
      }
      for &v in &o {
        if v != NONE && s.place[v as usize] != NONE && self.next_use(v, t, pos) == NONE {
          s.drop(v);
        }
      }
      let r = (self.inputs + g as usize) as u32;
      if self.next_use(r, t, pos) != NONE {
        s.take(self, r, t, NONE, registers, pos, &mut p);
      }
    }
    p
  }
}

/// Working memory of [`Dag::pressure`], kept between calls.
#[derive(Default)]
struct Scratch {
  delta: Vec<i32>,
  /// a value's index in `regs`, or `NONE`
  place: Vec<u32>,
  stored: Vec<bool>,
  regs: Vec<u32>,
}

impl Scratch {
  fn drop(&mut self, v: u32) {
    let i = self.place[v as usize] as usize;
    self.place[v as usize] = NONE;
    let last = self.regs.pop().unwrap();
    if last != v {
      self.regs[i] = last;
      self.place[last as usize] = i as u32;
    }
  }

  /// Put `v` into a register at position `t`; `keep` stays where it is.
  #[allow(clippy::too_many_arguments)]
  fn take(&mut self, dag: &Dag, v: u32, t: u32, keep: u32, registers: usize, pos: &[u32], p: &mut Pressure) {
    if self.regs.len() >= registers.max(3) {
      let mut victim = NONE;
      let mut far = 0;
      for &x in &self.regs {
        if x == keep {
          continue;
        }
        // a value read by this gate itself is not here any more unless it lives on
        let next = dag.next_use(x, t.wrapping_sub(1), pos);
        if victim == NONE || next > far {
          victim = x;
          far = next;
        }
      }
      if !self.stored[victim as usize] {
        self.stored[victim as usize] = true;
        p.spills += 1;
      }
      self.drop(victim);
    }
    self.place[v as usize] = self.regs.len() as u32;
    self.regs.push(v);
  }
}

/// The cost of a netlist's order on a machine with `registers` registers.
pub fn pressure(nl: &Netlist, registers: usize) -> Pressure {
  let dag = Dag::new(nl);
  let ord: Vec<u32> = (0..dag.gates as u32).collect();
  dag.pressure(&ord, &ord, registers, &mut Scratch::default())
}

fn inverse(ord: &[u32]) -> Vec<u32> {
  let mut pos = vec![0u32; ord.len()];
  for (t, &g) in ord.iter().enumerate() {
    pos[g as usize] = t as u32;
  }
  pos
}

/// What the search minimises: the moves, and a little for every step a value is kept, so that
/// orders with the same moves differ and the search has a slope to follow.
fn cost(p: &Pressure, gates: usize) -> f64 {
  (p.spills + p.reloads) as f64 + p.lifetime as f64 / (4 * gates.max(1)) as f64
}

/// Depth first from the outputs, the operand that needs more registers first (Sethi and Ullman's
/// rule for trees, applied to a graph: a gate that is already there is not made again).
fn depth_first(nl: &Netlist, dag: &Dag) -> Vec<u32> {
  let n = dag.gates;
  let gate = |v: u32| (v != NONE && v as usize >= dag.inputs).then(|| v as usize - dag.inputs);
  let mut need = vec![1u32; n];
  for g in 0..n {
    let o = dag.ops[g];
    need[g] = match (gate(o[0]), gate(o[1])) {
      (Some(a), Some(b)) if need[a] == need[b] => need[a] + 1,
      (Some(a), Some(b)) => need[a].max(need[b]),
      (Some(a), None) | (None, Some(a)) => need[a],
      (None, None) => 1,
    };
  }
  let mut done = vec![false; n];
  let mut ord = Vec::with_capacity(n);
  let mut roots: Vec<usize> = nl.outputs.iter().filter_map(|&o| if let Signal::Gate(g) = o { Some(g as usize) } else { None }).collect();
  roots.extend(0..n);
  let mut stack: Vec<(usize, bool)> = Vec::new();
  for root in roots {
    stack.push((root, false));
    while let Some((g, expanded)) = stack.pop() {
      if done[g] {
        continue;
      }
      if expanded {
        done[g] = true;
        ord.push(g as u32);
        continue;
      }
      stack.push((g, true));
      let mut below: Vec<usize> = dag.ops[g].iter().filter_map(|&v| gate(v)).filter(|&x| !done[x]).collect();
      // the one pushed last is made first
      below.sort_by_key(|&x| need[x]);
      for x in below {
        stack.push((x, false));
      }
    }
  }
  ord
}

/// One gate at a time: among those whose operands are made, the one that ends the most values,
/// then the one that reads the newest value.
fn greedy(dag: &Dag) -> Vec<u32> {
  let n = dag.gates;
  let nv = dag.inputs + n;
  let mut left: Vec<u32> = (0..nv).map(|v| dag.users[v].len() as u32).collect();
  let mut made = vec![u32::MAX; nv];
  for m in made.iter_mut().take(dag.inputs) {
    *m = 0;
  }
  let mut waiting: Vec<u32> = (0..n).map(|g| dag.ops[g].iter().filter(|&&v| v != NONE && v as usize >= dag.inputs).count() as u32).collect();
  let mut ready: Vec<u32> = (0..n as u32).filter(|&g| waiting[g as usize] == 0).collect();
  let mut ord = Vec::with_capacity(n);
  while !ready.is_empty() {
    let mut best = 0;
    let mut best_key = (i32::MIN, 0u32, 0u32);
    for (i, &g) in ready.iter().enumerate() {
      let mut ends = 0i32;
      let mut newest = 0u32;
      for &v in &dag.ops[g as usize] {
        if v == NONE {
          continue;
        }
        let v = v as usize;
        if dag.tracked[v] && left[v] == 1 && !dag.output[v] {
          ends += 1;
        }
        newest = newest.max(made[v]);
      }
      let key = (ends, newest, u32::MAX - g);
      if key > best_key {
        best_key = key;
        best = i;
      }
    }
    let g = ready.swap_remove(best);
    let t = ord.len() as u32 + 1;
    ord.push(g);
    for &v in &dag.ops[g as usize] {
      if v != NONE {
        left[v as usize] -= 1;
      }
    }
    let r = dag.inputs + g as usize;
    made[r] = t;
    for &u in &dag.users[r] {
      waiting[u as usize] -= 1;
      if waiting[u as usize] == 0 {
        ready.push(u);
      }
    }
  }
  ord
}

/// From the outputs back, one gate at a time: among those whose readers are all placed, the one
/// that adds the fewest live values (its operands that were not live yet, less its own value),
/// then the one whose value became live last; `noise` breaks some ties at random. The order is
/// the reverse of the order of choice.
fn bottom_up(dag: &Dag, rng: &mut Rng, noise: bool) -> Vec<u32> {
  let n = dag.gates;
  let nv = dag.inputs + n;
  let mut waiting: Vec<u32> = (0..n).map(|g| dag.users[dag.inputs + g].len() as u32).collect();
  // when a value became live (in steps of the backward walk), u32::MAX if not yet
  let mut since = vec![u32::MAX; nv];
  for v in dag.inputs..nv {
    if dag.output[v] {
      since[v] = 0;
    }
  }
  let mut ready: Vec<u32> = (0..n as u32).filter(|&g| waiting[g as usize] == 0).collect();
  let mut rev = Vec::with_capacity(n);
  let mut step = 1u32;
  while !ready.is_empty() {
    let mut best = 0;
    let mut best_key = (i32::MAX, 0u32, 0u32);
    for (i, &g) in ready.iter().enumerate() {
      let mut add = 0i32;
      for &v in &dag.ops[g as usize] {
        if v != NONE && dag.tracked[v as usize] && since[v as usize] == u32::MAX {
          add += 1;
        }
      }
      let me = dag.inputs + g as usize;
      if since[me] != u32::MAX {
        add -= 1;
      }
      let recent = if since[me] == u32::MAX { 0 } else { since[me] + 1 };
      let tie = if noise { rng.below(4) as u32 } else { 0 };
      let key = (add, u32::MAX - recent, tie);
      if key < best_key {
        best_key = key;
        best = i;
      }
    }
    let g = ready.swap_remove(best);
    rev.push(g);
    for &v in &dag.ops[g as usize] {
      if v == NONE {
        continue;
      }
      if since[v as usize] == u32::MAX {
        since[v as usize] = step;
      }
      if v as usize >= dag.inputs {
        let x = v as usize - dag.inputs;
        waiting[x] -= 1;
        if waiting[x] == 0 {
          ready.push(x as u32);
        }
      }
    }
    step += 1;
  }
  rev.reverse();
  rev
}

/// The netlist with its gates in an order that needs few moves between registers and memory on a
/// machine with `registers` registers: the best of the order it has, a depth-first one and a
/// greedy one, improved by moving one gate at a time (`effort` moves tried per gate, some that
/// make things worse accepted at first and fewer as the search goes on; `seed` varies them). The
/// gates are the same and read the same values: only their order and their numbers change.
pub fn schedule(nl: &Netlist, registers: usize, effort: usize, seed: u64) -> Netlist {
  let dag = Dag::new(nl);
  let n = dag.gates;
  if n < 2 {
    return nl.clone();
  }
  let mut scratch = Scratch::default();
  let mut eval = |ord: &[u32], pos: &[u32]| cost(&dag.pressure(ord, pos, registers, &mut scratch), n);
  let mut ord: Vec<u32> = (0..n as u32).collect();
  let mut cur = eval(&ord, &ord);
  let mut rng = Rng(seed ^ 0x5c4e_d01e);
  let mut starts = vec![depth_first(nl, &dag), greedy(&dag), bottom_up(&dag, &mut rng, false)];
  for _ in 0..8 {
    starts.push(bottom_up(&dag, &mut rng, true));
  }
  for cand in starts {
    debug_assert_eq!(cand.len(), n);
    let c = eval(&cand, &inverse(&cand));
    if c < cur {
      cur = c;
      ord = cand;
    }
  }
  let mut pos = inverse(&ord);
  let mut best = (cur, ord.clone());
  let total = effort * n;
  let (hot, cold) = (1.0f64, 0.02f64);
  for i in 0..total {
    let g = rng.below(n);
    let p = pos[g] as usize;
    // between the last operand made and the first reader
    let mut lo = 0usize;
    for &v in &dag.ops[g] {
      if v != NONE && v as usize >= dag.inputs {
        lo = lo.max(pos[v as usize - dag.inputs] as usize + 1);
      }
    }
    let mut hi = n - 1;
    for &u in &dag.users[dag.inputs + g] {
      hi = hi.min(pos[u as usize] as usize - 1);
    }
    if rng.below(4) == 0 {
      // the gate with the gates only it reads, moved together to just before its first reader
      // (or, if nothing reads it, kept where it is with the cone gathered before it)
      let target = dag.users[dag.inputs + g].iter().map(|&u| pos[u as usize] as usize).min();
      let before = ord.clone();
      gather(&dag, &mut ord, &mut pos, g, target);
      let c = eval(&ord, &pos);
      let temp = hot * (cold / hot).powf(i as f64 / total as f64);
      if c <= cur || (rng.below(1 << 24) as f64 / (1 << 24) as f64) < ((cur - c) / temp).exp() {
        cur = c;
        if c < best.0 {
          best = (c, ord.clone());
        }
      } else {
        ord = before;
        pos = inverse(&ord);
      }
      continue;
    }
    if hi <= lo {
      continue;
    }
    let mut q = if rng.below(3) == 0 {
      // as late or as early as it may go
      if rng.below(2) == 0 { hi } else { lo }
    } else {
      lo + rng.below(hi + 1 - lo)
    };
    if q == p {
      continue;
    }
    if q > hi {
      q = hi;
    }
    let shift = |ord: &mut [u32], pos: &mut [u32], from: usize, to: usize| {
      if from < to {
        ord[from..=to].rotate_left(1);
      } else {
        ord[to..=from].rotate_right(1);
      }
      for t in from.min(to)..=from.max(to) {
        pos[ord[t] as usize] = t as u32;
      }
    };
    shift(&mut ord, &mut pos, p, q);
    let c = eval(&ord, &pos);
    let temp = hot * (cold / hot).powf(i as f64 / total as f64);
    let accept = c <= cur || (rng.below(1 << 24) as f64 / (1 << 24) as f64) < ((cur - c) / temp).exp();
    if accept {
      cur = c;
      if c < best.0 {
        best = (c, ord.clone());
      }
    } else {
      shift(&mut ord, &mut pos, q, p);
    }
  }
  reorder(nl, &best.1)
}

/// Move gate `g` and its cone (the gates whose every reader is in the cone) so that they stand in
/// their present order right before place `target` (a place in the present order), or right
/// before where `g` stands if there is no target.
fn gather(dag: &Dag, ord: &mut Vec<u32>, pos: &mut Vec<u32>, g: usize, target: Option<usize>) {
  let n = dag.gates;
  let mut inside = vec![false; n];
  inside[g] = true;
  // in reverse order of place: a gate's readers are decided before it
  let mut cand: Vec<usize> = vec![g];
  let mut members: Vec<usize> = Vec::new();
  while let Some(x) = cand.pop() {
    members.push(x);
    for &v in &dag.ops[x] {
      if v == NONE || (v as usize) < dag.inputs {
        continue;
      }
      let y = v as usize - dag.inputs;
      if inside[y] || dag.output[v as usize] {
        continue;
      }
      if dag.users[v as usize].iter().all(|&u| inside[u as usize]) {
        inside[y] = true;
        cand.push(y);
      }
    }
  }
  let at = target.unwrap_or(pos[g] as usize + 1);
  let mut cone: Vec<u32> = members.iter().map(|&x| x as u32).collect();
  cone.sort_by_key(|&x| pos[x as usize]);
  let mut out: Vec<u32> = Vec::with_capacity(n);
  for (t, &x) in ord.iter().enumerate() {
    if t == at {
      out.extend_from_slice(&cone);
    }
    if !inside[x as usize] {
      out.push(x);
    }
  }
  if at >= n {
    out.extend_from_slice(&cone);
  }
  *ord = out;
  for (t, &x) in ord.iter().enumerate() {
    pos[x as usize] = t as u32;
  }
}

/// The netlist with gate `ord[t]` at place `t`.
fn reorder(nl: &Netlist, ord: &[u32]) -> Netlist {
  let pos = inverse(ord);
  let map = |s: Signal| match s {
    Signal::Gate(g) => Signal::Gate(pos[g as usize]),
    other => other,
  };
  let gates: Vec<Gate> = ord
    .iter()
    .map(|&g| {
      let x = nl.gates[g as usize];
      Gate { op: x.op, a: map(x.a), b: map(x.b) }
    })
    .collect();
  Netlist { bits: nl.bits, inputs: nl.inputs.clone(), gates, outputs: nl.outputs.iter().map(|&o| map(o)).collect() }
}

/// How two netlists were found to compute the same function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Same {
  /// the decision diagrams of their outputs are the same
  Diagrams,
  /// the diagrams outgrew the store; the two are the same gates in another order
  Gates,
}

/// Whether two netlists over the same inputs compute the same outputs: by decision diagrams of
/// at most `bdd_nodes` nodes, which settles it either way; if those do not fit, by comparing the
/// gates themselves, which proves two orders of one network equal and says nothing of others.
pub fn same_function(a: &Netlist, b: &Netlist, bdd_nodes: usize) -> Result<Same, String> {
  if a.inputs != b.inputs || a.outputs.len() != b.outputs.len() {
    return Err("the netlists have other inputs or another number of outputs".to_string());
  }
  let ni = a.inputs.len();
  // the inputs as they are listed, and with the first cell's bits last
  let first = a.inputs.iter().take_while(|i| i.0 == a.inputs[0].0).count();
  for order in 0..2 {
    let level = |i: usize| if order == 0 { i } else { (i + ni - first) % ni };
    let mut d = Bdd::new(ni, bdd_nodes);
    let mut outs: Vec<Vec<bdd::Ref>> = Vec::new();
    for nl in [a, b] {
      let mut refs: Vec<bdd::Ref> = Vec::with_capacity(nl.gates.len());
      let get = |s: Signal, refs: &[bdd::Ref], d: &mut Bdd| match s {
        Signal::Zero => bdd::ZERO,
        Signal::One => bdd::ONE,
        Signal::Input(i) => d.var(level(i as usize)),
        Signal::Gate(g) => refs[g as usize],
      };
      for g in &nl.gates {
        let x = get(g.a, &refs, &mut d);
        let r = match g.op {
          Op::Not => x ^ 1,
          op => {
            let y = get(g.b, &refs, &mut d);
            match op {
              Op::And => d.and(x, y),
              Op::Or => d.or(x, y),
              _ => d.xor(x, y),
            }
          }
        };
        refs.push(r);
        if d.full {
          break;
        }
      }
      if d.full {
        break;
      }
      outs.push(nl.outputs.iter().map(|&o| get(o, &refs, &mut d)).collect());
    }
    if !d.full && outs.len() == 2 {
      return if outs[0] == outs[1] { Ok(Same::Diagrams) } else { Err("the netlists compute different functions".to_string()) };
    }
  }
  // the same gates: every gate as (operation, operands), numbered as it first appears
  let mut ids: HashMap<(Op, u32, u32), u32> = HashMap::new();
  let mut canon = |nl: &Netlist| -> Vec<u32> {
    let mut id: Vec<u32> = Vec::with_capacity(nl.gates.len());
    let of = |s: Signal, id: &[u32]| match s {
      Signal::Zero => 0,
      Signal::One => 1,
      Signal::Input(i) => 2 + i as u32,
      Signal::Gate(g) => id[g as usize],
    };
    for g in &nl.gates {
      let x = of(g.a, &id);
      let y = if g.op == Op::Not { 0 } else { of(g.b, &id) };
      let key = (g.op, x.min(y), x.max(y));
      let next = 2 + ni as u32 + ids.len() as u32;
      id.push(*ids.entry(key).or_insert(next));
    }
    nl.outputs.iter().map(|&o| of(o, &id)).collect()
  };
  if canon(a) == canon(b) {
    Ok(Same::Gates)
  } else {
    Err("the diagrams do not fit, and the netlists are not the same gates in another order".to_string())
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn random(rng: &mut Rng, inputs: usize, gates: usize, outputs: usize) -> Netlist {
    let cells = [ca_rule::Pos::C, ca_rule::Pos::N, ca_rule::Pos::E, ca_rule::Pos::S, ca_rule::Pos::W];
    let ins = Netlist::inputs_for(&cells, (inputs / 5) as u32);
    let mut g: Vec<Gate> = Vec::new();
    for i in 0..gates {
      let pick = |rng: &mut Rng| {
        // mostly recent values, so that the network is deep and wide in places
        let span = ins.len() + i;
        let k = if rng.below(3) == 0 { rng.below(span) } else { span - 1 - rng.below(span.min(12)) };
        if k < ins.len() {
          Signal::Input(k as u16)
        } else {
          Signal::Gate((k - ins.len()) as u32)
        }
      };
      let op = [Op::And, Op::Or, Op::Xor, Op::Not][rng.below(4)];
      let (a, b) = (pick(rng), pick(rng));
      g.push(Gate { op, a, b: if op == Op::Not { Signal::Zero } else { b } });
    }
    let outputs = (0..outputs).map(|k| Signal::Gate((gates - 1 - k * 7) as u32)).collect();
    Netlist { bits: (inputs / 5) as u32, inputs: ins, gates: g, outputs }
  }

  #[test]
  fn an_order_is_the_same_function_and_no_worse() {
    let mut rng = Rng(11);
    for round in 0..6 {
      let nl = random(&mut rng, 15, 150 + 40 * round, 3);
      for registers in [4, 8, 16] {
        let new = schedule(&nl, registers, 60, round as u64);
        assert_eq!(new.gates.len(), nl.gates.len());
        assert_eq!(same_function(&nl, &new, 1 << 20), Ok(Same::Diagrams));
        // with no room for diagrams the gates themselves are compared
        assert_eq!(same_function(&nl, &new, 16), Ok(Same::Gates));
        let (before, after) = (pressure(&nl, registers), pressure(&new, registers));
        assert!(after.spills + after.reloads <= before.spills + before.reloads, "{before:?} -> {after:?}");
        // every gate reads earlier gates only
        for (i, g) in new.gates.iter().enumerate() {
          for s in [g.a, g.b] {
            if let Signal::Gate(x) = s {
              assert!((x as usize) < i);
            }
          }
        }
      }
    }
  }

  #[test]
  fn a_changed_gate_is_found() {
    let mut rng = Rng(5);
    let nl = random(&mut rng, 15, 120, 3);
    let mut other = nl.clone();
    let last = other.gates.len() - 1;
    other.gates[last].op = if other.gates[last].op == Op::Xor { Op::And } else { Op::Xor };
    assert!(same_function(&nl, &other, 1 << 20).is_err());
    assert!(same_function(&nl, &other, 16).is_err());
  }

  #[test]
  fn a_chain_needs_one_register_and_a_fan_many() {
    // t0 = c0 & c1, t1 = t0 ^ c2, ...: one value live at a time
    let cells = [ca_rule::Pos::C];
    let ins = Netlist::inputs_for(&cells, 8);
    let mut gates = vec![Gate { op: Op::And, a: Signal::Input(0), b: Signal::Input(1) }];
    for i in 2..8u16 {
      gates.push(Gate { op: Op::Xor, a: Signal::Gate(gates.len() as u32 - 1), b: Signal::Input(i) });
    }
    let nl = Netlist { bits: 8, inputs: ins, outputs: vec![Signal::Gate(gates.len() as u32 - 1)], gates };
    let p = pressure(&nl, 16);
    assert_eq!((p.peak, p.spills, p.reloads), (1, 0, 0));
  }
}
