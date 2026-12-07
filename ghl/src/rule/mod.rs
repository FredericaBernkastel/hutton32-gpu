//! Rules of Golly's HashLife family: a deterministic transition function of a radius-1
//! neighbourhood (von Neumann, Moore, hexagonal or one-dimensional) over at most 256 states.
//!
//! A rule is held in one of two forms for the CPU, and optionally as a gate network for the
//! bit-sliced engines:
//!
//! * a **table** of `2^(bits * cells)` bytes indexed by the neighbourhood, where `bits` is the
//!   number of bit-planes a state needs; this is the form of every rule whose table fits (Life-like
//!   rules: 512 bytes; Hutton32b: 32 MiB);
//! * a **rule tree** (Golly's `@TREE`) for rules whose table would not fit, a decision DAG walked
//!   neighbour by neighbour;
//! * a **network** of two-input gates over bit-planes, evaluating 32 or 64 cells per machine word:
//!   the adder tree of a Life-like rule, generated from its B and S sets, the embedded circuits of
//!   the four von Neumann-family rules, and the embedded networks of 33 further tables of Golly's
//!   rule files (`generated/tables/`). Rules without one run on the table or the tree.
//!
//! Index layout of a table: one field of `bits` bits per cell of the neighbourhood, in the order of
//! [`Neighbourhood::fields`] (field 0 least significant). For Hutton32 and Hutton32b this is
//! `w | s << 5 | e << 10 | n << 15 | c << 20`, the layout of the harness and of the GPU kernels.
//!
//! **B0 rules.** A Life-like rule in which an empty neighbourhood gives birth is run as Golly runs
//! it: with Smax (S8 on the Moore neighbourhood) as the complementary rule, the stored cells being the
//! complement of the true ones at every generation; without Smax as two rules alternated between
//! even and odd generations, the stored cells being the complement at odd generations. Neither
//! converted rule has B0, so the memo engines run them unchanged; [`Rule::inversion`] tells a front
//! end when to swap the colours of states 0 and 1, as Golly does.

mod bs;
pub(crate) mod hutton;
mod icons;
mod network;
mod table;
#[path = "generated/tables.rs"]
mod tables;
mod tree;
pub use hutton::{HUTTON32B_NETLIST, HUTTON32B_RULE, HUTTON32_COLORS, HUTTON32_NETLIST, HUTTON32_TABLE, JVN29_NETLIST, JVN29_TABLE, NOBILI32_NETLIST, NOBILI32_TABLE};
pub use network::{Kind as NetworkKind, Platforms};
pub(crate) use network::Use;

use std::{path::Path, sync::Arc};

pub use bs::parse_bs;
pub use icons::{IconSet, Icons, Shape as IconShape, ICON_SIZES};
pub use network::{Gate, Netlist, Network, Op as GateOp, Signal};
pub use tree::RuleTree;

use crate::{Error, Result};

/// The cells of a radius-1 neighbourhood and the neighbourhoods of Golly's HashLife family, shared
/// with the other crates of the workspace.
pub use ca_rule::{Neighbourhood, Pos};

/// What computes a generation of a rule on one platform.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Form {
  /// its gate network, on bit-planes: compiled (the GPU's kernels; on the CPU every embedded
  /// network), or interpreted gate by gate (the CPU, a network given at run time)
  Network { gates: usize },
  /// its lookup table (LUT): the neighbourhood's states are the index
  Lut,
  /// its rule tree, walked per cell (a rule whose LUT is too large)
  RuleTree,
}

/// One of the two platforms a rule runs on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Platform {
  Cpu,
  Gpu,
}

/// A form a caller chooses for one platform ([`crate::Config::cpu_form`], [`Rule::with_forms`]),
/// in place of the default the measurement set.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FormChoice {
  /// the rule's gate network ([`Rule::network`]): compiled where it is embedded, interpreted on
  /// the CPU where it was given at run time
  Network,
  /// the adder tree of a Life-like rule's B and S sets
  AdderTree,
  /// the LUT or the rule tree, as the engine picks by size
  Lookups,
  /// the rule's LUT, whatever its size
  Lut,
  /// the rule's tree (a rule loaded from a `@TREE`)
  RuleTree,
}

/// Who chose a platform's form ([`Forms`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SetBy {
  /// the default, from measurement on the rule's real patterns (research/tools/circuits_vs_lut.py)
  Measured,
  /// the default, not measured on real content (no network, a network given at run time, a rule
  /// without real patterns)
  Default,
  /// the caller ([`crate::Config::cpu_form`], `gpu_form`, `network_on`, [`Rule::with_forms`])
  Caller,
}

/// The forms a rule runs in on the CPU and on the GPU ([`Rule::forms`]), who chose each, and the
/// measurement behind each where there is one ("lost to lookups on the CPU by 3.1×").
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Forms {
  pub cpu: Form,
  pub gpu: Form,
  pub cpu_reason: Option<&'static str>,
  pub gpu_reason: Option<&'static str>,
  pub cpu_set_by: SetBy,
  pub gpu_set_by: SetBy,
}

/// The reason of a form [`Rule::with_forms`] (`Config::cpu_form`, `gpu_form`) chose.
pub(crate) const CHOSEN: &str = "set by the configuration (Config::cpu_form or gpu_form)";

/// The reason of a form [`Rule::with_network_on`] (and so `Config::network_on`) chose.
pub(crate) const CONFIGURED: &str = "set by the configuration (Config::network_on)";

/// The reason of a network given at run time for the CPU's lookups.
const INTERPRETED: &str = "a network given at run time: the CPU would interpret it, which lost to lookups on every rule table measured";

/// When the stored cells are the complement of the true ones (B0 rules, as in Golly).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Inversion {
  Never,
  /// B0 without Smax: two rules alternate and odd generations are stored inverted.
  OddGenerations,
  /// B0 with Smax: the complementary rule, stored inverted at every generation.
  Always,
}

/// Where a rule came from, for reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
  LifeLike,
  /// One of the two canonical tables of `research/rules`, built from the transition function.
  Canonical,
  Table,
  Tree,
  Custom,
}

struct Inner {
  name: String,
  nbhd: Neighbourhood,
  states: u32,
  bits: u32,
  table: Option<Vec<u8>>,
  tree: Option<RuleTree>,
  life_like: Option<(u16, u16)>,
  network: Option<Arc<Network>>,
  /// B0 without Smax: the rule of odd generations (this one is the rule of even generations)
  odd: Option<Rule>,
  inversion: Inversion,
  palette: Vec<[u8; 3]>,
  /// what the rule's file says about drawing its states (`@ICONS`, `@NAMES`)
  looks: Looks,
  /// the forms a caller chose on the CPU and on the GPU, with the reason to report
  forced: [Option<(Use, &'static str)>; 2],
  source: Source,
}

/// A rule file's icons and state names.
#[derive(Clone, Default)]
pub(crate) struct Looks {
  icons: Option<Arc<Icons>>,
  names: Option<Arc<[String]>>,
}

impl Looks {
  /// From the sections of a rule file, for a rule of `states` states coloured by `palette`.
  fn from_sections(sections: &[(String, String)], states: u32, palette: &[[u8; 3]]) -> Looks {
    let body = |name: &str| sections.iter().find(|s| s.0 == name).map(|s| s.1.as_str());
    Looks {
      icons: body("@ICONS").and_then(|b| icons::parse_icons(b, states, palette)).map(Arc::new),
      names: body("@NAMES").map(|b| icons::parse_names(b, states).into()),
    }
  }
}

/// A rule of Golly's HashLife family, cheap to clone.
#[derive(Clone)]
pub struct Rule(Arc<Inner>);

impl std::fmt::Debug for Rule {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Rule")
      .field("name", &self.0.name)
      .field("neighbourhood", &self.0.nbhd)
      .field("states", &self.0.states)
      .field("form", &if self.0.table.is_some() { "table" } else { "tree" })
      .field("network", &self.0.network.as_ref().map(|n| n.gates().len()))
      .finish()
  }
}

impl PartialEq for Rule {
  fn eq(&self, other: &Self) -> bool {
    Arc::ptr_eq(&self.0, &other.0)
      || (self.0.name == other.0.name && self.0.nbhd == other.0.nbhd && self.0.states == other.0.states && self.0.table == other.0.table)
  }
}

/// The largest table built: 2^28 bytes. Larger rules become rule trees.
pub const MAX_TABLE_BITS: u32 = 28;

/// Bit-planes needed for `states` states.
pub fn planes_for(states: u32) -> u32 {
  assert!((1..=256).contains(&states), "a rule has 1 to 256 states");
  let mut b = 1;
  while (1u32 << b) < states {
    b += 1;
  }
  b
}

impl Rule {
  // ---- construction ---------------------------------------------------------------------------

  /// A rule by name: `Life`, B/S notation (`B3/S23`, `b36s23`, `B2/S34H`, `B2/SV`, `23/3`), or one of
  /// the canonical rules `Hutton32`, `Hutton32b`, `Nobili32` and `JvN29`. Rule files are loaded with
  /// [`Rule::load`].
  pub fn named(name: &str) -> Result<Rule> {
    let t = name.trim();
    match t.to_ascii_lowercase().as_str() {
      "hutton32" => return Ok(hutton::rule(hutton::Variant::Hutton32)),
      "hutton32b" => return Ok(hutton::rule(hutton::Variant::Hutton32b)),
      "nobili32" => return Ok(hutton::nobili32()),
      "jvn29" => return Ok(hutton::jvn29()),
      _ => {}
    }
    if let Some((b, s, nbhd)) = parse_bs(t) {
      return Rule::life_like_named(t, b, s, nbhd);
    }
    Err(Error::Rule(format!("unknown rule {t:?}: not B/S notation and not a canonical rule; load rule files with Rule::load")))
  }

  /// A Life-like rule: bit k of `birth` / `survive` = born / survives with k live neighbours.
  pub fn life_like(birth: u16, survive: u16, nbhd: Neighbourhood) -> Result<Rule> {
    Rule::life_like_named(&bs::bs_name(birth, survive, nbhd), birth, survive, nbhd)
  }

  fn life_like_named(name: &str, birth: u16, survive: u16, nbhd: Neighbourhood) -> Result<Rule> {
    if nbhd == Neighbourhood::OneDimensional {
      return Err(Error::Rule("B/S notation is not defined on the one-dimensional neighbourhood".into()));
    }
    let max = nbhd.neighbours() as u16;
    let all = (1u16 << (max + 1)) - 1;
    if birth & !all != 0 || survive & !all != 0 {
      return Err(Error::Rule(format!("{name}: a neighbour count above {max}")));
    }
    let palette = vec![[48, 48, 48], [255, 255, 255]];
    if birth & 1 == 0 {
      return Ok(Rule::from_life_like(name, birth, survive, nbhd, Inversion::Never, None, palette));
    }
    // B0: Golly's emulation (liferules.cpp)
    let comp = |m: u16| -> u16 { (0..=max).filter(|&n| m >> (max - n) & 1 == 0).fold(0, |a, n| a | 1 << n) };
    let flip = |m: u16| -> u16 { (0..=max).filter(|&n| m >> (max - n) & 1 == 1).fold(0, |a, n| a | 1 << n) };
    if survive >> max & 1 == 1 {
      // h(c, n) = 1 - f(1 - c, N - n): born where N - n is no survival count, survives where N - n is no birth count
      let (b, s) = (comp(survive), comp(birth));
      Ok(Rule::from_life_like(name, b, s, nbhd, Inversion::Always, None, palette))
    } else {
      // even generations: g(c, n) = 1 - f(c, n); odd ones: g'(c, n) = f(1 - c, N - n)
      let (be, se) = (!birth & all, !survive & all);
      let (bo, so) = (flip(survive), flip(birth));
      let odd = Rule::from_life_like(&format!("{name} (odd generations)"), bo, so, nbhd, Inversion::OddGenerations, None, palette.clone());
      Ok(Rule::from_life_like(name, be, se, nbhd, Inversion::OddGenerations, Some(odd), palette))
    }
  }

  fn from_life_like(name: &str, birth: u16, survive: u16, nbhd: Neighbourhood, inversion: Inversion, odd: Option<Rule>, palette: Vec<[u8; 3]>) -> Rule {
    debug_assert!(birth & 1 == 0);
    let table = bs::life_like_table(birth, survive, nbhd);
    let network = match nbhd {
      Neighbourhood::Moore | Neighbourhood::Hexagonal | Neighbourhood::VonNeumann => Some(Arc::new(Network::life_like(birth, survive, nbhd))),
      Neighbourhood::OneDimensional => None,
    };
    let mut r = Rule(Arc::new(Inner {
      name: name.to_string(),
      nbhd,
      states: 2,
      bits: 1,
      table: Some(table),
      tree: None,
      life_like: Some((birth, survive)),
      network,
      odd,
      inversion,
      palette,
      looks: Looks::default(),
      forced: [None; 2],
      source: Source::LifeLike,
    }));
    // an embedded network of these B and S sets, where it outran the adder tree or the LUT
    if nbhd == Neighbourhood::Moore {
      if let Some(net) = hutton::life_network(birth, survive, &r) {
        Arc::get_mut(&mut r.0).expect("a new rule").network = Some(net);
      }
    }
    r
  }

  /// A rule from its table (`2^(bits * cells)` entries, index layout of [`Neighbourhood::fields`]).
  pub fn from_table(name: &str, nbhd: Neighbourhood, states: u32, table: Vec<u8>, palette: Option<Vec<[u8; 3]>>) -> Result<Rule> {
    let bits = planes_for(states);
    let want = 1usize << (bits as usize * nbhd.cells());
    if table.len() != want {
      return Err(Error::Rule(format!("{name}: table has {} entries, the neighbourhood needs {want}", table.len())));
    }
    if let Some(&bad) = table.iter().find(|&&v| v as u32 >= states) {
      return Err(Error::Rule(format!("{name}: table produces state {bad}, the rule has {states}")));
    }
    if table[0] != 0 {
      return Err(Error::Rule(format!("{name}: an empty neighbourhood gives birth (B0); HashLife cannot run table rules with B0")));
    }
    Ok(Rule(Arc::new(Inner {
      name: name.to_string(),
      nbhd,
      states,
      bits,
      table: Some(table),
      tree: None,
      life_like: None,
      network: None,
      odd: None,
      inversion: Inversion::Never,
      palette: palette.unwrap_or_else(|| default_palette(states)),
      looks: Looks::default(),
      forced: [None; 2],
      source: Source::Custom,
    })))
  }

  /// A rule from a rule tree (Golly's `@TREE`). Its table is built as well when it fits.
  pub fn from_tree(name: &str, tree: RuleTree, palette: Option<Vec<[u8; 3]>>) -> Result<Rule> {
    let nbhd = tree.neighbourhood();
    let states = tree.states();
    let bits = planes_for(states);
    let table = if bits as usize * nbhd.cells() <= MAX_TABLE_BITS as usize { Some(tree.to_table(nbhd, bits)) } else { None };
    let zero = match &table {
      Some(t) => t[0],
      None => tree.eval_fields(&vec![0u8; nbhd.cells()]),
    };
    if zero != 0 {
      return Err(Error::Rule(format!("{name}: an empty neighbourhood gives birth (B0); HashLife cannot run tree rules with B0")));
    }
    Ok(Rule(Arc::new(Inner {
      name: name.to_string(),
      nbhd,
      states,
      bits,
      table,
      tree: Some(tree),
      life_like: None,
      network: None,
      odd: None,
      inversion: Inversion::Never,
      palette: palette.unwrap_or_else(|| default_palette(states)),
      looks: Looks::default(),
      forced: [None; 2],
      source: Source::Tree,
    })))
  }

  /// The same rule with a gate network attached, for the bit-sliced engines. The network must
  /// compute the rule's table on every neighbourhood; [`Network::verify`] checks it exhaustively.
  pub fn with_network(&self, network: Network) -> Result<Rule> {
    if network.bits() != self.0.bits {
      return Err(Error::Rule(format!("network has {} bit-planes, the rule {}", network.bits(), self.0.bits)));
    }
    let mut inner = Inner {
      name: self.0.name.clone(),
      nbhd: self.0.nbhd,
      states: self.0.states,
      bits: self.0.bits,
      table: self.0.table.clone(),
      tree: self.0.tree.clone(),
      life_like: self.0.life_like,
      network: Some(Arc::new(network)),
      odd: self.0.odd.clone(),
      inversion: self.0.inversion,
      palette: self.0.palette.clone(),
      looks: self.0.looks.clone(),
      forced: self.0.forced,
      source: self.0.source.clone(),
    };
    inner.source = if inner.source == Source::Canonical { Source::Canonical } else { inner.source };
    Ok(Rule(Arc::new(inner)))
  }

  /// Load a Golly rule file: `.rule` (`@RULE` with `@TABLE` or `@TREE`, and `@COLORS`, `@ICONS`
  /// and `@NAMES`), a bare `.table` or `.tree` file. The rule is named after `@RULE`, or after the
  /// file.
  pub fn load(path: impl AsRef<Path>) -> Result<Rule> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    Rule::from_rule_text(&text, &stem, &ext)
  }

  /// Parse the text of a rule file. `name` is used when there is no `@RULE` line; `ext` is the
  /// file's extension (`rule`, `table` or `tree`) and decides how a file without sections is read.
  ///
  /// As Golly reads a `.rule` file: a section starts at a line beginning with `@` and an upper-case
  /// letter; of two sections with the same name the first is used, unknown ones are ignored; the
  /// rule is the first `@TABLE` or `@TREE` section, whichever comes first; the name is the rest of
  /// the `@RULE` line. `@COLORS` gives the palette, `@ICONS` the icons ([`Rule::icons`]) and
  /// `@NAMES` the names of the states ([`Rule::state_names`]).
  pub fn from_rule_text(text: &str, name: &str, ext: &str) -> Result<Rule> {
    let sections = split_sections(text, ext);
    let rule_name = sections.iter().find(|s| s.0 == "@RULE").map(|s| s.1.lines().next().unwrap_or("").trim().to_string());
    let name = rule_name.filter(|n| !n.is_empty()).unwrap_or_else(|| name.to_string());
    let colors = sections.iter().find(|s| s.0 == "@COLORS").map(|s| s.1.clone());
    let first = sections.iter().find(|s| s.0 == "@TABLE" || s.0 == "@TREE");
    if let Some((_, body)) = first.filter(|s| s.0 == "@TABLE") {
      let t = table::parse(body).map_err(|e| Error::Rule(format!("{name}: {e}")))?;
      let palette = colors.map(|c| apply_colors(&c, t.states));
      let mut r = table::build_rule(&name, &t, palette)?;
      // a copy of a canonical rule's file runs on that rule's circuit, the file of another table
      // whose network is embedded on that network
      let net = if r.0.network.is_some() {
        None
      } else {
        r.0.table.as_deref().and_then(|tb| hutton::embedded_network(r.0.nbhd, r.0.states, tb)).or_else(|| hutton::table_network(hutton::Keyed::Table, body, &r))
      };
      let inner = Arc::get_mut(&mut r.0).expect("a new rule");
      if let Some(net) = net {
        inner.network = Some(net);
      }
      inner.looks = Looks::from_sections(&sections, inner.states, &inner.palette);
      return Ok(r);
    }
    if let Some((_, body)) = first {
      let tree = RuleTree::parse(body).map_err(|e| Error::Rule(format!("{name}: {e}")))?;
      let palette = colors.map(|c| apply_colors(&c, tree.states()));
      let mut r = Rule::from_tree(&name, tree, palette)?;
      // the file of a tree whose network is embedded runs on that network
      let net = hutton::table_network(hutton::Keyed::Tree, body, &r);
      let inner = Arc::get_mut(&mut r.0).expect("a new rule");
      inner.network = net;
      inner.looks = Looks::from_sections(&sections, inner.states, &inner.palette);
      return Ok(r);
    }
    Err(Error::Rule(format!("{name}: no @TABLE or @TREE section")))
  }

  /// Load a Golly `@TABLE` rule file and compile its table into a gate network with
  /// `ruletable2netlist` (feature `compile`), so that the bit-sliced engines run it instead of the
  /// byte-LUT or rule-tree kernels. The compiler checks its result on every neighbourhood when the
  /// rule has at most 2^30 of them, and the network is checked against the rule's table here as
  /// well. `seconds` bounds the optimiser (0 skips it); 32-state rules take minutes.
  #[cfg(feature = "compile")]
  pub fn load_compiled(path: impl AsRef<Path>, seconds: f64) -> Result<Rule> {
    let path = path.as_ref();
    let rule = Rule::load(path)?;
    let text = std::fs::read_to_string(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let table = ca_rule::Table::parse(rule.name(), &text).map_err(|e| Error::Rule(format!("{}: {e}", path.display())))?;
    let opts = ruletable2netlist::Options { seconds, raw: seconds <= 0.0, ..Default::default() };
    let compiled = ruletable2netlist::compile(&table, &opts).map_err(|e| Error::Rule(format!("{}: {e}", rule.name())))?;
    let net = Network::from_netlist(compiled.netlist);
    if rule.table().is_some() {
      let bad = net.verify(&rule);
      if bad != 0 {
        return Err(Error::Rule(format!("{}: the compiled network differs from the table on {bad} neighbourhoods", rule.name())));
      }
    } else if !compiled.report.exhaustive {
      // exactness everywhere: a network tested on a sample only is not used
      return Err(Error::Rule(format!("{}: the compiled network was tested on a sample of the neighbourhoods, not proven on all of them", rule.name())));
    }
    rule.with_network(net)
  }

  // ---- accessors ------------------------------------------------------------------------------

  pub fn name(&self) -> &str {
    &self.0.name
  }
  pub fn neighbourhood(&self) -> Neighbourhood {
    self.0.nbhd
  }
  pub fn states(&self) -> u32 {
    self.0.states
  }
  /// Bit-planes per cell: `ceil(log2(states))`, at least 1.
  pub fn planes(&self) -> u32 {
    self.0.bits
  }
  /// The transition table, when the rule has one.
  pub fn table(&self) -> Option<&[u8]> {
    self.0.table.as_deref()
  }
  pub fn tree(&self) -> Option<&RuleTree> {
    self.0.tree.as_ref()
  }
  /// What computes a generation on the CPU and on the GPU: the network where it runs there
  /// ([`Network::platforms`]), the LUT or the rule tree elsewhere (on the CPU by the recursion's
  /// default threshold, a LUT of up to 2^16 entries; `Tuning::lookups` sets it otherwise per
  /// universe). A rule whose generations
  /// alternate runs on its network on the GPU wherever it has one.
  pub fn forms(&self) -> Forms {
    let net = self.network();
    let cpu = self.form_on(Platform::Cpu, |u| self.gates_of(u));
    let gpu = self.form_on(Platform::Gpu, |u| self.gates_of(u));
    // (a rule without a network: the measurement of the network it was not given, if any)
    let (mut cpu_reason, mut gpu_reason) = match net {
      Some(n) if n.reasons() != (None, None) => n.reasons(),
      _ => hutton::measured_reasons(self.name()),
    };
    if net.is_some_and(|n| n.kind() == NetworkKind::Other) && self.cpu_use() != Use::Network {
      cpu_reason = cpu_reason.or(Some(INTERPRETED));
    }
    // measured on real content, or the engine's default
    let measured = |r: Option<&str>| if r.is_some_and(|r| r != INTERPRETED && !r.starts_with("not decided")) { SetBy::Measured } else { SetBy::Default };
    let (mut cpu_set_by, mut gpu_set_by) = (measured(cpu_reason), measured(gpu_reason));
    if let Some((_, why)) = self.0.forced[0] {
      (cpu_set_by, cpu_reason) = (SetBy::Caller, Some(why));
    }
    if let Some((_, why)) = self.0.forced[1] {
      (gpu_set_by, gpu_reason) = (SetBy::Caller, Some(why));
    }
    Forms { cpu, gpu, cpu_reason, gpu_reason, cpu_set_by, gpu_set_by }
  }

  /// What the CPU runs this rule on: the caller's choice, else the default measured for its
  /// network, else its lookups.
  pub(crate) fn cpu_use(&self) -> Use {
    match (self.0.forced[0], self.network()) {
      (Some((u, _)), _) => u,
      (None, Some(n)) => n.uses()[0],
      (None, None) => Use::Lookups,
    }
  }

  /// The LUT the CPU looks this rule up in, `None` where it walks the tree: the caller's LUT or
  /// tree, else the LUT where it has at most `fits` entries or the rule has no tree.
  pub(crate) fn cpu_table(&self, fits: usize) -> Option<&[u8]> {
    match self.cpu_use() {
      Use::Lut => self.table(),
      Use::Tree if self.tree().is_some() => None,
      _ => self.table().filter(|t| t.len() <= fits || self.tree().is_none()),
    }
  }

  /// The LUT of the GPU's lookup kernel, `None` where it walks the tree: the LUT wherever there
  /// is one, unless the caller chose the tree.
  pub(crate) fn gpu_table(&self) -> Option<&[u8]> {
    match self.gpu_use() {
      Use::Tree if self.tree().is_some() => None,
      _ => self.table(),
    }
  }

  /// The form on platform `p`, as [`Rule::forms`] gives it, the gates of a network counted by
  /// `gates` (the scheduler's class of kernel asks no count: counting an adder tree builds it).
  pub(crate) fn form_on(&self, p: Platform, gates: impl Fn(Use) -> usize) -> Form {
    // the lookups of the recursion's floor (`cpu::cellwin`): a LUT that fits the cache, the tree past that
    let (u, lut) = match p {
      Platform::Cpu => (self.cpu_use(), self.cpu_table(1 << 16).is_some()),
      Platform::Gpu => (self.gpu_use(), self.gpu_table().is_some()),
    };
    match u {
      Use::Network | Use::Adder => Form::Network { gates: gates(u) },
      _ if lut => Form::Lut,
      _ => Form::RuleTree,
    }
  }

  /// The gates of the network `u` names: the rule's own, or its adder tree.
  fn gates_of(&self, u: Use) -> usize {
    match (u, self.life_like_masks()) {
      (Use::Adder, Some((b, s))) => Network::life_like(b, s, self.0.nbhd).gates().len(),
      _ => self.network().map_or(0, |n| n.gates().len()),
    }
  }

  /// What the GPU runs this rule on (a rule whose generations alternate: a network whatever the
  /// measurement says, the adder tree where its own network lost).
  pub(crate) fn gpu_use(&self) -> Use {
    let chosen = match (self.0.forced[1], self.network()) {
      (Some((u, _)), _) => u,
      (None, Some(n)) => n.uses()[1],
      (None, None) => Use::Lookups,
    };
    match chosen {
      Use::Lookups | Use::Lut | Use::Tree if self.network().is_some() && (self.alternates() || self.inversion() == Inversion::OddGenerations) => {
        if self.life_like_masks().is_some() {
          Use::Adder
        } else {
          Use::Network
        }
      }
      u => u,
    }
  }

  /// The network the GPU compiles into its kernels for this rule, if any: its own, or the adder
  /// tree of its B and S sets ([`Rule::gpu_use`]).
  pub(crate) fn gpu_network(&self) -> Option<std::borrow::Cow<'_, Network>> {
    match (self.gpu_use(), self.life_like_masks()) {
      (Use::Network, _) => self.network().map(std::borrow::Cow::Borrowed),
      (Use::Adder, Some((b, s))) => Some(std::borrow::Cow::Owned(Network::life_like(b, s, self.0.nbhd))),
      _ => None,
    }
  }

  /// The same rule with its network, and the network of its odd generations, on the platforms
  /// `on` and on the lookups elsewhere, whatever was measured (measurements; the universe's
  /// [`crate::Config::network_on`]). A rule without a network is returned as it is.
  pub fn with_network_on(&self, on: Platforms) -> Rule {
    if self.network().is_none() {
      return self.clone();
    }
    let of = |b: bool| Some((if b { Use::Network } else { Use::Lookups }, CONFIGURED));
    self.forced([of(on.cpu), of(on.gpu)])
  }

  /// The same rule with the forms the caller chose on the CPU and on the GPU (`None`: the default
  /// measured for it), both halves of a B0 rule.
  ///
  /// # Errors
  ///
  /// A form the rule does not have: a network for a rule without one, an adder tree for a rule
  /// that is not Life-like, a LUT for a rule too large for one, a tree for a rule from a table; a
  /// LUT or tree on the GPU for a rule whose generations alternate (its kernels tell them apart by
  /// networks only).
  pub fn with_forms(&self, cpu: Option<FormChoice>, gpu: Option<FormChoice>) -> Result<Rule> {
    let mut uses = [None; 2];
    for (i, c) in [cpu, gpu].into_iter().enumerate() {
      let Some(c) = c else { continue };
      let (u, ok) = match c {
        FormChoice::Network => (Use::Network, self.network().is_some()),
        FormChoice::AdderTree => (Use::Adder, self.life_like_masks().is_some()),
        FormChoice::Lookups => (Use::Lookups, true),
        FormChoice::Lut => (Use::Lut, self.table().is_some()),
        FormChoice::RuleTree => (Use::Tree, self.tree().is_some()),
      };
      if !ok {
        return Err(Error::Config(format!("{}: no {c:?} form", self.name())));
      }
      if i == 1 && self.alternates() && matches!(u, Use::Lut | Use::Tree) {
        return Err(Error::Config(format!("{}: its generations alternate, and the GPU's lookup kernels cannot tell them apart", self.name())));
      }
      uses[i] = Some((u, CHOSEN));
    }
    Ok(self.forced(uses))
  }

  /// The same rule, both halves of a B0 rule, with `forced` over the forms where it says so.
  fn forced(&self, forced: [Option<(Use, &'static str)>; 2]) -> Rule {
    let mut inner = Inner {
      name: self.0.name.clone(),
      nbhd: self.0.nbhd,
      states: self.0.states,
      bits: self.0.bits,
      table: self.0.table.clone(),
      tree: self.0.tree.clone(),
      life_like: self.0.life_like,
      network: self.0.network.clone(),
      odd: self.0.odd.as_ref().map(|o| o.forced(forced)),
      inversion: self.0.inversion,
      palette: self.0.palette.clone(),
      looks: self.0.looks.clone(),
      forced: self.0.forced,
      source: self.0.source.clone(),
    };
    for (slot, f) in inner.forced.iter_mut().zip(forced) {
      if f.is_some() {
        *slot = f;
      }
    }
    Rule(Arc::new(inner))
  }

  /// The same Life-like rule on its adder tree on both platforms, both halves of a B0 rule, its
  /// embedded network set aside (measurements). Any other rule is returned as it is.
  pub fn with_adder_tree(&self) -> Rule {
    let Some((b, s)) = self.life_like_masks() else { return self.clone() };
    let mut r = self.with_network(Network::life_like(b, s, self.0.nbhd)).expect("one plane");
    if let Some(odd) = &self.0.odd {
      Arc::get_mut(&mut r.0).expect("a new rule").odd = Some(odd.with_adder_tree());
    }
    r
  }

  /// The gate network of the rule, when it has one (Life-like rules, Hutton32b).
  pub fn network(&self) -> Option<&Network> {
    self.0.network.as_deref()
  }
  /// `(birth, survive)` masks of a Life-like rule, after the B0 conversion.
  pub fn life_like_masks(&self) -> Option<(u16, u16)> {
    self.0.life_like
  }
  pub fn palette(&self) -> &[[u8; 3]] {
    &self.0.palette
  }
  /// The icons of the rule's file (`@ICONS`), for cells drawn large: `None` when it gives none.
  /// Hutton32 and Hutton32b by name have the icons of `Hutton32b.rule`.
  pub fn icons(&self) -> Option<&Icons> {
    self.0.looks.icons.as_deref()
  }
  /// The names of the rule's states (`@NAMES`), one per state, `""` for a state the file does not
  /// name; `None` when the file has no names.
  pub fn state_names(&self) -> Option<&[String]> {
    self.0.looks.names.as_deref()
  }
  pub fn inversion(&self) -> Inversion {
    self.0.inversion
  }
  /// Whether the stored cells at generation `g` are the complement of the true ones.
  pub fn inverted_at(&self, g: u64) -> bool {
    match self.0.inversion {
      Inversion::Never => false,
      Inversion::Always => true,
      Inversion::OddGenerations => g % 2 == 1,
    }
  }
  /// The rule that steps generation `g` to `g + 1`: the odd-generation rule of an alternating B0
  /// rule at odd `g`, this rule otherwise.
  pub fn for_generation(&self, g: u64) -> &Rule {
    match &self.0.odd {
      Some(o) if g % 2 == 1 => o,
      _ => self,
    }
  }
  /// Two rules alternate: memoized steps must start at even generations.
  pub fn alternates(&self) -> bool {
    self.0.odd.is_some()
  }
  pub fn source(&self) -> &Source {
    &self.0.source
  }

  /// Index of a neighbourhood in the table: `cells[i]` is the state of [`Neighbourhood::fields`]`[i]`.
  #[inline]
  pub fn index(&self, cells: &[u8]) -> usize {
    let b = self.0.bits;
    let mut i = 0usize;
    for (f, &c) in cells.iter().enumerate() {
      i |= (c as usize) << (b as usize * f);
    }
    i
  }

  /// The next state of a cell: `cells[i]` is the state of [`Neighbourhood::fields`]`[i]`.
  #[inline]
  pub fn next(&self, cells: &[u8]) -> u8 {
    match &self.0.table {
      Some(t) => t[self.index(cells)],
      None => self.0.tree.as_ref().unwrap().eval_fields(cells),
    }
  }
}

/// Golly's default colours for a rule without `@COLORS`: state 0 black, the others a gradient from
/// red to yellow.
pub fn default_palette(states: u32) -> Vec<[u8; 3]> {
  let mut p = vec![[0, 0, 0]];
  let n = states.saturating_sub(1).max(1);
  for i in 0..states.saturating_sub(1) {
    let t = if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 };
    p.push([255, (255.0 * t).round() as u8, 0]);
  }
  p
}

/// A rule's colours: Golly's defaults ([`default_palette`]) changed by the lines of a `@COLORS`
/// section, in order. A line whose first four numbers are `state r g b` sets one state (states the
/// rule does not have are ignored); a line of six numbers `r1 g1 b1 r2 g2 b2` sets every live state
/// to a gradient from the first colour to the second. Text after the numbers, blank lines and lines
/// starting with `#` are ignored.
fn apply_colors(body: &str, states: u32) -> Vec<[u8; 3]> {
  let mut p = default_palette(states);
  let n = states as usize;
  for line in body.lines() {
    let line = line.trim();
    if line.starts_with('#') {
      continue;
    }
    // the numbers at the start of the line
    let v: Vec<u32> = line.split_whitespace().map_while(|t| t.parse().ok()).collect();
    let rgb = |r: u32, g: u32, b: u32| [r.min(255) as u8, g.min(255) as u8, b.min(255) as u8];
    if v.len() >= 6 {
      // Golly's gradient: the first live state the first colour, the last the second, the
      // states between them evenly spaced and rounded
      let (a, z) = (rgb(v[0], v[1], v[2]), rgb(v[3], v[4], v[5]));
      let max = n.saturating_sub(1);
      for st in 1..=max {
        p[st] = if max <= 1 || st == 1 {
          a
        } else if st == max {
          z
        } else {
          let k = (st - 1) as f64 / (max - 1) as f64;
          let mix = |x: u8, y: u8| (x as f64 + (y as f64 - x as f64) * k + 0.5).floor() as u8;
          [mix(a[0], z[0]), mix(a[1], z[1]), mix(a[2], z[2])]
        };
      }
    } else if v.len() >= 4 {
      if (v[0] as usize) < n {
        p[v[0] as usize] = rgb(v[1], v[2], v[3]);
      }
    }
  }
  p
}

/// Whether a line of a `.rule` file starts a section: `@` and an upper-case letter at its start.
fn is_section(line: &str) -> bool {
  let b = line.as_bytes();
  b.len() >= 2 && b[0] == b'@' && b[1].is_ascii_uppercase()
}

/// `(section name, body)` pairs of a rule file; a section's body starts with the rest of its `@`
/// line. A file without sections is one `@TABLE` (`.table`) or `@TREE` (`.tree`) section.
fn split_sections(text: &str, ext: &str) -> Vec<(String, String)> {
  let has_sections = text.lines().any(is_section);
  if !has_sections {
    let name = if ext == "tree" || text.contains("num_neighbors") { "@TREE" } else { "@TABLE" };
    return vec![(name.to_string(), text.to_string())];
  }
  let mut out: Vec<(String, String)> = Vec::new();
  for line in text.lines() {
    if is_section(line) {
      let mut parts = line.splitn(2, char::is_whitespace);
      let head = parts.next().unwrap().to_string();
      let rest = parts.next().unwrap_or("").to_string();
      out.push((head, format!("{rest}\n")));
    } else if let Some(last) = out.last_mut() {
      last.1.push_str(line);
      last.1.push('\n');
    }
  }
  out
}

/// Rules with embedded networks whose files are in the repository (research/rules/golly-3.2), and
/// Life-like rules whose embedded networks are run on both platforms: samples for the engines'
/// tests of compiled networks (Moore; three planes, two and one).
#[cfg(test)]
pub(crate) fn embedded_samples() -> Vec<Rule> {
  let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../research/rules/golly-3.2");
  ["LifeHistory", "WireWorldMarked", "MRM"]
    .iter()
    .map(|n| {
      let r = Rule::load(dir.join(format!("{n}.rule"))).unwrap_or_else(|e| panic!("{n}: {e}"));
      assert!(matches!(r.network().map(|n| n.kind()), Some(NetworkKind::Embedded(_))), "{n}: an embedded network");
      r
    })
    // and Life-like rules with embedded networks, run on them (a B0 rule: both halves)
    .chain(["B3/S23", "B03/S23", "B1357/S1357"].iter().map(|n| Rule::named(n).unwrap().with_network_on(Platforms::BOTH)).filter(|r| matches!(r.network().map(|n| n.kind()), Some(NetworkKind::Embedded(_)))))
    .collect()
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn life_table_and_network_agree() {
    let r = Rule::named("B3/S23").unwrap();
    assert_eq!(r.states(), 2);
    assert_eq!(r.planes(), 1);
    let net = r.network().unwrap();
    assert_eq!(net.verify(&r), 0);
  }

  /// The canonical rules: the hash that recognises each table, the circuit of each on every
  /// neighbourhood, and a copy of each file loaded as a rule file.
  #[test]
  fn canonical_circuits_and_hashes() {
    let rules = [
      (Rule::named("Hutton32").unwrap(), hutton::HUTTON32_HASH, NetworkKind::Hutton32, HUTTON32_TABLE, "table"),
      (Rule::named("Hutton32b").unwrap(), hutton::HUTTON32B_HASH, NetworkKind::Hutton32b, HUTTON32B_RULE, "rule"),
      (Rule::named("Nobili32").unwrap(), hutton::NOBILI32_HASH, NetworkKind::Nobili32, NOBILI32_TABLE, "table"),
      (Rule::named("JvN29").unwrap(), hutton::JVN29_HASH, NetworkKind::JvN29, JVN29_TABLE, "table"),
    ];
    for (r, hash, kind, file, ext) in rules {
      let got = hutton::table_hash(r.table().unwrap());
      assert_eq!(got, hash, "{}: table_hash is {got:#018x}", r.name());
      let net = r.network().unwrap();
      assert_eq!(net.kind(), kind);
      assert_eq!(net.verify(&r), 0, "{}: the circuit differs from the table", r.name());
      let loaded = Rule::from_rule_text(file, "copy", ext).unwrap();
      assert_eq!(loaded.table(), r.table(), "{}", r.name());
      assert_eq!(loaded.network().map(|n| n.kind()), Some(kind), "{}: a copy of the file gets the circuit", r.name());
    }
  }

  /// How many neighbourhoods of valid states the compiled network `c` computes otherwise than
  /// `rule`: all of them when there are at most `most`, otherwise `most` random ones (a seeded
  /// generator); the number checked comes second.
  fn compiled_differs(c: &crate::cpu::simd::Compiled, rule: &Rule, most: u64) -> (u64, u64) {
    let fields = rule.neighbourhood().fields();
    let (states, planes) = (rule.states() as u64, rule.planes() as usize);
    let all = (0..fields.len()).try_fold(1u64, |n, _| n.checked_mul(states)).filter(|&n| n <= most);
    let n = all.unwrap_or(most);
    let index: Vec<usize> = fields.iter().map(|&p| crate::cpu::leaf::pos_index(p)).collect();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut o = [0u64; 8];
    let mut lanes = vec![vec![0u8; fields.len()]; 64];
    let (mut bad, mut i) = (0u64, 0u64);
    while i < n {
      let m = (n - i).min(64) as usize;
      let mut nb = [[0u64; 9]; 8];
      for (lane, cells) in lanes.iter_mut().enumerate().take(m) {
        let mut v = i + lane as u64;
        for (f, cell) in cells.iter_mut().enumerate() {
          *cell = if all.is_some() {
            let d = v % states;
            v /= states;
            d as u8
          } else {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % states) as u8
          };
          for (k, plane) in nb.iter_mut().enumerate().take(planes) {
            plane[index[f]] |= ((*cell as u64 >> k) & 1) << lane;
          }
        }
      }
      (c.u64)(&nb, &mut o);
      for (lane, cells) in lanes.iter().enumerate().take(m) {
        let got = (0..planes).fold(0u8, |v, k| v | (((o[k] >> lane) & 1) as u8) << k);
        bad += (got != rule.next(cells)) as u64;
      }
      i += m as u64;
    }
    (bad, n)
  }

  /// The embedded networks of other tables and trees: every rule file found (research/rules,
  /// Golly's Rules folder beside `$BGOLLY` or its default install) gets its network, keyed by its
  /// first `@TABLE` or `@TREE` section, on the platforms measured for it; the network equals the rule
  /// on 2^16 random neighbourhoods, and its compiled code on every neighbourhood of valid states
  /// where there are at most 2^26 of them (MarBlocks-7-rep's 4.0e7 among them) and on 2^26 random
  /// ones otherwise. A file whose table differs in a transition gets none, one that differs in
  /// comments and spacing gets it.
  #[test]
  fn table_circuits() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let golly = std::env::var("BGOLLY").map(|b| Path::new(&b).parent().unwrap().to_path_buf()).unwrap_or_else(|_| Path::new(r"C:\Program Files\golly-5.1-win-64bit").to_path_buf());
    let dirs = [root.join("research/rules"), root.join("research/rules/golly-3.2"), golly.join("Rules")];
    let compiled = &crate::cpu::simd::tables::TABLES;
    assert_eq!(compiled.len(), tables::TABLE_CIRCUITS.len());
    let mut found = 0;
    for (i, e) in tables::TABLE_CIRCUITS.iter().enumerate() {
      let name = e.name;
      assert_eq!(compiled[i].name, name, "the compiled networks in the index's order");
      if e.keyed == hutton::Keyed::Life {
        // a Life-like rule of these B and S sets gets it, and the compiled code equals its LUT on
        // all 512 neighbourhoods
        let (birth, survive) = (e.key as u16, (e.key >> 16) as u16);
        let r = Rule::life_like(birth, survive, Neighbourhood::Moore).unwrap();
        assert_eq!(r.name(), name);
        let net = r.network().unwrap_or_else(|| panic!("{name}: no network attached"));
        assert_eq!((net.kind(), net.uses()), (NetworkKind::Embedded(i as u16), [e.cpu, e.gpu]), "{name}");
        assert_eq!(net.verify(&r), 0, "{name}: the network differs from the LUT");
        assert_eq!(compiled_differs(&compiled[i], &r, 1 << 26), (0, 512), "{name}: the compiled network differs from the LUT");
        // and not on the hexagonal neighbourhood
        assert!(Rule::life_like(birth & 0x7e, survive & 0x7f, Neighbourhood::Hexagonal).unwrap().network().is_some_and(|n| matches!(n.kind(), NetworkKind::LifeLike(..))));
        found += 1;
        continue;
      }
      let Some(path) = dirs.iter().map(|d| d.join(format!("{name}.rule"))).find(|p| p.exists()) else {
        eprintln!("{name}: no rule file here, not checked");
        continue;
      };
      found += 1;
      let file = std::fs::read_to_string(&path).unwrap();
      let r = Rule::from_rule_text(&file, name, "rule").unwrap();
      let net = r.network().unwrap_or_else(|| panic!("{name}: no network attached"));
      let want = Network::parse(e.netlist).unwrap();
      assert_eq!((net.kind(), net.gates().len()), (NetworkKind::Embedded(i as u16), want.gates().len()), "{name}");
      assert_eq!(net.uses(), [e.cpu, e.gpu], "{name}");
      assert!(hutton::agrees(net, &r, 1024), "{name}: the network differs from the rule");
      let (bad, n) = compiled_differs(&compiled[i], &r, 1 << 26);
      assert_eq!(bad, 0, "{name}: the compiled network differs from the rule on {bad} of {n} neighbourhoods");
      eprintln!("{name}: compiled network checked on {n} neighbourhoods");
      // the same section spaced and commented otherwise: the same key
      let sections = split_sections(&file, "rule");
      let section = match e.keyed {
        hutton::Keyed::Table => "@TABLE",
        hutton::Keyed::Tree => "@TREE",
        hutton::Keyed::Life => unreachable!("checked above"),
      };
      let first = sections.iter().find(|s| s.0 == "@TABLE" || s.0 == "@TREE").unwrap();
      assert_eq!(first.0, section, "{name}: keyed by the section Golly runs");
      let body = &first.1;
      assert_eq!(hutton::table_key(body), e.key, "{name}");
      let respaced: String = body.lines().map(|l| format!("  {}   # a comment\n\n", l.replace(',', ",  "))).collect();
      assert_eq!(hutton::table_key(&respaced), hutton::table_key(&body.lines().map(|l| format!("{}\n", l.replace(',', ", "))).collect::<String>()));
    }
    // a table changed in one transition finds no network
    let wire = "@RULE W\n@TABLE\nn_states:4\nneighborhood:Moore\nsymmetries:rotate8\nvar a={0,1,2,3}\n1,a,a,a,a,a,a,a,a,2\n";
    assert!(Rule::from_rule_text(wire, "W", "rule").unwrap().network().is_none());
    eprintln!("{found} of {} embedded table networks checked", tables::TABLE_CIRCUITS.len());
  }

  /// The `.rule` format as Golly reads it: the first of a `@TABLE` and a `@TREE` section, a section
  /// only at a line's start, the name from the `@RULE` line, `@COLORS` lines and gradients.
  #[test]
  fn rule_file_sections_and_colors() {
    let table = "n_states:3\nneighborhood:vonNeumann\nsymmetries:none\n0,1,0,0,0,2\n";
    let tree = "num_states=3\nnum_neighbors=4\nnum_nodes=5\n1 0 1 2\n2 0 0 0\n3 1 1 1\n4 2 2 2\n5 3 3 3\n";
    // the tree (which changes nothing) comes first, or the table
    let r = Rule::from_rule_text(&format!("@RULE T\n@TREE\n{tree}@TABLE\n{table}"), "f", "rule").unwrap();
    assert!(r.tree().is_some());
    let r = Rule::from_rule_text(&format!("@RULE T\n@TABLE\n{table}@TREE\n{tree}"), "f", "rule").unwrap();
    assert!(r.tree().is_none());
    // an indented @ line and a lower-case one are text of the section they are in
    let r = Rule::from_rule_text(&format!("@RULE Doc\nA rule.\n  @TABLE in the text\n@table too\n@TABLE\n{table}"), "f", "rule").unwrap();
    assert_eq!(r.name(), "Doc");
    // no name on the @RULE line: the file's
    let r = Rule::from_rule_text(&format!("@RULE\nA description.\n@TABLE\n{table}"), "file", "rule").unwrap();
    assert_eq!(r.name(), "file");
    // colours: a state, text after the numbers, an explicit black, state 0, then a gradient that
    // a later line overrides
    let colors = "@COLORS\n# comment\n0 48 48 48 dark gray\n2 0 0 0 black 7\n";
    let r = Rule::from_rule_text(&format!("@RULE C\n@TABLE\n{table}{colors}"), "f", "rule").unwrap();
    assert_eq!(r.palette(), &[[48, 48, 48], default_palette(3)[1], [0, 0, 0]]);
    let five = "n_states:5\nneighborhood:vonNeumann\nsymmetries:none\n0,1,0,0,0,2\n";
    let r = Rule::from_rule_text(&format!("@RULE G\n@TABLE\n{five}@COLORS\n255 0 0  0 0 255 red to blue\n3 1 2 3\n"), "f", "rule").unwrap();
    assert_eq!(r.palette(), &[[0, 0, 0], [255, 0, 0], [170, 0, 85], [1, 2, 3], [0, 0, 255]]);
  }

  /// Hutton32b's icons: three sizes in grey, one per live state, the same by name as from its file,
  /// and WireWorld's names as Golly's documentation gives them.
  #[test]
  fn icons_and_names() {
    let file = Rule::from_rule_text(HUTTON32B_RULE, "f", "rule").unwrap();
    let ic = file.icons().expect("Hutton32b.rule has icons");
    assert!(!ic.multicolour() && ic.shape().is_none());
    assert_eq!(ic.sets().map(IconSet::size).collect::<Vec<_>>(), ICON_SIZES);
    for s in ic.sets() {
      assert!(s.icon(31).is_some() && s.icon(32).is_none() && s.icon(0).is_none());
      // a grey level covers state 0 with the state's colour
      let icon = s.icon(9).unwrap();
      assert!(icon.iter().all(|p| p[3] == 0 || p[..3] == file.palette()[9]));
      assert!(icon.iter().any(|p| p[3] == 255) && icon.iter().any(|p| p[3] == 0));
    }
    assert!(file.state_names().is_none());
    for named in [Rule::named("Hutton32b").unwrap(), Rule::named("Hutton32").unwrap()] {
      assert_eq!(named.icons(), Some(ic));
    }
    assert!(Rule::named("Life").unwrap().icons().is_none());
    let table = "n_states:4
neighborhood:Moore
symmetries:rotate8
var a={0,1,2,3}
1,a,a,a,a,a,a,a,a,2
";
    let ww = Rule::from_rule_text(&format!("@RULE W
@TABLE
{table}@NAMES

0 empty
1 electron head
2 electron tail
3 copper wire
@ICONS
circles
"), "f", "rule").unwrap();
    assert_eq!(ww.state_names().unwrap(), ["empty", "electron head", "electron tail", "copper wire"]);
    assert_eq!(ww.icons().and_then(Icons::shape), Some(IconShape::Circles));
  }

  #[test]
  fn b0_conversions() {
    // B0 with S8: complementary rule, stored inverted always
    let r = Rule::named("B03/S238").unwrap();
    assert_eq!(r.inversion(), Inversion::Always);
    assert_eq!(r.life_like_masks().unwrap().0 & 1, 0);
    // B0 without S8: two alternating rules, neither with B0
    let r = Rule::named("B03/S23").unwrap();
    assert!(r.alternates());
    assert_eq!(r.life_like_masks().unwrap().0 & 1, 0);
    assert_eq!(r.for_generation(1).life_like_masks().unwrap().0 & 1, 0);
  }

  #[test]
  fn parse_sections() {
    let text = "@RULE Test\n@TABLE\nn_states:2\nneighborhood:Moore\nsymmetries:permute\n0,1,1,1,0,0,0,0,0,1\n1,1,1,0,0,0,0,0,0,1\n1,1,1,1,0,0,0,0,0,1\n1,0,0,0,0,0,0,0,0,0\n";
    let r = Rule::from_rule_text(text, "x", "rule").unwrap();
    assert_eq!(r.name(), "Test");
    // a dead cell with exactly three live neighbours anywhere is born
    let mut cells = vec![0u8; 9];
    for f in [0usize, 5, 8] {
      cells[f] = 1;
    }
    assert_eq!(r.next(&cells), 1);
  }
}
