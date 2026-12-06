//! The palette (ui/spec.html, Palette and keys): a line to type in, and the commands that match
//! it, each with its key; or, for a command that needs a value, the value, with completion.

/// What the palette's line is for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mode {
  /// finding a command by name
  Commands,
  /// the value of `action`
  Value { action: String, ask: Ask },
}

/// The kinds of value a command asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ask {
  /// a count of generations
  Count,
  /// a power of two of generations (a frame's)
  Stride,
  /// a cell
  Cell,
  /// a rule
  Rule,
  /// a path to a pattern
  Path,
  /// a soup's side, rule and seed
  Soup,
  /// one of the recent patterns
  Recent,
  /// a level of light
  Nits,
  /// a strength of glow
  Glow,
  /// states of the rule
  States,
  /// a scale
  Scale,
}

impl Ask {
  pub fn prompt(self) -> &'static str {
    match self {
      Ask::Count => "generations: 65536, 2^16, 1e6, 272*16, 16 ticks",
      Ask::Stride => "generations a frame, a power of two: 4096, 2^12",
      Ask::Cell => "a cell: x,y (1024,-7, 2^40,0)",
      Ask::Rule => "a rule: B3/S23, a name, or a path to a .rule, .table or .tree file",
      Ask::Path => "a pattern: a path, completed from the disk (Ctrl+O again: Windows' dialog)",
      Ask::Soup => "side, rule, seed: 512, 512 B3/S23, 512 B3/S23 7",
      Ask::Recent => "a recent pattern, newest first",
      Ask::Nits => "nits: 600, 1000",
      Ask::Glow => "none, 1.5, 3.4 (the reference's)",
      Ask::States => "the states that glow: all, none, 1 3 5-7",
      Ask::Scale => "3 pixels a cell, 1.5 cells a pixel, 2^10.5",
    }
  }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Palette {
  pub mode: Mode,
  pub text: String,
  /// the row chosen among the matches
  pub selected: usize,
  /// the commands that apply to what is under the pointer, listed first (opened by the right
  /// button)
  pub first: Vec<String>,
}

impl Palette {
  pub fn commands() -> Palette {
    Palette { mode: Mode::Commands, text: String::new(), selected: 0, first: Vec::new() }
  }
  pub fn value(action: &str, ask: Ask, text: String) -> Palette {
    Palette { mode: Mode::Value { action: action.to_string(), ask }, text, selected: 0, first: Vec::new() }
  }
}

/// How well `query` matches `label`: `None` for not at all; lower is better. Words that begin
/// with the query's letters first, then the letters as a run anywhere, then in order with gaps.
pub fn score(query: &str, label: &str) -> Option<u32> {
  let q: Vec<char> = query.trim().to_lowercase().chars().filter(|c| !c.is_whitespace()).collect();
  if q.is_empty() {
    return Some(1000);
  }
  let l = label.to_lowercase();
  let qs: String = query.trim().to_lowercase();
  if l.starts_with(&qs) {
    return Some(0);
  }
  if l.split(|c: char| !c.is_alphanumeric()).any(|w| w.starts_with(&qs)) {
    return Some(10);
  }
  if l.contains(&qs) {
    return Some(20);
  }
  // initials: "rtg" for "Run to a generation"
  let initials: String = l.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).filter_map(|w| w.chars().next()).collect();
  if initials.starts_with(&q.iter().collect::<String>()) {
    return Some(30);
  }
  // in order, with gaps: the fewer gaps the better
  let lc: Vec<char> = l.chars().collect();
  let mut i = 0;
  let mut gaps = 0;
  let mut last: Option<usize> = None;
  for &c in &q {
    while i < lc.len() && lc[i] != c {
      i += 1;
    }
    if i == lc.len() {
      return None;
    }
    if let Some(p) = last {
      if i > p + 1 {
        gaps += 1;
      }
    }
    last = Some(i);
    i += 1;
  }
  Some(40 + gaps)
}

/// The longest prefix all of `items` share.
pub fn common_prefix(items: &[String]) -> String {
  let Some(first) = items.first() else { return String::new() };
  let mut n = first.len();
  for s in &items[1..] {
    n = n.min(first.chars().zip(s.chars()).take_while(|(a, b)| a.eq_ignore_ascii_case(b)).map(|(a, _)| a.len_utf8()).sum());
  }
  first[..n].to_string()
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_few_letters_find_a_command() {
    assert!(score("run to", "Run to a generation…").unwrap() < score("run to", "Back to the start").unwrap_or(999));
    assert_eq!(score("rtag", "Run to a generation…"), Some(30));
    assert!(score("zzz", "Play or pause").is_none());
    assert!(score("fit", "Fit the pattern").is_some());
  }
}
