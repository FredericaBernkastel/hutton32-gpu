//! Every refusal the program can make: one value of one type, with what was asked, what stopped
//! it and what can be done next (ui/spec.html, What every surface shares, Refusals). Nothing has
//! changed when one is made; it stays in the message row until it is dismissed or replaced.

/// A refusal, by what refused it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
  /// a pattern without a tick asked to step by one
  NoTick,
  /// a value typed in the palette that the command cannot take
  Value { asked: String, why: String },
  /// a file that could not be read at all
  Unreadable { file: String, why: String },
  /// a file read, and wrong at a line
  AtLine { file: String, line: usize, what: String },
  /// a rule nothing answers to
  UnknownRule { file: Option<String>, rule: String, looked: Vec<String> },
  /// a file of no kind the program reads
  NotAPattern { file: String },
  /// cells in states the rule asked for does not have
  States { rule: String, has: u32, needs: u32 },
  /// an action whose surface is not built in this release of the program
  Later { action: String, waits: String },
  /// run to a generation before the start
  BeforeOrigin { asked: u64, origin: u64 },
  /// a universe with no live cell asked to be fitted or found
  Empty { asked: String },
  /// a recent file that has gone from the disk
  Gone { file: String },
  /// a panel command with no panel in the focus
  NoPanel { asked: String },
  /// no panel snapped at the side an arrow named
  NoNeighbour { side: String },
  /// a kept view that was never kept
  NoView { slot: u8 },
  /// a command that needs something not there yet (a GPU, a pattern on disk)
  Unavailable { asked: String, why: String, next: String },
}

impl Refusal {
  /// What was asked.
  pub fn asked(&self) -> String {
    match self {
      Refusal::NoTick => "Not stepped by a tick".into(),
      Refusal::Value { asked, .. } => format!("Not run: {asked}"),
      Refusal::Unreadable { file, .. } | Refusal::AtLine { file, .. } | Refusal::NotAPattern { file } => format!("Not opened: {file}"),
      Refusal::UnknownRule { file: Some(f), .. } => format!("Not opened: {f}"),
      Refusal::UnknownRule { file: None, rule, .. } => format!("Rule not changed to {rule}"),
      Refusal::States { rule, .. } => format!("Rule not changed to {rule}"),
      Refusal::Later { action, .. } => action.clone(),
      Refusal::BeforeOrigin { asked, .. } => format!("Not run to generation {}", super::values::group(*asked)),
      Refusal::Empty { asked } => asked.clone(),
      Refusal::Gone { file } => format!("Not opened: {file}"),
      Refusal::NoPanel { asked } => asked.clone(),
      Refusal::NoNeighbour { .. } => "Not linked".into(),
      Refusal::NoView { slot } => format!("Not back to view {slot}"),
      Refusal::Unavailable { asked, .. } => asked.clone(),
    }
  }

  /// What stopped it.
  pub fn stopped(&self) -> String {
    match self {
      Refusal::NoTick => "the pattern has no tick".into(),
      Refusal::Value { why, .. } => why.clone(),
      Refusal::Unreadable { why, .. } => why.clone(),
      Refusal::AtLine { line, what, .. } => format!("line {line}: {what}"),
      Refusal::UnknownRule { file: Some(_), rule, looked } => format!("it names the rule {rule}; no file of that name beside it{}", folders(looked)),
      Refusal::UnknownRule { file: None, rule, looked } => format!("no rule is named {rule}, and no file of that name{}", folders(looked)),
      Refusal::NotAPattern { .. } => "it is neither a pattern (RLE, macrocell, gzipped or not) nor a rule (.rule, .table, .tree)".into(),
      Refusal::States { rule, has, needs } => format!("the cells use {needs} states, and {rule} has {has}"),
      Refusal::Later { waits, .. } => format!("this program does not do it yet: it comes with {waits}"),
      Refusal::BeforeOrigin { origin, .. } => format!("the run starts at generation {}", super::values::group(*origin)),
      Refusal::Empty { .. } => "the universe has no live cell".into(),
      Refusal::Gone { .. } => "the file is no longer on the disk".into(),
      Refusal::NoPanel { .. } => "the focus is on the universe, not on a panel".into(),
      Refusal::NoNeighbour { side } => format!("no panel is snapped at the {side} of this one"),
      Refusal::NoView { .. } => "no view was kept under that digit for this pattern".into(),
      Refusal::Unavailable { why, .. } => why.clone(),
    }
  }

  /// What can be done next.
  pub fn next(&self) -> String {
    match self {
      Refusal::NoTick => "Set it with Set the pattern's tick, in the palette (Ctrl+K)".into(),
      Refusal::Value { .. } => "Type it again".into(),
      Refusal::Unreadable { .. } | Refusal::AtLine { .. } => "The universe on screen is unchanged".into(),
      Refusal::UnknownRule { .. } => "Add the rule's folder in the settings, or choose a rule by name (Choose the rule…)".into(),
      Refusal::NotAPattern { .. } => "Open a pattern or a rule file".into(),
      Refusal::States { .. } => "Choose a rule with as many states; the universe is unchanged".into(),
      Refusal::Later { .. } => "Every command of this release is in the palette (Ctrl+K)".into(),
      Refusal::BeforeOrigin { .. } => "Rewind (Home), or make an earlier generation the start".into(),
      Refusal::Empty { .. } => "Open a pattern (Ctrl+O) or draw some cells".into(),
      Refusal::Gone { .. } => "It stays in the list, marked; open another".into(),
      Refusal::NoPanel { .. } => "Tab to a panel first".into(),
      Refusal::NoNeighbour { .. } => "Snap a panel to it first (P M, then the arrows)".into(),
      Refusal::NoView { .. } => "Keep one with M and a digit".into(),
      Refusal::Unavailable { next, .. } => next.clone(),
    }
  }

  /// The one sentence the message row shows.
  pub fn sentence(&self) -> String {
    format!("{}: {}. {}.", self.asked(), self.stopped(), self.next())
  }

  /// One refusal of every kind, for the test that walks the type.
  pub fn examples() -> Vec<Refusal> {
    let s = String::from;
    vec![
      Refusal::NoTick,
      Refusal::Value { asked: s("Run to a generation"), why: s("1.5 is a fraction") },
      Refusal::Unreadable { file: s("counter.rle"), why: s("access is denied") },
      Refusal::AtLine { file: s("counter.rle"), line: 14, what: s("state 33, and Hutton32b has 32") },
      Refusal::UnknownRule { file: Some(s("loop.rle")), rule: s("Langtons-Loops"), looked: vec![s("D:\\golly\\Rules")] },
      Refusal::UnknownRule { file: None, rule: s("Nonesuch"), looked: vec![] },
      Refusal::NotAPattern { file: s("notes.txt") },
      Refusal::States { rule: s("B3/S23"), has: 2, needs: 32 },
      Refusal::Later { action: s("Light what changed"), waits: s("phase 2, Light and scale") },
      Refusal::BeforeOrigin { asked: 5, origin: 272 },
      Refusal::Empty { asked: s("Not fitted") },
      Refusal::Gone { file: s("old.rle") },
      Refusal::NoPanel { asked: s("Panel not minimized") },
      Refusal::NoNeighbour { side: s("left") },
      Refusal::NoView { slot: 3 },
      Refusal::Unavailable { asked: s("Not reloaded"), why: s("the pattern came from no file"), next: s("Open a pattern (Ctrl+O)") },
    ]
  }
}

fn folders(looked: &[String]) -> String {
  if looked.is_empty() {
    " and no folder of rules is set".into()
  } else {
    format!(" or in {}", looked.join(", "))
  }
}
