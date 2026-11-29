//! The library's error type.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
  /// a rule that cannot be parsed or run
  Rule(String),
  /// a file that cannot be read or written
  Io(String),
  /// a pattern file that cannot be parsed, or a pattern that does not fit
  Pattern(String),
  /// the GPU: no adapter, a limit, a device error
  Gpu(String),
  /// an invalid configuration
  Config(String),
}

impl fmt::Display for Error {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Error::Rule(m) => write!(f, "rule: {m}"),
      Error::Io(m) => write!(f, "i/o: {m}"),
      Error::Pattern(m) => write!(f, "pattern: {m}"),
      Error::Gpu(m) => write!(f, "gpu: {m}"),
      Error::Config(m) => write!(f, "config: {m}"),
    }
  }
}

impl std::error::Error for Error {}

/// The message that marks a GPU memo table that filled up.
const TABLE_FULL: &str = "a memo table is full";

impl Error {
  /// A GPU memo table filled up. The memo engine grows its tables and runs the burst again, so
  /// a caller sees this only from tables at their largest size.
  pub(crate) fn table_full(which: &str) -> Error {
    Error::Gpu(format!("{TABLE_FULL}: {which}"))
  }
  pub(crate) fn is_table_full(&self) -> bool {
    matches!(self, Error::Gpu(m) if m.starts_with(TABLE_FULL))
  }
  /// Which tables a table-full error names: `(nodes, tiles)`; both when it names neither.
  pub(crate) fn full_tables(&self) -> (bool, bool) {
    match self {
      Error::Gpu(m) if m.starts_with(TABLE_FULL) => {
        let (n, t) = (m.ends_with("nodes"), m.ends_with("tiles"));
        if n || t {
          (n, t)
        } else {
          (true, true)
        }
      }
      _ => (false, false),
    }
  }
}

impl From<std::io::Error> for Error {
  fn from(e: std::io::Error) -> Self {
    Error::Io(e.to_string())
  }
}

pub type Result<T> = std::result::Result<T, Error>;
