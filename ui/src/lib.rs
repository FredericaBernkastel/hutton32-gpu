//! The interface of GHL (ui/spec.html): one window, the universe all of it, every command by
//! key and by name.
//!
//! The chain a gesture travels: a key or a pointer event (the platform, in `main`), an action
//! ([`keys`]), a command and the state of the interface ([`app`]), the session
//! ([`ghl::live::Session`]), a frame composed ([`compose`]), the display. The scenario tests enter
//! at the command: they apply [`app::Command`]s to an [`app::App`] and read the outcome.
//!
//! What each module owns, and what it never does, is the table of the specification's "The
//! code's shape"; `tests/lint.rs` holds the never column over the modules' imports.

pub mod app;
pub mod compose;
pub mod files;
pub mod keys;
pub mod layout;
pub mod patterns;
pub mod settings;
pub mod work;
