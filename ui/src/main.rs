//! The program: the window and its threads (the platform), around the interface (`ghl_ui`).
//!
//!     ghl-ui [PATTERN] [--fullscreen] [--size WxH] [--measure SECONDS --log PATH]
//!
//! A pattern named opens in place of the default preset. `--measure` is the timing run of the
//! specification (How it is built and held: the instruments): the universe plays as fast as the
//! frames allow for that long, every frame's time is kept, and a summary goes to the log.

mod platform;

fn main() {
  platform::run(platform::Args::parse());
}
