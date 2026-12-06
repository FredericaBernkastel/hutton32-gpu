//! The frame: cells through the palette, the chrome, the slots' text (ui/spec.html, How it is
//! built and held: the code's shape). It never calls the engine and never asks the time: the app
//! hands it a scene and the session's frame.

pub mod chrome;
pub mod gpu;
pub mod icons;
pub mod post;
pub mod theme;
