//! BiRefNet Studio — a small GPUI front-end for real-time portrait matting.

// The `objc` / `block` macros expand to `cfg(cargo-clippy)` checks.
#![allow(unexpected_cfgs)]

pub mod engine;
pub mod picker;
pub mod source;
pub mod ui;

#[cfg(target_os = "macos")]
pub mod macos;

#[cfg(not(target_os = "macos"))]
compile_error!("birefnet-ui currently targets macOS (Apple MLX + AVFoundation).");
