//! Reusable v1 voicebank shared core: contract types, full publish validation,
//! deterministic library loading/indexing/query, review workflows and read-only
//! syllable arrangement planning.
//!
//! This module intentionally has no GUI, Tauri or audio-device dependencies.
//! Library assets are confined to the manifest root. Explicit arrangement plans
//! accept caller-supplied absolute WAV paths separately from library candidates.

mod issue;
mod library;
mod plan;
mod review;
mod types;
mod validate;

pub use issue::*;
pub use library::*;
pub use plan::*;
pub use review::*;
pub use types::*;
pub use validate::*;

#[cfg(test)]
mod tests;
