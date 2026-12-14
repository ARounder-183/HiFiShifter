//! Reusable v1 voicebank shared core: contract types, full publish validation,
//! deterministic library loading/indexing/query, review workflows and read-only
//! syllable arrangement planning.
//!
//! This module intentionally has no GUI, Tauri or audio-device dependencies.
//! Filesystem access is limited to a voicebank root (manifest directory) and
//! every relative asset path is validated to stay inside that root.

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
