//! Pure edit planning for the `hfs_edit` MCP tool.
//!
//! The planner validates every operation against an isolated `TimelineState` draft
//! and returns the candidate state plus receipts. Committing the candidate (revision
//! compare-and-swap, undo checkpoints, host writeback) stays in each surface: the App
//! `mcp::editor` and the plug-in `mcp::backend`. Keeping the planner here means both
//! surfaces accept exactly the same operation vocabulary, bounds and receipts.
//!
//! Operations that need App-only services (silence analysis, fake-stereo scanning)
//! go through [`draft::EditSurface`]; a surface without those services returns
//! `None` and the planner fails the whole batch with a structured error.

pub mod draft;
pub mod midi;
pub mod notebook;

pub use draft::Failure;
