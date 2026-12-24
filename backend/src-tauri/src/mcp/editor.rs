//! App-side re-export of the shared `hfs_*` editor executor.
//!
//! The implementation lives in `hifishifter-editor-service`; this module only
//! keeps the historical `crate::mcp::editor::*` path alive for the App and
//! declares the App MCP executor test suite.

pub(crate) use hifishifter_editor_service::editor::*;

#[cfg(test)]
#[path = "editor_tests.rs"]
mod tests;
