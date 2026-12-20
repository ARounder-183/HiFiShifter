//! App-side adapter for the shared fenced Agent notebook helpers.
//!
//! The pure marker parsing and section editing live in `hifishifter-mcp-edit::notebook`
//! so the App and the plug-in MCP surface cannot diverge.

pub(super) use hifishifter_mcp_edit::notebook::{
    list_agent_sections, remove_fenced_section, upsert_fenced_section,
};
