//! App-side re-export of the shared MIDI MCP adapter helpers.
//!
//! The implementation moved to `hifishifter-mcp-edit::midi` so the plug-in Hub
//! validates MIDI edits with the same code as the App.

pub(super) use hifishifter_mcp_edit::midi::*;
