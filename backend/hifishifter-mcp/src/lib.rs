//! Protocol boundary. The App implements `EditorBackend`; this crate never owns a project copy.
//!
//! The typed contract, guide and normalization helpers live in the transport-free
//! `hifishifter-mcp-contract` crate so host backends (the standalone App and the
//! plugin MCP Hub) share one definition without linking this HTTP stack.

pub use hifishifter_mcp_contract::*;
pub use hifishifter_mcp_contract::{activity, agent_view, contract, guide, normalize};

pub mod bridge;
pub mod discovery;
pub mod server;
pub mod stdio;
pub mod voicebank;
