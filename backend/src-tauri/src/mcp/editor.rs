//! App-side re-export of the shared `hfs_*` editor executor.
//!
//! The implementation lives in `hifishifter-editor-service`; this module only
//! keeps the historical `crate::mcp::editor::*` path alive for the App and
//! declares the App MCP executor test suite.

pub(crate) use hifishifter_editor_service::editor::*;
use hifishifter_kernel::editor::params;
use hifishifter_kernel::state::{HistoryOp, TimelineState};
use hifishifter_mcp::*;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[cfg(test)]
#[path = "editor_tests.rs"]
mod tests;
