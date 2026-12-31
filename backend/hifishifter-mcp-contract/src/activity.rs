//! Shared in-flight MCP activity bookkeeping for the App and plug-in surfaces.
//!
//! Both surfaces expose the same `activity` object and `recent_operations` list.
//! Keeping the tracker here means the phase priority, the recent ring size and
//! the record shape cannot drift between the standalone App and the plug-in Hub.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// How many records the in-memory recent ring keeps.
pub const ACTIVITY_RECENT_LIMIT: usize = 64;
/// How many recent records a status snapshot returns.
pub const ACTIVITY_RETURN_LIMIT: usize = 10;

/// Hard upper bounds for in-flight MCP tool calls. Enforced before any handler
/// runs so a client cannot pin unbounded blocking workers or trigger concurrent
/// long renders.
#[derive(Debug, Clone, Copy)]
pub struct ActivityLimits {
    pub max_active_calls: usize,
    pub max_active_calls_per_session: usize,
    pub max_concurrent_rendering_calls: usize,
}

impl Default for ActivityLimits {
    fn default() -> Self {
        Self {
            max_active_calls: 64,
            max_active_calls_per_session: 16,
            max_concurrent_rendering_calls: 1,
        }
    }
}

/// Why `try_begin_call` refused a call. Each variant renders the same
/// `MCP_BUSY` error object on every surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActivityLimit {
    ActiveCalls { limit: usize },
    SessionCalls { limit: usize, session_id: String },
    Rendering { limit: usize },
}

impl ActivityLimit {
    pub fn to_json(&self) -> Value {
        match self {
            Self::ActiveCalls { limit } => json!({
                "ok": false,
                "code": "MCP_BUSY",
                "message": format!("MCP tool call limit reached ({limit} active calls)"),
                "details": {
                    "reason": "active_call_limit",
                    "limit": limit,
                    "retryable": true
                }
            }),
            Self::SessionCalls { limit, session_id } => json!({
                "ok": false,
                "code": "MCP_BUSY",
                "message": format!("MCP session call limit reached ({limit} active calls)"),
                "details": {
                    "reason": "session_active_call_limit",
                    "limit": limit,
                    "session_id": session_id,
                    "retryable": true
                }
            }),
            Self::Rendering { limit } => json!({
                "ok": false,
                "code": "MCP_BUSY",
                "message": "Another MCP render/export is already running; wait for it to finish",
                "details": {
                    "reason": "render_concurrency_limit",
                    "limit": limit,
                    "retryable": true
                }
            }),
        }
    }
}

/// One finished tool call, mirrored into `activity.last`, `recent_operations`
/// and the durable call audit file. Field names are the public contract.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivityRecord {
    pub tool: String,
    pub label: Option<String>,
    pub session_id: String,
    pub phase: String,
    pub at_ms: u64,
    pub duration_ms: u64,
    pub ok: bool,
    pub code: Option<String>,
    pub revision: Option<String>,
    pub output_paths: Vec<String>,
}

impl ActivityRecord {
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

struct ActiveCall {
    session_id: String,
    tool: String,
    phase: String,
    label: Option<String>,
    started: Instant,
    cancel: Option<Arc<AtomicBool>>,
}

/// In-memory (never persisted) ring of active and recent tool calls.
#[derive(Default)]
pub struct ActivityTracker {
    active: HashMap<u64, ActiveCall>,
    recent: VecDeque<ActivityRecord>,
    last: Option<ActivityRecord>,
    next_id: u64,
}

impl ActivityTracker {
    /// Admit one call or return the structured `MCP_BUSY` refusal.
    pub fn try_begin_call(
        &mut self,
        session_id: &str,
        tool: &str,
        phase: &str,
        label: Option<String>,
        cancel: Option<Arc<AtomicBool>>,
        limits: &ActivityLimits,
    ) -> Result<u64, ActivityLimit> {
        if self.active.len() >= limits.max_active_calls {
            return Err(ActivityLimit::ActiveCalls {
                limit: limits.max_active_calls,
            });
        }
        let session_calls = self
            .active
            .values()
            .filter(|call| call.session_id == session_id)
            .count();
        if session_calls >= limits.max_active_calls_per_session {
            return Err(ActivityLimit::SessionCalls {
                limit: limits.max_active_calls_per_session,
                session_id: session_id.to_owned(),
            });
        }
        if phase == "rendering" {
            let rendering = self
                .active
                .values()
                .filter(|call| call.phase == "rendering")
                .count();
            if rendering >= limits.max_concurrent_rendering_calls {
                return Err(ActivityLimit::Rendering {
                    limit: limits.max_concurrent_rendering_calls,
                });
            }
        }
        self.next_id = self.next_id.saturating_add(1);
        let id = self.next_id;
        self.active.insert(
            id,
            ActiveCall {
                session_id: session_id.to_owned(),
                tool: tool.to_owned(),
                phase: phase.to_owned(),
                label,
                started: Instant::now(),
                cancel,
            },
        );
        Ok(id)
    }

    /// Close one tracked call and append a recent record.
    pub fn finish_call(
        &mut self,
        call_id: u64,
        ok: bool,
        code: Option<String>,
        duration_ms: Option<u64>,
        revision: Option<String>,
        output_paths: Vec<String>,
    ) -> Option<ActivityRecord> {
        let active = self.active.remove(&call_id)?;
        let duration_ms =
            duration_ms.unwrap_or_else(|| active.started.elapsed().as_millis() as u64);
        let record = ActivityRecord {
            tool: active.tool,
            label: active.label,
            session_id: active.session_id,
            phase: active.phase,
            at_ms: now_unix_ms(),
            duration_ms,
            ok,
            code,
            revision,
            output_paths,
        };
        self.last = Some(record.clone());
        self.recent.push_front(record.clone());
        while self.recent.len() > ACTIVITY_RECENT_LIMIT {
            self.recent.pop_back();
        }
        Some(record)
    }

    pub fn cancel_active_calls(&self) {
        for call in self.active.values() {
            if let Some(cancel) = &call.cancel {
                cancel.store(true, Ordering::SeqCst);
            }
        }
    }

    pub fn active_calls(&self) -> usize {
        self.active.len()
    }

    /// Aggregate phase for the activity chip. Rendering outranks waiting,
    /// waiting outranks editing, and an open session is `connected`.
    pub fn phase(&self, connected_sessions: usize) -> &'static str {
        let mut editing = 0usize;
        let mut rendering = 0usize;
        let mut waiting = 0usize;
        for call in self.active.values() {
            match call.phase.as_str() {
                "rendering" => rendering += 1,
                "waiting" => waiting += 1,
                _ => editing += 1,
            }
        }
        if rendering > 0 {
            "rendering"
        } else if waiting > 0 {
            "waiting"
        } else if editing > 0 {
            "editing"
        } else if connected_sessions > 0 {
            "connected"
        } else {
            "idle"
        }
    }

    /// The shared `activity` object. There is deliberately no `mode` field:
    /// read-only/edit is a per-target permission, not an activity property.
    pub fn activity_snapshot(&self, connected_sessions: usize) -> Value {
        json!({
            "connected_sessions": connected_sessions,
            "active_calls": self.active_calls(),
            "phase": self.phase(connected_sessions),
            "last": self.last.as_ref().map(ActivityRecord::to_value).unwrap_or(Value::Null),
        })
    }

    pub fn recent_operations(&self, limit: usize) -> Vec<Value> {
        self.recent
            .iter()
            .take(limit)
            .map(ActivityRecord::to_value)
            .collect()
    }

    pub fn reset(&mut self) {
        self.active.clear();
        self.recent.clear();
        self.last = None;
    }
}

/// Extract the output paths an MCP result advertises. Shared so both surfaces
/// record the same fields in activity/audit.
pub fn result_output_paths(value: &Value) -> Vec<String> {
    let mut paths = Vec::new();
    for key in [
        "output_wav_path",
        "output_path",
        "path",
        "manifest_path",
        "reel_path",
    ] {
        if let Some(path) = value.get(key).and_then(Value::as_str) {
            if !path.is_empty() && !paths.iter().any(|existing| existing == path) {
                paths.push(path.to_owned());
            }
        }
    }
    if let Some(path) = value.pointer("/project_copy/path").and_then(Value::as_str) {
        if !path.is_empty() && !paths.iter().any(|existing| existing == path) {
            paths.push(path.to_owned());
        }
    }
    paths
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn begin(tracker: &mut ActivityTracker, session: &str, phase: &str) -> u64 {
        tracker
            .try_begin_call(
                session,
                "hfs_test",
                phase,
                None,
                None,
                &ActivityLimits::default(),
            )
            .expect("call admitted")
    }

    #[test]
    fn phase_priority_is_rendering_then_waiting_then_editing_then_connected() {
        let mut tracker = ActivityTracker::default();
        assert_eq!(tracker.phase(0), "idle");
        assert_eq!(tracker.phase(2), "connected");
        let editing = begin(&mut tracker, "s", "connected");
        assert_eq!(tracker.phase(1), "editing");
        let waiting = begin(&mut tracker, "s", "waiting");
        assert_eq!(tracker.phase(1), "waiting");
        let rendering = begin(&mut tracker, "s", "rendering");
        assert_eq!(tracker.phase(1), "rendering");
        tracker.finish_call(rendering, true, None, Some(1), None, Vec::new());
        tracker.finish_call(waiting, true, None, Some(1), None, Vec::new());
        tracker.finish_call(editing, true, None, Some(1), None, Vec::new());
        assert_eq!(tracker.phase(1), "connected");
    }

    #[test]
    fn limits_refuse_calls_with_structured_reasons() {
        let mut tracker = ActivityTracker::default();
        let limits = ActivityLimits {
            max_active_calls: 2,
            max_active_calls_per_session: 1,
            max_concurrent_rendering_calls: 1,
        };
        begin_with_limits(&mut tracker, "s1", &limits);
        assert!(matches!(
            tracker.try_begin_call("s1", "hfs_test", "connected", None, None, &limits),
            Err(ActivityLimit::SessionCalls { .. })
        ));
        begin_with_limits(&mut tracker, "s2", &limits);
        assert!(matches!(
            tracker.try_begin_call("s3", "hfs_test", "connected", None, None, &limits),
            Err(ActivityLimit::ActiveCalls { .. })
        ));
    }

    fn begin_with_limits(tracker: &mut ActivityTracker, session: &str, limits: &ActivityLimits) {
        tracker
            .try_begin_call(session, "hfs_test", "connected", None, None, limits)
            .expect("call admitted");
    }

    #[test]
    fn activity_snapshot_has_no_mode_and_recent_returns_newest_first() {
        let mut tracker = ActivityTracker::default();
        let first = begin(&mut tracker, "s", "connected");
        tracker.finish_call(
            first,
            true,
            None,
            Some(3),
            Some("rev".into()),
            vec!["a.wav".into()],
        );
        let snapshot = tracker.activity_snapshot(1);
        assert!(snapshot.get("mode").is_none());
        assert_eq!(snapshot["connected_sessions"], 1);
        assert_eq!(snapshot["phase"], "connected");
        assert_eq!(snapshot["last"]["tool"], "hfs_test");
        let recent = tracker.recent_operations(10);
        assert_eq!(recent.len(), 1);
        assert_eq!(recent[0]["output_paths"][0], "a.wav");
    }
}
