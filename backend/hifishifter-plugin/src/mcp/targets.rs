//! Document targets for the in-process plug-in MCP Hub.
//!
//! A target is a live HiFiShifter editing session — an ARA document or a Capture
//! session — that already has an `EditorSession`. The Hub never lazily creates a
//! session and never guesses the "active" one.

use std::collections::HashSet;
use std::sync::Arc;

use crate::editor::routing;
use crate::editor::session::EditorSession;
use crate::render::extension::ExtensionOwner;

/// What kind of editing session a target points at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TargetKind {
    AraDocument,
    Capture,
}

impl TargetKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AraDocument => "ara-document",
            Self::Capture => "capture",
        }
    }
}

/// The stable (process-local) identity of one target.
///
/// ARA targets keep the historical `doc:{pid}:{document_id}` identity. Capture
/// targets use the session's process-local serial, which is assigned at session
/// creation and never reused — an opaque revision from a closed Capture session
/// must never validate against a new one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum TargetKey {
    Document(u64),
    Capture(u64),
}

impl TargetKey {
    pub fn sort_key(self) -> (u8, u64) {
        match self {
            Self::Document(id) => (0, id),
            Self::Capture(serial) => (1, serial),
        }
    }
}

#[derive(Clone)]
pub(crate) struct Target {
    pub target_id: String,
    pub key: TargetKey,
    pub session: Arc<EditorSession>,
    pub owner: Arc<ExtensionOwner>,
}

impl Target {
    pub fn kind(&self) -> TargetKind {
        match self.key {
            TargetKey::Document(_) => TargetKind::AraDocument,
            TargetKey::Capture(_) => TargetKind::Capture,
        }
    }

    pub fn document_id(&self) -> Option<u64> {
        match self.key {
            TargetKey::Document(id) => Some(id),
            TargetKey::Capture(_) => None,
        }
    }

    /// Human-readable target name for the MCP dialog and `hfs_list_targets`.
    ///
    /// The name is a convenience label only: routing always goes through
    /// `target_id`, and the name is never treated as a security identity.
    pub fn display_name(&self) -> String {
        match self.key {
            TargetKey::Document(document_id) => {
                format!("HiFiShifter ARA document {document_id}")
            }
            TargetKey::Capture(serial) => {
                let status = self.owner.capture().status();
                let span_sec = status.span.and_then(|span| {
                    let frames = span.end_frame.saturating_sub(span.start_frame);
                    let rate = if span.sample_rate > 0 {
                        span.sample_rate as f64
                    } else {
                        1.0
                    };
                    (frames > 0).then_some(frames as f64 / rate)
                });
                match (status.take_count, span_sec) {
                    (0, _) => format!("Capture {serial}"),
                    (count, Some(sec)) => {
                        format!("Capture {serial} — take {count} · {sec:.1}s")
                    }
                    (count, None) => format!("Capture {serial} — take {count}"),
                }
            }
        }
    }
}

pub(crate) fn target_id_for(document_id: u64) -> String {
    format!("doc:{}:{document_id}", std::process::id())
}

pub(crate) fn capture_target_id_for(session_serial: u64) -> String {
    format!("capture:{}:{session_serial}", std::process::id())
}

/// All live editing sessions (ARA documents or Capture sessions), in a stable,
/// process-local order: documents by id first, then Capture sessions by serial.
///
/// This only reads `OnceLock`s — it never creates a session. A Capture session
/// that was never opened is therefore not listed.
pub(crate) fn list() -> Vec<Target> {
    let (leaders, _followers) = routing::live_document_leaders();
    let mut seen_documents: HashSet<u64> = HashSet::new();
    let mut out: Vec<Target> = Vec::new();
    for owner in leaders {
        let Some(session) = owner.existing_editor_session() else {
            continue;
        };
        if session.is_closed() {
            continue;
        }
        let key = if session.is_capture() {
            TargetKey::Capture(session.session_serial())
        } else {
            let Some(document) = session.document() else {
                continue;
            };
            if !document.is_alive() {
                continue;
            }
            if !seen_documents.insert(document.id) {
                continue;
            }
            TargetKey::Document(document.id)
        };
        let target_id = match key {
            TargetKey::Document(document_id) => target_id_for(document_id),
            TargetKey::Capture(serial) => capture_target_id_for(serial),
        };
        out.push(Target {
            target_id,
            key,
            session,
            owner,
        });
    }
    out.sort_by_key(|target| target.key.sort_key());
    out
}

pub(crate) fn find(target_id: &str) -> Option<Target> {
    list()
        .into_iter()
        .find(|target| target.target_id == target_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor::routing::RouteLease;

    fn capture_owner() -> Arc<ExtensionOwner> {
        let owner = Arc::new(ExtensionOwner::default());
        owner.set_setup_sample_rate(48_000.0);
        owner.note_binding_window_closed_without_ara();
        owner
    }

    #[test]
    fn target_ids_are_process_scoped_and_distinct_by_kind() {
        assert_eq!(target_id_for(42), format!("doc:{}:42", std::process::id()));
        let capture = capture_target_id_for(7);
        assert_eq!(capture, format!("capture:{}:7", std::process::id()));
        assert_ne!(capture, target_id_for(7));
    }

    /// A Capture session becomes a target only once its editor session exists;
    /// listing must never create one.
    #[test]
    fn capture_session_is_listed_only_after_the_session_exists() {
        let owner = capture_owner();
        let _lease = RouteLease::new(&owner);
        assert!(
            !list()
                .iter()
                .any(|target| Arc::ptr_eq(&target.owner, &owner)),
            "list() must not create a Capture session"
        );
        let session = owner.editor_session().expect("capture session");
        let found: Vec<Target> = list()
            .into_iter()
            .filter(|target| Arc::ptr_eq(&target.owner, &owner))
            .collect();
        assert_eq!(
            found.len(),
            1,
            "exactly one target per live Capture instance"
        );
        assert_eq!(found[0].kind(), TargetKind::Capture);
        assert_eq!(
            found[0].target_id,
            capture_target_id_for(session.session_serial())
        );
        assert_eq!(found[0].document_id(), None);
        assert!(found[0].display_name().starts_with("Capture "));
        session.close();
        assert!(
            !list()
                .iter()
                .any(|target| Arc::ptr_eq(&target.owner, &owner)),
            "a closed Capture session is not a target"
        );
    }

    /// Two Capture sessions must never share a target id or a revision prefix.
    #[test]
    fn two_capture_sessions_have_distinct_target_ids_and_revisions() {
        let owner_a = capture_owner();
        let _lease_a = RouteLease::new(&owner_a);
        let owner_b = capture_owner();
        let _lease_b = RouteLease::new(&owner_b);
        let session_a = owner_a.editor_session().unwrap();
        let session_b = owner_b.editor_session().unwrap();
        let target_a = list()
            .into_iter()
            .find(|target| Arc::ptr_eq(&target.owner, &owner_a))
            .unwrap();
        let target_b = list()
            .into_iter()
            .find(|target| Arc::ptr_eq(&target.owner, &owner_b))
            .unwrap();
        assert_ne!(target_a.target_id, target_b.target_id);
        assert_ne!(session_a.session_serial(), session_b.session_serial());
        let rev_a = session_a.mcp_revision();
        let rev_b = session_b.mcp_revision();
        assert!(rev_a.contains(":capture:"), "{rev_a}");
        assert!(rev_b.contains(":capture:"), "{rev_b}");
        assert_ne!(rev_a, rev_b);
        let prefix_a: Vec<&str> = rev_a.split(':').take(4).collect();
        assert_eq!(prefix_a[0], "plugin");
        assert_eq!(prefix_a[2], "capture");
        assert_eq!(prefix_a[3], session_a.session_serial().to_string());
        session_a.close();
        session_b.close();
    }

    /// ARA targets keep the historical `doc:{pid}:{document_id}` id and
    /// `plugin:{pid}:{document_id}:...` revision shape.
    #[test]
    fn ara_document_target_keeps_the_legacy_id_and_revision_shape() {
        let (model, owners, _ids) = crate::editor::session::tests::workspace_fixture();
        let _lease = RouteLease::new(&owners[0]);
        let session = owners[0].editor_session().unwrap();
        let document = session.document().expect("ARA document");
        let target = list()
            .into_iter()
            .find(|target| target.target_id == target_id_for(document.id))
            .expect("ARA target");
        assert_eq!(target.kind(), TargetKind::AraDocument);
        assert_eq!(target.document_id(), Some(document.id));
        let expected_prefix = format!("plugin:{}:{}:", std::process::id(), document.id);
        assert!(session.mcp_revision().starts_with(&expected_prefix));
        assert!(!session.mcp_revision().contains(":capture:"));
        document.close();
        drop(model);
    }
}
