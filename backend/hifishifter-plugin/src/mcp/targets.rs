//! Document targets for the in-process plug-in MCP Hub.
//!
//! A target is a live HiFiShifter document that already has an `EditorSession`.
//! The Hub never lazily creates a session and never guesses the "active" one.

use std::sync::Arc;

use crate::editor::routing;
use crate::editor::session::EditorSession;
use crate::render::extension::ExtensionOwner;

#[derive(Clone)]
pub(crate) struct Target {
    pub target_id: String,
    pub document_id: u64,
    pub session: Arc<EditorSession>,
    pub owner: Arc<ExtensionOwner>,
}

pub(crate) fn target_id_for(document_id: u64) -> String {
    format!("doc:{}:{document_id}", std::process::id())
}

/// All live documents with an existing editor session, in stable document-id order.
pub(crate) fn list() -> Vec<Target> {
    let mut out: Vec<Target> = Vec::new();
    let (leaders, _followers) = routing::live_document_leaders();
    for owner in leaders {
        let Ok(document) = owner.editor_document() else {
            continue;
        };
        if !document.is_alive() {
            continue;
        }
        if out.iter().any(|target| target.document_id == document.id) {
            continue;
        }
        let Some(session) = document.existing_editor_session() else {
            continue;
        };
        out.push(Target {
            target_id: target_id_for(document.id),
            document_id: document.id,
            session,
            owner,
        });
    }
    out.sort_by(|a, b| a.document_id.cmp(&b.document_id));
    out
}

pub(crate) fn find(target_id: &str) -> Option<Target> {
    list()
        .into_iter()
        .find(|target| target.target_id == target_id)
}
