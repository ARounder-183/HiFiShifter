//! Headless `hifs validate` helpers (thin wrappers over the shared validator).

use crate::session::HeadlessSession;
use hifishifter_mcp::{EditorRequest, ValidateRequest};
use serde_json::Value;

pub fn validate_session(
    session: &HeadlessSession,
    check_media: bool,
    check_hashes: bool,
    strict: bool,
    for_render: bool,
) -> Value {
    session.execute(EditorRequest::Validate(ValidateRequest {
        path: None,
        check_media: Some(check_media),
        check_hashes: Some(check_hashes),
        strict: Some(strict),
        for_render: Some(for_render),
    }))
}
