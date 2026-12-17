//! Embedded workflow guides served over MCP.
//!
//! The repository ships detailed Markdown skills and reference manuals. A user
//! who only connects an MCP client must be able to read the same material without
//! cloning the repository, so the build embeds these files. There is deliberately
//! one source: the files under `skills/hfs-use` and `docs`.

use serde_json::{json, Value};

pub const GUIDE_VERSION: &str = "2026-12-17.2";
pub const RESOURCE_REFERENCE_MCP: &str = "hifishifter://reference/mcp";
pub const RESOURCE_REFERENCE_API: &str = "hifishifter://reference/mcp-api";
pub const GUIDE_RESOURCE_PREFIX: &str = "hifishifter://guide/";

pub struct GuideDoc {
    pub topic: &'static str,
    pub title: &'static str,
    pub markdown: &'static str,
}

fn embedded_start() -> &'static str {
    include_str!("../../../skills/hfs-use/SKILL.md")
}
fn embedded_project_edit() -> &'static str {
    include_str!("../../../skills/hfs-use/工程编辑.md")
}
fn embedded_midi() -> &'static str {
    include_str!("../../../skills/hfs-use/MIDI.md")
}
fn embedded_beat() -> &'static str {
    include_str!("../../../skills/hfs-use/对拍与扒谱.md")
}
fn embedded_audition() -> &'static str {
    include_str!("../../../skills/hfs-use/试听与交付.md")
}
fn embedded_voicebank() -> &'static str {
    include_str!("../../../skills/hfs-use/人力拼接/流程.md")
}
fn embedded_voicebank_production() -> &'static str {
    include_str!("../../../skills/hfs-use/音源制作/流程.md")
}
fn embedded_mcp_reference() -> &'static str {
    include_str!("../../../docs/mcp.md")
}
fn embedded_api_reference() -> &'static str {
    include_str!("../../../docs/mcp-api-reference.md")
}

pub const GUIDE_TOPICS: &[&str] = &[
    "start",
    "project-edit",
    "midi",
    "beat-transcription",
    "audition-delivery",
    "voicebank",
    "voicebank-production",
];

pub const GUIDE_TITLES: &[(&str, &str)] = &[
    ("start", "HiFiShifter MCP quick start"),
    ("project-edit", "Project editing"),
    ("midi", "MIDI workflow"),
    ("beat-transcription", "Beat transcription"),
    ("audition-delivery", "Audition and delivery"),
    ("voicebank", "Voicebank assembly"),
    ("voicebank-production", "Voicebank production"),
];

pub fn guide_document(topic: &str) -> Option<GuideDoc> {
    let title = GUIDE_TITLES
        .iter()
        .find(|(name, _)| *name == topic)
        .map(|(_, title)| *title)?;
    let markdown = match topic {
        "start" => embedded_start(),
        "project-edit" => embedded_project_edit(),
        "midi" => embedded_midi(),
        "beat-transcription" => embedded_beat(),
        "audition-delivery" => embedded_audition(),
        "voicebank" => embedded_voicebank(),
        "voicebank-production" => embedded_voicebank_production(),
        _ => return None,
    };
    Some(GuideDoc {
        topic: GUIDE_TITLES
            .iter()
            .find(|(name, _)| *name == topic)
            .map(|(name, _)| *name)
            .unwrap_or("start"),
        title,
        markdown,
    })
}

pub fn reference_document(uri: &str) -> Option<(&'static str, &'static str)> {
    match uri {
        RESOURCE_REFERENCE_MCP => Some(("HiFiShifter MCP guide", embedded_mcp_reference())),
        RESOURCE_REFERENCE_API => Some(("HiFiShifter MCP API reference", embedded_api_reference())),
        _ => uri
            .strip_prefix(GUIDE_RESOURCE_PREFIX)
            .and_then(|topic| guide_document(topic).map(|doc| (doc.title, doc.markdown))),
    }
}

pub fn resources() -> Vec<Value> {
    let mut out = Vec::new();
    for (topic, title) in GUIDE_TITLES {
        out.push(json!({
            "uri": format!("{GUIDE_RESOURCE_PREFIX}{topic}"),
            "name": format!("guide-{topic}"),
            "title": *title,
            "description": "Embedded HiFiShifter workflow guide (Markdown, no repository checkout required).",
            "mimeType": "text/markdown"
        }));
    }
    out.push(json!({
        "uri": RESOURCE_REFERENCE_MCP,
        "name": "reference-mcp",
        "title": "HiFiShifter MCP guide",
        "description": "Complete MCP behavior, permissions, safety and workflow reference.",
        "mimeType": "text/markdown"
    }));
    out.push(json!({
        "uri": RESOURCE_REFERENCE_API,
        "name": "reference-mcp-api",
        "title": "HiFiShifter MCP API reference",
        "description": "Tool, field, error and budget reference.",
        "mimeType": "text/markdown"
    }));
    out
}

pub fn prompts() -> Vec<Value> {
    vec![
        json!({
            "name": "inspect-project-readonly",
            "title": "Inspect the project (read-only)",
            "description": "Summarize the current project, tracks, clips and revision without editing."
        }),
        json!({
            "name": "fix-vocal-midi",
            "title": "Fix a vocal take from MIDI",
            "description": "Audit a MIDI take, propose note fixes, preview and apply them atomically."
        }),
        json!({
            "name": "tail-fade-and-audition",
            "title": "Tail fade and audition",
            "description": "Plan a small fade on the active phrase, render a bounded preview and verify it."
        }),
    ]
}

pub fn prompt_messages(name: &str) -> Option<(&'static str, String)> {
    match name {
        "inspect-project-readonly" => Some((
            "Read-only project inspection",
            "Call hfs_get_guide(topic=\"start\") and hfs_get_context first. Read the visible project with hfs_query(kind=...), report the revision, track/clip structure, and any missing media or pending analysis. Do not call hfs_edit, hfs_history, hfs_transport or hfs_editor_view. If the project has unsaved changes, only report them."
                .to_string(),
        )),
        "fix-vocal-midi" => Some((
            "Fix a vocal take from MIDI",
            "Call hfs_get_guide(topic=\"midi\") and hfs_get_context. Read the target clip with hfs_query(kind=midi_take), then midi_notes/midi_expression with pagination. State the current content_hash and expected_revision. Propose a small atomic hfs_edit, preview it, then report what changed. Never bypass the content-hash CAS or undo a human step without explicit permission."
                .to_string(),
        )),
        "tail-fade-and-audition" => Some((
            "Tail fade and audition",
            "Call hfs_get_guide(topic=\"audition-delivery\") and hfs_get_context. Identify the active phrase from the timeline/curves, propose a short fade with explicit IDs, preview a bounded window with hfs_render_preview, check metrics, then apply one atomic hfs_edit with its label set. Confirm that the preview file is local and never return inline audio."
                .to_string(),
        )),
        _ => None,
    }
}
