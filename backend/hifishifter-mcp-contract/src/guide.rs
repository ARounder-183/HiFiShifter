//! Embedded workflow guides served over MCP.
//!
//! The repository ships detailed Markdown skills and reference manuals. A user
//! who only connects an MCP client must be able to read the same material without
//! cloning the repository, so the build embeds these files. There is deliberately
//! one source: the files under `skills/hfs-use` and `docs`.

use serde_json::{json, Value};

pub const GUIDE_VERSION: &str = "2026-12-18.4";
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

/// Markdown guide for the plug-in MCP surface. The App start guide describes
/// App-only workflows and is not accurate inside a DAW host process.
pub const PLUGIN_START_MARKDOWN: &str = r#"# HiFiShifter plug-in MCP quick start

You are connected to the HiFiShifter plug-in MCP Hub inside the DAW host process.
The Hub serves HiFiShifter documents, not a standalone App project.

1. Call `hfs_list_targets`. Each live HiFiShifter document with an existing editor
   session is a target (`target_id` is opaque; it is only valid in this host
   process and changes when the document is reopened).
2. If exactly one target exists, the first target-scoped call binds it and reports
   `selected_by: "sole"`. If more than one exists, calls return
   `MCP_TARGET_REQUIRED` with candidates; call `hfs_use_target(target_id=...)` to
   bind this MCP session. Pass `target_id: null` to unbind. The binding is per MCP
   session and never changes another session or the document.
3. Call `hfs_get_context`. Read `revision`, `permissions`, `host_kind`,
   `host_capabilities` and `tool_availability`. There is no implicit "current
   document": never guess the most recently active document.
4. Read data with `hfs_query`. Supported kinds in v1: timeline, tracks, clips,
   playback, settings, history, render, notebook, curve, static, midi_take.
5. The user grants document permissions in the plug-in Agent MCP dialog. The
   default is read-only. A closed document returns `MCP_TARGET_GONE`; the binding
   is cleared and never falls back to another document.
6. Tools that exist only in the standalone App return
   `MCP_UNSUPPORTED_IN_PLUGIN`. Host capability gaps return
   `MCP_HOST_CAPABILITY_UNAVAILABLE`. Do not assume the App tool set is available.
7. With `permissions.edit_document: true`, `hfs_edit` commits curve, static
   parameter and track mix edits (`write_curve`, `restore_curve`,
   `transform_curve`, `set_static`, `patch_track`). Every edit needs
   `expected_revision` (the whole-document revision from `hfs_get_context`) and a
   unique `idempotency_key`; `expected_scope` is rejected. Host-owned operations
   (clip/track geometry, MIDI notes, tempo, project length) fail the whole batch
   with `MCP_HOST_CAPABILITY_UNAVAILABLE`; nothing is partially applied.
8. With `permissions.control_ui`, `hfs_editor_view` reads or updates the attached
   editor view (it returns `VIEW_UNAVAILABLE` when no view is attached) and
   `hfs_transport` plays/stops/seeks only when the host advertises
   `transport_control`. `hfs_settings` can read settings and, with
   `edit_document`, set the project stretch override; `hfs_notebook` can read
   and, with `edit_document`, upsert/remove fenced Agent sections.
9. `hfs_history` can undo/redo Agent steps on local-history documents. When the
   DAW owns this document's undo stack, it returns
   `MCP_HOST_CAPABILITY_UNAVAILABLE`; use the DAW's own undo then.
10. `hfs_render_preview` (bounded to 30 s WAV), `hfs_export_audio`
    (`wav`/`mp3`/`flac`) and `hfs_export_midi` (`.mid`/`.midi`) work on this
    document's mapped timeline, not on the whole DAW project. `hfs_export_audio`
    requires explicit `track_ids` and rejects `split_tracks_dir`,
    `collect_media_dir`, `project_copy_path` and voicebank fields with
    `MCP_UNSUPPORTED_IN_PLUGIN`. Outputs must be inside an authorized
    `file_roots` folder or the plug-in's private output workspace
    (`hfs_set_workspace`); overwriting also needs `allow_overwrite: true` plus
    `overwrite: true`. Preview/export is process-wide concurrency 1, honours
    MCP request cancellation, and never overwrites source media.
11. Project lifecycle, voicebank, planning and compare workflows remain App-only
    and return `MCP_UNSUPPORTED_IN_PLUGIN`.

stdio clients: `HiFiShifter --mcp-stdio --mcp-target=<target_id>` connects to the
Hub that owns that live document target and injects its lease token. After
initialize the bridge binds that MCP session to the target with
`hfs_use_target`; a missing or closed target fails initialization and the bridge
never forwards an unbound session (it never falls back to another document or
the App). This needs a stateful session (a returned Mcp-Session-Id). Without
`--mcp-target`, the bridge selects standalone App leases only. `--mcp-target`
cannot be combined with `--mcp-project`, `--mcp-url` or `--mcp-token-file`.

Scope tokens: the plug-in has no per-root-track scope revisions in v1;
`scope_revisions` is null and `scope_cas` is false. Whole-document `revision` is
the only freshness token.
"#;

/// Guide document for `hfs_get_guide(topic="start")` on the plug-in surface.
pub fn plugin_start_document() -> GuideDoc {
    GuideDoc {
        topic: "start",
        title: "HiFiShifter plug-in MCP quick start",
        markdown: PLUGIN_START_MARKDOWN,
    }
}
