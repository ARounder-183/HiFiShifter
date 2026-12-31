//! Embedded workflow guides served over MCP.
//!
//! The repository ships detailed Markdown skills and reference manuals. A user
//! who only connects an MCP client must be able to read the same material without
//! cloning the repository, so the build embeds these files. There is deliberately
//! one source: the files under `skills/hfs-use` and `docs`.

use serde_json::{json, Value};

pub const GUIDE_VERSION: &str = "2026-12-28.1";
pub const RESOURCE_REFERENCE_MCP: &str = "hifishifter://reference/mcp";
pub const RESOURCE_REFERENCE_API: &str = "hifishifter://reference/mcp-api";
pub const GUIDE_RESOURCE_PREFIX: &str = "hifishifter://guide/";

/// Comma-separated topic list for MCP tool descriptions (rmcp `#[tool]`
/// requires a string literal). Asserted against `guide_topics()` by the
/// registry test below.
pub const GUIDE_TOPICS_CSV: &str = "agent, start, project-edit, midi, beat-transcription, audition-delivery, voicebank, voicebank-production, computer-use, headless, cli, scripting";

pub struct GuideDoc {
    pub topic: &'static str,
    pub title: &'static str,
    pub markdown: &'static str,
}

/// One row of the single guide registry: topic, title and the embedded document.
/// Adding a guide is one entry here plus the Markdown file; the topic list,
/// titles, resources and error hints all read from this table.
struct GuideSpec {
    topic: &'static str,
    title: &'static str,
    markdown: fn() -> &'static str,
}

fn embedded_start() -> &'static str {
    include_str!("../../../skills/hfs-use/SKILL.md")
}
fn embedded_agent() -> &'static str {
    include_str!("../../../docs/headless-agent-protocol.md")
}
fn embedded_project_edit() -> &'static str {
    include_str!("../../../skills/hfs-use/project-edit.md")
}
fn embedded_midi() -> &'static str {
    include_str!("../../../skills/hfs-use/midi.md")
}
fn embedded_beat() -> &'static str {
    include_str!("../../../skills/hfs-use/beat-transcription.md")
}
fn embedded_audition() -> &'static str {
    include_str!("../../../skills/hfs-use/audition-delivery.md")
}
fn embedded_voicebank() -> &'static str {
    include_str!("../../../skills/hfs-use/voicebank/workflow.md")
}
fn embedded_voicebank_production() -> &'static str {
    include_str!("../../../skills/hfs-use/voicebank-production/workflow.md")
}
fn embedded_computer_use() -> &'static str {
    include_str!("../../../skills/hfs-use/computer-use.md")
}
fn embedded_mcp_reference() -> &'static str {
    include_str!("../../../docs/mcp.md")
}
fn embedded_api_reference() -> &'static str {
    include_str!("../../../docs/mcp-api-reference.md")
}
fn embedded_headless() -> &'static str {
    include_str!("../../../skills/hfs-use/headless.md")
}
fn embedded_cli_manual() -> &'static str {
    include_str!("../../../docs/headless-cli.md")
}
fn embedded_scripting() -> &'static str {
    include_str!("../../../docs/headless-scripting.md")
}

const GUIDES: &[GuideSpec] = &[
    GuideSpec {
        topic: "agent",
        title: "Headless Agent Protocol",
        markdown: embedded_agent,
    },
    GuideSpec {
        topic: "start",
        title: "HiFiShifter MCP quick start",
        markdown: embedded_start,
    },
    GuideSpec {
        topic: "project-edit",
        title: "Project editing",
        markdown: embedded_project_edit,
    },
    GuideSpec {
        topic: "midi",
        title: "MIDI workflow",
        markdown: embedded_midi,
    },
    GuideSpec {
        topic: "beat-transcription",
        title: "Beat transcription",
        markdown: embedded_beat,
    },
    GuideSpec {
        topic: "audition-delivery",
        title: "Audition and delivery",
        markdown: embedded_audition,
    },
    GuideSpec {
        topic: "voicebank",
        title: "Voicebank assembly",
        markdown: embedded_voicebank,
    },
    GuideSpec {
        topic: "voicebank-production",
        title: "Voicebank production",
        markdown: embedded_voicebank_production,
    },
    GuideSpec {
        topic: "computer-use",
        title: "Computer Use and accessibility",
        markdown: embedded_computer_use,
    },
    GuideSpec {
        topic: "headless",
        title: "Headless CLI (hifs command line and MCP)",
        markdown: embedded_headless,
    },
    GuideSpec {
        topic: "cli",
        title: "Headless CLI manual (docs/headless-cli.md)",
        markdown: embedded_cli_manual,
    },
    GuideSpec {
        topic: "scripting",
        title: "Headless scripting guide (hifs flows, steps and vars)",
        markdown: embedded_scripting,
    },
];

/// Every guide topic in registry order. This is the only list MCP surfaces and
/// error hints expose.
pub fn guide_topics() -> Vec<&'static str> {
    GUIDES.iter().map(|guide| guide.topic).collect()
}

pub fn guide_document(topic: &str) -> Option<GuideDoc> {
    GUIDES
        .iter()
        .find(|guide| guide.topic == topic)
        .map(|guide| GuideDoc {
            topic: guide.topic,
            title: guide.title,
            markdown: (guide.markdown)(),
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
    for guide in GUIDES {
        out.push(json!({
            "uri": format!("{GUIDE_RESOURCE_PREFIX}{}", guide.topic),
            "name": format!("guide-{}", guide.topic),
            "title": guide.title,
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
pub const PLUGIN_START_MARKDOWN: &str = r#"# HiFiShifter 插件版 MCP 快速开始

你已连接到 DAW 宿主进程内的 HiFiShifter 插件版 MCP Hub。该 Hub 服务的是 HiFiShifter 编辑会话——ARA 文档和 Capture 会话——不是独立 App 工程。若要通过无障碍树做 UI 自动化，请先读 `hfs_get_guide(topic="computer-use")`。

1. 调用 `hfs_list_targets`。每个 live 的 HiFiShifter 编辑会话都是一个 target：ARA 文档（`kind: "ara-document"`）或 Capture 会话（`kind: "capture"`）。`target_id` 是不透明的，只在当前宿主进程内有效，并在会话重新打开后改变。Capture target 在 `capture_stop` 之后或该 Capture 实例的编辑器打开后出现；`hfs_list_targets` 从不创建会话。
2. 若恰好只有一个 target，第一个按 target 限定的调用会自动绑定它，并报告 `selected_by: "sole"`。若有多个，调用会返回 `MCP_TARGET_REQUIRED` 及候选列表；调用 `hfs_use_target(target_id=...)` 绑定当前 MCP 会话。传 `target_id: null` 解绑。绑定只属于当前 MCP 会话，绝不会改变其他会话或 target。
3. 调用 `hfs_get_context`。读取 `revision`、`permissions`、`host_kind`、`host_capabilities` 和 `tool_availability`。没有隐式的“当前 target”：绝不要猜最近活跃的 target。`tool_availability` 按该 target 计算（Capture target 没有 `transport_control`，使用本地历史）。
4. 用 `hfs_query` 读数据。v1 支持的 kind：timeline、tracks、clips、playback、settings、history、render、notebook、curve、static、midi_take。
5. 用户在插件版 Agent MCP 对话框中按 target 授予权限。默认只读。target 已关闭时返回 `MCP_TARGET_GONE`；绑定被清除，绝不会回退到其他 target。
6. 仅独立 App 存在的工具返回 `MCP_UNSUPPORTED_IN_PLUGIN`。宿主能力缺口返回 `MCP_HOST_CAPABILITY_UNAVAILABLE`。不要假设 App 的工具集可用。
7. 当 `permissions.edit_document: true` 时，`hfs_edit` 可提交曲线、静态参数和轨道混音编辑（`write_curve`、`restore_curve`、`transform_curve`、`set_static`、`patch_track`）。Capture target 还可修改轨道名称/颜色、速度图（`set_tempo`）和参数块（`set_param_blocks`）；这些通过 Capture 组件状态持久化。每次编辑都需要 `expected_revision`（来自 `hfs_get_context` 的整个 target revision）和唯一的 `idempotency_key`；`expected_scope` 会被拒绝。片段/轨道几何、MIDI 音符和工程长度总是让整批以 `MCP_HOST_CAPABILITY_UNAVAILABLE` 失败（Capture 几何由捕获存储投影）；不会部分应用。
8. 当 `permissions.control_ui` 时，`hfs_editor_view` 可读取或更新已附着的编辑器视图（没有附着视图时返回 `VIEW_UNAVAILABLE`）；`hfs_transport` 仅在宿主声明 `transport_control` 时播放/停止/定位。`hfs_settings` 可读设置，并在 `edit_document` 下设置工程拉伸 override；`hfs_notebook` 可读，并在 `edit_document` 下插入/更新/移除带围栏的 Agent 章节。
9. `hfs_history` 可在本地历史 target 上撤销/重做 Agent 步骤。Capture target 始终使用本地历史，因此 Agent 步骤可以撤销；当 DAW 拥有该 target 的撤销栈时，返回 `MCP_HOST_CAPABILITY_UNAVAILABLE`，请改用 DAW 自己的撤销。
10. `hfs_render_preview`（最长 30 秒 WAV）、`hfs_export_audio`（`wav`/`mp3`/`flac`）、`hfs_export_midi`（`.mid`/`.midi`）以及音高线导出的 `hfs_export_pitch_midi` / `hfs_preview_pitch_midi_export` 作用于该 target 映射的时间线，不是整个 DAW 工程。`hfs_export_audio` 必须显式传 `track_ids`，并以 `MCP_UNSUPPORTED_IN_PLUGIN` 拒绝 `track_selection`、`split_tracks_dir`、`collect_media_dir`、`project_copy_path` 和 voicebank 字段。输出必须位于已授权的 `file_roots` 文件夹或插件私有输出工作区（`hfs_set_workspace`）；覆盖还需要 `allow_overwrite: true` 加 `overwrite: true`。预览/导出在进程内并发为 1，遵循 MCP 请求取消，且绝不覆盖源媒体。
11. 工程生命周期、voicebank、计划与 compare 工作流仍为 App-only，返回 `MCP_UNSUPPORTED_IN_PLUGIN`。

stdio 客户端：`HiFiShifter --mcp-stdio --mcp-plugin` 跟随唯一的 live 插件 target，无需硬编码 target_id：当恰好一个插件 host 只有一个 live target 时，桥接会连接、注入租约 token，并用 `hfs_use_target` 绑定该 MCP 会话；零个 target、多个 host 或多个 target 时，会带候选列表失败关闭（绝不回退到 App 或其他 target）。宿主重启后，同一选择器会重新解析唯一 target。`--mcp-plugin --mcp-target=<target_id>` 是精确的固定选择。`HiFiShifter --mcp-stdio --mcp-target=<target_id>` 也会连接到拥有该 live target 的 Hub 并注入其租约 token；target 缺失或已关闭时初始化失败，桥接绝不转发未绑定的会话。未带 `--mcp-target`/`--mcp-plugin` 时，桥接只选择独立 App 租约。`--mcp-target` 和 `--mcp-plugin` 不能与 `--mcp-project`、`--mcp-url` 或 `--mcp-token-file` 同时使用。

作用域令牌：插件 v1 没有按根轨的 scope revision；`scope_revisions` 为 null，`scope_cas` 为 false。整个 target 的 `revision` 是唯一的新鲜度令牌。
"#;

/// Guide document for `hfs_get_guide(topic="start")` on the plug-in surface.
pub fn plugin_start_document() -> GuideDoc {
    GuideDoc {
        topic: "start",
        title: "HiFiShifter plug-in MCP quick start",
        markdown: PLUGIN_START_MARKDOWN,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guide_registry_is_the_single_source_for_topics_and_documents() {
        let topics = guide_topics();
        assert!(topics.contains(&"computer-use"));
        assert_eq!(topics.len(), GUIDES.len());
        assert_eq!(GUIDE_TOPICS_CSV, topics.join(", "));
        for topic in &topics {
            let document = guide_document(topic).expect("registry topic must resolve");
            assert_eq!(document.topic, *topic);
            assert!(!document.title.is_empty());
            assert!(!document.markdown.is_empty());
        }
        assert!(guide_document("not-a-topic").is_none());
        assert_eq!(topics.first().copied(), Some("agent"));
    }

    #[test]
    fn agent_guide_is_general_protocol_not_a_task_recipe() {
        let document = guide_document("agent").expect("agent guide");
        assert_eq!(document.title, "Headless Agent Protocol");
        assert!(document.markdown.contains("三个事实源"));
        assert!(document.markdown.contains("verdict"));
        assert!(document.markdown.contains("details.remedies"));
        assert!(document.markdown.contains("insert_operations_before"));
        for task_recipe in ["flatten_to_note", "target_midi", "C4", "compose_enabled"] {
            assert!(
                !document.markdown.contains(task_recipe),
                "agent protocol must not contain task recipe token {task_recipe}"
            );
        }
    }

    #[test]
    fn scripting_guide_documents_flow_definitions_and_vars() {
        let document = guide_document("scripting").expect("scripting guide");
        assert!(document.title.contains("flows"));
        assert!(document.markdown.contains("hifs flow list"));
        assert!(document.markdown.contains("hifs-flow/1"));
        assert!(document.markdown.contains("## 6. `vars`"));
        assert!(document.markdown.contains("batch_var_syntax"));
    }
    #[test]
    fn computer_use_guide_is_discoverable_as_a_resource() {
        let resource = resources()
            .into_iter()
            .find(|resource| resource["uri"] == "hifishifter://guide/computer-use")
            .expect("computer-use resource");
        assert_eq!(resource["title"], "Computer Use and accessibility");
        assert!(guide_document("computer-use")
            .expect("computer-use document")
            .markdown
            .contains("无障碍树"));
    }

    #[test]
    fn plugin_start_guide_uses_canonical_chinese() {
        let document = plugin_start_document();
        assert!(document.markdown.contains("你已连接到"));
        assert!(document.markdown.contains("无障碍树"));
    }
}
