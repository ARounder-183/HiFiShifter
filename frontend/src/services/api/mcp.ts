import { invoke } from "../invoke";
import type { TimelineResult } from "../../types/api";

/** Permission switches exposed by the App MCP dialog. Defaults are read-only. */
export interface McpPermissions {
    edit_project: boolean;
    control_ui: boolean;
    allow_overwrite: boolean;
    file_roots: string[];
    private_root?: string;
}

/** Partial App permission update; omitted fields keep their current value. */
export interface McpPermissionsPatch {
    editProject?: boolean;
    controlUi?: boolean;
    allowOverwrite?: boolean;
    fileRoots?: string[];
}

/** Partial App preference update; omitted fields keep their current value. */
export interface McpPreferencesPatch {
    tokenEnabled?: boolean;
    startOnLaunch?: boolean;
    /** `null` clears the preference and returns to the OS-assigned port. */
    preferredPort?: number | null;
}

export interface McpActivityRecord {
    tool: string;
    label?: string | null;
    session_id?: string;
    phase?: string;
    at_ms?: number;
    duration_ms?: number;
    ok?: boolean;
    code?: string | null;
    revision?: string | null;
    output_paths?: string[];
}

export type McpActivityPhase =
    "idle" | "connected" | "editing" | "rendering" | "waiting" | "stopping";

/** Capabilities the backend exposes for the Agent MCP dialog. */
export interface AgentAccessStatusCapabilities {
    token_preference: boolean;
    startup_preferences: boolean;
    port_preference: boolean;
    multiple_targets: boolean;
}

export interface McpActivity {
    connected_sessions: number;
    active_calls: number;
    phase: McpActivityPhase;
    last: McpActivityRecord | null;
}

export interface McpStatus {
    ok: boolean;
    enabled: boolean;
    token_enabled?: boolean;
    start_on_launch?: boolean;
    preferred_port?: number | null;
    port?: number;
    endpoint?: string;
    instance_id?: string;
    auth_required?: boolean;
    capabilities?: AgentAccessStatusCapabilities;
    permissions?: McpPermissions;
    activity?: McpActivity;
    recent_operations?: McpActivityRecord[];
    client_config?: Record<string, unknown>;
    client_config_stdio?: Record<string, unknown>;
    guide_version?: string;
    code?: string;
    message?: string;
}

export type McpGuideSource = "resource" | "embedded" | "repo" | "missing";

export interface McpGuideInfo {
    ok: boolean;
    surface?: string;
    source?: McpGuideSource;
    resource_dir?: string | null;
    guide_root?: string | null;
    doc_path?: string | null;
    api_reference_path?: string | null;
    markdown?: string | null;
    topics?: string[];
    guide_version?: string;
    resource_uri?: string;
    note?: string | null;
}

export interface McpConnectionTest {
    ok: boolean;
    port?: number;
    latency_ms?: number;
    code?: string;
    message?: string;
    protocol_version?: string;
    server_name?: string;
    server_version?: string;
    auth_required?: boolean;
    session_id_present?: boolean;
    session_closed?: boolean;
}

export const mcpApi = {
    status: () => invoke<McpStatus>("get_mcp_status"),
    setEnabled: (enabled: boolean) => invoke<McpStatus>("set_mcp_enabled", enabled),
    setPermissions: (patch: McpPermissionsPatch) => invoke<McpStatus>("set_mcp_permissions", patch),
    setPreferences: (patch: McpPreferencesPatch) => invoke<McpStatus>("set_mcp_preferences", patch),
    testConnection: () => invoke<McpConnectionTest>("test_mcp_connection"),
    guideInfo: () => invoke<McpGuideInfo>("get_mcp_guide_info"),
    pickDirectory: () =>
        invoke<{ ok: boolean; canceled?: boolean; path?: string; error?: string }>(
            "pick_directory",
        ),
    view: () => invoke<{ ok: boolean; revision: string; timeline: TimelineResult }>("get_mcp_view"),
    acknowledgeView: (revision: string) =>
        invoke<{ ok: boolean }>("acknowledge_mcp_view", revision),
    replyView: (requestId: string, result: unknown) =>
        invoke<{ ok: boolean }>("reply_mcp_view", requestId, result),
};

/** Target exposed by the plug-in MCP Hub: a live ARA document or Capture session. */
export interface PluginMcpTarget {
    target_id: string;
    name: string;
    kind: string;
    host_kind: string;
    view_attached: boolean;
    permissions: {
        edit_document: boolean;
        control_ui: boolean;
        allow_overwrite: boolean;
        file_roots: string[];
    };
    revision: string;
    document_id?: number | null;
    capabilities_summary?: {
        edit: boolean;
        control_ui: boolean;
        files: string[];
        history_backend: "host" | "local" | string;
        transport_control: boolean;
    };
    bound_sessions?: number;
    is_current?: boolean;
}

/** Status snapshot returned by the plug-in MCP Hub commands. */
export interface PluginMcpStatus {
    ok: boolean;
    surface: "plugin";
    enabled: boolean;
    port?: number | null;
    endpoint?: string | null;
    token_enabled?: boolean;
    auth_required?: boolean;
    capabilities?: AgentAccessStatusCapabilities;
    targets: PluginMcpTarget[];
    guide_version?: string;
    pid?: number;
    host?: string;
    current_target_id?: string | null;
    activity?: McpActivity;
    recent_operations?: McpActivityRecord[];
    client_config?: Record<string, unknown> | null;
    client_config_stdio?: Record<string, unknown> | null;
    message?: string;
    code?: string;
}

/** Partial document permission update accepted by the plug-in MCP dialog. */
export interface PluginMcpPermissionsPatch {
    edit_document?: boolean;
    control_ui?: boolean;
    allow_overwrite?: boolean;
    file_roots?: string[];
}

/** Non-permission preferences accepted by the plug-in MCP dialog. */
export interface PluginMcpPreferencesPatch {
    token_enabled?: boolean;
}

export const pluginMcpApi = {
    status: () => invoke<PluginMcpStatus>("plugin_mcp_status"),
    enable: () => invoke<PluginMcpStatus>("plugin_mcp_enable"),
    disable: () => invoke<PluginMcpStatus>("plugin_mcp_disable"),
    setPreferences: (patch: PluginMcpPreferencesPatch) =>
        invoke<PluginMcpStatus>("plugin_mcp_set_preferences", patch),
    setPermissions: (targetId: string | null, permissions: PluginMcpPermissionsPatch) =>
        invoke<PluginMcpStatus>("plugin_mcp_set_permissions", targetId, permissions),
    testConnection: () => invoke<McpConnectionTest>("plugin_mcp_test_connection"),
    guideInfo: () => invoke<McpGuideInfo>("plugin_mcp_guide_info"),
    openDocs: () => invoke<{ ok: boolean; doc_path?: string }>("plugin_mcp_open_docs"),
    undoLastAgentStep: () => invoke<Record<string, unknown>>("plugin_mcp_undo_last_agent_step"),
    pickDirectory: () =>
        invoke<{ ok: boolean; canceled?: boolean; path?: string }>("pick_directory"),
};
