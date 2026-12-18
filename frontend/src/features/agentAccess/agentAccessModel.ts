/**
 * Surface-neutral view model for the Agent MCP dialog and activity indicator.
 *
 * The App and the plug-in emit different status JSON (`edit_project` vs
 * `edit_document`, one implicit project vs a target list, HTTP-first vs
 * stdio-first). Components must not learn either shape: they consume this
 * normalized view only.
 */
import type {
    McpActivity,
    McpActivityRecord,
    McpGuideInfo,
    McpStatus,
    PluginMcpStatus,
    PluginMcpTarget,
} from "../../services/api/mcp";

export type AgentAccessSurface = "app" | "plugin";
export type AgentAccessPhase =
    "idle" | "connected" | "editing" | "rendering" | "waiting" | "stopping";
export type AgentAccessTargetKind = "project" | "ara-document" | "capture";
export type AgentAccessHistoryBackend = "local" | "host";
export type AgentAccessDocSource = "resource" | "embedded" | "repo" | "missing";

export interface AgentAccessPermissions {
    edit: boolean;
    controlUi: boolean;
    overwrite: boolean;
    fileRoots: string[];
    privateRoot: string | null;
}

export interface AgentAccessTarget {
    id: string;
    name: string;
    kind: AgentAccessTargetKind;
    selected: boolean;
    permissions: AgentAccessPermissions;
    historyBackend: AgentAccessHistoryBackend;
    revision: string | null;
    hostKind: string | null;
    viewAttached: boolean;
    boundSessions: number;
    isCurrent: boolean;
    documentId: number | null;
}

/** A successful `hfs_edit` shown under “Recent changes”. */
export interface AgentAccessRecord {
    id: string;
    tool: string;
    label: string | null;
    ok: boolean;
    code: string | null;
    atMs: number;
}

export interface AgentAccessDocs {
    available: boolean;
    source: AgentAccessDocSource;
    docPath: string | null;
    guideRoot: string | null;
    resourceDir: string | null;
    guideVersion: string | null;
    markdown: string | null;
    topics: string[];
}

export interface AgentAccessCapabilities {
    startupPreferences: boolean;
    portPreference: boolean;
    tokenPreference: boolean;
    multipleTargets: boolean;
}

export interface AgentAccessConnection {
    port: number | null;
    endpoint: string | null;
    tokenEnabled: boolean;
    tokenRequired: boolean;
    startOnLaunch: boolean;
    preferredPort: number | null;
    clientConfig: Record<string, unknown> | null;
    clientConfigStdio: Record<string, unknown> | null;
    stdioConfigHint: string | null;
    appExecutable: string | null;
}

export interface AgentAccessDiagnostics {
    host: string | null;
    pid: number | null;
}

export interface AgentAccessView {
    surface: AgentAccessSurface;
    enabled: boolean;
    phase: AgentAccessPhase;
    connectedSessions: number;
    targets: AgentAccessTarget[];
    selectedTargetId: string | null;
    currentTargetId: string | null;
    recentEdits: AgentAccessRecord[];
    docs: AgentAccessDocs;
    capabilities: AgentAccessCapabilities;
    connection: AgentAccessConnection;
    diagnostics: AgentAccessDiagnostics;
}

/** Patch shape the store speaks; mapped to each backend's field names. */
export interface AgentAccessPermissionsPatch {
    edit?: boolean;
    controlUi?: boolean;
    overwrite?: boolean;
    fileRoots?: string[];
}

export interface AgentAccessPreferencesPatch {
    tokenEnabled?: boolean;
    startOnLaunch?: boolean;
    preferredPort?: number | null;
}

function activityPhase(activity: McpActivity | undefined): AgentAccessPhase {
    return activity?.phase ?? "idle";
}

function toRecentEdits(records: McpActivityRecord[] | undefined): AgentAccessRecord[] {
    return (records ?? [])
        .filter((record) => record.tool === "hfs_edit" && record.ok !== false)
        .map((record, index) => ({
            id: `${record.at_ms ?? 0}-${index}`,
            tool: record.tool,
            label: record.label ?? null,
            ok: true,
            code: record.code ?? null,
            atMs: record.at_ms ?? 0,
        }));
}

function toDocs(
    surface: AgentAccessSurface,
    statusGuideVersion: string | undefined,
    guide: McpGuideInfo | null | undefined,
): AgentAccessDocs {
    const source = guide?.source ?? (surface === "plugin" ? "embedded" : "missing");
    const docPath = guide?.doc_path ?? null;
    const markdown = guide?.markdown ?? null;
    const guideVersion = guide?.guide_version ?? statusGuideVersion ?? null;
    return {
        available: Boolean(
            docPath ||
            markdown ||
            source === "resource" ||
            source === "repo" ||
            source === "embedded",
        ),
        source,
        docPath,
        guideRoot: guide?.guide_root ?? null,
        resourceDir: guide?.resource_dir ?? null,
        guideVersion,
        markdown,
        topics: guide?.topics ?? [],
    };
}

function appView(status: McpStatus, guide: McpGuideInfo | null | undefined): AgentAccessView {
    const permissions = status.permissions;
    const target: AgentAccessTarget = {
        id: "app",
        name: "",
        kind: "project",
        selected: true,
        permissions: {
            edit: permissions?.edit_project ?? false,
            controlUi: permissions?.control_ui ?? false,
            overwrite: permissions?.allow_overwrite ?? false,
            fileRoots: permissions?.file_roots ?? [],
            privateRoot: permissions?.private_root ?? null,
        },
        historyBackend: "local",
        revision: null,
        hostKind: "app",
        viewAttached: true,
        boundSessions: 0,
        isCurrent: true,
        documentId: null,
    };
    return {
        surface: "app",
        enabled: status.enabled,
        phase: activityPhase(status.activity),
        connectedSessions: status.activity?.connected_sessions ?? 0,
        targets: [target],
        selectedTargetId: "app",
        currentTargetId: "app",
        recentEdits: toRecentEdits(status.recent_operations),
        docs: toDocs("app", status.guide_version, guide),
        capabilities: {
            startupPreferences: true,
            portPreference: true,
            tokenPreference: true,
            multipleTargets: false,
        },
        connection: {
            port: status.port ?? null,
            endpoint: status.endpoint ?? null,
            tokenEnabled: status.token_enabled ?? false,
            tokenRequired: status.auth_required ?? false,
            startOnLaunch: status.start_on_launch ?? false,
            preferredPort: status.preferred_port ?? null,
            clientConfig: status.client_config ?? null,
            clientConfigStdio: status.client_config_stdio ?? null,
            stdioConfigHint: null,
            appExecutable: null,
        },
        diagnostics: { host: null, pid: null },
    };
}

function targetKind(kind: string): AgentAccessTargetKind {
    if (kind === "capture") return "capture";
    if (kind === "ara-document") return "ara-document";
    return "project";
}

function pluginTarget(target: PluginMcpTarget, currentTargetId: string | null): AgentAccessTarget {
    const summary = target.capabilities_summary;
    return {
        id: target.target_id,
        name: target.name,
        kind: targetKind(target.kind),
        selected: target.target_id === currentTargetId,
        permissions: {
            edit: target.permissions.edit_document,
            controlUi: target.permissions.control_ui,
            overwrite: target.permissions.allow_overwrite,
            fileRoots: target.permissions.file_roots,
            privateRoot: null,
        },
        historyBackend: summary?.history_backend === "host" ? "host" : "local",
        revision: target.revision ?? null,
        hostKind: target.host_kind ?? null,
        viewAttached: Boolean(target.view_attached),
        boundSessions: target.bound_sessions ?? 0,
        isCurrent: Boolean(target.is_current),
        documentId: target.document_id ?? null,
    };
}

function pluginView(
    status: PluginMcpStatus,
    guide: McpGuideInfo | null | undefined,
): AgentAccessView {
    const currentTargetId = status.current_target_id ?? null;
    const targets = (status.targets ?? []).map((target) => pluginTarget(target, currentTargetId));
    return {
        surface: "plugin",
        enabled: status.enabled,
        phase: activityPhase(status.activity),
        connectedSessions: status.activity?.connected_sessions ?? 0,
        targets,
        selectedTargetId: currentTargetId ?? targets[0]?.id ?? null,
        currentTargetId,
        recentEdits: toRecentEdits(status.recent_operations),
        docs: toDocs("plugin", status.guide_version, guide),
        capabilities: {
            startupPreferences: false,
            portPreference: false,
            tokenPreference: false,
            multipleTargets: true,
        },
        connection: {
            port: status.port ?? null,
            endpoint: status.endpoint ?? null,
            tokenEnabled: true,
            tokenRequired: status.token_required ?? true,
            startOnLaunch: false,
            preferredPort: null,
            clientConfig: status.client_config ?? null,
            clientConfigStdio: status.client_config_stdio ?? null,
            stdioConfigHint: status.stdio_config_hint ?? null,
            appExecutable: status.app_executable ?? null,
        },
        diagnostics: { host: status.host ?? null, pid: status.pid ?? null },
    };
}

/** Normalize either surface's status JSON into the one UI view model. */
export function toAgentAccessView(
    surface: AgentAccessSurface,
    status: McpStatus | PluginMcpStatus,
    guide: McpGuideInfo | null | undefined,
): AgentAccessView {
    if (surface === "plugin") return pluginView(status as PluginMcpStatus, guide);
    return appView(status as McpStatus, guide);
}

/** The target whose permissions the dialog is editing. */
export function selectedAgentAccessTarget(view: AgentAccessView | null): AgentAccessTarget | null {
    if (!view) return null;
    return (
        view.targets.find((target) => target.id === view.selectedTargetId) ??
        view.targets[0] ??
        null
    );
}

/**
 * Keep a valid selection across status updates: the chosen target survives if
 * it still exists, otherwise fall back to the session's current target and then
 * to the first target.
 */
export function mergeAgentAccessSelection(
    view: AgentAccessView,
    selectedTargetId: string | null,
): AgentAccessView {
    const ids = new Set(view.targets.map((target) => target.id));
    const fallback =
        view.currentTargetId && ids.has(view.currentTargetId)
            ? view.currentTargetId
            : (view.targets[0]?.id ?? null);
    const chosen = selectedTargetId && ids.has(selectedTargetId) ? selectedTargetId : fallback;
    return {
        ...view,
        selectedTargetId: chosen,
        targets: view.targets.map((target) => ({
            ...target,
            selected: target.id === chosen,
        })),
    };
}
