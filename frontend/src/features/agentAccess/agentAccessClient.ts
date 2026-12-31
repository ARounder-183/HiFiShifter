/**
 * One client per surface. The store and dialog never branch on `surface`:
 * each factory maps the shared Agent access operations onto that host's API.
 */
import { fileBrowserApi } from "../../services/api/fileBrowser";
import {
    mcpApi,
    pluginMcpApi,
    type McpConnectionTest,
    type McpGuideInfo,
    type McpStatus,
    type PluginMcpStatus,
} from "../../services/api/mcp";
import {
    errorText,
    type AgentAccessPermissionsPatch,
    type AgentAccessPreferencesPatch,
    type AgentAccessSurface,
} from "./agentAccessModel";

export interface AgentAccessClient {
    readonly surface: AgentAccessSurface;
    status(): Promise<McpStatus | PluginMcpStatus>;
    guideInfo(): Promise<McpGuideInfo>;
    setEnabled(enabled: boolean): Promise<McpStatus | PluginMcpStatus>;
    setPermissions(
        targetId: string | null,
        patch: AgentAccessPermissionsPatch,
    ): Promise<McpStatus | PluginMcpStatus>;
    setPreferences(patch: AgentAccessPreferencesPatch): Promise<McpStatus | PluginMcpStatus>;
    pickDirectory(): Promise<{ ok: boolean; path?: string; canceled?: boolean }>;
    testConnection(): Promise<McpConnectionTest>;
    openDocs(docPath: string | null): Promise<boolean>;
    undoLastAgentEdit(): Promise<{ ok: boolean; message?: string }>;
}

export function createAppAgentAccessClient(): AgentAccessClient {
    return {
        surface: "app",
        status: () => mcpApi.status(),
        guideInfo: () => mcpApi.guideInfo(),
        setEnabled: (enabled) => mcpApi.setEnabled(enabled),
        setPermissions: (_targetId, patch) =>
            mcpApi.setPermissions({
                ...(patch.edit !== undefined ? { editProject: patch.edit } : {}),
                ...(patch.controlUi !== undefined ? { controlUi: patch.controlUi } : {}),
                ...(patch.overwrite !== undefined ? { allowOverwrite: patch.overwrite } : {}),
                ...(patch.fileRoots !== undefined ? { fileRoots: patch.fileRoots } : {}),
            }),
        setPreferences: (patch) => mcpApi.setPreferences(patch),
        pickDirectory: () => mcpApi.pickDirectory(),
        testConnection: () => mcpApi.testConnection(),
        openDocs: async (docPath) => {
            if (!docPath) return false;
            await fileBrowserApi.openPathWithDefaultApp(docPath);
            return true;
        },
        undoLastAgentEdit: async () => {
            try {
                const [{ store }, { undoRemote }] = await Promise.all([
                    import("../../app/store"),
                    import("../session/sessionSlice"),
                ]);
                await store.dispatch(undoRemote()).unwrap();
                return { ok: true };
            } catch (error) {
                return { ok: false, message: errorText(error) };
            }
        },
    };
}

export function createPluginAgentAccessClient(): AgentAccessClient {
    return {
        surface: "plugin",
        status: () => pluginMcpApi.status(),
        guideInfo: () => pluginMcpApi.guideInfo(),
        setEnabled: (enabled) => (enabled ? pluginMcpApi.enable() : pluginMcpApi.disable()),
        setPermissions: (targetId, patch) => {
            if (!targetId) throw new Error("The plug-in target is no longer available");
            return pluginMcpApi.setPermissions(targetId, {
                ...(patch.edit !== undefined ? { edit_document: patch.edit } : {}),
                ...(patch.controlUi !== undefined ? { control_ui: patch.controlUi } : {}),
                ...(patch.overwrite !== undefined ? { allow_overwrite: patch.overwrite } : {}),
                ...(patch.fileRoots !== undefined ? { file_roots: patch.fileRoots } : {}),
            });
        },
        setPreferences: async (patch) => {
            if (patch.startOnLaunch !== undefined || patch.preferredPort !== undefined) {
                throw new Error("This preference is only available in the standalone App");
            }
            return pluginMcpApi.setPreferences({
                ...(patch.tokenEnabled !== undefined ? { token_enabled: patch.tokenEnabled } : {}),
            });
        },
        pickDirectory: () => pluginMcpApi.pickDirectory(),
        testConnection: () => pluginMcpApi.testConnection(),
        openDocs: async () => {
            await pluginMcpApi.openDocs();
            return true;
        },
        undoLastAgentEdit: async () => {
            try {
                const result = (await pluginMcpApi.undoLastAgentStep()) as {
                    ok?: boolean;
                    message?: string;
                };
                if (result?.ok === false) {
                    return {
                        ok: false,
                        message: result.message ?? "The plug-in could not undo the Agent step",
                    };
                }
                return { ok: true };
            } catch (error) {
                return { ok: false, message: errorText(error) };
            }
        },
    };
}
