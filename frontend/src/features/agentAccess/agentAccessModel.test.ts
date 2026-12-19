import { describe, expect, it } from "vitest";

import type { McpStatus, PluginMcpStatus } from "../../services/api/mcp";
import {
    agentAccessAccessToken,
    agentAccessConnectInfo,
    errorText,
    mergeAgentAccessSelection,
    selectedAgentAccessTarget,
    toAgentAccessView,
} from "./agentAccessModel";

function appStatus(overrides: Partial<McpStatus> = {}): McpStatus {
    return {
        ok: true,
        enabled: true,
        token_enabled: true,
        start_on_launch: false,
        preferred_port: 39393,
        port: 39393,
        endpoint: "http://127.0.0.1:39393/mcp",
        auth_required: true,
        capabilities: {
            token_preference: true,
            startup_preferences: true,
            port_preference: true,
            multiple_targets: false,
        },
        permissions: {
            edit_project: true,
            control_ui: false,
            allow_overwrite: true,
            file_roots: ["D:/audio"],
            private_root: "D:/private",
        },
        activity: {
            connected_sessions: 1,
            active_calls: 0,
            phase: "connected",
            last: null,
        },
        recent_operations: [
            { tool: "hfs_edit", label: "shift curve", ok: true, at_ms: 10 },
            { tool: "hfs_get_context", label: "read", ok: true, at_ms: 20 },
            { tool: "hfs_edit", label: "bad edit", ok: false, at_ms: 30 },
        ],
        guide_version: "2026-12-19.2",
        client_config: { mcpServers: {} },
        client_config_stdio: { mcpServers: {} },
        ...overrides,
    };
}

function pluginStatus(overrides: Partial<PluginMcpStatus> = {}): PluginMcpStatus {
    return {
        ok: true,
        surface: "plugin",
        enabled: true,
        port: 51234,
        endpoint: "http://127.0.0.1:51234/mcp",
        token_enabled: true,
        auth_required: true,
        capabilities: {
            token_preference: true,
            startup_preferences: false,
            port_preference: false,
            multiple_targets: true,
        },
        targets: [
            {
                target_id: "capture:1:7",
                name: "Capture 7",
                kind: "capture",
                host_kind: "capture",
                view_attached: true,
                permissions: {
                    edit_document: true,
                    control_ui: false,
                    allow_overwrite: false,
                    file_roots: ["D:/out"],
                },
                revision: "rev-1",
                capabilities_summary: {
                    edit: true,
                    control_ui: false,
                    files: ["D:/out"],
                    history_backend: "local",
                    transport_control: false,
                },
                bound_sessions: 2,
                is_current: true,
            },
            {
                target_id: "doc:1:3",
                name: "Song",
                kind: "ara-document",
                host_kind: "native",
                view_attached: false,
                permissions: {
                    edit_document: false,
                    control_ui: false,
                    allow_overwrite: false,
                    file_roots: [],
                },
                revision: "rev-2",
                capabilities_summary: {
                    edit: false,
                    control_ui: false,
                    files: [],
                    history_backend: "host",
                    transport_control: true,
                },
                bound_sessions: 0,
                is_current: false,
            },
        ],
        current_target_id: "capture:1:7",
        activity: {
            connected_sessions: 1,
            active_calls: 0,
            phase: "connected",
            last: null,
        },
        recent_operations: [],
        client_config: null,
        client_config_stdio: null,
        ...overrides,
    };
}

describe("toAgentAccessView", () => {
    it("normalizes the App status into one target with unified permission names", () => {
        const view = toAgentAccessView("app", appStatus(), {
            ok: true,
            source: "resource",
            doc_path: "C:/docs/mcp.md",
        });
        expect(view.surface).toBe("app");
        expect(view.targets).toHaveLength(1);
        expect(view.targets[0].id).toBe("app");
        expect(view.targets[0].kind).toBe("project");
        expect(view.targets[0].permissions).toEqual({
            edit: true,
            controlUi: false,
            overwrite: true,
            fileRoots: ["D:/audio"],
        });
        expect(view.capabilities).toEqual({
            startupPreferences: true,
            portPreference: true,
            tokenPreference: true,
            multipleTargets: false,
        });
        expect(view.docs.available).toBe(true);
        expect(view.docs.source).toBe("resource");
        expect(view.docs.docPath).toBe("C:/docs/mcp.md");
        expect(view.connection.tokenEnabled).toBe(true);
        expect(view.connection.tokenRequired).toBe(true);
    });

    it("normalizes plug-in targets and keeps the current target selected", () => {
        const view = toAgentAccessView("plugin", pluginStatus(), null);
        expect(view.surface).toBe("plugin");
        expect(view.targets.map((target) => target.id)).toEqual(["capture:1:7", "doc:1:3"]);
        expect(view.selectedTargetId).toBe("capture:1:7");
        expect(view.targets[0].permissions.edit).toBe(true);
        expect(view.targets[0].historyBackend).toBe("local");
        expect(view.targets[1].historyBackend).toBe("host");
        expect(view.targets[1].kind).toBe("ara-document");
        expect(view.capabilities.multipleTargets).toBe(true);
        expect(view.capabilities.startupPreferences).toBe(false);
        expect(view.connection.tokenEnabled).toBe(true);
        expect(view.connection.tokenRequired).toBe(true);
        expect(view.docs.source).toBe("embedded");
        expect(view.docs.available).toBe(true);
    });

    it("copies capabilities from the backend instead of inferring them from the surface", () => {
        const view = toAgentAccessView(
            "plugin",
            pluginStatus({
                token_enabled: false,
                auth_required: false,
                capabilities: {
                    token_preference: false,
                    startup_preferences: true,
                    port_preference: true,
                    multiple_targets: false,
                },
            }),
            null,
        );
        expect(view.connection.tokenEnabled).toBe(false);
        expect(view.connection.tokenRequired).toBe(false);
        expect(view.capabilities).toEqual({
            startupPreferences: true,
            portPreference: true,
            tokenPreference: false,
            multipleTargets: false,
        });
    });

    it("keeps only successful hfs_edit records for the recent-changes list", () => {
        const view = toAgentAccessView("app", appStatus(), null);
        expect(view.recentEdits).toHaveLength(1);
        expect(view.recentEdits[0].label).toBe("shift curve");
        expect(view.recentEdits[0].tool).toBe("hfs_edit");
    });

    it("reports missing docs only when no path, markdown or bundle source exists", () => {
        const view = toAgentAccessView("app", appStatus(), { ok: true, source: "missing" });
        expect(view.docs.available).toBe(false);
        expect(view.docs.source).toBe("missing");
    });

    it("keeps a valid selection and falls back to the current target", () => {
        const view = toAgentAccessView("plugin", pluginStatus(), null);
        expect(selectedAgentAccessTarget(view)?.id).toBe("capture:1:7");
        const switched = mergeAgentAccessSelection(view, "doc:1:3");
        expect(switched.selectedTargetId).toBe("doc:1:3");
        expect(switched.targets.find((target) => target.id === "doc:1:3")?.selected).toBe(true);
        const stale = mergeAgentAccessSelection(view, "missing:target");
        expect(stale.selectedTargetId).toBe("capture:1:7");
    });

    it("formats thrown objects without [object Object]", () => {
        expect(errorText({ code: "MCP_BIND_FAILED", message: "port busy" })).toBe("port busy");
        expect(errorText({ code: "MCP_BIND_FAILED" })).toBe("MCP_BIND_FAILED");
        expect(errorText(new Error("boom"))).toBe("boom");
    });
});

describe("agentAccessConnectInfo", () => {
    it("maps copy-ready configs to the fields an Agent form asks for", () => {
        const view = toAgentAccessView(
            "app",
            appStatus({
                client_config: {
                    mcpServers: {
                        HiFiShifter: {
                            url: "http://127.0.0.1:39393/mcp",
                            headers: { Authorization: "Bearer secret-token" },
                        },
                    },
                },
                client_config_stdio: {
                    mcpServers: {
                        HiFiShifter: {
                            command: "C:/Program Files/HiFiShifter/HiFiShifter.exe",
                            args: ["--mcp-stdio"],
                        },
                    },
                },
            }),
            null,
        );
        expect(agentAccessConnectInfo(view)).toEqual({
            serverName: "HiFiShifter",
            command: "C:/Program Files/HiFiShifter/HiFiShifter.exe",
            args: "--mcp-stdio",
            url: "http://127.0.0.1:39393/mcp",
            authRequired: true,
        });
        expect(agentAccessAccessToken(view)).toBe("secret-token");
    });

    it("falls back to the surface name and reports no command without a stdio config", () => {
        const view = toAgentAccessView("plugin", pluginStatus(), null);
        expect(agentAccessConnectInfo(view)).toEqual({
            serverName: "HiFiShifter-Plugin",
            command: null,
            args: null,
            url: "http://127.0.0.1:51234/mcp",
            authRequired: true,
        });
        expect(agentAccessAccessToken(view)).toBeNull();
    });
});
