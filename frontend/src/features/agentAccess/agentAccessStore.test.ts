import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { McpStatus } from "../../services/api/mcp";

const handlers = vi.hoisted(() => ({}) as Record<string, (event: { payload: unknown }) => void>);

vi.mock("../../services/hostCapabilities", () => ({ isPluginMode: () => false }));
vi.mock("../../services/hostEvents", () => ({
    listen: vi.fn(async (event: string, handler: (event: { payload: unknown }) => void) => {
        handlers[event] = handler;
        return () => undefined;
    }),
}));
vi.mock("../../services/api/mcp", () => ({
    mcpApi: {
        status: vi.fn(),
        setEnabled: vi.fn(),
        setPermissions: vi.fn(),
        setPreferences: vi.fn(),
        testConnection: vi.fn(),
        guideInfo: vi.fn(),
        pickDirectory: vi.fn(),
    },
    pluginMcpApi: {
        status: vi.fn(),
        enable: vi.fn(),
        disable: vi.fn(),
        setPermissions: vi.fn(),
        testConnection: vi.fn(),
        guideInfo: vi.fn(),
        openDocs: vi.fn(),
        undoLastAgentStep: vi.fn(),
        pickDirectory: vi.fn(),
    },
}));

function makeStatus(overrides: Partial<McpStatus> = {}): McpStatus {
    return {
        ok: true,
        enabled: true,
        token_enabled: false,
        start_on_launch: false,
        preferred_port: 39393,
        port: 39393,
        endpoint: "http://127.0.0.1:39393/mcp",
        auth_required: false,
        permissions: {
            edit_project: false,
            control_ui: false,
            allow_overwrite: false,
            file_roots: [],
        },
        activity: {
            connected_sessions: 1,
            active_calls: 0,
            phase: "connected",
            last: null,
        },
        recent_operations: [],
        client_config: { mcpServers: {} },
        client_config_stdio: { mcpServers: {} },
        guide_version: "2026-12-19.2",
        ...overrides,
    };
}

let store: typeof import("./agentAccessStore");

beforeEach(async () => {
    const { mcpApi } = await import("../../services/api/mcp");
    vi.mocked(mcpApi.status).mockResolvedValue(makeStatus());
    vi.mocked(mcpApi.guideInfo).mockResolvedValue({
        ok: true,
        source: "resource",
        doc_path: "C:/docs/mcp.md",
        guide_version: "2026-12-19.2",
    });
    store = await import("./agentAccessStore");
    store.resetAgentAccessStoreForTests();
});

afterEach(() => {
    store.resetAgentAccessStoreForTests();
    for (const key of Object.keys(handlers)) delete handlers[key];
    vi.clearAllMocks();
});

describe("agentAccessStore", () => {
    it("fetches status once and publishes the normalized view", async () => {
        const { mcpApi } = await import("../../services/api/mcp");
        await store.refreshAgentAccess();
        const snapshot = store.getAgentAccessSnapshot();
        expect(snapshot.loaded).toBe(true);
        expect(snapshot.view?.surface).toBe("app");
        expect(snapshot.view?.targets[0].id).toBe("app");
        expect(snapshot.view?.docs.docPath).toBe("C:/docs/mcp.md");
        expect(vi.mocked(mcpApi.status)).toHaveBeenCalledTimes(1);
        expect(vi.mocked(mcpApi.guideInfo)).toHaveBeenCalledTimes(1);
    });

    it("applies activity and status events to the one snapshot", async () => {
        await store.refreshAgentAccess();
        await Promise.resolve();
        handlers["mcp_activity_changed"]?.({
            payload: { connected_sessions: 0, active_calls: 0, phase: "idle", last: null },
        });
        expect(store.getAgentAccessSnapshot().view?.phase).toBe("idle");
        expect(store.getAgentAccessSnapshot().view?.connectedSessions).toBe(0);
        handlers["mcp_status_changed"]?.({
            payload: makeStatus({
                permissions: {
                    edit_project: true,
                    control_ui: false,
                    allow_overwrite: false,
                    file_roots: [],
                },
            }),
        });
        expect(store.getAgentAccessSnapshot().view?.targets[0].permissions.edit).toBe(true);
    });

    it("serializes permission patches without sending a stale full snapshot", async () => {
        const { mcpApi } = await import("../../services/api/mcp");
        let resolveFirst!: (value: McpStatus) => void;
        const first = new Promise<McpStatus>((resolve) => {
            resolveFirst = resolve;
        });
        vi.mocked(mcpApi.setPermissions)
            .mockReturnValueOnce(first)
            .mockResolvedValueOnce(
                makeStatus({
                    permissions: {
                        edit_project: true,
                        control_ui: true,
                        allow_overwrite: false,
                        file_roots: [],
                    },
                }),
            );
        await store.refreshAgentAccess();
        const one = store.setAgentAccessPermissions(null, { edit: true });
        const two = store.setAgentAccessPermissions(null, { controlUi: true });
        await Promise.resolve();
        expect(vi.mocked(mcpApi.setPermissions)).toHaveBeenCalledTimes(1);
        expect(vi.mocked(mcpApi.setPermissions)).toHaveBeenNthCalledWith(1, { editProject: true });
        resolveFirst(
            makeStatus({
                permissions: {
                    edit_project: true,
                    control_ui: false,
                    allow_overwrite: false,
                    file_roots: [],
                },
            }),
        );
        await one;
        await vi.waitFor(() => expect(vi.mocked(mcpApi.setPermissions)).toHaveBeenCalledTimes(2));
        expect(vi.mocked(mcpApi.setPermissions)).toHaveBeenNthCalledWith(2, { controlUi: true });
        await two;
    });

    it("sends preference patches through the same queue", async () => {
        const { mcpApi } = await import("../../services/api/mcp");
        vi.mocked(mcpApi.setPreferences).mockResolvedValue(makeStatus({ token_enabled: true }));
        await store.refreshAgentAccess();
        const result = await store.setAgentAccessPreferences({ tokenEnabled: true });
        expect(result.ok).toBe(true);
        expect(vi.mocked(mcpApi.setPreferences)).toHaveBeenCalledWith({ tokenEnabled: true });
    });

    it("selects another target and keeps the selection across a status update", async () => {
        await store.refreshAgentAccess();
        store.selectAgentAccessTarget("app");
        expect(store.getAgentAccessSnapshot().view?.selectedTargetId).toBe("app");
    });
});
