import { describe, expect, it, vi } from "vitest";

vi.mock("../../services/api/mcp", () => ({
    mcpApi: {
        status: vi.fn(),
        guideInfo: vi.fn(),
        setEnabled: vi.fn(),
        setPermissions: vi.fn(async () => ({ ok: true, enabled: true })),
        setPreferences: vi.fn(),
        pickDirectory: vi.fn(),
        testConnection: vi.fn(),
    },
    pluginMcpApi: {
        status: vi.fn(),
        guideInfo: vi.fn(),
        enable: vi.fn(),
        disable: vi.fn(),
        setPermissions: vi.fn(async () => ({ ok: true, enabled: true, targets: [] })),
        setPreferences: vi.fn(async () => ({ ok: true, enabled: true, targets: [] })),
        pickDirectory: vi.fn(),
        testConnection: vi.fn(),
        openDocs: vi.fn(),
        undoLastAgentStep: vi.fn(),
    },
}));
vi.mock("../../services/api/fileBrowser", () => ({
    fileBrowserApi: { openPathWithDefaultApp: vi.fn(async () => undefined) },
}));

import { mcpApi, pluginMcpApi } from "../../services/api/mcp";
import { createAppAgentAccessClient, createPluginAgentAccessClient } from "./agentAccessClient";

describe("agentAccessClient", () => {
    it("maps App permission patches onto the App API", async () => {
        const client = createAppAgentAccessClient();
        await client.setPermissions("app", { edit: true, overwrite: true });
        expect(vi.mocked(mcpApi.setPermissions)).toHaveBeenCalledWith({
            editProject: true,
            allowOverwrite: true,
        });
    });

    it("maps plug-in permission and preference patches onto snake_case fields", async () => {
        const client = createPluginAgentAccessClient();
        await client.setPermissions("doc:1:7", { edit: true, fileRoots: ["D:/out"] });
        expect(vi.mocked(pluginMcpApi.setPermissions)).toHaveBeenCalledWith("doc:1:7", {
            edit_document: true,
            file_roots: ["D:/out"],
        });
        await client.setPreferences({ tokenEnabled: true });
        expect(vi.mocked(pluginMcpApi.setPreferences)).toHaveBeenCalledWith({
            token_enabled: true,
        });
    });

    it("refuses App-only preferences on the plug-in client", async () => {
        const client = createPluginAgentAccessClient();
        await expect(client.setPreferences({ startOnLaunch: true })).rejects.toThrow(
            "standalone App",
        );
    });
});
