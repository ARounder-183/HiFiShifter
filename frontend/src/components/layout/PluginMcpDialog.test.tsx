// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";

import { PluginMcpDialog } from "./PluginMcpDialog";
import { I18nProvider } from "../../i18n/I18nProvider";
import { enUS } from "../../i18n/en-US";
import type { PluginMcpStatus } from "../../services/api/mcp";

vi.mock("../../services/api/mcp", () => ({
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
    mcpApi: {},
}));
vi.mock("../../services/hostEvents", () => ({ listen: vi.fn(async () => () => {}) }));

class ResizeObserverStub {
    observe() {}
    unobserve() {}
    disconnect() {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

function makeStatus(overrides: Partial<PluginMcpStatus> = {}): PluginMcpStatus {
    return {
        ok: true,
        surface: "plugin",
        enabled: true,
        port: 51234,
        endpoint: "http://127.0.0.1:51234/mcp",
        token: "t0ken",
        token_required: true,
        targets: [
            {
                target_id: "capture:1:7",
                name: "Capture 7",
                kind: "capture",
                host_kind: "capture",
                view_attached: true,
                permissions: {
                    edit_document: false,
                    control_ui: false,
                    allow_overwrite: false,
                    file_roots: [],
                },
                revision: "plugin:1:capture:7:0:0:0:0:0:0",
                document_id: null,
                capabilities_summary: {
                    edit: false,
                    control_ui: false,
                    files: [],
                    history_backend: "local",
                    transport_control: false,
                },
                bound_sessions: 1,
                is_current: true,
            },
        ],
        current_target_id: "capture:1:7",
        activity: {
            mode: "edit",
            connected_sessions: 1,
            active_calls: 0,
            phase: "connected",
            last: null,
        },
        recent_operations: [
            { tool: "hfs_edit", label: "shift curve", ok: true, at_ms: 10, code: null },
        ],
        client_config: { mcpServers: {} },
        client_config_stdio: { mcpServers: {} },
        ...overrides,
    };
}

let container: HTMLDivElement;
let root: Root;

beforeEach(async () => {
    const { pluginMcpApi } = await import("../../services/api/mcp");
    vi.mocked(pluginMcpApi.status).mockResolvedValue(makeStatus());
    vi.mocked(pluginMcpApi.guideInfo).mockResolvedValue({
        ok: true,
        guide_version: "2026-12-19.1",
        markdown: "# Plugin guide\n\nCall hfs_list_targets first.",
    });
    localStorage.setItem("hifishifter.locale", "en-US");
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
});

afterEach(() => {
    act(() => root.unmount());
    container.remove();
    document.body.innerHTML = "";
    localStorage.removeItem("hifishifter.locale");
    vi.clearAllMocks();
});

async function renderDialog() {
    await act(async () => {
        root.render(
            <I18nProvider>
                <PluginMcpDialog open onOpenChange={() => undefined} />
            </I18nProvider>,
        );
    });
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 10));
    });
}

function buttonByText(text: string): HTMLButtonElement {
    const button = Array.from(document.body.querySelectorAll("button")).find(
        (element) => element.textContent?.trim() === text,
    );
    if (!button) throw new Error(`button not found: ${text}`);
    return button as HTMLButtonElement;
}

function switchByLabel(labelText: string): HTMLButtonElement {
    const label = Array.from(document.body.querySelectorAll("label")).find(
        (element) => element.textContent?.trim() === labelText,
    );
    if (!label) throw new Error(`label not found: ${labelText}`);
    const control = document.getElementById(label.htmlFor);
    if (!(control instanceof HTMLButtonElement)) throw new Error(`switch not found: ${labelText}`);
    return control;
}

describe("PluginMcpDialog", () => {
    it("shows the permission section right after enabling (current target stays set)", async () => {
        const { pluginMcpApi } = await import("../../services/api/mcp");
        vi.mocked(pluginMcpApi.status).mockResolvedValue(makeStatus({ enabled: false }));
        vi.mocked(pluginMcpApi.enable).mockResolvedValue(makeStatus());
        await renderDialog();
        expect(document.body.textContent).not.toContain(enUS.plugin_mcp_permission_edit);
        await act(async () => {
            buttonByText(enUS.plugin_mcp_enable).click();
        });
        await act(async () => {
            await new Promise((resolve) => setTimeout(resolve, 10));
        });
        expect(vi.mocked(pluginMcpApi.enable)).toHaveBeenCalledTimes(1);
        expect(document.body.textContent).toContain(enUS.plugin_mcp_permission_edit);
    });

    it("selects another target and saves its permissions by target_id", async () => {
        const { pluginMcpApi } = await import("../../services/api/mcp");
        const second = {
            ...makeStatus().targets[0],
            target_id: "doc:1:3",
            name: "HiFiShifter ARA document 3",
            kind: "ara-document",
            host_kind: "native",
            is_current: false,
            capabilities_summary: {
                edit: false,
                control_ui: false,
                files: [],
                history_backend: "host",
                transport_control: true,
            },
        };
        vi.mocked(pluginMcpApi.status).mockResolvedValue(
            makeStatus({ targets: [...makeStatus().targets, second] }),
        );
        vi.mocked(pluginMcpApi.setPermissions).mockResolvedValue(
            makeStatus({ targets: [...makeStatus().targets, second] }),
        );
        await renderDialog();
        await act(async () => {
            buttonByText(second.name).click();
        });
        const editSwitch = switchByLabel(enUS.plugin_mcp_permission_edit);
        await act(async () => {
            editSwitch.click();
        });
        await act(async () => {
            await new Promise((resolve) => setTimeout(resolve, 10));
        });
        expect(vi.mocked(pluginMcpApi.setPermissions)).toHaveBeenCalledWith("doc:1:3", {
            edit_document: true,
            control_ui: false,
            allow_overwrite: false,
            file_roots: [],
        });
    });

    it("shows activity, recent operations and the client configuration sections", async () => {
        await renderDialog();
        const text = document.body.textContent ?? "";
        expect(text).toContain(enUS.mcp_phase_connected);
        expect(text).toContain("hfs_edit");
        expect(text).toContain("shift curve");
        expect(text).toContain(enUS.plugin_mcp_step_client);
        expect(text).toContain(enUS.plugin_mcp_step_recent);
        expect(text).toContain(enUS.plugin_mcp_kind_capture);
        expect(text).toContain(enUS.plugin_mcp_this_document);
        expect(text).toContain(enUS.plugin_mcp_history_local);
        expect(text).toContain("edit off");
    });

    it("shows the embedded quick-start guide and its version", async () => {
        await renderDialog();
        expect(document.body.textContent).toContain(
            enUS.plugin_mcp_guide_version.replace("{version}", "2026-12-19.1"),
        );
        await act(async () => {
            buttonByText(enUS.mcp_open_docs).click();
        });
        expect(document.body.textContent).toContain("Call hfs_list_targets first.");
    });

    it("opens the bundled local guide when the plug-in resource has docs", async () => {
        const { pluginMcpApi } = await import("../../services/api/mcp");
        vi.mocked(pluginMcpApi.guideInfo).mockResolvedValue({
            ok: true,
            source: "resource",
            guide_version: "2026-12-19.1",
            markdown: "# Plugin guide",
            doc_path: "C:\\HiFiShifter\\docs\\mcp.md",
        });
        vi.mocked(pluginMcpApi.openDocs).mockResolvedValue({
            ok: true,
            doc_path: "C:\\HiFiShifter\\docs\\mcp.md",
        });
        await renderDialog();
        await act(async () => {
            buttonByText(enUS.mcp_open_docs).click();
        });
        expect(vi.mocked(pluginMcpApi.openDocs)).toHaveBeenCalledTimes(1);
    });
    it("shows an honest stdio placeholder when the app executable is unknown", async () => {
        const { pluginMcpApi } = await import("../../services/api/mcp");
        vi.mocked(pluginMcpApi.status).mockResolvedValue(
            makeStatus({ client_config_stdio: null, stdio_config_hint: "hint" }),
        );
        await renderDialog();
        expect(document.body.textContent).toContain(enUS.plugin_mcp_stdio_missing);
        expect(document.body.textContent).toContain("<path to HiFiShifter>");
    });

    it("disables undo for host-history targets and explains where to undo", async () => {
        const { pluginMcpApi } = await import("../../services/api/mcp");
        const target = {
            ...makeStatus().targets[0],
            kind: "ara-document",
            host_kind: "native",
            capabilities_summary: {
                edit: false,
                control_ui: false,
                files: [],
                history_backend: "host",
                transport_control: true,
            },
        };
        vi.mocked(pluginMcpApi.status).mockResolvedValue(makeStatus({ targets: [target] }));
        await renderDialog();
        expect(document.body.textContent).toContain(enUS.plugin_mcp_undo_in_daw);
        expect(buttonByText(enUS.mcp_undo_last_agent_step).disabled).toBe(true);
    });
});
