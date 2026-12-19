// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";

import { AgentAccessDialog } from "./AgentAccessDialog";
import { I18nProvider } from "../../i18n/I18nProvider";
import { enUS } from "../../i18n/en-US";
import sessionReducer from "../../features/session/sessionSlice";
import keybindingsReducer from "../../features/keybindings/keybindingsSlice";
import type { McpStatus, PluginMcpStatus } from "../../services/api/mcp";

const mode = vi.hoisted(() => ({ plugin: false }));

vi.mock("../../services/api/mcp", () => ({
    mcpApi: {
        status: vi.fn(),
        setEnabled: vi.fn(),
        setPreferences: vi.fn(),
        setPermissions: vi.fn(),
        testConnection: vi.fn(),
        guideInfo: vi.fn(),
        pickDirectory: vi.fn(),
    },
    pluginMcpApi: {
        status: vi.fn(),
        enable: vi.fn(),
        disable: vi.fn(),
        setPreferences: vi.fn(),
        setPermissions: vi.fn(),
        testConnection: vi.fn(),
        guideInfo: vi.fn(),
        openDocs: vi.fn(),
        undoLastAgentStep: vi.fn(),
        pickDirectory: vi.fn(),
    },
}));
vi.mock("../../services/hostEvents", () => ({ listen: vi.fn(async () => () => {}) }));
vi.mock("../../services/hostCapabilities", () => ({ isPluginMode: () => mode.plugin }));
vi.mock("../../services/api/fileBrowser", () => ({
    fileBrowserApi: { openPathWithDefaultApp: vi.fn(async () => undefined) },
}));

class ResizeObserverStub {
    observe() {}
    unobserve() {}
    disconnect() {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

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
        capabilities: {
            token_preference: true,
            startup_preferences: true,
            port_preference: true,
            multiple_targets: false,
        },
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
        client_config: { mcpServers: { HiFiShifter: { url: "http://127.0.0.1:39393/mcp" } } },
        client_config_stdio: {
            mcpServers: {
                HiFiShifter: {
                    command: "C:/Program Files/HiFiShifter/HiFiShifter.exe",
                    args: ["--mcp-stdio"],
                },
            },
        },
        guide_version: "2026-12-19.2",
        ...overrides,
    };
}

function makePluginStatus(overrides: Partial<PluginMcpStatus> = {}): PluginMcpStatus {
    return {
        ok: true,
        surface: "plugin",
        enabled: true,
        port: 51234,
        endpoint: "http://127.0.0.1:51234/mcp",
        token_enabled: false,
        auth_required: false,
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
                    edit_document: false,
                    control_ui: false,
                    allow_overwrite: false,
                    file_roots: [],
                },
                revision: "plugin:1:capture:7:0",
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

function deferred<T>() {
    let resolve!: (value: T) => void;
    const promise = new Promise<T>((res) => {
        resolve = res;
    });
    return { promise, resolve };
}

let container: HTMLDivElement;
let root: Root;
let storeModule: typeof import("../../features/agentAccess/agentAccessStore");

beforeEach(async () => {
    mode.plugin = false;
    const { mcpApi, pluginMcpApi } = await import("../../services/api/mcp");
    vi.mocked(mcpApi.status).mockResolvedValue(makeStatus());
    vi.mocked(mcpApi.guideInfo).mockResolvedValue({
        ok: true,
        source: "resource",
        doc_path: "C:/docs/mcp.md",
        guide_version: "2026-12-19.2",
    });
    vi.mocked(pluginMcpApi.status).mockResolvedValue(makePluginStatus());
    vi.mocked(pluginMcpApi.guideInfo).mockResolvedValue({
        ok: true,
        source: "embedded",
        guide_version: "2026-12-19.2",
        markdown: "# Plugin guide\n\nCall hfs_list_targets first.",
    });
    storeModule = await import("../../features/agentAccess/agentAccessStore");
    storeModule.resetAgentAccessStoreForTests();
    localStorage.setItem("hifishifter.locale", "en-US");
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
});

afterEach(() => {
    act(() => root.unmount());
    storeModule.resetAgentAccessStoreForTests();
    container.remove();
    document.body.innerHTML = "";
    localStorage.removeItem("hifishifter.locale");
    vi.clearAllMocks();
});

async function renderDialog(onOpenChange: (open: boolean) => void = () => undefined) {
    const store = configureStore({
        reducer: { session: sessionReducer, keybindings: keybindingsReducer },
    });
    await act(async () => {
        root.render(
            <Provider store={store}>
                <I18nProvider>
                    <AgentAccessDialog open onOpenChange={onOpenChange} />
                </I18nProvider>
            </Provider>,
        );
    });
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 20));
    });
}

function buttonByText(text: string): HTMLButtonElement {
    const button = Array.from(document.body.querySelectorAll("button")).find(
        (element) => element.textContent?.trim() === text,
    );
    if (!button) throw new Error(`button not found: ${text}`);
    return button as HTMLButtonElement;
}

function buttonByAriaLabel(label: string): HTMLButtonElement {
    const button = Array.from(document.body.querySelectorAll("button")).find(
        (element) => element.getAttribute("aria-label") === label,
    );
    if (!button) throw new Error(`button not found: ${label}`);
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

describe("AgentAccessDialog (App)", () => {
    it("shows only the simple default view until advanced settings is opened", async () => {
        await renderDialog();
        const text = document.body.textContent ?? "";
        expect(text).toContain(enUS.agent_access_enable);
        expect(text).toContain(enUS.agent_access_permission_edit);
        expect(text).toContain(enUS.agent_access_copy_config);
        expect(text).toContain(enUS.agent_access_open_docs);
        expect(text).toContain(enUS.agent_access_advanced);
        expect(text).not.toContain(enUS.agent_access_token);
        expect(text).not.toContain(enUS.agent_access_port);
        expect(text).not.toContain(enUS.agent_access_test_connection);

        await act(async () => {
            buttonByText(enUS.agent_access_advanced).click();
        });
        const opened = document.body.textContent ?? "";
        expect(opened).toContain(enUS.agent_access_token);
        expect(opened).toContain(enUS.agent_access_port);
        expect(opened).toContain(enUS.agent_access_test_connection);
        expect(opened).toContain(enUS.agent_access_copy_http);
        expect(opened).toContain(enUS.agent_access_copy_stdio);
        expect(document.body.querySelector("select")).toBeNull();
        expect(document.body.querySelector("textarea")).toBeNull();
        expect(opened).not.toContain("Connection type");
        expect(opened).not.toContain("Diagnostics");
        expect(opened).not.toContain("Example prompt");
    });

    it("shows the Agent-form fields and copies individual values", async () => {
        const writeText = vi.fn(async () => undefined);
        Object.defineProperty(navigator, "clipboard", {
            value: { writeText },
            configurable: true,
        });
        await renderDialog();
        const text = document.body.textContent ?? "";
        expect(text).toContain(enUS.agent_access_connect_title);
        expect(text).toContain(enUS.agent_access_connect_command);
        expect(text).toContain(enUS.agent_access_connect_args);
        expect(text).toContain("C:/Program Files/HiFiShifter/HiFiShifter.exe");
        expect(text).toContain("--mcp-stdio");
        expect(text).toContain("http://127.0.0.1:39393/mcp");
        expect(text).toContain(enUS.agent_access_connect_auth_none);
        await act(async () => {
            buttonByAriaLabel("Copy Command").click();
        });
        expect(writeText).toHaveBeenLastCalledWith("C:/Program Files/HiFiShifter/HiFiShifter.exe");
    });

    it("has the standard footer close button", async () => {
        const onOpenChange = vi.fn();
        await renderDialog(onOpenChange);
        await act(async () => {
            buttonByText(enUS.close).click();
        });
        expect(onOpenChange).toHaveBeenCalledWith(false);
    });

    it("copies the access token without displaying it", async () => {
        const writeText = vi.fn(async () => undefined);
        Object.defineProperty(navigator, "clipboard", {
            value: { writeText },
            configurable: true,
        });
        const { mcpApi } = await import("../../services/api/mcp");
        vi.mocked(mcpApi.status).mockResolvedValue(
            makeStatus({
                token_enabled: true,
                auth_required: true,
                client_config: {
                    mcpServers: {
                        HiFiShifter: {
                            url: "http://127.0.0.1:39393/mcp",
                            headers: { Authorization: "Bearer super-secret-token" },
                        },
                    },
                },
            }),
        );
        await renderDialog();
        expect(document.body.textContent).not.toContain("super-secret-token");
        expect(document.body.textContent).toContain(enUS.agent_access_connect_auth_bearer);
        await act(async () => {
            buttonByAriaLabel(enUS.agent_access_connect_copy_token).click();
        });
        expect(writeText).toHaveBeenLastCalledWith("super-secret-token");
    });

    it("shows an explicit diagnostic when the installed docs bundle is missing", async () => {
        const { mcpApi } = await import("../../services/api/mcp");
        vi.mocked(mcpApi.guideInfo).mockResolvedValue({
            ok: true,
            source: "missing",
            doc_path: null,
        });
        await renderDialog();
        expect(document.body.textContent).toContain(enUS.agent_access_docs_missing);
        expect(buttonByText(enUS.agent_access_open_docs).disabled).toBe(true);
    });

    it("keeps the focused switch enabled while a preference change is in flight", async () => {
        const pending = deferred<McpStatus>();
        const { mcpApi } = await import("../../services/api/mcp");
        vi.mocked(mcpApi.setPreferences).mockReturnValueOnce(pending.promise);
        await renderDialog();
        await act(async () => {
            buttonByText(enUS.agent_access_advanced).click();
        });

        const tokenSwitch = switchByLabel(enUS.agent_access_token);
        tokenSwitch.focus();
        expect(document.activeElement).toBe(tokenSwitch);
        await act(async () => {
            tokenSwitch.click();
        });
        expect(tokenSwitch.disabled).toBe(false);
        expect(document.activeElement).toBe(tokenSwitch);
        expect(vi.mocked(mcpApi.setPreferences)).toHaveBeenCalledWith({ tokenEnabled: true });

        await act(async () => {
            pending.resolve(makeStatus({ token_enabled: true }));
        });
        await vi.waitFor(() => expect(tokenSwitch.getAttribute("aria-checked")).toBe("true"));
    });

    it("serializes rapid preference patches", async () => {
        const first = deferred<McpStatus>();
        const second = deferred<McpStatus>();
        const { mcpApi } = await import("../../services/api/mcp");
        vi.mocked(mcpApi.setPreferences)
            .mockReturnValueOnce(first.promise)
            .mockReturnValueOnce(second.promise);
        await renderDialog();
        await act(async () => {
            buttonByText(enUS.agent_access_advanced).click();
        });
        const tokenSwitch = switchByLabel(enUS.agent_access_token);
        const startSwitch = switchByLabel(enUS.agent_access_start_on_launch);
        await act(async () => {
            tokenSwitch.click();
        });
        await act(async () => {
            startSwitch.click();
        });
        expect(vi.mocked(mcpApi.setPreferences)).toHaveBeenCalledTimes(1);
        expect(vi.mocked(mcpApi.setPreferences)).toHaveBeenNthCalledWith(1, {
            tokenEnabled: true,
        });
        await act(async () => {
            first.resolve(makeStatus({ token_enabled: true }));
        });
        await vi.waitFor(() => expect(vi.mocked(mcpApi.setPreferences)).toHaveBeenCalledTimes(2));
        expect(vi.mocked(mcpApi.setPreferences)).toHaveBeenNthCalledWith(2, {
            startOnLaunch: true,
        });
        await act(async () => {
            second.resolve(makeStatus({ token_enabled: true, start_on_launch: true }));
        });
    });

    it("sends a partial permission patch when the edit switch is toggled", async () => {
        const { mcpApi } = await import("../../services/api/mcp");
        vi.mocked(mcpApi.setPermissions).mockResolvedValue(
            makeStatus({
                permissions: {
                    edit_project: true,
                    control_ui: false,
                    allow_overwrite: false,
                    file_roots: [],
                },
            }),
        );
        await renderDialog();
        const editSwitch = switchByLabel(enUS.agent_access_permission_edit);
        await act(async () => {
            editSwitch.click();
        });
        await vi.waitFor(() =>
            expect(vi.mocked(mcpApi.setPermissions)).toHaveBeenCalledWith({ editProject: true }),
        );
    });
});

describe("AgentAccessDialog (plug-in)", () => {
    beforeEach(() => {
        mode.plugin = true;
    });

    it("shows the permission switch right after enabling", async () => {
        const { pluginMcpApi } = await import("../../services/api/mcp");
        vi.mocked(pluginMcpApi.status).mockResolvedValue(makePluginStatus({ enabled: false }));
        vi.mocked(pluginMcpApi.enable).mockResolvedValue(makePluginStatus());
        await renderDialog();
        expect(document.body.textContent).not.toContain(enUS.agent_access_permission_edit_document);
        await act(async () => {
            switchByLabel(enUS.agent_access_enable).click();
        });
        await vi.waitFor(() =>
            expect(document.body.textContent).toContain(enUS.agent_access_permission_edit_document),
        );
    });

    it("selects another target and sends its permission patch by target id", async () => {
        const { pluginMcpApi } = await import("../../services/api/mcp");
        const second = {
            ...makePluginStatus().targets[0],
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
            makePluginStatus({ targets: [...makePluginStatus().targets, second] }),
        );
        vi.mocked(pluginMcpApi.setPermissions).mockResolvedValue(
            makePluginStatus({ targets: [...makePluginStatus().targets, second] }),
        );
        await renderDialog();
        const native = document.body.querySelector("select");
        expect(native, "multi-target selector renders a native fallback").toBeTruthy();
        await act(async () => {
            native!.value = "doc:1:3";
            native!.dispatchEvent(new Event("change", { bubbles: true }));
        });
        const editSwitch = switchByLabel(enUS.agent_access_permission_edit_document);
        await act(async () => {
            editSwitch.click();
        });
        await vi.waitFor(() =>
            expect(vi.mocked(pluginMcpApi.setPermissions)).toHaveBeenCalledWith("doc:1:3", {
                edit_document: true,
            }),
        );
    });

    it("shows a single target name without a selector", async () => {
        await renderDialog();
        expect(document.body.textContent).toContain("Capture 7");
        expect(document.body.querySelector("select")).toBeNull();
    });

    it("copies the HTTP config by default and the stdio config only from advanced settings", async () => {
        const { pluginMcpApi } = await import("../../services/api/mcp");
        const writeText = vi.fn(async () => undefined);
        Object.defineProperty(navigator, "clipboard", {
            value: { writeText },
            configurable: true,
        });
        const http = {
            mcpServers: { "HiFiShifter-Plugin": { url: "http://127.0.0.1:51234/mcp" } },
        };
        const stdio = {
            mcpServers: {
                "HiFiShifter-Plugin": {
                    command: "C:/plug/bin/hfs-mcp-bridge",
                    args: ["--mcp-plugin"],
                },
            },
        };
        vi.mocked(pluginMcpApi.status).mockResolvedValue(
            makePluginStatus({ client_config: http, client_config_stdio: stdio }),
        );
        await renderDialog();
        await act(async () => {
            buttonByText(enUS.agent_access_copy_config).click();
        });
        expect(writeText).toHaveBeenLastCalledWith(JSON.stringify(http, null, 2));
        await act(async () => {
            buttonByText(enUS.agent_access_advanced).click();
        });
        await act(async () => {
            buttonByText(enUS.agent_access_copy_stdio).click();
        });
        expect(writeText).toHaveBeenLastCalledWith(JSON.stringify(stdio, null, 2));
    });

    it("shows the embedded guide when no local doc path exists", async () => {
        await renderDialog();
        await act(async () => {
            buttonByText(enUS.agent_access_open_docs).click();
        });
        expect(document.body.textContent).toContain("Call hfs_list_targets first.");
    });

    it("offers the token switch in advanced settings and sends the plug-in preference", async () => {
        const { pluginMcpApi, mcpApi } = await import("../../services/api/mcp");
        vi.mocked(pluginMcpApi.setPreferences).mockResolvedValue(
            makePluginStatus({ token_enabled: true, auth_required: true }),
        );
        await renderDialog();
        await act(async () => {
            buttonByText(enUS.agent_access_advanced).click();
        });
        expect(document.body.querySelector("select")).toBeNull();
        expect(document.body.querySelector("textarea")).toBeNull();
        const tokenSwitch = switchByLabel(enUS.agent_access_token);
        expect(tokenSwitch.getAttribute("aria-checked")).toBe("false");
        await act(async () => {
            tokenSwitch.click();
        });
        await vi.waitFor(() =>
            expect(vi.mocked(pluginMcpApi.setPreferences)).toHaveBeenCalledWith({
                token_enabled: true,
            }),
        );
        expect(vi.mocked(mcpApi.setPreferences)).not.toHaveBeenCalled();
    });

    it("disables the stdio copy button when the bundle has no bridge", async () => {
        const { pluginMcpApi } = await import("../../services/api/mcp");
        vi.mocked(pluginMcpApi.status).mockResolvedValue(
            makePluginStatus({ client_config_stdio: null }),
        );
        await renderDialog();
        await act(async () => {
            buttonByText(enUS.agent_access_advanced).click();
        });
        expect(buttonByText(enUS.agent_access_copy_stdio).disabled).toBe(true);
        expect(document.body.textContent).not.toContain("<path to HiFiShifter>");
    });

    it("explains DAW-owned undo for host-history targets", async () => {
        const { pluginMcpApi } = await import("../../services/api/mcp");
        const target = {
            ...makePluginStatus().targets[0],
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
        vi.mocked(pluginMcpApi.status).mockResolvedValue(makePluginStatus({ targets: [target] }));
        await renderDialog();
        expect(document.body.textContent).toContain(enUS.agent_access_undo_in_daw);
        expect(() => buttonByText(enUS.agent_access_undo)).toThrow();
    });
});
