// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";

import { McpDialog } from "./McpDialog";
import { I18nProvider } from "../../i18n/I18nProvider";
import { enUS } from "../../i18n/en-US";
import sessionReducer from "../../features/session/sessionSlice";
import keybindingsReducer from "../../features/keybindings/keybindingsSlice";
import type { McpStatus } from "../../services/api/mcp";

vi.mock("../../services/api/mcp", () => ({
    mcpApi: {
        status: vi.fn(),
        setEnabled: vi.fn(),
        setPreferences: vi.fn(),
        setPermissions: vi.fn(),
        testConnection: vi.fn(),
        guideInfo: vi.fn(),
        pickDirectory: vi.fn(),
        view: vi.fn(),
        acknowledgeView: vi.fn(),
        replyView: vi.fn(),
    },
}));
vi.mock("../../services/hostEvents", () => ({ listen: vi.fn(async () => () => {}) }));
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
        permissions: {
            edit_project: false,
            control_ui: false,
            allow_overwrite: false,
            file_roots: [],
        },
        activity: {
            mode: "read_only",
            connected_sessions: 0,
            active_calls: 0,
            phase: "idle",
            last: null,
        },
        recent_operations: [],
        client_config: { mcpServers: {} },
        client_config_stdio: { mcpServers: {} },
        ...overrides,
    };
}

function deferred(): { promise: Promise<McpStatus>; resolve: (value: McpStatus) => void } {
    let resolve!: (value: McpStatus) => void;
    const promise = new Promise<McpStatus>((res) => {
        resolve = res;
    });
    return { promise, resolve };
}

let container: HTMLDivElement;
let root: Root;

beforeEach(async () => {
    const { mcpApi } = await import("../../services/api/mcp");
    vi.mocked(mcpApi.status).mockResolvedValue(makeStatus());
    vi.mocked(mcpApi.guideInfo).mockResolvedValue({ ok: true, doc_path: null });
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

function switchByLabel(labelText: string): HTMLButtonElement {
    const label = Array.from(document.body.querySelectorAll("label")).find(
        (element) => element.textContent?.trim() === labelText,
    );
    if (!label) throw new Error(`label not found: ${labelText}`);
    const control = document.getElementById(label.htmlFor);
    if (!(control instanceof HTMLButtonElement)) throw new Error(`switch not found: ${labelText}`);
    return control;
}

async function renderDialog() {
    const store = configureStore({
        reducer: { session: sessionReducer, keybindings: keybindingsReducer },
    });
    await act(async () => {
        root.render(
            <Provider store={store}>
                <I18nProvider>
                    <McpDialog open onOpenChange={() => undefined} />
                </I18nProvider>
            </Provider>,
        );
    });
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 10));
    });
}

describe("McpDialog option updates", () => {
    it("keeps the focused switch enabled while a preference change is in flight", async () => {
        const pending = deferred();
        const { mcpApi } = await import("../../services/api/mcp");
        vi.mocked(mcpApi.setPreferences).mockReturnValueOnce(pending.promise);
        await renderDialog();

        const tokenSwitch = switchByLabel(enUS.mcp_preference_token);
        tokenSwitch.focus();
        expect(document.activeElement).toBe(tokenSwitch);

        await act(async () => {
            tokenSwitch.click();
        });

        // 修复前这里会把整张对话框的控件都 disabled：焦点被移回 body，
        // Radix 的 FocusScope 再把焦点送回第一个可聚焦控件，正文滚回顶部。
        expect(tokenSwitch.disabled).toBe(false);
        expect(document.activeElement).toBe(tokenSwitch);
        expect(mcpApi.setPreferences).toHaveBeenCalledWith(true, false, 39393);

        await act(async () => {
            pending.resolve(makeStatus({ token_enabled: true }));
        });
        await vi.waitFor(() => expect(tokenSwitch.getAttribute("aria-checked")).toBe("true"));
    });

    it("shows an explicit diagnostic when the installed docs bundle is missing", async () => {
        const { mcpApi } = await import("../../services/api/mcp");
        vi.mocked(mcpApi.guideInfo).mockResolvedValue({
            ok: true,
            source: "missing",
            doc_path: null,
            resource_dir: "C:\\HiFiShifter",
        });
        await renderDialog();

        expect(document.body.textContent).toContain(enUS.mcp_docs_missing);
        const button = Array.from(document.body.querySelectorAll("button")).find(
            (element) => element.textContent?.trim() === enUS.mcp_open_docs,
        );
        expect(button?.disabled).toBe(true);
    });

    it("serializes rapid preference changes so the latest values survive", async () => {
        const first = deferred();
        const second = deferred();
        const { mcpApi } = await import("../../services/api/mcp");
        vi.mocked(mcpApi.setPreferences)
            .mockReturnValueOnce(first.promise)
            .mockReturnValueOnce(second.promise);
        await renderDialog();

        const tokenSwitch = switchByLabel(enUS.mcp_preference_token);
        const startSwitch = switchByLabel(enUS.mcp_preference_start_on_launch);
        await act(async () => {
            tokenSwitch.click();
        });
        await act(async () => {
            startSwitch.click();
        });

        expect(mcpApi.setPreferences).toHaveBeenCalledTimes(1);
        expect(mcpApi.setPreferences).toHaveBeenNthCalledWith(1, true, false, 39393);

        await act(async () => {
            first.resolve(makeStatus({ token_enabled: true }));
        });
        await vi.waitFor(() => expect(mcpApi.setPreferences).toHaveBeenCalledTimes(2));
        expect(mcpApi.setPreferences).toHaveBeenNthCalledWith(2, true, true, 39393);

        await act(async () => {
            second.resolve(makeStatus({ token_enabled: true, start_on_launch: true }));
        });
    });
});
