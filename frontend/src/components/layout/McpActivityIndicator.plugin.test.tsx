// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";

import { McpActivityIndicator } from "./McpActivityIndicator";
import { I18nProvider } from "../../i18n/I18nProvider";
import { enUS } from "../../i18n/en-US";
import sessionReducer from "../../features/session/sessionSlice";
import keybindingsReducer from "../../features/keybindings/keybindingsSlice";

const handlers = vi.hoisted(() => ({}) as Record<string, (event: { payload: unknown }) => void>);

vi.mock("../../services/api/mcp", () => ({
    mcpApi: { status: vi.fn(), guideInfo: vi.fn() },
    pluginMcpApi: {
        status: vi.fn(),
        guideInfo: vi.fn(),
        undoLastAgentStep: vi.fn(async () => ({ ok: true })),
    },
}));
vi.mock("../../services/hostEvents", () => ({
    listen: vi.fn(async (event: string, handler: (event: { payload: unknown }) => void) => {
        handlers[event] = handler;
        return () => undefined;
    }),
}));
vi.mock("../../services/hostCapabilities", () => ({ isPluginMode: () => true }));

class ResizeObserverStub {
    observe() {}
    unobserve() {}
    disconnect() {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

let container: HTMLDivElement;
let root: Root;
let storeModule: typeof import("../../features/agentAccess/agentAccessStore");

beforeEach(async () => {
    for (const key of Object.keys(handlers)) delete handlers[key];
    const { pluginMcpApi } = await import("../../services/api/mcp");
    vi.mocked(pluginMcpApi.status).mockResolvedValue({
        ok: true,
        surface: "plugin",
        enabled: true,
        targets: [],
        activity: {
            connected_sessions: 0,
            active_calls: 0,
            phase: "idle",
            last: null,
        },
    });
    vi.mocked(pluginMcpApi.guideInfo).mockResolvedValue({
        ok: true,
        source: "embedded",
        markdown: "# guide",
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

async function renderIndicator() {
    const store = configureStore({
        reducer: { session: sessionReducer, keybindings: keybindingsReducer },
    });
    await act(async () => {
        root.render(
            <Provider store={store}>
                <I18nProvider>
                    <McpActivityIndicator />
                </I18nProvider>
            </Provider>,
        );
    });
    await act(async () => {
        await new Promise((resolve) => setTimeout(resolve, 20));
    });
}

describe("McpActivityIndicator (plug-in mode)", () => {
    it("renders the plug-in MCP status chip instead of returning early", async () => {
        await renderIndicator();
        expect(document.body.textContent).toContain(enUS.mcp_activity_enabled);
    });

    it("does not promise undo when the host owns the undo stack", async () => {
        await renderIndicator();
        await act(async () => {
            handlers["mcp_agent_edit_applied"]?.({
                payload: { label: "shift", history_backend: "host" },
            });
        });
        expect(document.body.textContent).toContain(
            enUS.agent_access_edit_toast_host.replace("{label}", "shift"),
        );
        const undoButton = Array.from(document.body.querySelectorAll("button")).find(
            (button) => button.textContent?.trim() === enUS.menu_undo,
        );
        expect(undoButton).toBeUndefined();
    });

    it("shows undo for local-history targets and calls the plug-in undo command", async () => {
        const { pluginMcpApi } = await import("../../services/api/mcp");
        await renderIndicator();
        await act(async () => {
            handlers["mcp_agent_edit_applied"]?.({
                payload: { label: "shift", history_backend: "local" },
            });
        });
        const undo = Array.from(document.body.querySelectorAll("button")).find(
            (button) => button.textContent?.trim() === enUS.menu_undo,
        );
        expect(undo).toBeTruthy();
        await act(async () => {
            undo!.click();
        });
        expect(vi.mocked(pluginMcpApi.undoLastAgentStep)).toHaveBeenCalledTimes(1);
    });
});
