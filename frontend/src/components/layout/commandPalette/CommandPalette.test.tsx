// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { CommandPalette } from "./CommandPalette";
import type { CommandScope, PaletteCommand } from "../../../features/commandPalette/commandTypes";
import { DEFAULT_KEYBINDINGS } from "../../../features/keybindings/defaultKeybindings";
import type { KeybindingMap } from "../../../features/keybindings/types";
import { DEFAULT_SEARCH_SETTINGS } from "../../../features/search/searchSettings";
import { isShortcutSuppressed, resetShortcutScopesForTests } from "../../../ui/shortcutScope";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const t = (key: string) => key;
const tVars = (key: string, vars: Record<string, string | number>) =>
    key.replace(/\{(\w+)\}/g, (_m, name: string) => String(vars[name] ?? ""));
const keybindings = DEFAULT_KEYBINDINGS as unknown as KeybindingMap;

let host: HTMLDivElement;
let root: Root;

function command(
    id: string,
    label: string,
    opts: {
        disabled?: string;
        run?: () => void;
        scope?: PaletteCommand["scope"];
        group?: PaletteCommand["group"];
        shortcut?: string;
    } = {},
): PaletteCommand {
    return {
        id,
        scope: opts.scope ?? "app",
        group: opts.group ?? "edit",
        label,
        keywords: [],
        shortcut: opts.shortcut ?? null,
        getDisabledReason: () => opts.disabled ?? null,
        run: opts.run ?? (() => undefined),
    };
}

function mount(
    commands: PaletteCommand[],
    onRun = vi.fn(),
    onClose = vi.fn(),
    activeScopes: readonly CommandScope[] = ["app"],
) {
    return act(async () => {
        root.render(
            <CommandPalette
                commands={commands}
                activeScopes={activeScopes}
                recentIds={[]}
                keybindings={keybindings}
                searchSettings={{ ...DEFAULT_SEARCH_SETTINGS, translit: false }}
                t={t as never}
                tVars={tVars as never}
                onRun={onRun}
                onClose={onClose}
            />,
        );
    });
}

function input(): HTMLInputElement {
    const el = document.querySelector<HTMLInputElement>("[data-hs-command-palette] input");
    if (!el) throw new Error("input missing");
    return el;
}

function rows(): HTMLElement[] {
    return [...document.querySelectorAll<HTMLElement>("[data-hs-command-palette-row]")];
}

async function type(value: string) {
    const el = input();
    await act(async () => {
        const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
        setter?.call(el, value);
        el.dispatchEvent(new Event("input", { bubbles: true }));
    });
}

async function press(key: string, init: KeyboardEventInit = {}) {
    await act(async () => {
        input().dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true, ...init }));
    });
}

beforeEach(() => {
    resetShortcutScopesForTests();
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    vi.stubGlobal("requestAnimationFrame", undefined);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
    resetShortcutScopesForTests();
    vi.restoreAllMocks();
});

describe("command palette surface", () => {
    it("portals and suppresses global shortcuts while open", async () => {
        await mount([command("a", "Alpha")]);
        expect(document.querySelector("[data-hs-command-palette]")).not.toBeNull();
        expect(isShortcutSuppressed()).toBe(true);
    });

    it("uses combobox + aria-activedescendant, and options are not tab stops", async () => {
        await mount([command("a", "Alpha"), command("b", "Beta")]);
        const el = input();
        expect(el.getAttribute("role")).toBe("combobox");
        const activeId = el.getAttribute("aria-activedescendant");
        expect(activeId).toBeTruthy();
        expect(document.getElementById(activeId!)?.getAttribute("role")).toBe("option");
        expect(rows().every((row) => row.getAttribute("tabindex") == null)).toBe(true);
    });

    it("moves with configured bindings and clamps at the end", async () => {
        const scroll = vi.fn();
        Object.defineProperty(HTMLElement.prototype, "scrollIntoView", {
            value: scroll,
            configurable: true,
        });
        await mount([command("a", "Alpha"), command("b", "Beta")]);
        await type("a");
        // "a" matches both labels; first row active. Clamp at end and scroll the active option.
        await press("ArrowDown");
        await press("ArrowDown");
        const selected = rows().filter((row) => row.getAttribute("aria-selected") === "true");
        expect(selected).toHaveLength(1);
        expect(scroll).toHaveBeenCalled();
    });

    it("respects a remapped next binding and ignores the old one", async () => {
        const remapped = {
            ...keybindings,
            "commandPalette.next": [{ key: "j", ctrl: true }],
        } as KeybindingMap;
        await act(async () => {
            root.render(
                <CommandPalette
                    commands={[command("a", "Alpha"), command("b", "Beta")]}
                    activeScopes={["app"]}
                    recentIds={[]}
                    keybindings={remapped}
                    searchSettings={{ ...DEFAULT_SEARCH_SETTINGS, translit: false }}
                    t={t as never}
                    tVars={tVars as never}
                    onRun={vi.fn()}
                    onClose={vi.fn()}
                />,
            );
        });
        const before = input().getAttribute("aria-activedescendant");
        await press("ArrowDown");
        expect(input().getAttribute("aria-activedescendant")).toBe(before);
        await press("j", { ctrlKey: true });
        expect(input().getAttribute("aria-activedescendant")).not.toBe(before);
    });

    it("ignores navigation while an IME composition is active", async () => {
        await mount([command("a", "Alpha"), command("b", "Beta")]);
        const before = input().getAttribute("aria-activedescendant");
        await act(async () => {
            const event = new KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true });
            Object.defineProperty(event, "isComposing", { value: true });
            input().dispatchEvent(event);
        });
        expect(input().getAttribute("aria-activedescendant")).toBe(before);
    });

    it("runs enabled rows with Enter and does not run a disabled row", async () => {
        const onRun = vi.fn();
        const onClose = vi.fn();
        await mount(
            [
                command("a", "Alpha", { run: () => onRun("a") }),
                command("b", "Beta", { disabled: "No target" }),
            ],
            onRun,
            onClose,
        );
        await type("a");
        await press("Enter");
        expect(onRun).toHaveBeenCalledTimes(1);
        expect((onRun.mock.calls[0]![0] as PaletteCommand).id).toBe("a");
        expect(onClose).toHaveBeenCalledTimes(1);
    });

    it("keeps the palette open on a disabled row and shows its reason", async () => {
        const onRun = vi.fn();
        const onClose = vi.fn();
        await mount(
            [
                command("a", "Alpha", { run: () => onRun("a") }),
                command("b", "Beta", { disabled: "No target" }),
            ],
            onRun,
            onClose,
        );
        await type("a");
        await press("ArrowDown");
        await press("Enter");
        expect(onRun).not.toHaveBeenCalled();
        expect(onClose).not.toHaveBeenCalled();
        expect(document.querySelector("[data-hs-command-palette-notice]")?.textContent).toContain(
            "No target",
        );
    });

    it("closes on Escape via its action binding", async () => {
        const onClose = vi.fn();
        await mount([command("a", "Alpha")], vi.fn(), onClose);
        await press("Escape");
        expect(onClose).toHaveBeenCalledTimes(1);
    });

    it("ranks current-context commands ahead of the global app commands", async () => {
        const appCommands = Array.from({ length: 12 }, (_, index) =>
            command("app.cmd" + index, "App " + index, { group: "project" }),
        );
        await mount(
            [
                ...appCommands,
                command("timeline.clip.split", "Split clip", {
                    scope: "timeline",
                    group: "clip",
                }),
            ],
            vi.fn(),
            vi.fn(),
            ["timeline", "app"],
        );
        const availableRows = [
            ...document.querySelectorAll<HTMLElement>(
                '[data-hs-command-palette-section="available"] [data-hs-command-palette-row]',
            ),
        ];
        const ids = availableRows.map((row) => row.getAttribute("data-hs-command-palette-row"));
        expect(ids[0]).toBe("timeline.clip.split");
        expect(availableRows).toHaveLength(8);
        expect(
            document
                .querySelector("[data-hs-command-palette]")
                ?.getAttribute("data-hs-command-palette-context"),
        ).toBe("timeline");
        expect(
            document.querySelector('[data-hs-command-palette-scope="current"]')?.textContent,
        ).toContain("command_scope_timeline");
    });

    it("keeps a long shortcut label on one line", async () => {
        await mount([command("app.saveAs", "Save as", { shortcut: "Ctrl+Shift+S" })]);
        const shortcut = document.querySelector<HTMLElement>("[data-hs-command-palette-shortcut]");
        expect(shortcut?.textContent).toBe("Ctrl+Shift+S");
        expect(shortcut?.classList.contains("whitespace-nowrap")).toBe(true);
        expect(shortcut?.classList.contains("w-20")).toBe(false);
    });
});
