// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { MidiStatusLine } from "./MidiStatusLine";
import type { MidiShellModel } from "./midiModelFacades";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

function shell(overrides: Partial<Record<string, unknown>> = {}) {
    return {
        t: (key: keyof typeof enUS) => enUS[key],
        tVars: (key: keyof typeof enUS, vars: Record<string, string | number>) =>
            String(enUS[key]).replace(/\{(\w+)\}/g, (_m, name: string) => String(vars[name] ?? "")),
        error: "",
        errorDetail: "",
        notice: "",
        canWrite: true,
        takeReadonly: false,
        midiSettings: { visibleChannels: 0xffff },
        snapshot: null,
        itemTarget: { kind: "take", writable: true },
        clip: { id: "clip" },
        ...overrides,
    } as unknown as MidiShellModel;
}

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});
afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

async function mount(model: MidiShellModel) {
    await act(async () => {
        root.render(
            <I18nProvider>
                <MidiStatusLine shell={model} />
            </I18nProvider>,
        );
    });
}

describe("MidiStatusLine", () => {
    it("错误是第一条，且挂在左下角", async () => {
        await mount(shell({ error: "boom", canWrite: false }));
        const line = host.querySelector("[data-hs-midi-status-line]");
        expect(line).not.toBeNull();
        expect(line!.className).toContain("bottom-2.5");
        expect(line!.className).toContain("left-2");
        expect(line!.textContent).toContain("boom");
        expect(line!.textContent).not.toContain(enUS.midi_readonly_host);
    });

    it("只读且没有错误时显示只读结论", async () => {
        await mount(shell({ canWrite: false }));
        expect(host.textContent).toContain(enUS.midi_readonly_host);
    });

    it("没有结论时什么都不渲染", async () => {
        await mount(shell({ itemTarget: { kind: "take", writable: true } }));
        expect(host.querySelector("[data-hs-midi-status-line]")).toBeNull();
    });

    it("草稿态说草稿，不说未选择", async () => {
        await mount(shell({ itemTarget: { kind: "draft", writable: true }, clip: null }));
        expect(host.textContent).toContain(enUS.midi_draft_item);
        expect(host.textContent).not.toContain(enUS.midi_editor_empty);
    });
});
