// @vitest-environment jsdom
/**
 * 来源页的**启用开关**（I629 / J6）。
 *
 * 旧实现的唯一入口是一个在来源关闭时被禁用的「来源设置」按钮 —— 用户永远点不到
 * 那个能让来源打开的东西。现在开关本身常驻、可点，规则只在打开后出现。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { I18nProvider } from "../../../i18n/I18nProvider";
import { enUS } from "../../../i18n/en-US";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiPitchSourcePanel } from "./MidiPitchSourcePanel";
import type { MidiRollModel } from "./midiModelTypes";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
if ((globalThis as { ResizeObserver?: unknown }).ResizeObserver === undefined) {
    (globalThis as { ResizeObserver: unknown }).ResizeObserver = class {
        observe(): void {}
        unobserve(): void {}
        disconnect(): void {}
    };
}

const t = (key: keyof typeof enUS) => String(enUS[key]);
const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>) =>
    String(enUS[key]).replace(/\{(\w+)\}/g, (_, name: string) => String(vars[name] ?? ""));

function rollWith(enabled: boolean, run = vi.fn()) {
    return {
        t,
        tVars,
        isDark: false,
        pitchSourceNotes: [],
        runMenuCommand: run,
        setPitchSourceOptions: vi.fn(),
        snapshot: {
            pitchSource: {
                enabled,
                options: { channels: 0xffff, flatten: "highest", fillGaps: false },
            },
        },
    } as unknown as MidiRollModel;
}

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

async function mount(roll: MidiRollModel) {
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <MidiPitchSourcePanel roll={roll} />
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
}

describe("MidiPitchSourcePanel", () => {
    it("来源关闭时开关仍可点，点击走 pitchSourceEnabled", async () => {
        const run = vi.fn();
        await mount(rollWith(false, run));
        const toggle = document.querySelector('[role="switch"]') as HTMLElement | null;
        expect(toggle).not.toBeNull();
        expect(toggle!.getAttribute("aria-checked")).toBe("false");
        expect(document.body.textContent).toContain(enUS.midi_pitch_source_off_hint);
        expect(document.body.textContent).not.toContain(enUS.midi_pitch_source_channels);
        await act(async () => toggle!.click());
        expect(run).toHaveBeenCalledWith("pitchSourceEnabled");
    });

    it("来源打开时显示规则表单与派生摘要", async () => {
        await mount(rollWith(true));
        const toggle = document.querySelector('[role="switch"]') as HTMLElement | null;
        expect(toggle!.getAttribute("aria-checked")).toBe("true");
        expect(document.body.textContent).toContain(enUS.midi_pitch_source_channels);
        expect(document.body.textContent).toContain(enUS.midi_pitch_source_help);
    });
});
