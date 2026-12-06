// @vitest-environment jsdom
/**
 * 信息对话框里的**原长**必须是可编辑的。
 *
 * 【为什么要这条】原长此前只以只读形式出现：用户能看见"内容长度 4.00s"，却没有任何
 * 入口把它改成 8 秒 —— 而它决定循环周期与导出长度。这一条钉的是"有字段就必须有入口"。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import sessionReducer from "../../../features/session/sessionSlice";
import keybindingsReducer from "../../../features/keybindings/keybindingsSlice";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { enUS } from "../../../i18n/en-US";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiInfoDialog } from "./MidiInfoDialog";
import type { MidiTakeData } from "../../../features/midiEditor/types";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const store = configureStore({
    reducer: { session: sessionReducer, keybindings: keybindingsReducer },
});

const DATA = {
    pitchSource: {
        enabled: false,
        options: { channels: 0xffff, flatten: "highest", fillGaps: false },
    },
    notes: [],
    expression: [],
    lengthSec: 4,
    sourceBpm: 120,
    ticksPerBeat: 480,
    pitchBendRanges: Array.from({ length: 16 }, () => 2),
    tempoMap: [],
    timeSignatures: [],
    keySignatures: [],
    name: "MIDI",
    preview: { enabled: true, gainDb: -12, timbre: "soft_sine", polyphony: 32, channels: 0xffff },
} as unknown as MidiTakeData;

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

async function mount(commitTakeLength = vi.fn()): Promise<ReturnType<typeof vi.fn>> {
    await act(async () => {
        root.render(
            <Provider store={store}>
                <AppThemeProvider>
                    <I18nProvider>
                        <MidiInfoDialog
                            data={DATA}
                            itemLengthSec={8}
                            commitTakeLength={commitTakeLength}
                            formatDuration={(sec) => sec.toFixed(2) + "s"}
                            primaryTimeUnit="seconds"
                            timeContext={{
                                bpm: 120,
                                beatsPerBar: 4,
                                grid: "1/16",
                                tempoMap: null,
                            }}
                            onClose={() => undefined}
                            t={(key: keyof typeof enUS) => enUS[key]}
                            tVars={(
                                key: keyof typeof enUS,
                                vars: Record<string, string | number>,
                            ) =>
                                String(enUS[key]).replace(/\{(\w+)\}/g, (_m, name: string) =>
                                    String(vars[name] ?? ""),
                                )
                            }
                        />
                    </I18nProvider>
                </AppThemeProvider>
            </Provider>,
        );
    });
    return commitTakeLength;
}

describe("MidiInfoDialog 原长", () => {
    it("内容长度是输入框，不是只读文本", async () => {
        await mount();
        const label = Array.from(document.querySelectorAll("span")).find(
            (node) => node.textContent === enUS.midi_info_content_length,
        );
        expect(label, "找不到内容长度行").not.toBeUndefined();
        const input = document.querySelector<HTMLInputElement>("input[type='number']");
        expect(input, "内容长度没有输入框").not.toBeNull();
        expect(input!.value).toBe("4");
    });

    it("提交时调用唯一的写路径", async () => {
        const commit = await mount();
        const input = document.querySelector<HTMLInputElement>("input[type='number']")!;
        await act(async () => {
            input.focus();
            const setter = Object.getOwnPropertyDescriptor(
                HTMLInputElement.prototype,
                "value",
            )!.set!;
            setter.call(input, "12");
            input.dispatchEvent(new Event("input", { bubbles: true }));
            input.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
        });
        expect(commit).toHaveBeenCalled();
        expect(commit.mock.calls[0]![0]).toBe(12);
    });
});
