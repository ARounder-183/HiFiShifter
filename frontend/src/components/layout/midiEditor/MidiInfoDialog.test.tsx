// @vitest-environment jsdom
/**
 * 信息对话框是**只读**的（R-04 / I84）。
 *
 * 【为什么要这条】整张表 13 行全是"这条 take 是什么"的事实，只有"内容长度"一行
 * 曾经是个输入框，旁边还并排着同一个数的第二份读数。于是同一个量有三个写入口
 * （工具条字段 / 标尺手柄 / 这里）、两份读数 —— 而"信息"这个词的意思恰恰是
 * "你改不了，但你看得见"。
 *
 * 写入口只剩两个：工具条字段与标尺手柄。这条门禁钉的是"第三个不要再回来"。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import sessionReducer from "../../../features/session/sessionSlice";
import keybindingsReducer from "../../../features/keybindings/keybindingsSlice";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { enUS } from "../../../i18n/en-US";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiInfoDialog } from "./MidiInfoDialog";
import type { MidiTakeData } from "../../../features/midiEditor/types";
import { resolveClipConsumption } from "../../../features/timeline/clipConsumption";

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

async function mount(
    consumption: Parameters<typeof MidiInfoDialog>[0]["consumption"] = null,
): Promise<void> {
    await act(async () => {
        root.render(
            <Provider store={store}>
                <AppThemeProvider>
                    <I18nProvider>
                        <MidiInfoDialog
                            data={DATA}
                            itemLengthSec={8}
                            consumption={consumption}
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
                            ) => {
                                /*
                                 * 不用正则替换：模板串里写反斜杠花括号会被 JS 吃掉，
                                 * 于是正则变成 /(w+)/ 而永远匹配不到 {value} —— 这条
                                 * 测试自己踩过一次（症状是断言里出现字面量 {value}）。
                                 */
                                let out = String(enUS[key]);
                                for (const [name, value] of Object.entries(vars)) {
                                    out = out.split("{" + name + "}").join(String(value));
                                }
                                return out;
                            }}
                        />
                    </I18nProvider>
                </AppThemeProvider>
            </Provider>,
        );
    });
}

describe("MidiInfoDialog", () => {
    it("没有任何输入框（信息 = 只读）", async () => {
        await mount();
        expect(document.querySelector("input")).toBeNull();
        expect(document.querySelector("textarea")).toBeNull();
    });

    it("内容长度作为一行**事实**出现，且与片段长度并排", async () => {
        await mount();
        const labels = Array.from(document.querySelectorAll("span")).map(
            (node) => node.textContent ?? "",
        );
        const clipAt = labels.indexOf(enUS.midi_info_length);
        const contentAt = labels.indexOf(enUS.midi_info_content_length);
        expect(clipAt, "找不到片段长度行").toBeGreaterThanOrEqual(0);
        expect(contentAt, "找不到内容长度行").toBeGreaterThanOrEqual(0);
        // 两行紧挨着：差值一眼可见（I14 的两个数）。
        expect(contentAt).toBe(clipAt + 2);
        // 值走同一个时长格式化器（4 秒 → "4.000"）。
        expect(labels[contentAt + 1]).toContain("4");
    });
});

/*
 * ★ 播放事实五行（I303）：范围 / 圈数 / 速率 / 倒放 / Loop。
 *
 * 信息面板此前只写"长度 / 内容长度"，于是"为什么光标会回绕""为什么这段不响"
 * 在界面上没有任何地方能回答。五行补上之后，同一个面板能解释播放窗口本身。
 */
describe("MidiInfoDialog · 播放事实", () => {
    const LOOPED = resolveClipConsumption({
        startSec: 10,
        lengthSec: 18,
        sourceStartSec: 0,
        sourceEndSec: 4,
        playbackRate: 2,
        reversed: false,
        loopEnabled: true,
        loopPeriodSec: 4,
        contentLengthSec: 4,
    });

    const values = () =>
        Array.from(document.querySelectorAll("span")).map((node) => node.textContent ?? "");

    it("Loop 片段：五行都有值", async () => {
        await mount(LOOPED);
        const cells = values();
        for (const key of [
            "midi_info_play_range",
            "midi_info_laps",
            "midi_info_rate",
            "midi_info_reversed",
            "midi_info_loop",
        ] as const) {
            expect(cells, "缺少一行：" + key).toContain(enUS[key]);
        }
        // 圈数：18 秒 ÷ (4 秒 ÷ 速率 2) = 9 圈。
        const lapsAt = cells.indexOf(enUS.midi_info_laps);
        expect(cells[lapsAt + 1]).toBe("×9");
        const rateAt = cells.indexOf(enUS.midi_info_rate);
        expect(cells[rateAt + 1]).toBe("×2.00");
        const loopAt = cells.indexOf(enUS.midi_info_loop);
        expect(cells[loopAt + 1]).toBe(enUS.midi_info_yes);
        const reversedAt = cells.indexOf(enUS.midi_info_reversed);
        expect(cells[reversedAt + 1]).toBe(enUS.midi_info_no);
    });

    it("草稿（没有消费描述）：五行都是 —", async () => {
        await mount(null);
        const cells = values();
        for (const key of [
            "midi_info_play_range",
            "midi_info_laps",
            "midi_info_rate",
            "midi_info_reversed",
            "midi_info_loop",
        ] as const) {
            const at = cells.indexOf(enUS[key]);
            expect(at, "缺少一行：" + key).toBeGreaterThanOrEqual(0);
            expect(cells[at + 1]).toBe("—");
        }
    });
});
