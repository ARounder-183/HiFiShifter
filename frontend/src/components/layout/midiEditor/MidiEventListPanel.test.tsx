// @vitest-environment jsdom
/**
 * 事件列表（右轨「片段」页的下半段）：**只画看得见的那几行**，点一行就带你去。
 *
 * 【为什么要窗口化】一条 10 分钟的鼓轨有一万枚音符。全量渲染 = 一万个按钮，
 * 而右轨只看得见十来行 —— 那一次挂载就是几百毫秒的卡顿。
 *
 * 【为什么点一行要"选中 + 居中"两件事】列表回答的是"它在哪儿"：只选中，用户还
 * 得自己在画布上找；只居中，画布上那一枚不亮。两件一起做才是"带我去那儿"。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { I18nProvider } from "../../../i18n/I18nProvider";
import { enUS } from "../../../i18n/en-US";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiEventListPanel } from "./MidiEventListPanel";
import type { MidiNote } from "../../../features/midiEditor/types";
import { MIDI_EVENT_ROW_PX } from "./midiEventListModel";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

function note(index: number): MidiNote {
    return {
        startSec: index * 0.5,
        endSec: index * 0.5 + 0.25,
        note: 60 + (index % 12),
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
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

const t = (key: keyof typeof enUS) => String(enUS[key]);

async function mount(notes: readonly MidiNote[], onSelect: (index: number) => void) {
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <MidiEventListPanel
                        notes={notes}
                        onSelect={onSelect}
                        formatPosition={(sec) => sec.toFixed(2) + "s"}
                        formatDuration={(sec) => sec.toFixed(2) + "s"}
                        t={t}
                    />
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
}

function rows(): HTMLElement[] {
    return Array.from(document.querySelectorAll<HTMLElement>("[data-hs-midi-event-row]"));
}

describe("MidiEventListPanel", () => {
    it("1000 行只渲染可见的那 20 行（外加 2 行 overscan）", async () => {
        const notes = Array.from({ length: 1000 }, (_unused, index) => note(index));
        await mount(notes, () => undefined);
        expect(rows().length).toBe(22);
        // 行高是排版与窗口化共用的同一个数。
        expect(rows()[0]!.style.height).toBe(MIDI_EVENT_ROW_PX + "px");
        // 上下撑高的空白让滚动条长度仍然等于 1000 行。
        const scroller = document.querySelector<HTMLElement>("[data-hs-midi-event-scroller]");
        expect(scroller).not.toBeNull();
        const spacers = Array.from(scroller!.querySelectorAll<HTMLElement>("div[aria-hidden]"));
        expect(spacers.length).toBe(2);
        expect(spacers[1]!.style.height).toBe((1000 - 22) * MIDI_EVENT_ROW_PX + "px");
    });

    it("点一行：把那一行的**原下标**交出去（不是排序后的位置）", async () => {
        /* 起点倒序：排序会把它们翻过来，于是"排序后的第 0 行"对应原下标 2。 */
        const notes = [note(2), note(1), note(0)];
        const onSelect = vi.fn();
        await mount(notes, onSelect);
        const first = rows()[0]!;
        expect(first.getAttribute("data-hs-midi-event-row")).toBe("2");
        await act(async () => first.click());
        expect(onSelect).toHaveBeenCalledWith(2);
    });

    it("空表：给一句说明，不是一张空表头", async () => {
        await mount([], () => undefined);
        expect(rows()).toHaveLength(0);
        expect(document.body.textContent ?? "").toContain(enUS.midi_event_list_empty);
    });
});
