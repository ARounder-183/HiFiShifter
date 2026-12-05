// @vitest-environment jsdom
/**
 * 事件列表（F-04）。
 *
 * 【要钉死什么】三件：行序按**起点 → 音高**（同起点的和弦按音高排，而不是按数组
 * 下标）；点一行会把那一枚的**下标**交回去（选中而不是打开）；空表给出空态而
 * 不是一张空网格。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { MidiEventListDialog } from "./MidiEventListDialog";
import type { MidiNote } from "../../../features/midiEditor/types";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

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

const t = (key: keyof typeof enUS) => String(enUS[key]);
const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>) =>
    String(enUS[key]).replace(/\{(\w+)\}/g, (_m, name: string) => String(vars[name] ?? ""));

function note(startSec: number, endSec: number, pitch = 60): MidiNote {
    return {
        startSec,
        endSec,
        note: pitch,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
}

function mount(notes: readonly MidiNote[], onSelect = vi.fn()) {
    act(() => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <MidiEventListDialog
                        notes={notes}
                        onSelect={onSelect}
                        formatPosition={(sec) => sec.toFixed(2) + "s"}
                        formatDuration={(sec) => sec.toFixed(3) + "s"}
                        onClose={vi.fn()}
                        t={t}
                        tVars={tVars}
                    />
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
    // AppDialog 渲染在 portal 里（Radix Dialog）。
    return document.body;
}

test("行序按起点 → 音高（不是数组下标）", () => {
    const el = mount([note(2, 2.5, 60), note(0, 0.5, 64), note(0, 0.5, 60)]);
    const rows = [...el.querySelectorAll<HTMLElement>("[data-hs-midi-event-row]")];
    expect(rows.map((row) => row.getAttribute("data-hs-midi-event-row"))).toEqual(["2", "1", "0"]);
});

test("点一行把那一枚的下标交回去", () => {
    const onSelect = vi.fn();
    const el = mount([note(2, 2.5, 60), note(0, 0.5, 64)], onSelect);
    const first = el.querySelector<HTMLElement>("[data-hs-midi-event-row]")!;
    act(() => first.click());
    // 第一行是 0 s 的那一枚 ⇒ 它在原数组里的下标是 1。
    expect(onSelect).toHaveBeenCalledWith(1);
});

test("空表给出空态（不是一张空网格）", () => {
    const el = mount([]);
    expect(el.querySelectorAll("[data-hs-midi-event-row]")).toHaveLength(0);
    expect(el.textContent ?? "").toContain(String(enUS.midi_event_list_empty));
});

test("极短音符的时值仍然可读（三位小数）", () => {
    const el = mount([note(0, 0.003)]);
    expect(el.textContent ?? "").toContain("0.003s");
});
