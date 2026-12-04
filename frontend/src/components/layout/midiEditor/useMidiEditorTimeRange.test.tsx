// @vitest-environment jsdom
/**
 * 标尺顶部的时间范围拖动（M-02）。
 *
 * 三条契约：
 * 1. 拖动结束写出一段范围，并把它**通知**出去（面板据此更新状态片）；
 * 2. 新选区 = 范围内的音符 ∩ 原选区（范围只缩小、不扩大）；
 * 3. 没有拖动的单击 = 清除范围（"取消"的唯一自然手势）。
 */
import type React from "react";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import {
    readMidiTimeRange,
    resetMidiTimeRangeForTests,
} from "../../../features/midiEditor/timeRange";
import { useMidiEditorTimeRange } from "./useMidiEditorTimeRange";
import type { MidiViewport } from "./midiViewport";
import type { MidiNoteHandle } from "./midiNoteIdentity";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const VIEWPORT: MidiViewport = {
    pxPerSec: 100,
    scrollLeftPx: 0,
    scrollTopPx: 0,
    contentWidthPx: 1000,
    paddedContentWidthPx: 1400,
    rowHeightPx: 12,
    viewportWidthPx: 800,
    viewportHeightPx: 400,
};

function note(startSec: number): MidiNote {
    return {
        startSec,
        endSec: startSec + 0.5,
        note: 60,
        velocity: 100,
        releaseVelocity: 0,
        channel: 0,
        muted: false,
    };
}

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    resetMidiTimeRangeForTests();
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

function mount(args: {
    notes: MidiNote[];
    selectAgainst: (
        table: readonly MidiNote[],
        indices: readonly number[],
        intentional: boolean,
    ) => void;
}): HTMLElement {
    const selectionRef: React.RefObject<ReadonlySet<MidiNoteHandle>> = {
        current: new Set<MidiNoteHandle>(),
    };
    function Harness() {
        const api = useMidiEditorTimeRange({
            bindingKey: "clip|take",
            readViewport: () => VIEWPORT,
            baseNotes: () => args.notes,
            selectionRef,
            selectAgainst: args.selectAgainst,
            requestFrame: () => undefined,
        });
        return (
            <div
                data-band
                style={{ height: 6, position: "absolute", left: 0, top: 0, right: 0 }}
                onPointerDown={(event) => api.onTimeRangePointerDown(event)}
            />
        );
    }
    act(() => {
        root.render(<Harness />);
    });
    const band = host.querySelector<HTMLElement>("[data-band]")!;
    // jsdom 没有排版：把带子的矩形桩成"左缘 0、宽 800"。
    band.getBoundingClientRect = () =>
        ({
            left: 0,
            top: 0,
            right: 800,
            bottom: 6,
            width: 800,
            height: 6,
            x: 0,
            y: 0,
            toJSON: () => ({}),
        }) as DOMRect;
    return band;
}

function pointerDown(band: HTMLElement, clientX: number): void {
    act(() => {
        band.dispatchEvent(
            new MouseEvent("pointerdown", { bubbles: true, button: 0, clientX, clientY: 3 }),
        );
    });
}

function moveTo(clientX: number): void {
    act(() => {
        window.dispatchEvent(new MouseEvent("mousemove", { bubbles: true, clientX, clientY: 3 }));
    });
}

function release(clientX: number): void {
    act(() => {
        window.dispatchEvent(new MouseEvent("mouseup", { bubbles: true, clientX, clientY: 3 }));
    });
}

describe("useMidiEditorTimeRange", () => {
    it("拖出 1s–3s：范围写进原子，选区取范围内的音符", () => {
        const notes = [note(0.5), note(1.5), note(2.5), note(4)];
        const selectAgainst = vi.fn();
        const band = mount({ notes, selectAgainst });

        pointerDown(band, 100); // 1.0s
        moveTo(300); // 3.0s
        release(300);

        expect(readMidiTimeRange()).toEqual({ startSec: 1, endSec: 3 });
        expect(selectAgainst).toHaveBeenCalledTimes(1);
        expect(selectAgainst.mock.calls[0]![1]).toEqual([1, 2]);
        expect(selectAgainst.mock.calls[0]![2]).toBe(true);
    });

    it("单击不拖动 = 清除范围，且不动选区", () => {
        const notes = [note(0.5), note(1.5)];
        const selectAgainst = vi.fn();
        const band = mount({ notes, selectAgainst });

        pointerDown(band, 100);
        release(100);

        expect(readMidiTimeRange()).toBeNull();
        expect(selectAgainst).not.toHaveBeenCalled();
    });
});
