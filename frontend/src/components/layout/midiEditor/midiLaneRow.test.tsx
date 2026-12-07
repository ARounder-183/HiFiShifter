// @vitest-environment jsdom
/**
 * 行带的**结构契约**（I89 / I90 / I96）—— 这一组钉的是问题 2、4、9 的修法。
 *
 * 1. 一条行 = **一个** `data-hs-midi-lane-row` 节点；
 * 2. 抓手是行带的**直接子元素**且 `left-0 right-0` ⇒ 它的包含块就是整宽的行带
 *    （挂在一个 56px 的窄列里，它就是"左上角一个很短的抓手"）；
 * 3. 值轴宽 = `AXIS_W`，绘图区左缘紧接其后；
 * 4. 头部高 = `MIDI_LANE_HEADER_PX`，名字能完整写出来（不再被 56px 截成「力...」）。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { resolveMidiEditorColors } from "./midiEditorColors";
import { MidiLaneRow } from "./MidiLaneRow";
import type { MidiLanesModel } from "./midiModelFacades";
import { MIDI_LANE_HEADER_PX, type MidiLaneSpec } from "../../../features/midiEditor/lanes";
import { AXIS_W } from "../pianoRoll/constants";
import { enUS } from "../../../i18n/en-US";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

const COLORS = resolveMidiEditorColors(true);

const SPEC: MidiLaneSpec = {
    id: "lane-1",
    source: { kind: "control_change", controller: 74 },
    heightPx: 96,
    channel: 3,
};

function makeModel(overrides: Partial<Record<string, unknown>> = {}): MidiLanesModel {
    const base = {
        laneSpecs: [SPEC],
        laneVisible: true,
        laneReadonlyFor: () => false,
        laneReadonlyReasonFor: () => null,
        expressionEditChannelFor: () => 0,
        expressionRoundTrip: "full",
        expressionEvents: [],
        readExpressionEvents: () => [],
        readDisplayNotes: () => [],
        readSelected: () => new Set<number>(),
        readViewport: () => ({ pxPerSec: 100, scrollLeftPx: 0, viewportWidthPx: 400 }),
        subscribePaint: () => () => undefined,
        colors: COLORS,
        fontFamily: "sans-serif",
        isDark: true,
        viewportApi: { timelineTicks: [] },
        onLanePointerDown: () => undefined,
        onLanePointerMove: () => undefined,
        onLanePointerLeave: () => undefined,
        onLaneDoubleClick: () => undefined,
        onLaneContextMenu: () => undefined,
        setLaneSource: () => undefined,
        setLaneChannel: () => undefined,
        setLaneHeight: () => undefined,
        addLane: () => undefined,
        removeLane: () => undefined,
        setLaneVisible: () => undefined,
        t: (key: keyof typeof enUS) => String(enUS[key] ?? key),
        tVars: (key: keyof typeof enUS, vars: Record<string, string | number>) =>
            String(enUS[key] ?? key).replace(/\{(\w+)\}/g, (_m, name: string) =>
                String(vars[name] ?? ""),
            ),
        ...overrides,
    };
    return base as unknown as MidiLanesModel;
}

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    HTMLCanvasElement.prototype.getBoundingClientRect = function () {
        return {
            x: 0,
            y: 0,
            width: 400,
            height: 77,
            top: 0,
            left: 0,
            right: 400,
            bottom: 77,
            toJSON: () => ({}),
        } as DOMRect;
    } as never;
    HTMLCanvasElement.prototype.getContext = (() => {
        const noop = () => undefined;
        return {
            fillStyle: "",
            strokeStyle: "",
            lineWidth: 1,
            globalAlpha: 1,
            font: "",
            textAlign: "start",
            textBaseline: "alphabetic",
            fillRect: noop,
            clearRect: noop,
            beginPath: noop,
            moveTo: noop,
            lineTo: noop,
            stroke: noop,
            save: noop,
            restore: noop,
            fillText: noop,
            setTransform: noop,
            measureText: () => ({ width: 10 }),
        } as unknown as CanvasRenderingContext2D;
    }) as never;
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

async function mount(model: MidiLanesModel, spec: MidiLaneSpec = SPEC): Promise<void> {
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <MidiLaneRow
                        lanes={model}
                        spec={spec}
                        maxStackPx={800}
                        onLiveHeight={() => undefined}
                    />
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
}

describe("MidiLaneRow（行带）", () => {
    it("一条行只有一个 data-hs-midi-lane-row 节点，没有左右两列", async () => {
        await mount(makeModel());
        expect(host.querySelectorAll("[data-hs-midi-lane-row]")).toHaveLength(1);
        expect(host.querySelector("[data-hs-midi-lane-surface]")).toBeNull();
        // 头部 / 值轴 / 绘图区都在**同一个**行带里。
        const band = host.querySelector("[data-hs-midi-lane-row]")!;
        expect(band.querySelector("[data-hs-midi-lane-head]")).not.toBeNull();
        expect(band.querySelector("[data-hs-midi-lane-axis]")).not.toBeNull();
        expect(band.querySelector("[data-hs-midi-lane-plot]")).not.toBeNull();
    });

    it("抓手是行带的直接子元素，且 left-0 right-0（包含块 = 整宽）", async () => {
        await mount(makeModel());
        const grip = host.querySelector<HTMLElement>("[data-hs-midi-lane-grip]");
        expect(grip).not.toBeNull();
        const band = host.querySelector("[data-hs-midi-lane-row]")!;
        expect(grip!.parentElement).toBe(band);
        expect(grip!.className).toContain("left-0");
        expect(grip!.className).toContain("right-0");
        // 行带不得裁剪：抓手上下各 3px 越界，裁了第一条行就只剩一半。
        expect(band.className).not.toContain("overflow-hidden");
    });

    it("值轴宽 = AXIS_W，绘图区左缘紧接其后", async () => {
        await mount(makeModel());
        const axis = host.querySelector<HTMLElement>("[data-hs-midi-lane-axis]")!;
        expect(axis.style.width).toBe(AXIS_W + "px");
        // 轴与绘图区是同一个 flex 行的两个兄弟。
        expect(axis.nextElementSibling).toBe(host.querySelector("[data-hs-midi-lane-plot]"));
    });

    it("头部高 = MIDI_LANE_HEADER_PX，名字完整（CC 74 不被截断）", async () => {
        await mount(makeModel());
        const head = host.querySelector<HTMLElement>("[data-hs-midi-lane-head]")!;
        expect(head.style.height).toBe(MIDI_LANE_HEADER_PX + "px");
        expect(head.textContent).toContain("CC 74");
        expect(head.textContent).not.toContain("...");
    });

    it("通道色条是行带上的整行高色条（不在头部按钮里）", async () => {
        await mount(makeModel());
        const stripe = host.querySelector<HTMLElement>("[data-hs-midi-lane-channel]")!;
        expect(stripe).not.toBeNull();
        expect(stripe.parentElement).toBe(host.querySelector("[data-hs-midi-lane-row]"));
        expect(stripe.className).toContain("inset-y-0");
    });
});
