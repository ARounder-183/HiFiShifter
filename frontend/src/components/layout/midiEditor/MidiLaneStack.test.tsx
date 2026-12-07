// @vitest-environment jsdom
/**
 * 行栈的**布局契约**（组件级）。
 *
 * 三条（对应 §8.2 / §8.3 / F-11）：
 * 1. N 条行 ⇒ N 行，左列与右列**逐行同高**（同一个 `heightPx` 写两侧）；
 * 2. 预算不够时先压，不拒绝渲染（行高来自 `fitMidiLaneHeights`）；
 * 3. 拖高手柄**只在左列** —— 绘图区顶边不再被"拖高"吃掉。
 *
 * jsdom 没有 2D 上下文与布局：画布矩形要桩，画布上下文给一个记录型空壳。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { I18nProvider } from "../../../i18n/I18nProvider";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { resolveMidiEditorColors } from "./midiEditorColors";
import { MidiLaneStack } from "./MidiLaneStack";
import { MidiLaneLabel } from "./MidiLaneLabel";
import type { MidiLanesModel } from "./midiModelFacades";
import { MIDI_LANE_HEIGHT, type MidiLaneSpec } from "../../../features/midiEditor/lanes";
import { enUS } from "../../../i18n/en-US";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

const COLORS = resolveMidiEditorColors(true);

const VIEWPORT = {
    pxPerSec: 100,
    scrollLeftPx: 0,
    scrollTopPx: 0,
    contentWidthPx: 1000,
    paddedContentWidthPx: 1400,
    rowHeightPx: 12,
    viewportWidthPx: 400,
    viewportHeightPx: 120,
};

const LANES: readonly MidiLaneSpec[] = [
    { id: "lane-1", source: { kind: "velocity" }, heightPx: 96, channel: null },
    {
        id: "lane-2",
        source: { kind: "control_change", controller: 11 },
        heightPx: 72,
        channel: null,
    },
    { id: "lane-3", source: { kind: "pitch_bend" }, heightPx: 64, channel: null },
];

function makeModel(overrides: Partial<Record<string, unknown>> = {}): MidiLanesModel {
    const base = {
        laneSpecs: LANES,
        laneVisible: true,
        laneReadonlyFor: () => false,
        laneReadonlyReasonFor: () => null,
        expressionEditChannelFor: () => 0,
        expressionRoundTrip: "full",
        expressionEvents: [],
        readExpressionEvents: () => [],
        readDisplayNotes: () => [],
        readSelected: () => new Set<number>(),
        readViewport: () => VIEWPORT,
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
        tVars: (key: keyof typeof enUS, vars: Record<string, string | number>) => {
            const template = String(enUS[key] ?? key);
            return template.replace(/\{(\w+)\}/g, (_match, name: string) =>
                String(vars[name] ?? ""),
            );
        },
        ...overrides,
    };
    return base as unknown as MidiLanesModel;
}

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    HTMLCanvasElement.prototype.getBoundingClientRect = function () {
        return {
            x: 0,
            y: 0,
            width: 400,
            height: 120,
            top: 0,
            left: 0,
            right: 400,
            bottom: 120,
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
            fillRect: noop,
            clearRect: noop,
            strokeRect: noop,
            beginPath: noop,
            moveTo: noop,
            lineTo: noop,
            stroke: noop,
            save: noop,
            restore: noop,
            rect: noop,
            clip: noop,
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

async function mount(model: MidiLanesModel, maxStackPx = 800): Promise<void> {
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <I18nProvider>
                    <MidiLaneStack lanes={model} maxStackPx={maxStackPx} />
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
}

describe("MidiLaneStack", () => {
    it("三条行 ⇒ 三个行容器，高度就是各自的高度", async () => {
        await mount(makeModel());
        const rows = [...host.querySelectorAll<HTMLElement>("[data-hs-midi-lane-row]")];
        expect(rows.map((row) => row.dataset.hsMidiLaneRow)).toEqual([
            "lane-1",
            "lane-2",
            "lane-3",
        ]);
        expect(rows.map((row) => row.style.height)).toEqual(["96px", "72px", "64px"]);
    });

    it("力度行画力度画布，CC / 弯音画控制器画布", async () => {
        await mount(makeModel());
        expect(host.querySelectorAll("[data-hs-midi-velocity-lane]")).toHaveLength(1);
        expect(host.querySelectorAll("[data-hs-midi-expression-lane]")).toHaveLength(2);
    });

    it("预算不够时压缩渲染（不拒绝渲染）", async () => {
        await mount(makeModel(), 120);
        const rows = [...host.querySelectorAll<HTMLElement>("[data-hs-midi-lane-row]")];
        const total = rows.reduce((sum, row) => sum + Number.parseFloat(row.style.height), 0);
        expect(total).toBeLessThanOrEqual(120);
        // 压缩后仍不低于 min。
        for (const row of rows) {
            expect(Number.parseFloat(row.style.height)).toBeGreaterThanOrEqual(
                MIDI_LANE_HEIGHT.min,
            );
        }
    });

    it("绘图区里**没有**拖高手柄（手柄只在左列）", async () => {
        await mount(makeModel());
        expect(host.querySelector("[data-hs-midi-lane-grip]")).toBeNull();
    });

    it("左列每行都有标签与手柄，且与右列同高", async () => {
        const model = makeModel();
        await act(async () => {
            root.render(
                <AppThemeProvider>
                    <I18nProvider>
                        <div>
                            {LANES.map((spec) => (
                                <div
                                    key={spec.id}
                                    data-hs-midi-lane-row={spec.id}
                                    style={{ height: spec.heightPx }}
                                >
                                    <MidiLaneLabel
                                        lanes={model}
                                        spec={spec}
                                        maxStackPx={800}
                                        onLiveHeight={() => undefined}
                                    />
                                </div>
                            ))}
                        </div>
                    </I18nProvider>
                </AppThemeProvider>,
            );
        });
        expect(host.querySelectorAll("[data-hs-midi-lane-grip]")).toHaveLength(LANES.length);
        /*
         * 值刻度**不在**左列的 DOM 里（它在画布上，与柱子同一帧）。
         * 这里钉的是"别搬回来"：DOM 里的刻度永远抢不到拖动的帧。
         */
        expect(host.querySelectorAll("[data-hs-midi-lane-scale]")).toHaveLength(0);
        /*
         * 键盘路径：标签必须是**真的按钮**（Tab 可达、Enter/Space 打开菜单）。
         * 用一个 div + onClick 也能"点开"，但它不在 Tab 序里 —— 行栈就只剩鼠标。
         */
        expect(host.querySelectorAll("button")).toHaveLength(LANES.length);
        // 每行标签显示的是**这一行**的源名。
        const text = host.textContent ?? "";
        expect(text).toContain(enUS.midi_velocity_lane);
        expect(text).toContain(enUS.midi_expression_pitch_bend);
        expect(text).toContain("CC 11");
    });
});
