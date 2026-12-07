// @vitest-environment jsdom
/**
 * 行栈的**布局契约**（组件级）。
 *
 * 三条（对应 §3.2 / I89 / I90）：
 * 1. N 条行 ⇒ N 条**行带**（一条行只有一个 DOM 节点）；
 * 2. 预算不够时先压，不拒绝渲染（行高来自 `fitMidiLaneHeights`）；
 * 3. 播放头竖线在一个 `left: AXIS_W` 的裁剪盒里 —— 它的坐标是视口坐标，
 *    而行栈从面板左缘开始（左边 56px 是值轴）。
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
import type { MidiLanesModel } from "./midiModelFacades";
import { MIDI_LANE_HEIGHT, type MidiLaneSpec } from "../../../features/midiEditor/lanes";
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

const VIEWPORT = {
    pxPerSec: 100,
    scrollLeftPx: 0,
    scrollTopPx: 0,
    documentWidthPx: 1000,
    contentWidthPx: 1000,
    paddedContentWidthPx: 1400,
    rowHeightPx: 12,
    viewportWidthPx: 400,
    viewportHeightPx: 120,
};

/*
 * 控制器行的 channel 是**写入通道**，必须具体（见 MidiLaneSpec.channel）。
 * 这里给两条不同的通道：同一号 CC 在 CH 1 / CH 2 上是两条不同的曲线。
 */
const LANES: readonly MidiLaneSpec[] = [
    { id: "lane-1", source: { kind: "velocity" }, heightPx: 96, channel: null },
    {
        id: "lane-2",
        source: { kind: "control_change", controller: 11 },
        heightPx: 72,
        channel: 0,
    },
    { id: "lane-3", source: { kind: "pitch_bend" }, heightPx: 64, channel: 1 },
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
        readSelectedPointIndex: () => null,
        readHoverPointIndex: () => null,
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
        onLaneKeyDown: () => undefined,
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
    localStorage.setItem("hifishifter.locale", "en-US");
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
            font: "",
            textAlign: "start",
            textBaseline: "alphabetic",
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
                    <MidiLaneStack
                        lanes={model}
                        maxStackPx={maxStackPx}
                        onLiveHeight={() => undefined}
                    />
                </I18nProvider>
            </AppThemeProvider>,
        );
    });
}

describe("MidiLaneStack", () => {
    it("三条行 ⇒ 三个行带，高度就是各自的高度", async () => {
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

    it("每条行各一块值轴画布（第 7 块画布）", async () => {
        await mount(makeModel());
        expect(host.querySelectorAll("[data-hs-midi-lane-axis-canvas]")).toHaveLength(LANES.length);
    });

    it("预算不够时压缩渲染（不拒绝渲染）", async () => {
        await mount(makeModel(), 150);
        const rows = [...host.querySelectorAll<HTMLElement>("[data-hs-midi-lane-row]")];
        const total = rows.reduce((sum, row) => sum + Number.parseFloat(row.style.height), 0);
        expect(total).toBeLessThanOrEqual(150);
        // 压缩后仍不低于 min。
        for (const row of rows) {
            expect(Number.parseFloat(row.style.height)).toBeGreaterThanOrEqual(
                MIDI_LANE_HEIGHT.min,
            );
        }
    });

    it("没有 data-hs-midi-lane-surface（两列结构已不存在）", async () => {
        await mount(makeModel());
        expect(host.querySelector("[data-hs-midi-lane-surface]")).toBeNull();
    });

    /*
     * 【核心回归】行栈整块在滚动容器**之外**，wheel 不会冒泡到卷帘。没有自己的
     * 监听时，矩阵里的 controllerLane 那一组规则是死代码：用户在控制器行上滚动，
     * 要么滚动整个页面，要么什么都不发生。
     */
    it("行栈自己挂滚轮监听：转发成 controllerLane 表面", async () => {
        const calls: string[] = [];
        const model = makeModel({
            viewportApi: {
                timelineTicks: [],
                handleSurfaceWheel: (surface: string) => calls.push(surface),
            },
        });
        await mount(model);
        const stack = host.querySelector<HTMLElement>("[data-hs-midi-lane-stack]");
        expect(stack).not.toBeNull();
        await act(async () => {
            stack!.dispatchEvent(new WheelEvent("wheel", { deltaY: 100, bubbles: true }));
        });
        expect(calls).toEqual(["controllerLane"]);
    });

    it("在行头上滚动也命中（监听挂在根节点，不是绘图区）", async () => {
        const calls: string[] = [];
        const model = makeModel({
            viewportApi: {
                timelineTicks: [],
                handleSurfaceWheel: (surface: string) => calls.push(surface),
            },
        });
        await mount(model);
        const head = host.querySelector<HTMLElement>("[data-hs-midi-lane-head]");
        expect(head).not.toBeNull();
        await act(async () => {
            head!.dispatchEvent(new WheelEvent("wheel", { deltaY: -100, bubbles: true }));
        });
        expect(calls).toEqual(["controllerLane"]);
    });

    it("播放头竖线在一个 left = AXIS_W 的裁剪盒里", async () => {
        await mount(makeModel());
        const line = host.querySelector<HTMLElement>("[data-hs-midi-lane-playhead]");
        expect(line).not.toBeNull();
        const box = line!.parentElement!;
        expect(box.style.left).toBe(AXIS_W + "px");
        expect(box.className).toContain("overflow-hidden");
        // 线本身不再自己算宽度（宽度由 `applyPlayheadDom` 与左缘同一次写入）。
        expect(line!.style.width).toBe("");
    });
});
