// @vitest-environment jsdom
/**
 * 参数编辑器 MIDI 音符层（canvas）的门控与重绘时机。
 *
 * 钉住四条契约：
 * 1. **门控**：`enabled` 为假或参数轴不是 pitch 时一帧都不画；
 * 2. **永不接管指针**：`pointer-events-none`（这一层是参考，不是编辑目标）；
 * 3. **跟随渲染视口**：渲染视口发布后**直接重绘**，且不依赖 React 重渲染；
 * 4. **几何与主画布同源**：块的中心 y 必须等于 `pitchValueToY(pitch + 0.5)`，
 *    横向必须落在 `secToViewportPx(axis, startSec)` 上（±0.5px）。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { MidiNotePreviewCanvas } from "./MidiNotePreviewCanvas";
import { MIDI_PREVIEW_ALPHA } from "../../../features/midiEditor/midiPreviewAlpha";
import {
    publishRenderViewport,
    readRenderViewport,
    resetRenderViewportForTests,
} from "./panel/renderViewport";
import { pitchValueToY } from "../../../features/midiEditor/previewProjection";
import type { ClipInfo, TrackInfo } from "../../../features/session/sessionTypes";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";
import { createTimelineAxis } from "../renderKernel/timelineAxis";
import { resolvePianoRollSurfaceFrame } from "../../../features/midiEditor/projection/surfaceFrame";
import * as frontendLogModule from "../../../services/frontendLog";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

interface Fill {
    readonly x: number;
    readonly y: number;
    readonly w: number;
    readonly h: number;
    /** 落笔时的 `globalAlpha`（N-03 的浓度断言读它）。 */
    readonly alpha: number;
}

/** 只记录 `fillRect` 的哑上下文（jsdom 没有 2D 上下文）。 */
interface Stroke {
    readonly dash: readonly number[];
    readonly lineWidth: number;
    readonly alpha: number;
}

function createRecordingContext(): { ctx: unknown; fills: Fill[]; strokes: Stroke[] } {
    const fills: Fill[] = [];
    const strokes: Stroke[] = [];
    let alpha = 1;
    let dash: readonly number[] = [];
    let lineWidth = 1;
    const ctx = new Proxy(
        {},
        {
            get: (_target, key) => {
                if (key === "fillRect") {
                    return (x: number, y: number, w: number, h: number) => {
                        fills.push({ x, y, w, h, alpha });
                    };
                }
                if (key === "stroke") {
                    return () => strokes.push({ dash: [...dash], lineWidth, alpha });
                }
                if (key === "setLineDash") {
                    return (next: readonly number[]) => {
                        dash = Array.isArray(next) ? [...next] : [];
                    };
                }
                if (key === "measureText") return () => ({ width: 10 });
                return () => undefined;
            },
            set: (_target, key, value) => {
                if (key === "globalAlpha") alpha = typeof value === "number" ? value : 1;
                if (key === "lineWidth") lineWidth = typeof value === "number" ? value : 1;
                return true;
            },
        },
    );
    return { ctx, fills, strokes };
}

let host: HTMLDivElement;
let root: Root;
let recording: { ctx: unknown; fills: Fill[]; strokes: Stroke[] };
const originalGetContext = HTMLCanvasElement.prototype.getContext;
const originalGetBoundingClientRect = HTMLCanvasElement.prototype.getBoundingClientRect;

beforeEach(() => {
    resetRenderViewportForTests();
    recording = createRecordingContext();
    HTMLCanvasElement.prototype.getContext = (() => recording.ctx) as never;
    // jsdom 没有布局：默认 rect 是 0x0，而组件会跳过小于 8px 的画布。
    // 这里给一个真实尺寸，让门控测的是绘制契约而不是 jsdom 的布局缺失。
    HTMLCanvasElement.prototype.getBoundingClientRect = (() =>
        ({
            width: 400,
            height: 300,
            top: 0,
            left: 0,
            right: 400,
            bottom: 300,
        }) as DOMRect) as never;
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
    HTMLCanvasElement.prototype.getContext = originalGetContext;
    HTMLCanvasElement.prototype.getBoundingClientRect = originalGetBoundingClientRect;
});

const TRACK = { id: "track", name: "T" } as unknown as TrackInfo;

function clip(overrides: Partial<ClipInfo> = {}): ClipInfo {
    return {
        id: "clip",
        trackId: "track",
        name: "MIDI",
        startSec: 0,
        lengthSec: 2,
        gain: 1,
        playbackRate: 1,
        muted: false,
        fadeInSec: 0,
        fadeOutSec: 0,
        midiContentKind: "midi_take",
        midiTakeNoteCount: 2,
        midiTakeNoteData: [
            { startSec: 0, endSec: 0.5, note: 60, velocity: 100, channel: 0, muted: false },
            { startSec: 1, endSec: 1.5, note: 64, velocity: 100, channel: 0, muted: false },
        ],
        ...overrides,
    } as ClipInfo;
}

async function render(props: {
    clips: ClipInfo[];
    enabled: boolean;
    focusedClipId?: string | null;
    tracks?: TrackInfo[];
    visibleChannels?: number;
}): Promise<HTMLElement> {
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <MidiNotePreviewCanvas
                    clips={props.clips}
                    tracks={props.tracks ?? [TRACK]}
                    enabled={props.enabled}
                    focusedClipId={props.focusedClipId ?? null}
                    visibleChannels={props.visibleChannels ?? 0xffff}
                />
            </AppThemeProvider>,
        );
    });
    return host;
}

function publish(param = "pitch", overrides: Record<string, number> = {}): void {
    const pxPerSec = overrides.pxPerSec ?? 150;
    const scrollLeftPx = overrides.scrollLeftPx ?? 0;
    const widthPx = overrides.widthPx ?? 400;
    const heightPx = overrides.heightPx ?? 300;
    const valueCenter = overrides.valueCenter ?? 60;
    const valueSpan = overrides.valueSpan ?? 24;
    const dpr = overrides.dpr ?? 1;
    const axis = createTimelineAxis({ pxPerSec, scrollLeftPx, viewportWidthPx: widthPx, dpr });
    publishRenderViewport({
        scrollLeftPx,
        pxPerSec,
        widthPx,
        heightPx,
        param,
        valueCenter,
        valueSpan,
        dpr,
        surfaceFrame: resolvePianoRollSurfaceFrame({
            axis,
            pitchAxis: { mode: "absolute", valueCenter, valueSpan },
            widthPx,
            heightPx,
            dpr,
        }),
    });
}

describe("MidiNotePreviewCanvas", () => {
    it("渲染 canvas 且永不接管指针", async () => {
        publish();
        const dom = await render({ clips: [clip()], enabled: true });
        const canvas = dom.querySelector("[data-hs-midi-note-preview]");
        expect(canvas).not.toBeNull();
        expect(canvas!.tagName).toBe("CANVAS");
        expect(canvas!.className).toContain("pointer-events-none");
        /*
         * canvas 是 replaced element：绝对定位 + inset-0 且 width/height:auto 时
         * 取**固有尺寸**，不会自动撑满父级。必须显式 h-full w-full，否则
         * `canvas.width = frame.width * dpr` 会反向放大布局尺寸，下一帧测到更大
         * 的 rect、再写更大的 width —— 分形增长，音符层整块消失。
         */
        expect(canvas!.className).toContain("h-full");
        expect(canvas!.className).toContain("w-full");
        // 旧实现的 DOM 音符层必须彻底消失。
        expect(dom.querySelector("div.pointer-events-none.absolute.inset-0")).toBeNull();
    });

    it("门控关闭时一帧都不画", async () => {
        publish();
        recording.fills.length = 0;
        await render({ clips: [clip()], enabled: false });
        expect(recording.fills).toHaveLength(0);
    });

    it("参数轴不是 pitch 时不画", async () => {
        publish("formant");
        recording.fills.length = 0;
        await render({ clips: [clip()], enabled: true });
        expect(recording.fills).toHaveLength(0);
    });

    it("有 midiNotes 片段时逐枚画块", async () => {
        publish();
        recording.fills.length = 0;
        await render({ clips: [clip()], enabled: true });
        expect(recording.fills.length).toBe(2);
    });

    it("音高来源身份不挂音符层，只画 2px 虚线参考线（M-15）", async () => {
        publish();
        recording.fills.length = 0;
        recording.strokes.length = 0;
        await render({
            clips: [
                clip({
                    midiPitchSource: {
                        enabled: true,
                        options: { channels: 0xffff, flatten: "highest", fillGaps: false },
                    },
                }),
            ],
            enabled: true,
        });
        expect(recording.fills).toHaveLength(0);
        expect(recording.strokes.length).toBeGreaterThan(0);
        expect(recording.strokes[0]!.dash).toEqual([4, 3]);
        expect(recording.strokes[0]!.lineWidth).toBe(2);
    });

    it("主画布尚未发布时（1×1 占位 surfaceFrame）不记 canvas-size-mismatch", async () => {
        const warn = vi.spyOn(frontendLogModule, "frontendLog").mockImplementation(() => undefined);
        recording.fills.length = 0;
        await render({ clips: [clip()], enabled: true });
        const mismatches = warn.mock.calls.filter(
            (call) => call[1] === "midi.preview.canvas-size-mismatch",
        );
        expect(mismatches).toHaveLength(0);
        expect(recording.fills).toHaveLength(0);
        warn.mockRestore();
    });

    it("渲染视口发布后直接重绘（不依赖 React 重渲染）", async () => {
        publish();
        recording.fills.length = 0;
        await render({ clips: [clip()], enabled: true });
        const before = recording.fills.length;
        expect(before).toBe(2);
        await act(async () => {
            publish("pitch", { scrollLeftPx: 10 });
        });
        expect(recording.fills.length).toBeGreaterThan(before);
    });

    it("块心 y 与钢琴键行心同一函数（±1 物理像素）", async () => {
        /*
         * 【为什么是 1 个**物理**像素而不是 0.5 CSS px】行边界与块高都落在设备像素
         * 上（行格栅）：边界取整误差 <= 0.5 物理像素，块高居中再取整又 <= 0.5，
         * 合计上界 1 个物理像素。把它写成 0.5 CSS px 会逼着实现放弃像素对齐 ——
         * 那正是"同一排线时粗时细"的来源。
         */
        publish();
        recording.fills.length = 0;
        await render({ clips: [clip()], enabled: true });
        const [first] = recording.fills;
        expect(first).toBeDefined();
        const expected = pitchValueToY(60 + 0.5, 60, 24, 300);
        const center = first!.y + first!.h / 2;
        const dpr = window.devicePixelRatio || 1;
        expect(Math.abs(center - expected)).toBeLessThanOrEqual(1 / dpr + 1e-9);
    });

    it("分数高度：块心用主画布 surfaceFrame 的同一个 lattice（≤0.5 物理像素）", async () => {
        publish("pitch", { heightPx: 300.25, dpr: 1.5 });
        recording.fills.length = 0;
        await render({ clips: [clip()], enabled: true });
        const frame = readRenderViewport().surfaceFrame;
        const note = clip().midiTakeNoteData![0]!;
        const expected = frame.pitchLattice.centerPx(note.note);
        const first = recording.fills[0]!;
        const center = first.y + first.h / 2;
        expect(Math.abs(center - expected)).toBeLessThanOrEqual(0.5 / frame.dpr + 1e-9);
    });

    it("横向位置来自渲染视口的轴（±0.5px）", async () => {
        publish();
        recording.fills.length = 0;
        await render({ clips: [clip()], enabled: true });
        const [first] = recording.fills;
        // 音符 0 从 0s 开始、片段从 0s 开始、scrollLeft=0 ⇒ x=0。
        expect(Math.abs(first!.x - 0)).toBeLessThanOrEqual(0.5);
        // 第二枚从 1s 开始 ⇒ 150px/s × 1s = 150px。
        const second = recording.fills[1]!;
        expect(Math.abs(second.x - 150)).toBeLessThanOrEqual(0.5);
    });

    /*
     * N-03：轨道静音 / 独奏必须影响背景层的浓度。
     *
     * 【为什么量的是 alpha 而不是"画了几块"】不可听的轨道**仍然要画**（用户需要看到
     * 内容还在），只是与"音符自身静音"同一种弱化。若这里改成"一块都不画"，用户会
     * 以为内容丢了 —— 那比静音没生效更糟。
     */
    it("轨道静音：整条片段按静音浓度画（N-03）", async () => {
        publish();
        recording.fills.length = 0;
        await render({
            clips: [clip()],
            enabled: true,
            focusedClipId: "clip",
            tracks: [{ id: "track", name: "T", muted: true, solo: false } as unknown as TrackInfo],
        });
        expect(recording.fills.length).toBe(2);
        expect(recording.fills[0]!.alpha).toBeCloseTo(
            MIDI_PREVIEW_ALPHA.paramFocused * MIDI_PREVIEW_ALPHA.muted,
            6,
        );
    });

    it("别的轨道在独奏：本轨片段同样被压暗（N-03）", async () => {
        publish();
        recording.fills.length = 0;
        await render({
            clips: [clip()],
            enabled: true,
            focusedClipId: "clip",
            tracks: [
                { id: "track", name: "T", muted: false, solo: false } as unknown as TrackInfo,
                { id: "other", name: "O", muted: false, solo: true } as unknown as TrackInfo,
            ],
        });
        expect(recording.fills[0]!.alpha).toBeCloseTo(
            MIDI_PREVIEW_ALPHA.paramFocused * MIDI_PREVIEW_ALPHA.muted,
            6,
        );
    });

    it("轨道可听时保持基准浓度（对照组）", async () => {
        publish();
        recording.fills.length = 0;
        await render({
            clips: [clip()],
            enabled: true,
            focusedClipId: "clip",
            tracks: [{ id: "track", name: "T", muted: false, solo: false } as unknown as TrackInfo],
        });
        expect(recording.fills[0]!.alpha).toBeCloseTo(MIDI_PREVIEW_ALPHA.paramFocused, 6);
    });

    /*
     * 项目级映射：**所有** MIDI 片段都画，焦点只决定浓度与绘制顺序。
     *
     * 【为什么量 fills 的数量】"画不画"是这一轮的核心变化；浓度由 N-03 那组用例
     * 单独钉住。用 alpha 断言会让这条在调色板微调时误报。
     */
    it("画工程里所有 MIDI 片段，而不只是焦点片段", async () => {
        publish("pitch", { pxPerSec: 50 });
        recording.fills.length = 0;
        await render({
            clips: [clip({ id: "focused", startSec: 0 }), clip({ id: "neighbour", startSec: 2 })],
            enabled: true,
            focusedClipId: "focused",
        });
        // 两条片段各 2 枚音符。
        expect(recording.fills).toHaveLength(4);
        // 焦点片段最后画（在最上层），因此前两枚是邻居。
        expect(recording.fills[0]!.alpha).toBeCloseTo(MIDI_PREVIEW_ALPHA.paramNeighbour, 6);
        expect(recording.fills[2]!.alpha).toBeCloseTo(MIDI_PREVIEW_ALPHA.paramFocused, 6);
    });

    it("跨 root track 的 MIDI 片段同样绘制", async () => {
        publish("pitch", { pxPerSec: 50 });
        recording.fills.length = 0;
        await render({
            clips: [
                clip({ id: "a", trackId: "track", startSec: 0 }),
                clip({ id: "b", trackId: "child", startSec: 2 }),
            ],
            enabled: true,
            focusedClipId: "a",
            tracks: [
                { id: "track", name: "T", parentId: null } as unknown as TrackInfo,
                { id: "child", name: "C", parentId: "track" } as unknown as TrackInfo,
            ],
        });
        expect(recording.fills).toHaveLength(4);
    });

    it("没有焦点片段时所有片段都按邻片段浓度画", async () => {
        publish("pitch", { pxPerSec: 50 });
        recording.fills.length = 0;
        await render({
            clips: [clip({ id: "a", startSec: 0 }), clip({ id: "b", startSec: 2 })],
            enabled: true,
            focusedClipId: null,
        });
        expect(recording.fills).toHaveLength(4);
        for (const fill of recording.fills) {
            expect(fill.alpha).toBeCloseTo(MIDI_PREVIEW_ALPHA.paramNeighbour, 6);
        }
    });

    /*
     * N-01：可见通道掩码必须真的过滤到背景层 —— 隐藏的通道不是"画淡一点"，
     * 而是**不画**（否则用户会看到点不到、选不中的音符块）。
     */
    it("visibleChannels 过滤掉隐藏通道的音符（N-01）", async () => {
        publish();
        recording.fills.length = 0;
        await render({
            clips: [
                clip({
                    midiTakeNoteData: [
                        {
                            startSec: 0,
                            endSec: 0.5,
                            note: 60,
                            velocity: 100,
                            channel: 0,
                            muted: false,
                        },
                        {
                            startSec: 1,
                            endSec: 1.5,
                            note: 64,
                            velocity: 100,
                            channel: 1,
                            muted: false,
                        },
                    ],
                }),
            ],
            enabled: true,
            visibleChannels: 0x0001,
        });
        expect(recording.fills).toHaveLength(1);
    });
});
