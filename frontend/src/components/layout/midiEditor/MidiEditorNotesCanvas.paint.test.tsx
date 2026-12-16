// @vitest-environment jsdom
/**
 * 画布的两条**上屏**契约（D1 / D2 的回归）。
 *
 * 【为什么这两条必须单独钉住】它们都"不是类型错误"：
 *
 * 1. **D1**：选区里存的是 handle（值键 + 同值序号），画布却拿值键去查 ——
 *    两个字符串永远不相等，于是选中态从来没有在画面上出现过。这里让
 *    `readSelected()` 返回 `{0}`，断言**第一枚**音符用了 `noteSelectedFill`。
 * 2. **D2**：`dataRef` 写在 `useEffect` 里、`paint()` 跑在 `useLayoutEffect` 里，
 *    同一次提交内 layout 先于 passive ⇒ 画布永远读上一次提交的 `data`。这里
 *    改一次 `readSelected` 并**只等一次提交**，断言选中色当场出现。
 *
 * jsdom 没有 2D 上下文，也没有布局：`getBoundingClientRect` 恒为 0×0，
 * 画布会停在 1×1 并把所有音符裁掉。因此这里桩掉两个边界（画布矩形 + 上下文），
 * 只验证"这一次提交画了什么颜色"。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { MidiEditorNotesCanvas } from "./MidiEditorNotesCanvas";
import { resolveMidiEditorColors } from "./midiCanvasStyle";
import { MIDI_CHANNEL_COUNT, midiChannelPaint } from "../../../features/midiEditor/channelIdentity";
import { noteColorFor } from "../../../features/midiEditor/noteColor";
import { readDevicePixelRatio } from "../../../utils/devicePixelLine";

/** 通道 0（测试里所有音符都是它）的选中填充 —— 身份色接管了"选中"这一层。 */
const SELECTED_FILL = midiChannelPaint(0, "dark").selectedFill;
import type { MidiNote } from "../../../features/midiEditor/types";
import { resolveDraftConsumption } from "../../../features/timeline/clipConsumption";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

const COLORS = resolveMidiEditorColors();

/** 只画得出来的一枚音符：音高 120 落在视口顶部那一行。 */
const NOTE: MidiNote = {
    note: 120,
    startSec: 0,
    endSec: 0.5,
    velocity: 100,
    releaseVelocity: 0,
    channel: 0,
    muted: false,
};

interface FillCall {
    readonly style: string;
    readonly x: number;
    readonly y: number;
    readonly width: number;
    readonly height: number;
    readonly alpha: number;
}

/** 记录一次描边：样式、线宽与矩形。 */
interface StrokeCall {
    readonly style: string;
    readonly lineWidth: number;
    readonly x: number;
    readonly y: number;
    readonly width: number;
    readonly height: number;
}

/** 记录型上下文：只关心"用什么颜色填了哪个矩形"。 */
function createRecordingContext(): {
    ctx: CanvasRenderingContext2D;
    fills: FillCall[];
    strokes: StrokeCall[];
} {
    const fills: FillCall[] = [];
    const strokes: StrokeCall[] = [];
    const noop = () => undefined;
    const ctx = {
        fillStyle: "",
        strokeStyle: "",
        lineWidth: 1,
        globalAlpha: 1,
        font: "",
        textBaseline: "",
        textAlign: "",
        fillRect(x: number, y: number, width: number, height: number) {
            fills.push({
                style: String(this.fillStyle),
                x,
                y,
                width,
                height,
                alpha: Number(this.globalAlpha),
            });
        },
        clearRect: noop,
        strokeRect(x: number, y: number, width: number, height: number) {
            strokes.push({
                style: String(this.strokeStyle),
                lineWidth: Number(this.lineWidth),
                x,
                y,
                width,
                height,
            });
        },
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
    };
    return {
        ctx: ctx as unknown as CanvasRenderingContext2D,
        fills,
        strokes,
    };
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

/** 画布尺寸：jsdom 恒为 0×0，必须桩成真实面板的大小。 */
function stubCanvasRect(): void {
    HTMLCanvasElement.prototype.getBoundingClientRect = function () {
        return {
            x: 0,
            y: 0,
            width: 400,
            height: 300,
            top: 0,
            left: 0,
            right: 400,
            bottom: 300,
            toJSON: () => ({}),
        } as DOMRect;
    } as never;
}

function makeData(readSelected: () => ReadonlySet<number>) {
    return {
        readNotes: () => [NOTE],
        readSelected,
        readSelectionPreview: () => null,
        fontFamily: "sans-serif",
        ghostNotes: [] as MidiNote[],
        audibleChannels: 0xffff,
        colors: COLORS,
        showGhosts: false,
        readMarquee: () => null,
        readSnapGuide: () => null,
        channelPaint: (channel: number) => midiChannelPaint(channel, "dark"),
        // 着色模式与时值标签：默认（通道 / 不写时值），本文件不测它们。
        noteColor: (note: MidiNote) =>
            noteColorFor({
                mode: "channel",
                note,
                channelPaint: (channel: number) => midiChannelPaint(channel, "dark"),
                theme: "dark",
            }),
        formatNoteLength: () => "",
        quantizePreview: null,
        takeDiff: null,
        showChannelBadge: false,
        playWindow: null,
        readItemWindow: () => resolveDraftConsumption(4),
        scaleSegments: [],
        readHoverIndex: () => -1,
        readPitchSource: (): {
            options: { channels: number; flatten: "highest" | "lowest"; fillGaps: boolean };
            expression: readonly never[];
            pitchBendRanges: readonly number[];
        } | null => null,
        visibleChannels: 0xffff,
    };
}

const VIEWPORT = {
    pxPerSec: 100,
    scrollLeftPx: 0,
    scrollTopPx: 0,
    documentWidthPx: 1000,
    contentWidthPx: 1000,
    paddedContentWidthPx: 1400,
    rowHeightPx: 12,
    viewportWidthPx: 400,
    viewportHeightPx: 300,
};

function renderCanvas(data: ReturnType<typeof makeData>, listeners: Set<() => void>) {
    return (
        <MidiEditorNotesCanvas
            data={data}
            readViewport={() => VIEWPORT}
            subscribePaint={(listener) => {
                listeners.add(listener);
                return () => listeners.delete(listener);
            }}
            onPointerDown={() => undefined}
            onPointerMove={() => undefined}
            onPointerLeave={() => undefined}
            onDoubleClick={() => undefined}
            onContextMenu={() => undefined}
        />
    );
}

describe("MidiEditorNotesCanvas 的上屏契约", () => {
    it("D1：readSelected() 里的下标用选中色绘制", async () => {
        stubCanvasRect();
        const recording = createRecordingContext();
        HTMLCanvasElement.prototype.getContext = (() => recording.ctx) as never;
        const listeners = new Set<() => void>();

        await act(async () => {
            root.render(
                renderCanvas(
                    makeData(() => new Set([0])),
                    listeners,
                ),
            );
        });

        const selected = recording.fills.filter((fill) => fill.style === SELECTED_FILL);
        expect(selected.length, "选中音符必须用选中色画过至少一次").toBeGreaterThan(0);
        expect(selected[0]!.width).toBeGreaterThan(0);
    });

    it("D1：没有选中时一枚都不该用选中色", async () => {
        stubCanvasRect();
        const recording = createRecordingContext();
        HTMLCanvasElement.prototype.getContext = (() => recording.ctx) as never;
        const listeners = new Set<() => void>();

        await act(async () => {
            root.render(
                renderCanvas(
                    makeData(() => new Set<number>()),
                    listeners,
                ),
            );
        });

        expect(recording.fills.some((fill) => fill.style === SELECTED_FILL)).toBe(false);
    });

    /*
     * M-01 / D-20：**哪些音符在驱动声音**必须看得见。
     *
     * 勾掉一个通道之后派生线变了、音符没变 —— 用户没有任何证据说明发生了什么。
     * 这条门禁要求"通道不在来源掩码内"的音符以更低的 alpha 画出来。
     */
    it("通道不在音高来源掩码内的音符被降透明", async () => {
        stubCanvasRect();
        const recording = createRecordingContext();
        HTMLCanvasElement.prototype.getContext = (() => recording.ctx) as never;
        const listeners = new Set<() => void>();
        const masked: MidiNote = { ...NOTE, channel: 3 };
        const data = {
            ...makeData(() => new Set<number>()),
            readNotes: () => [NOTE, masked],
            readPitchSource: () => ({
                // 只有通道 0 参与派生；通道 3 的音符必须变淡。
                options: { channels: 1, flatten: "highest" as const, fillGaps: false },
                expression: [],
                pitchBendRanges: Array.from({ length: 16 }, () => 2),
            }),
        };

        await act(async () => {
            root.render(renderCanvas(data, listeners));
        });

        const noteFills = recording.fills.filter(
            (fill) => fill.width > 1 && fill.height > 1 && fill.style !== "rgba(0, 0, 0, 0)",
        );
        const alphas = noteFills.map((fill) => fill.alpha);
        expect(Math.min(...alphas)).toBeLessThan(0.5);
        expect(Math.max(...alphas)).toBeGreaterThan(0.9);
    });

    it("D2：改一次 readSelected，选中色在同一次提交里出现（不靠外部重绘）", async () => {
        stubCanvasRect();
        const recording = createRecordingContext();
        HTMLCanvasElement.prototype.getContext = (() => recording.ctx) as never;
        const listeners = new Set<() => void>();

        await act(async () => {
            root.render(
                renderCanvas(
                    makeData(() => new Set<number>()),
                    listeners,
                ),
            );
        });
        expect(recording.fills.some((fill) => fill.style === SELECTED_FILL)).toBe(false);

        recording.fills.length = 0;
        await act(async () => {
            root.render(
                renderCanvas(
                    makeData(() => new Set([0])),
                    listeners,
                ),
            );
        });

        /*
         * 【判据】这里**没有**调用任何 paint 订阅者，也没有等第二帧。
         * 如果 `dataRef.current = data` 又跑回 `useEffect` 里，这一次提交画的仍是
         * 上一份 `readSelected`（空集）—— 断言当场失败。
         */
        expect(recording.fills.some((fill) => fill.style === SELECTED_FILL)).toBe(true);
    });

    it("悬停用**专用**的低对比描边，且是 1 物理像素；选中仍是 2 物理像素", async () => {
        stubCanvasRect();
        const recording = createRecordingContext();
        HTMLCanvasElement.prototype.getContext = (() => recording.ctx) as never;
        const listeners = new Set<() => void>();
        const dpr = readDevicePixelRatio();

        // 悬停：readHoverIndex 指向唯一那枚音符。
        await act(async () => {
            root.render(
                renderCanvas(
                    {
                        ...makeData(() => new Set<number>()),
                        readHoverIndex: () => 0,
                    },
                    listeners,
                ),
            );
        });
        const hoverStroke = recording.strokes.find(
            (stroke) => stroke.style === COLORS.noteHoverBorder,
        );
        expect(hoverStroke, "悬停必须用 noteHoverBorder").toBeTruthy();
        expect(hoverStroke!.lineWidth).toBeCloseTo(1 / dpr, 6);
        // 旧实现用 selectedBorder 画 hover —— 这条断言就是那条回归的护栏。
        expect(
            recording.strokes.some(
                (stroke) => stroke.style === midiChannelPaint(0, "dark").selectedBorder,
            ),
        ).toBe(false);

        recording.strokes.length = 0;
        await act(async () => {
            root.render(
                renderCanvas(
                    makeData(() => new Set([0])),
                    listeners,
                ),
            );
        });
        const selectedStroke = recording.strokes.find(
            (stroke) => stroke.style === midiChannelPaint(0, "dark").selectedBorder,
        );
        expect(selectedStroke, "选中必须用通道的 selectedBorder").toBeTruthy();
        expect(selectedStroke!.lineWidth).toBeCloseTo(2 / dpr, 6);
    });

    it("鬼影音符用中性灰，不等于任何通道的身份填充", async () => {
        stubCanvasRect();
        const recording = createRecordingContext();
        HTMLCanvasElement.prototype.getContext = (() => recording.ctx) as never;
        const listeners = new Set<() => void>();

        await act(async () => {
            root.render(
                renderCanvas(
                    {
                        ...makeData(() => new Set<number>()),
                        ghostNotes: [NOTE],
                        showGhosts: true,
                    },
                    listeners,
                ),
            );
        });

        const ghost = recording.fills.find((fill) => fill.style === COLORS.ghostFill);
        expect(ghost, "鬼影必须用 ghostFill").toBeTruthy();
        for (let channel = 0; channel < MIDI_CHANNEL_COUNT; channel += 1) {
            expect(COLORS.ghostFill).not.toBe(midiChannelPaint(channel, "dark").fill);
        }
    });
});
