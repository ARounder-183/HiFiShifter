// @vitest-environment jsdom
/**
 * 参数编辑器 MIDI 音符层（canvas）的门控与重绘时机。
 *
 * 钉住三条契约：
 * 1. **门控**：`enabled` 为假或参数轴不是 pitch 时一帧都不画；
 * 2. **永不接管指针**：`pointer-events-none`（这一层是参考，不是编辑目标）；
 * 3. **跟随视口**：总线发布新视口后**直接重绘**，且不依赖 React 重渲染
 *    （旧实现的 4000 个 div 正是每次滚动都重排一次）。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { MidiNotePreviewCanvas } from "./MidiNotePreviewCanvas";
import { pianoRollInteractionViewportBus } from "./pianoRollInteractionViewportBus";
import type { ClipInfo, TrackInfo } from "../../../features/session/sessionTypes";
import { AppThemeProvider } from "../../../theme/AppThemeProvider";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

/** 只记录 `fillRect` 的哑上下文（jsdom 没有 2D 上下文）。 */
function createRecordingContext(): { ctx: unknown; fills: number[] } {
    const fills: number[] = [];
    const ctx = new Proxy(
        {},
        {
            get: (_target, key) => {
                if (key === "fillRect") {
                    return (x: number) => {
                        fills.push(x);
                    };
                }
                if (key === "measureText") return () => ({ width: 10 });
                return () => undefined;
            },
            set: () => true,
        },
    );
    return { ctx, fills };
}

let host: HTMLDivElement;
let root: Root;
let recording: { ctx: unknown; fills: number[] };
const originalGetContext = HTMLCanvasElement.prototype.getContext;

beforeEach(() => {
    recording = createRecordingContext();
    HTMLCanvasElement.prototype.getContext = (() => recording.ctx) as never;
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
    HTMLCanvasElement.prototype.getContext = originalGetContext;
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
}): Promise<HTMLElement> {
    await act(async () => {
        root.render(
            <AppThemeProvider>
                <MidiNotePreviewCanvas
                    clips={props.clips}
                    tracks={[TRACK]}
                    rootTrackId={null}
                    enabled={props.enabled}
                    focusedClipId={props.focusedClipId ?? null}
                />
            </AppThemeProvider>,
        );
    });
    return host;
}

function publish(param = "pitch"): void {
    pianoRollInteractionViewportBus.publish({
        scrollLeftPx: 0,
        pxPerSec: 150,
        viewportWidthPx: 400,
        viewportHeightPx: 300,
        param,
        valueCenter: 60,
        valueSpan: 24,
        dpr: 1,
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

    it("音高来源身份不挂音符层（那条片段只画参考虚线）", async () => {
        publish();
        recording.fills.length = 0;
        await render({
            clips: [
                clip({
                    midiPitchSource: { channels: 0xffff, flatten: "highest", fillGaps: false },
                }),
            ],
            enabled: true,
        });
        expect(recording.fills).toHaveLength(0);
    });

    it("总线发布新视口后直接重绘（不依赖 React 重渲染）", async () => {
        publish();
        recording.fills.length = 0;
        await render({ clips: [clip()], enabled: true });
        const before = recording.fills.length;
        expect(before).toBe(2);
        // 平移一个像素：同一批音符仍被画，说明回调确实重绘了。
        await act(async () => {
            pianoRollInteractionViewportBus.publish({
                scrollLeftPx: 10,
                pxPerSec: 150,
                viewportWidthPx: 400,
                viewportHeightPx: 300,
                param: "pitch",
                valueCenter: 60,
                valueSpan: 24,
                dpr: 1,
            });
            await Promise.resolve();
        });
        expect(recording.fills.length).toBeGreaterThan(before);
    });
});
