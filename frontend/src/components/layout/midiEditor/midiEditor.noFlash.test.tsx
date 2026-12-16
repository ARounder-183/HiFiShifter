// @vitest-environment jsdom
/**
 * **松手不闪回**：画布每帧都从 `readNotes()` 现读，不缓存任何一份数组。
 *
 * 【为什么这条能钉住缺陷】旧实现把 React state 里的 `notes`（= confirmed）传进画布，
 * 松手瞬间 draft 被清掉、pending 还没建立，那一帧画的就是 confirmed —— 用户看到
 * 音符先回原位。现在画布只持有一个**读取函数**（= `displayNotesOf`），
 * 因此"pending 已建立"这一帧画出来的必然是 `after`。
 *
 * 这里不渲染整个面板（它依赖完整视口），只驱动真实画布的 paint 回调，按帧记录它
 * 实际读到的音符表。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { MidiEditorNotesCanvas } from "./MidiEditorNotesCanvas";
import { resolveMidiEditorColors } from "./midiCanvasStyle";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";
import { noteColorFor } from "../../../features/midiEditor/noteColor";
import type { MidiNote } from "../../../features/midiEditor/types";
import { resolveDraftConsumption } from "../../../features/timeline/clipConsumption";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

class ResizeObserverStub {
    observe(): void {}
    unobserve(): void {}
    disconnect(): void {}
}
(globalThis as { ResizeObserver?: unknown }).ResizeObserver ??= ResizeObserverStub;

const note = (n: number): MidiNote => ({
    note: n,
    startSec: 0,
    endSec: 0.5,
    velocity: 100,
    releaseVelocity: 0,
    channel: 0,
    muted: false,
});

/*
 * jsdom 没有 2D 上下文（`getContext` 返回 null）—— 画布会在取上下文那一步提前返回，
 * 于是 `readNotes` 一次都不会被调用。这里装一个只记录"被调用过"的哑上下文。
 */
const stubContext = new Proxy(
    {},
    {
        get: (_target, key) => {
            if (key === "measureText") return () => ({ width: 10 });
            return () => undefined;
        },
        set: () => true,
    },
);
HTMLCanvasElement.prototype.getContext = (() => stubContext) as never;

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

describe("MidiEditorNotesCanvas 松手不闪回", () => {
    it("每帧都从 readNotes() 现读：pending.after 上屏后不再出现 before", async () => {
        let current: readonly MidiNote[] = [note(60)];
        const seen: number[] = [];
        const listeners = new Set<() => void>();

        const data = {
            readNotes: () => {
                seen.push(current[0]?.note ?? -1);
                return current;
            },
            readSelected: () => new Set<number>(),
            readSelectionPreview: () => null,
            fontFamily: "sans-serif",
            ghostNotes: [],
            readPitchSource: () => null,
            visibleChannels: 0xffff,
            audibleChannels: 0xffff,
            colors: resolveMidiEditorColors(),
            showGhosts: false,
            readMarquee: () => null,
            readSnapGuide: () => null,
            channelPaint: (channel: number) => midiChannelPaint(channel, "dark"),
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
        };

        await act(async () => {
            root.render(
                <MidiEditorNotesCanvas
                    data={data}
                    readViewport={() => ({
                        pxPerSec: 100,
                        scrollLeftPx: 0,
                        scrollTopPx: 0,
                        documentWidthPx: 1000,
                        contentWidthPx: 1000,
                        paddedContentWidthPx: 1400,
                        rowHeightPx: 12,
                        viewportWidthPx: 400,
                        viewportHeightPx: 300,
                    })}
                    subscribePaint={(listener) => {
                        listeners.add(listener);
                        return () => listeners.delete(listener);
                    }}
                    onPointerDown={() => undefined}
                    onPointerMove={() => undefined}
                    onPointerLeave={() => undefined}
                    onDoubleClick={() => undefined}
                    onContextMenu={() => undefined}
                />,
            );
        });

        seen.length = 0;
        // 手势收尾：pending.after 已建立（同一 tick），画一帧。
        current = [note(64)];
        await act(async () => {
            for (const listener of listeners) listener();
        });
        // 回包到达：confirmed 变成 after，再画一帧。
        await act(async () => {
            for (const listener of listeners) listener();
        });

        expect(seen.length).toBeGreaterThan(0);
        expect(seen.every((pitch) => pitch === 64)).toBe(true);
    });
});
