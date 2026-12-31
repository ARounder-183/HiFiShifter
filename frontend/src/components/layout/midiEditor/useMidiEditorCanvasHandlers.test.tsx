// @vitest-environment jsdom
/**
 * 卷帘画布的**双击**：空白处 = 在指针处新建一枚音符。
 *
 * 【这条缺陷长什么样】`onCanvasDoubleClick` 的空白分支**只有一段注释**（空操作）。
 * 而控制器行的空白双击是"插入一个点" —— 两个表面自称同一套语法，实际不同。
 * 更直接的证据：注释自己写着"两次空手势单击，它们各自 seek 一次，然后什么都不发生"。
 *
 * 现在它是 REAPER / Cubase / Logic 的同一个默认：双击空白 = 就在这一格、按默认长度
 * 来一枚。拖动仍然是主路径（画多长由拖动决定）。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
    useMidiEditorCanvasHandlers,
    type MidiEditorCanvasHandlersApi,
    type MidiEditorCanvasHandlersArgs,
} from "./useMidiEditorCanvasHandlers";
import type { MidiNote } from "../../../features/midiEditor/types";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const VIEWPORT = {
    pxPerSec: 100,
    scrollLeftPx: 0,
    scrollTopPx: 0,
    documentWidthPx: 1000,
    contentWidthPx: 1000,
    paddedContentWidthPx: 1400,
    rowHeightPx: 12,
    viewportWidthPx: 400,
    viewportHeightPx: 600,
};

const NOTE: MidiNote = {
    startSec: 1,
    endSec: 1.5,
    note: 60,
    velocity: 100,
    releaseVelocity: 0,
    channel: 0,
    muted: false,
};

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

function Harness({
    args,
    apiRef,
}: {
    args: MidiEditorCanvasHandlersArgs;
    apiRef: { current: MidiEditorCanvasHandlersApi | null };
}) {
    apiRef.current = useMidiEditorCanvasHandlers(args);
    return null;
}

function makeArgs(over: Partial<MidiEditorCanvasHandlersArgs> = {}) {
    const createNoteAtPoint = vi.fn();
    const args: MidiEditorCanvasHandlersArgs = {
        interactive: true,
        canWrite: true,
        gestureRef: { current: null },
        gestureEndRef: { current: null },
        beginGesture: vi.fn(),
        // 与生产同义：画布内坐标 = 客户端坐标 − 画布原点（这里原点为 0）。
        canvasPoint: (event: { clientX: number; clientY: number }) => ({
            x: event.clientX,
            y: event.clientY,
        }),
        readViewport: () => VIEWPORT as never,
        applyCursor: vi.fn(),
        toolDefaultCursor: "default",
        clearHover: vi.fn(),
        showNoteHoverAt: vi.fn(),
        clearHoverKeepPointer: vi.fn(),
        openMenuAt: vi.fn(),
        repaint: vi.fn(),
        baseNotes: () => [] as readonly MidiNote[],
        liveNotes: () => [] as readonly MidiNote[],
        draftRef: { current: null },
        selectionRef: { current: new Set() },
        selectionIntentionalRef: { current: false },
        selectionAnchorRef: { current: null },
        applySelection: vi.fn(),
        selectAgainst: vi.fn(),
        commitOps: vi.fn(async () => true) as never,
        startAudition: vi.fn(),
        longPressTimerRef: { current: null },
        kbMultiSelect: {} as never,
        kbRangeSelect: {} as never,
        kbCopyDrag: {} as never,
        kbNoSnap: {} as never,
        kbErase: {} as never,
        grid: {} as never,
        snapEnabled: true,
        visibleChannels: 0xffff,
        createNoteAtPoint,
        ...over,
    };
    return { args, createNoteAtPoint };
}

async function mount(args: MidiEditorCanvasHandlersArgs) {
    const apiRef: { current: MidiEditorCanvasHandlersApi | null } = { current: null };
    await act(async () => {
        root.render(<Harness args={args} apiRef={apiRef} />);
    });
    return apiRef;
}

/** 一次双击（坐标由 `canvasPoint` 决定，这里是 300 / 200）。 */
function doubleClick(api: MidiEditorCanvasHandlersApi | null) {
    const canvas = document.createElement("canvas");
    api!.onCanvasDoubleClick({
        nativeEvent: { clientX: 300, clientY: 200 },
        currentTarget: canvas,
    } as never);
}

describe("卷帘画布的双击", () => {
    it("空白双击在指针处新建一枚音符", async () => {
        const { args, createNoteAtPoint } = makeArgs();
        const api = await mount(args);
        doubleClick(api.current);
        expect(createNoteAtPoint).toHaveBeenCalledTimes(1);
        // 落点来自**指针**（换算成源域秒与音高），不是播放头。
        const [sec, pitch] = createNoteAtPoint.mock.calls[0]!;
        expect(sec).toBeCloseTo(3);
        expect(pitch).toBeGreaterThanOrEqual(0);
        expect(pitch).toBeLessThanOrEqual(127);
    });

    it("命中音符时仍然是删除（不变）", async () => {
        const commitOps = vi.fn(async () => true);
        const { args, createNoteAtPoint } = makeArgs({
            baseNotes: () => [NOTE],
            commitOps: commitOps as never,
        });
        const api = await mount(args);
        // 1.0 秒 = 100px；音高 60 那一行的**中心**（见 pitchToY）。
        const y = (127.5 - 60) * VIEWPORT.rowHeightPx - VIEWPORT.scrollTopPx;
        await act(async () => {
            api.current!.onCanvasDoubleClick({
                nativeEvent: { clientX: 100, clientY: y },
                currentTarget: document.createElement("canvas"),
            } as never);
        });
        expect(commitOps).toHaveBeenCalled();
        expect(createNoteAtPoint).not.toHaveBeenCalled();
    });

    it("只读时空白双击什么都不做", async () => {
        const { args, createNoteAtPoint } = makeArgs({ canWrite: false });
        const api = await mount(args);
        doubleClick(api.current);
        expect(createNoteAtPoint).not.toHaveBeenCalled();
    });
});
