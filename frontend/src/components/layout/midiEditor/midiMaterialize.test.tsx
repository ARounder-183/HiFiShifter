// @vitest-environment jsdom
/**
 * 空编辑器物化：**一个命令、一条撤销、零重载**（I109–I115）。
 *
 * 这一组钉的是"交接之后"的三件事 —— 它们都不在画布上，因此手测很难发现，
 * 而每一条错了都会让用户觉得"画完第一枚音符，编辑器重新开了一次"：
 *
 * | 断言 | 用户看到什么 |
 * |---|---|
 * | 缓存键是 `clipId|takeId` | 换绑定后命中缓存，**不中置音高**（滚动与缩放一格不动） |
 * | 视口种在**这条 take** 的键上 | 同上（这是"不中置"的唯一依据） |
 * | 选区跨过交接 | 画完的那一枚仍然是选中的（下一步可以接着拖它） |
 * | 载荷按"保留时间线选区"派发 | 时间线选中的片段没有被编辑器偷走 |
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { MidiEditOp, MidiExpressionEvent, MidiNote } from "../../../features/midiEditor/types";
import { toBackendExpression } from "../../../features/midiEditor/types";
import { handlesOfIndices, type MidiNoteHandle } from "./midiNoteIdentity";
import { useMidiEditorContent, type MidiEditorContent } from "./useMidiEditorContent";
import { useMidiTakeSession, type MidiDraftCreation } from "./useMidiTakeSession";
import {
    midiSessionBindingKey,
    readMidiSession,
    type MidiEditorSessionViewport,
} from "./midiEditorSessionCache";

const params = vi.hoisted(() => ({
    getMidiTake: vi.fn(),
    editMidiTake: vi.fn(),
    createMidiClip: vi.fn(),
    createMidiItem: vi.fn(),
}));
vi.mock("../../../services/api/params", () => ({ paramsApi: params }));
vi.mock("../../../services/hostCapabilities", () => ({ hostMode: () => "app" }));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const VIEWPORT: MidiEditorSessionViewport = {
    pxPerSec: 64,
    rowHeightPx: 12,
    scrollLeftPx: 320,
    scrollTopPx: 96,
};

const note = (n: number): MidiNote => ({
    startSec: 0,
    endSec: 0.5,
    note: n,
    velocity: 100,
    releaseVelocity: 0,
    channel: 0,
    muted: false,
});

const backendNote = (n: number) => ({
    start_sec: 0,
    end_sec: 0.5,
    note: n,
    velocity: 100,
    channel: 0,
    muted: false,
    release_velocity: 0,
});

function snapshotWith(notes: MidiNote[], clipId: string) {
    return {
        clipId,
        takeId: clipId + "-take-1",
        contentHash: "hash-" + clipId,
        expressionRoundTrip: "full",
        pitchSource: null,
        pitchSourceNotes: [],
        data: {
            notes: notes.map((entry) => ({
                start_sec: entry.startSec,
                end_sec: entry.endSec,
                note: entry.note,
                velocity: entry.velocity,
                channel: entry.channel,
                muted: entry.muted,
                release_velocity: entry.releaseVelocity,
            })),
            expression: [],
            length_sec: 4,
            name: "MIDI",
        },
    };
}

let seq = 0;
let creation: MidiDraftCreation;
let host: HTMLDivElement;
let root: Root;
/*
 * 收集器必须是**模块级**的：Harness 每次渲染都会重建自己的局部变量，而
 * "物化把什么派发进了时间线"发生在某一次渲染之后 —— 读局部数组只会读到空。
 */
let dispatched: Array<{ type?: string }> = [];
let selectionCalls: Array<ReadonlySet<string>> = [];

interface HarnessApi {
    content: MidiEditorContent;
    commitOps: (
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
        options?: { readonly afterExpression?: readonly MidiExpressionEvent[] },
    ) => Promise<boolean>;
}

let api: HarnessApi | null = null;

beforeEach(() => {
    params.getMidiTake.mockReset();
    params.editMidiTake.mockReset();
    params.createMidiClip.mockReset();
    seq += 1;
    dispatched = [];
    selectionCalls = [];
    // 每个用例用不同的名字 ⇒ 不同的 clipId，会话缓存（模块级 LRU）不会互相污染。
    creation = { trackId: "track-1", startSec: 4, lengthSec: 8, name: "MIDI " + seq };
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    api = null;
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

function Harness() {
    const content = useMidiEditorContent();
    const session = useMidiTakeSession({
        clipId: null,
        takeId: "",
        isMidiTarget: false,
        bindingKey: "",
        dispatch: ((action: { type?: string }) => {
            dispatched.push(action);
            return action;
        }) as never,
        t: (key: string) => key,
        readDraftCreation: () => creation,
        bindCreated: () => undefined,
        captureViewport: () => VIEWPORT,
        notesRef: content.notesRef,
        pendingRef: content.pendingRef,
        commitConfirmed: content.commitConfirmed,
        setPendingEdit: content.setPendingEdit,
        clearTransient: content.clearTransient,
        setHold: content.setHold,
        readHold: content.readHold,
        setHoldExpression: content.setHoldExpression,
        readDisplayExpression: content.readDisplayExpression,
        isDraftTarget: () => true,
        selectionRef: { current: new Set() },
        selectionIntentionalRef: { current: false },
        applySelection: (next) => {
            selectionCalls.push(next as ReadonlySet<string>);
        },
        centerOnPitch: () => undefined,
    });
    api = {
        content,
        commitOps: (ops, keepKeys, options) => session.commitOps(ops, keepKeys, options),
    };
    return null;
}

describe("空编辑器物化", () => {
    it("缓存键精确到 take，且视口种在**这条 take** 的键上（不中置音高）", async () => {
        const clipId = "clip-" + seq;
        params.createMidiClip.mockResolvedValue({
            ok: true,
            clipId,
            takeId: clipId + "-take-1",
            snapshot: snapshotWith([note(60)], clipId),
            payload: { clips: [], scope_clip_ids: [clipId] },
        });

        await act(async () => {
            root.render(<Harness />);
        });
        await act(async () => {
            await api!.commitOps([{ type: "insert_notes", notes: [backendNote(60)] }]);
        });

        // 精确键命中（"不中置音高"的唯一依据就是这条缓存里的视口）。
        const exact = readMidiSession(midiSessionBindingKey(clipId, clipId + "-take-1"));
        expect(exact?.viewport).toEqual(VIEWPORT);
        expect(exact?.snapshot?.clipId).toBe(clipId);
        // 用 null 顶替 takeId 的那个键**必须**是空的（它曾经是唯一的写法）。
        expect(readMidiSession(midiSessionBindingKey(clipId, null))).toBeNull();
    });

    /*
     * ★ 空编辑器里**只画一条 CC**：物化同样是一条创建命令。
     *
     * 控制器事件可以独立存在（创建命令的 init 本来就支持 notes 为空、expression
     * 非空）。这条路径此前被"草稿态整条行栈只读"堵死，于是"先画控制器"根本不可能。
     */
    it("空编辑器只画一条 CC：创建命令带空 notes + 一个控制器事件", async () => {
        const clipId = "clip-" + seq;
        params.createMidiClip.mockResolvedValue({
            ok: true,
            clipId,
            takeId: clipId + "-take-1",
            snapshot: snapshotWith([], clipId),
            payload: null,
        });

        await act(async () => {
            root.render(<Harness />);
        });

        const expression: MidiExpressionEvent[] = [
            { timeSec: 2, kind: { type: "control_change", channel: 0, controller: 11, value: 64 } },
        ];
        await act(async () => {
            await api!.commitOps(
                [{ type: "set_expression", expression: expression.map(toBackendExpression) }],
                null,
                { afterExpression: expression },
            );
        });

        expect(params.createMidiClip).toHaveBeenCalledTimes(1);
        const args = params.createMidiClip.mock.calls[0]![0] as {
            init?: { notes?: unknown[]; expression?: unknown[] };
        };
        expect(args.init?.notes).toEqual([]);
        expect(args.init?.expression).toHaveLength(1);
        // 一条命令 = 一条撤销：没有第二条 editMidiTake。
        expect(params.editMidiTake).not.toHaveBeenCalled();
    });

    it("交接保留选区：快照采纳时按 handle 保住画完的那一枚", async () => {
        const clipId = "clip-" + seq;
        params.createMidiClip.mockResolvedValue({
            ok: true,
            clipId,
            takeId: clipId + "-take-1",
            snapshot: snapshotWith([note(60)], clipId),
            payload: null,
        });

        await act(async () => {
            root.render(<Harness />);
        });
        await act(async () => {
            /*
             * 绘制手势会带上"刚画完的那一枚"的 handle（见 midiGestureTable 的收尾）：
             * handle 是**值键 + 同值序号**，由 midiNoteIdentity 唯一构造 —— 这里也
             * 走那条构造路径，而不是手拼一个字符串。
             */
            const keep = handlesOfIndices([note(60)], [0]);
            await api!.commitOps([{ type: "insert_notes", notes: [backendNote(60)] }], keep);
        });

        // 最后一次选区写入必须是"画完的那一枚"（不是空集合）。
        const last = selectionCalls.at(-1);
        expect(last?.size).toBe(1);
        expect([...(last ?? [])][0]).toContain(":60:");
    });

    it("时间线载荷按**保留选区**的方式派发（编辑器不偷走时间线选中）", async () => {
        const clipId = "clip-" + seq;
        params.createMidiClip.mockResolvedValue({
            ok: true,
            clipId,
            takeId: clipId + "-take-1",
            snapshot: snapshotWith([note(60)], clipId),
            payload: { clips: [], scope_clip_ids: [clipId] },
        });

        await act(async () => {
            root.render(<Harness />);
        });
        await act(async () => {
            await api!.commitOps([{ type: "insert_notes", notes: [backendNote(60)] }]);
        });

        const types = dispatched.map((entry) => entry.type);
        expect(types).toContain("session/applyMidiEditPayload");
        // 显式"新建片段"对话框走的是另一个 action（那个采纳后端选区）。
        expect(types).not.toContain("session/applyMidiCreatePayload");
    });
});
