// @vitest-environment jsdom
/**
 * 草稿 → 真实 take 的**交接**（I75–I77、I109–I111）。
 *
 * 【这条缺陷长什么样】空编辑器里画下第一枚音符 → 松手 → 音符消失几百毫秒 →
 * 再出现在同一个位置。原因是"物化"被实现成一次**整页重载**：绑定一变，会话层
 * 走"新绑定无缓存"分支，清空 confirmed、重新中置音高、再读快照。而这中间画布
 * 没有内容 —— 用户刚画的那枚音符不在任何一层里。
 *
 * 修法不是"少清一点"，而是给交接一段**它自己的层**（`hold`）：`commitDraft` 在
 * 第一个 await 之前把结果立进 `hold`，写结束再释放。这个测试逐帧断言那一层
 * 一直在，因此它抓的是"画布有没有内容"，不是"某个函数有没有被调用"。
 *
 * 【为什么现在只有**一个**命令】物化不再是"建片段 → 等快照 → 写音符"三步。内容
 * 跟着创建命令一起落库（`init`），回包同时给出 `clipId` / `takeId` / `snapshot`，
 * 因此这一整段只有一个 IPC。测试里的"等建片段"就是"等那**一个**命令"。
 */
import React, { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { MidiEditOp, MidiNote } from "../../../features/midiEditor/types";
import { useMidiEditorContent, type MidiEditorContent } from "./useMidiEditorContent";
import { useMidiTakeSession, type MidiDraftCreation } from "./useMidiTakeSession";

const params = vi.hoisted(() => ({
    getMidiTake: vi.fn(),
    editMidiTake: vi.fn(),
    createMidiClip: vi.fn(),
    createMidiItem: vi.fn(),
}));
vi.mock("../../../services/api/params", () => ({ paramsApi: params }));
// 独立 App 路径（插件路径另有一条测试）。
vi.mock("../../../services/hostCapabilities", () => ({ hostMode: () => "app" }));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const note = (n: number): MidiNote => ({
    startSec: 0,
    endSec: 0.5,
    note: n,
    velocity: 100,
    releaseVelocity: 0,
    channel: 0,
    muted: false,
});

/** 后端形状的音符（`toBackendNote` 的产物）。 */
const backendNote = (n: number) => ({
    start_sec: 0,
    end_sec: 0.5,
    note: n,
    velocity: 100,
    channel: 0,
    muted: false,
    release_velocity: 0,
});

function snapshotWith(notes: MidiNote[], clipId = "clip-new") {
    return {
        clipId,
        takeId: clipId + "-take-1",
        contentHash: "hash-" + notes.length,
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

const CREATION: MidiDraftCreation = {
    trackId: "track-1",
    startSec: 4,
    lengthSec: 8,
    name: "MIDI 1",
};

interface HarnessApi {
    content: MidiEditorContent;
    commitOps: (ops: MidiEditOp[]) => Promise<boolean>;
    /** 最近一次 `bindCreated` 的目标（"绑定到哪条 take"）。 */
    bound: () => string;
}

let host: HTMLDivElement;
let root: Root;
let api: HarnessApi | null = null;

beforeEach(() => {
    params.getMidiTake.mockReset();
    params.editMidiTake.mockReset();
    params.createMidiClip.mockReset();
    params.createMidiItem.mockReset();
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    api = null;
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

/**
 * 草稿态的会话（`clipId = null` 才是真的草稿：没有绑定、没有快照）。
 *
 * `dispatch` 只需要是一个可调用对象：物化会把作用域载荷派发进时间线。
 */
function Harness() {
    const content = useMidiEditorContent();
    const boundRef = React.useRef("");
    const session = useMidiTakeSession({
        clipId: null,
        takeId: "",
        isMidiTarget: false,
        bindingKey: "",
        dispatch: (() => undefined) as never,
        t: (key: string) => key,
        readDraftCreation: () => CREATION,
        bindCreated: (next) => {
            boundRef.current = next.clipId + "|" + next.takeId;
        },
        captureViewport: () => null,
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
        applySelection: () => undefined,
        centerOnPitch: () => undefined,
    });
    api = {
        content,
        commitOps: (ops) => session.commitOps(ops),
        bound: () => boundRef.current,
    };
    return null;
}

describe("草稿物化的交接", () => {
    it("从 pointerup 到 ack，每一帧画布都有内容；且只发**一个**写命令", async () => {
        let releaseCreate: (value: unknown) => void = () => undefined;
        params.createMidiClip.mockReturnValue(
            new Promise((resolve) => {
                releaseCreate = resolve;
            }),
        );

        await act(async () => {
            root.render(<Harness />);
        });
        expect(api!.content.readDisplayNotes()).toHaveLength(0);

        let done: Promise<boolean> | null = null;
        await act(async () => {
            // 松手那一刻：同步前缀必须已经立起交接层。
            done = api!.commitOps([{ type: "insert_notes", notes: [backendNote(60)] }]);
        });
        // ① 创建命令还在等：画布必须已经显示那枚音符。
        expect(api!.content.readDisplayNotes()).toHaveLength(1);
        expect(api!.content.readDisplayNotes()[0]!.note).toBe(60);
        // 内容随创建命令一起走（一次命令 = 一条撤销）。
        expect(params.createMidiClip).toHaveBeenCalledTimes(1);
        expect(params.createMidiClip.mock.calls[0]![0]).toMatchObject({
            trackId: "track-1",
            startSec: 4,
            lengthSec: 8,
            init: { notes: [backendNote(60)] },
        });

        await act(async () => {
            releaseCreate({
                ok: true,
                clipId: "clip-new",
                takeId: "clip-new-take-1",
                snapshot: snapshotWith([note(60)]),
                payload: { clips: [], scope_clip_ids: ["clip-new"] },
            });
            await done;
        });
        // ② 写完了：内容来自 confirmed，交接层已释放，绑定精确到 take。
        expect(api!.content.readHold()).toBeNull();
        expect(api!.content.readDisplayNotes()).toHaveLength(1);
        expect(api!.content.readDisplayNotes()[0]!.note).toBe(60);
        expect(api!.bound()).toBe("clip-new|clip-new-take-1");
        // 草稿态**不**调 beginCommit/flushCommit 那条路（没有 `edit_midi_take`）。
        expect(params.editMidiTake).not.toHaveBeenCalled();
        // 也不拉全量时间线、不轮询快照。
        expect(params.getMidiTake).not.toHaveBeenCalled();
    });

    it("物化失败：交接层释放，画布退回 confirmed，一个字节都不写", async () => {
        params.createMidiClip.mockResolvedValue({ ok: false, error: "nope" });

        await act(async () => {
            root.render(<Harness />);
        });
        let ok = true;
        await act(async () => {
            ok = await api!.commitOps([{ type: "insert_notes", notes: [backendNote(60)] }]);
        });
        expect(ok).toBe(false);
        expect(api!.content.readHold()).toBeNull();
        expect(api!.content.readDisplayNotes()).toHaveLength(0);
        expect(params.editMidiTake).not.toHaveBeenCalled();
        expect(api!.bound()).toBe("");
    });

    it("连续两次快速绘制：只创建一次，两枚音符都在（I111）", async () => {
        let releaseCreate: (value: unknown) => void = () => undefined;
        params.createMidiClip.mockReturnValue(
            new Promise((resolve) => {
                releaseCreate = resolve;
            }),
        );
        params.editMidiTake.mockResolvedValue({
            ok: true,
            snapshot: snapshotWith([note(60), note(64)]),
        });

        await act(async () => {
            root.render(<Harness />);
        });
        let first: Promise<boolean> | null = null;
        let second: Promise<boolean> | null = null;
        await act(async () => {
            first = api!.commitOps([{ type: "insert_notes", notes: [backendNote(60)] }]);
            second = api!.commitOps([{ type: "insert_notes", notes: [backendNote(64)] }]);
        });
        // 两个任务都在交接层里：画布上两枚都在。
        expect(
            api!.content
                .readDisplayNotes()
                .map((entry) => entry.note)
                .sort(),
        ).toEqual([60, 64]);

        await act(async () => {
            releaseCreate({
                ok: true,
                clipId: "clip-new",
                takeId: "clip-new-take-1",
                snapshot: snapshotWith([note(60)]),
                payload: null,
            });
            await first;
            await second;
        });
        // 只创建一次（第二条走普通写路径）。
        expect(params.createMidiClip).toHaveBeenCalledTimes(1);
        expect(params.editMidiTake).toHaveBeenCalledTimes(1);
        expect(api!.content.readHold()).toBeNull();
    });
});
