// @vitest-environment jsdom
/**
 * 草稿 → 真实 take 的**交接**（I75–I77）。
 *
 * 【这条缺陷长什么样】空编辑器里画下第一枚音符 → 松手 → 音符消失几百毫秒 →
 * 再出现在同一个位置。原因是"物化"被实现成一次**整页重载**：绑定一变，会话层
 * 走"新绑定无缓存"分支，清空 confirmed、重新中置音高、再读快照。而这中间画布
 * 没有内容 —— 用户刚画的那枚音符不在任何一层里。
 *
 * 修法不是"少清一点"，而是给交接一段**它自己的层**（`hold`）：`commitOps` 在
 * 第一个 await 之前把结果立进 `hold`，写结束再释放。这个测试逐帧断言那一层
 * 一直在，因此它抓的是"画布有没有内容"，不是"某个函数有没有被调用"。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { MidiEditOp, MidiNote } from "../../../features/midiEditor/types";
import { useMidiEditorContent, type MidiEditorContent } from "./useMidiEditorContent";
import { useMidiTakeSession } from "./useMidiTakeSession";

const params = vi.hoisted(() => ({
    getMidiTake: vi.fn(),
    editMidiTake: vi.fn(),
}));
vi.mock("../../../services/api/params", () => ({ paramsApi: params }));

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

function snapshotWith(notes: MidiNote[]) {
    return {
        clipId: "clip-1",
        takeId: "",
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

interface HarnessApi {
    content: MidiEditorContent;
    commitOps: (ops: MidiEditOp[]) => Promise<boolean>;
}

let host: HTMLDivElement;
let root: Root;
let api: HarnessApi | null = null;

beforeEach(() => {
    params.getMidiTake.mockReset();
    params.editMidiTake.mockReset();
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    api = null;
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

function Harness(props: { ensureItem: () => Promise<string | null> }) {
    const content = useMidiEditorContent();
    const session = useMidiTakeSession({
        clipId: "clip-1",
        takeId: "",
        isMidiClip: true,
        bindingKey: "clip-1|",
        dispatch: (() => ({ unwrap: async () => ({ clips: [] }) })) as never,
        t: (key: string) => key,
        notesRef: content.notesRef,
        pendingRef: content.pendingRef,
        commitConfirmed: content.commitConfirmed,
        setPendingEdit: content.setPendingEdit,
        clearTransient: content.clearTransient,
        setHold: content.setHold,
        readHold: content.readHold,
        isDraftTarget: () => true,
        selectionRef: { current: new Set() },
        selectionIntentionalRef: { current: false },
        applySelection: () => undefined,
        centerOnPitch: () => undefined,
        ensureItem: props.ensureItem,
    });
    api = { content, commitOps: (ops) => session.commitOps(ops) };
    return null;
}

describe("草稿物化的交接", () => {
    it("从 pointerup 到 ack，每一帧画布都有内容", async () => {
        params.getMidiTake.mockResolvedValue({ ok: true, snapshot: snapshotWith([]) });
        let releaseEnsure: (value: string | null) => void = () => undefined;
        const ensureItem = () =>
            new Promise<string | null>((resolve) => {
                releaseEnsure = resolve;
            });

        await act(async () => {
            root.render(<Harness ensureItem={ensureItem} />);
        });
        // 绑定加载完成：confirmed 是空表。
        expect(api!.content.readDisplayNotes()).toHaveLength(0);

        let done: Promise<boolean> | null = null;
        await act(async () => {
            // 松手那一刻：同步前缀必须已经立起交接层。
            done = api!.commitOps([{ type: "insert_notes", notes: [backendNote(60)] }]);
        });
        // ① 建片段还在等（ensureItem 未 resolve）：画布必须已经显示那枚音符。
        expect(api!.content.readDisplayNotes()).toHaveLength(1);
        expect(api!.content.readDisplayNotes()[0]!.note).toBe(60);

        params.editMidiTake.mockResolvedValue({
            ok: true,
            snapshot: snapshotWith([note(60)]),
        });
        await act(async () => {
            releaseEnsure("clip-1");
            await done;
        });
        // ② 写完了：内容来自 confirmed，交接层已释放。
        expect(api!.content.readHold()).toBeNull();
        expect(api!.content.readDisplayNotes()).toHaveLength(1);
        expect(api!.content.readDisplayNotes()[0]!.note).toBe(60);
    });

    it("物化失败：交接层释放，画布退回 confirmed", async () => {
        params.getMidiTake.mockResolvedValue({ ok: true, snapshot: snapshotWith([]) });
        const ensureItem = async () => null;

        await act(async () => {
            root.render(<Harness ensureItem={ensureItem} />);
        });
        let ok = true;
        await act(async () => {
            ok = await api!.commitOps([{ type: "insert_notes", notes: [backendNote(60)] }]);
        });
        expect(ok).toBe(false);
        expect(api!.content.readHold()).toBeNull();
        expect(api!.content.readDisplayNotes()).toHaveLength(0);
        // 建不出来 ⇒ 一条写都不发。
        expect(params.editMidiTake).not.toHaveBeenCalled();
    });
});
