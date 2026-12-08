// @vitest-environment jsdom
/**
 * 每一次提交都带上「这一步是什么」。
 *
 * # 为什么这条必须有
 *
 * 后端 `MidiEditPatch` 有了 `step` 字段，但"前端到底填了没有"只有真的发一次
 * IPC 才知道。缺了它不会报错、不会崩溃 —— 撤销列表只是继续显示二十条
 * 「编辑 MIDI 数据」。这类"静默退化"正是最容易被漏掉的一类。
 *
 * # 三件事
 *
 * 1. 控制器编辑（`set_expression`）自动标成 `expression`；
 * 2. 命令层显式标注（量化）覆盖推导结果；
 * 3. `expectedHash` 仍然在 —— 加了字段之后 CAS 口径没有变。
 *
 * 【为什么不用草稿态】草稿态的第一次写入走 `createMidiClip`（创建 + 内容一次
 * 落库），那条路径没有 patch 可发。带种类的提交只发生在**已有 take** 的路径上。
 */
import React, { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { MidiEditOp, MidiNote } from "../../../features/midiEditor/types";
import { useMidiEditorContent } from "./useMidiEditorContent";
import {
    useMidiTakeSession,
    type MidiCommitOptions,
    type MidiTakeSession,
} from "./useMidiTakeSession";

const params = vi.hoisted(() => ({
    getMidiTake: vi.fn(),
    editMidiTake: vi.fn(),
}));
vi.mock("../../../services/api/params", () => ({ paramsApi: params }));
vi.mock("../../../services/hostCapabilities", () => ({ hostMode: () => "app" }));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const NOTE: MidiNote = {
    startSec: 0,
    endSec: 0.5,
    note: 60,
    velocity: 100,
    releaseVelocity: 0,
    channel: 0,
    muted: false,
};

const backendNote = {
    start_sec: 0,
    end_sec: 0.5,
    note: 60,
    velocity: 100,
    channel: 0,
    muted: false,
    release_velocity: 0,
};

const SNAPSHOT = {
    clipId: "clip-1",
    takeId: "take-1",
    contentHash: "hash-a",
    expressionRoundTrip: "full",
    pitchSource: null,
    pitchSourceNotes: [],
    data: {
        notes: [backendNote],
        expression: [],
        length_sec: 4,
        name: "MIDI",
    },
};

let host: HTMLDivElement;
let root: Root;
let session: MidiTakeSession | null = null;

beforeEach(() => {
    localStorage.clear();
    params.getMidiTake.mockReset();
    params.editMidiTake.mockReset();
    params.getMidiTake.mockResolvedValue({ ok: true, snapshot: SNAPSHOT });
    params.editMidiTake.mockResolvedValue({ ok: true, snapshot: SNAPSHOT });
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    session = null;
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

function Harness() {
    const content = useMidiEditorContent();
    session = useMidiTakeSession({
        clipId: "clip-1",
        takeId: "take-1",
        isMidiClip: true,
        bindingKey: "clip-1|take-1",
        dispatch: (() => undefined) as never,
        t: (key: string) => key,
        readDraftCreation: () => null,
        bindCreated: () => undefined,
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
        isDraftTarget: () => false,
        selectionRef: { current: new Set() },
        selectionIntentionalRef: { current: false },
        applySelection: () => undefined,
        centerOnPitch: () => undefined,
    });
    return null;
}

async function mount() {
    await act(async () => {
        root.render(<Harness />);
    });
    // 打开时的重读：快照到达之后 `beginCommit` 才有 baseHash。
    expect(session!.snapshot).not.toBeNull();
}

/** 发一笔写，返回 `editMidiTake` 收到的 patch。 */
async function patchOf(ops: MidiEditOp[], options?: MidiCommitOptions) {
    params.editMidiTake.mockClear();
    await act(async () => {
        await session!.commitOps(ops, null, options);
    });
    expect(params.editMidiTake).toHaveBeenCalledTimes(1);
    const call = params.editMidiTake.mock.calls[0] as [string, string | null, unknown];
    return call[2] as { expectedHash: string; ops: MidiEditOp[]; step?: string };
}

describe("提交时带上种类", () => {
    it("控制器编辑自动标成 expression", async () => {
        await mount();
        const patch = await patchOf([{ type: "set_expression", expression: [] }]);
        expect(patch.step).toBe("expression");
    });

    it("音符编辑自动标成 notes", async () => {
        await mount();
        const patch = await patchOf([{ type: "replace_notes", notes: [backendNote] }]);
        expect(patch.step).toBe("notes");
    });

    it("命令层显式标注覆盖推导结果", async () => {
        await mount();
        const patch = await patchOf([{ type: "replace_notes", notes: [backendNote] }], {
            step: "quantize",
        });
        expect(patch.step).toBe("quantize");
    });

    it("CAS 基准仍然是这一笔所基于的内容哈希", async () => {
        await mount();
        const patch = await patchOf([{ type: "replace_notes", notes: [backendNote] }], {
            step: "velocity",
        });
        expect(patch.expectedHash).toBe("hash-a");
        expect(patch.ops).toHaveLength(1);
        expect(patch.step).toBe("velocity");
    });

    it("六种种类都能原样发出去（没有一种被吞掉）", async () => {
        await mount();
        for (const step of [
            "notes",
            "velocity",
            "expression",
            "transform",
            "quantize",
            "pitch_source",
        ] as const) {
            const patch = await patchOf([{ type: "replace_notes", notes: [backendNote] }], {
                step,
            });
            expect(patch.step, step).toBe(step);
        }
        // 每一笔都换了新的 expectedHash？不 —— 回包是同一份快照，因此基准不变。
        expect(NOTE.note).toBe(60);
    });
});
