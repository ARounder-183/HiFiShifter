/**
 * 内容长度的**唯一写路径**（`commitTakeLength`）的三条纪律。
 *
 * 1. 先解释"为什么它不会变成你要的那个数"，再判"这一改有没有意义"；
 * 2. 草稿态只改本地长度，不发 IPC；
 * 3. 值一定经过 `resolveTakeLength`（与后端 `normalize()` 逐字同构）。
 *
 * 【为什么第 1 条值得一个专门的测试】旧实现的顺序是反的：先比"夹完 == 当前"就
 * 早退。于是"我想把它缩短到最后一个音符之前"这个**最常见的误操作**既不写、
 * 也不提示 —— 用户拖到 2 秒，松手弹回 12 秒，一句话都没有。这条缺陷不会崩、
 * 不会报错，只能靠断言"必须有 notice"抓住。
 */
import { describe, expect, it } from "vitest";

import type { MidiEditOp, MidiNote } from "../../../features/midiEditor/types";
import { MIDI_TAKE_LENGTH } from "../../../features/midiEditor/takeLength";
import { commitTakeLength, type MidiCommandContext } from "./midiCommandActions";

function note(startSec: number, endSec: number): MidiNote {
    return {
        startSec,
        endSec,
        note: 60,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
}

interface Harness {
    readonly ctx: MidiCommandContext;
    readonly notices: string[];
    readonly ops: MidiEditOp[];
    readonly draft: number[];
    setDraft(sec: number): void;
}

function harness(args: {
    notes: readonly MidiNote[];
    /** 快照里的显式长度；`null` = 草稿态（没有快照）。 */
    snapshotLengthSec: number | null;
    draftLengthSec?: number;
}): Harness {
    const notices: string[] = [];
    const ops: MidiEditOp[] = [];
    const draft: number[] = [];
    const ctx = {
        baseNotes: () => args.notes,
        commitOps: async (next: readonly MidiEditOp[]) => {
            ops.push(...next);
            return true;
        },
        showNotice: (text: string) => notices.push(text),
        snapshotRef: {
            current:
                args.snapshotLengthSec == null
                    ? null
                    : { data: { lengthSec: args.snapshotLengthSec } },
        },
        draftTakeLengthSec: args.snapshotLengthSec == null ? (args.draftLengthSec ?? 0) : null,
        setDraftTakeLength: (sec: number) => draft.push(sec),
        t: (key: string) => key,
    } as unknown as MidiCommandContext;
    return { ctx, notices, ops, draft, setDraft: () => undefined };
}

describe("commitTakeLength", () => {
    it("缩短到内容末端之下：值被抬到内容末端，并且**一定**有 notice", () => {
        const h = harness({ notes: [note(0, 12)], snapshotLengthSec: 16 });
        commitTakeLength(h.ctx, 2);
        expect(h.notices).toEqual(["midi_take_length_short_notice"]);
        expect(h.ops).toEqual([{ type: "set_length", lengthSec: 12 }]);
    });

    it("缩短到内容末端之下、且结果等于当前值：仍然要有 notice（旧实现在这里静默）", () => {
        const h = harness({ notes: [note(0, 12)], snapshotLengthSec: 12 });
        commitTakeLength(h.ctx, 2);
        expect(h.notices).toEqual(["midi_take_length_short_notice"]);
        // 值没变，因此不写 —— 但用户已经被告知为什么。
        expect(h.ops).toEqual([]);
    });

    it("无变化且没有越界：不写、不提示", () => {
        const h = harness({ notes: [note(0, 4)], snapshotLengthSec: 8 });
        commitTakeLength(h.ctx, 8);
        expect(h.notices).toEqual([]);
        expect(h.ops).toEqual([]);
    });

    it("拉长：写一条 set_length，值原样", () => {
        const h = harness({ notes: [note(0, 4)], snapshotLengthSec: 8 });
        commitTakeLength(h.ctx, 16);
        expect(h.notices).toEqual([]);
        expect(h.ops).toEqual([{ type: "set_length", lengthSec: 16 }]);
    });

    it("低于下限：夹到 MIN，不写 0", () => {
        const h = harness({ notes: [], snapshotLengthSec: 8 });
        commitTakeLength(h.ctx, 0);
        expect(h.ops).toEqual([{ type: "set_length", lengthSec: MIDI_TAKE_LENGTH.min }]);
    });

    it("草稿态：只改本地长度，一条 IPC 都不发", () => {
        const h = harness({ notes: [], snapshotLengthSec: null, draftLengthSec: 8 });
        commitTakeLength(h.ctx, 16);
        expect(h.ops).toEqual([]);
        expect(h.draft).toEqual([16]);
    });

    it("草稿态的内容末端同样抬高下限", () => {
        const h = harness({ notes: [note(0, 9)], snapshotLengthSec: null, draftLengthSec: 12 });
        commitTakeLength(h.ctx, 4);
        expect(h.draft).toEqual([9]);
        expect(h.notices).toEqual(["midi_take_length_short_notice"]);
    });

    it("草稿态已经在内容末端：不写、只解释", () => {
        const h = harness({ notes: [note(0, 9)], snapshotLengthSec: null, draftLengthSec: 8 });
        commitTakeLength(h.ctx, 4);
        expect(h.draft).toEqual([]);
        expect(h.notices).toEqual(["midi_take_length_short_notice"]);
    });
});
