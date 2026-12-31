/**
 * 内容长度的**唯一写路径**（`commitTakeLength`）的三条纪律。
 *
 * 1. 先解释"为什么它不会变成你要的那个数"，再判"这一改有没有意义"；
 * 2. 草稿态只改本地长度，不发 IPC；
 * 3. 值一定经过 `resolveTakeLength`（与后端 `normalize()` 逐字同构）；
 * 4. 返回值回答"这一改真的落库了吗" —— 标尺手柄的第三层显示值靠它收口
 *    （见 `features/midiEditor/takeLengthDisplay`）。
 *
 * 【为什么第 1 条值得一个专门的测试】旧实现的顺序是反的：先比"夹完 == 当前"就
 * 早退。于是"我想把它缩短到最后一个音符之前"这个**最常见的误操作**既不写、
 * 也不提示 —— 用户拖到 2 秒，松手弹回 12 秒，一句话都没有。这条缺陷不会崩、
 * 不会报错，只能靠断言"必须有 notice"抓住。
 */
import { describe, expect, it } from "vitest";

import type { MidiEditOp, MidiNote } from "../../../features/midiEditor/types";
import { MIDI_TAKE_LENGTH } from "../../../features/midiEditor/takeLength";
import { EMPTY_TAKE_LENGTH_DISPLAY } from "../../../features/midiEditor/takeLengthDisplay";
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
        // 写路径要立起"待回执"层（见 `commitTakeLength`）。
        takeLengthDisplayRef: { current: EMPTY_TAKE_LENGTH_DISPLAY },
        // 内容末端同时看音符与控制器事件（见 takeLength.contentEndSec）。
        expressionEventsRef: { current: [] },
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
        void commitTakeLength(h.ctx, 2);
        expect(h.notices).toEqual(["midi_take_length_short_notice"]);
        expect(h.ops).toEqual([{ type: "set_length", lengthSec: 12 }]);
    });

    it("缩短到内容末端之下、且结果等于当前值：仍然要有 notice（旧实现在这里静默）", () => {
        const h = harness({ notes: [note(0, 12)], snapshotLengthSec: 12 });
        void commitTakeLength(h.ctx, 2);
        expect(h.notices).toEqual(["midi_take_length_short_notice"]);
        // 值没变，因此不写 —— 但用户已经被告知为什么。
        expect(h.ops).toEqual([]);
    });

    it("无变化且没有越界：不写、不提示", () => {
        const h = harness({ notes: [note(0, 4)], snapshotLengthSec: 8 });
        void commitTakeLength(h.ctx, 8);
        expect(h.notices).toEqual([]);
        expect(h.ops).toEqual([]);
    });

    it("拉长：写一条 set_length，值原样", () => {
        const h = harness({ notes: [note(0, 4)], snapshotLengthSec: 8 });
        void commitTakeLength(h.ctx, 16);
        expect(h.notices).toEqual([]);
        expect(h.ops).toEqual([{ type: "set_length", lengthSec: 16 }]);
    });

    it("低于下限：夹到 MIN，不写 0", () => {
        const h = harness({ notes: [], snapshotLengthSec: 8 });
        void commitTakeLength(h.ctx, 0);
        expect(h.ops).toEqual([{ type: "set_length", lengthSec: MIDI_TAKE_LENGTH.min }]);
    });

    it("草稿态：只改本地长度，一条 IPC 都不发", () => {
        const h = harness({ notes: [], snapshotLengthSec: null, draftLengthSec: 8 });
        void commitTakeLength(h.ctx, 16);
        expect(h.ops).toEqual([]);
        expect(h.draft).toEqual([16]);
    });

    it("草稿态的内容末端同样抬高下限", () => {
        const h = harness({ notes: [note(0, 9)], snapshotLengthSec: null, draftLengthSec: 12 });
        void commitTakeLength(h.ctx, 4);
        expect(h.draft).toEqual([9]);
        expect(h.notices).toEqual(["midi_take_length_short_notice"]);
    });

    it("草稿态已经在内容末端：不写、只解释", () => {
        const h = harness({ notes: [note(0, 9)], snapshotLengthSec: null, draftLengthSec: 8 });
        void commitTakeLength(h.ctx, 4);
        expect(h.draft).toEqual([]);
        expect(h.notices).toEqual(["midi_take_length_short_notice"]);
    });
});

describe("commitTakeLength 的返回值（显示层的第三层靠它收口）", () => {
    it("无变化 ⇒ false：显示层立刻回到事实，不必等一次不存在的回执", async () => {
        const h = harness({ notes: [note(0, 4)], snapshotLengthSec: 8 });
        await expect(commitTakeLength(h.ctx, 8)).resolves.toBe(false);
    });

    it("真的写了一笔 ⇒ true：显示层留在待回执", async () => {
        const h = harness({ notes: [note(0, 4)], snapshotLengthSec: 8 });
        await expect(commitTakeLength(h.ctx, 16)).resolves.toBe(true);
    });

    it("草稿态写本地长度 ⇒ true（它同样会产生一次显示值变化）", async () => {
        const h = harness({ notes: [], snapshotLengthSec: null, draftLengthSec: 8 });
        await expect(commitTakeLength(h.ctx, 16)).resolves.toBe(true);
    });

    it("只弹了夹取提示、没有写 ⇒ false", async () => {
        const h = harness({ notes: [note(0, 12)], snapshotLengthSec: 12 });
        await expect(commitTakeLength(h.ctx, 2)).resolves.toBe(false);
    });
});
