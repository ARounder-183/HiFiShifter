/**
 * 编辑事务的纯逻辑：三层合成与写序号。
 *
 * 两条都是**用户能看见**的缺陷的可执行形式：
 * - pending 不上屏 ⇒ 松手先闪回原位；
 * - 写回包无序号 ⇒ 撤销之后音符又回来。
 */
import { describe, expect, it } from "vitest";

import { createWriteSequence, displayNotesOf } from "./midiEditorTransaction";
import type { MidiNote } from "../../../features/midiEditor/types";

const note = (n: number): MidiNote => ({
    note: n,
    startSec: 0,
    endSec: 1,
    velocity: 100,
    releaseVelocity: 0,
    channel: 0,
    muted: false,
});

describe("displayNotesOf", () => {
    const confirmed = [note(60)];
    const after = [note(64)];
    const draft = [note(67)];

    it("有 draft 时画 draft", () => {
        expect(
            displayNotesOf({ draft, hold: null, pending: { before: confirmed, after }, confirmed }),
        ).toBe(draft);
    });

    it("没有 draft 但有 hold 时画 hold（草稿物化交接中）", () => {
        expect(displayNotesOf({ draft: null, hold: after, pending: null, confirmed })).toBe(after);
    });

    it("hold 优先于 pending：交接还没结束时不画乐观层", () => {
        expect(
            displayNotesOf({
                draft: null,
                hold: draft,
                pending: { before: confirmed, after },
                confirmed,
            }),
        ).toBe(draft);
    });

    it("没有 draft / hold 但有 pending 时画 pending.after（不是 confirmed）", () => {
        expect(
            displayNotesOf({
                draft: null,
                hold: null,
                pending: { before: confirmed, after },
                confirmed,
            }),
        ).toBe(after);
    });

    it("全都没有时画 confirmed", () => {
        expect(displayNotesOf({ draft: null, hold: null, pending: null, confirmed })).toBe(
            confirmed,
        );
    });
});

describe("createWriteSequence", () => {
    it("只有最新一笔写是当前的", () => {
        const seq = createWriteSequence();
        const first = seq.begin();
        const second = seq.begin();
        expect(seq.isCurrent(first)).toBe(false);
        expect(seq.isCurrent(second)).toBe(true);
    });

    it("invalidate 之后在途回包全部作废（撤销 / 换绑定）", () => {
        const seq = createWriteSequence();
        const write = seq.begin();
        seq.invalidate();
        expect(seq.isCurrent(write)).toBe(false);
    });
});
