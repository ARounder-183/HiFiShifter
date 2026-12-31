// 松手那一刻的**顺序契约**：先立 pending，再清草稿，最后重绘。
//
// 【为什么这条要单独钉】E1（松手闪回）的根因不是"画错了"，而是"顺序反了"：
// 草稿先被清掉，下一帧就按 confirmed 的**旧位置**重绘，等回包到了再跳回新位置。
// 用户看到的是音符松手瞬间弹回原位 —— 一帧，但每拖一次都发生。
//
// 顺序在这里是可观察的事实：`commitOps` 进来时草稿还在（这一帧画的是新位置），
// `onStaged` 回来之后草稿才被清掉，而清掉之后的那次重绘读到的已经是 pending。
import { describe, expect, it, vi } from "vitest";
import type { MidiNote } from "../../../features/midiEditor/types";
import { commitDraft } from "./midiGestureRelease";
import type { MidiGestureBase } from "./midiGestureState";
import type { MidiGestureContext } from "./midiGestureTable";

function note(startSec: number, pitch = 60): MidiNote {
    return {
        startSec,
        endSec: startSec + 0.5,
        note: pitch,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
}

function gesture(base: readonly MidiNote[]): MidiGestureBase {
    return { base } as unknown as MidiGestureBase;
}

/** 一个只装了这一条路径需要的句柄的上下文；顺序全部记在 `order` 里。 */
function harness(args: {
    readonly draft: readonly MidiNote[];
    readonly commit: (options: { onStaged?: () => void } | undefined) => Promise<boolean>;
}) {
    const order: string[] = [];
    const draftRef: { current: readonly MidiNote[] | null } = { current: args.draft };
    let draftWhenCommitRan: readonly MidiNote[] | null = null;
    let draftWhenRepainted: readonly MidiNote[] | null = null;
    const commitOps = vi.fn(async (_ops, _keep, options) => {
        order.push("commit");
        draftWhenCommitRan = draftRef.current;
        return args.commit(options);
    });
    const ctx = {
        draftRef,
        repaint: () => {
            order.push("repaint");
            draftWhenRepainted = draftRef.current;
        },
        commitOps,
    } as unknown as MidiGestureContext;
    return {
        ctx,
        order,
        commitOps,
        draftRef,
        draftWhenCommitRan: () => draftWhenCommitRan,
        draftWhenRepainted: () => draftWhenRepainted,
    };
}

describe("commitDraft：先 stage，再清草稿", () => {
    it("commitOps 进来时草稿还在（这一帧画的是新位置，不是旧位置）", async () => {
        const base = [note(0)];
        const draft = [note(1)];
        const harnessed = harness({
            draft,
            commit: async (options) => {
                options?.onStaged?.();
                return true;
            },
        });
        commitDraft(harnessed.ctx, gesture(base), [0]);
        await Promise.resolve();
        expect(harnessed.draftWhenCommitRan()).toEqual(draft);
    });

    it("onStaged 之后才清草稿，清完的那次重绘读到的是 null（= pending 视图）", async () => {
        const harnessed = harness({
            draft: [note(1)],
            commit: async (options) => {
                options?.onStaged?.();
                return true;
            },
        });
        commitDraft(harnessed.ctx, gesture([note(0)]), [0]);
        await Promise.resolve();
        expect(harnessed.order).toEqual(["commit", "repaint"]);
        expect(harnessed.draftRef.current).toBeNull();
        expect(harnessed.draftWhenRepainted()).toBeNull();
    });

    it("提交带上这次手势涉及的下标（keepKeys）", async () => {
        const harnessed = harness({
            draft: [note(1), note(2, 64)],
            commit: async (options) => {
                options?.onStaged?.();
                return true;
            },
        });
        commitDraft(harnessed.ctx, gesture([note(0), note(2, 64)]), [0]);
        await Promise.resolve();
        const [ops, keep] = harnessed.commitOps.mock.calls[0]!;
        expect(ops).toHaveLength(1);
        expect((keep as ReadonlySet<string>).size).toBe(1);
    });

    it("没有 stage 成功（回包说 false 且没人 stage）⇒ 草稿留着，下一次还能重试", async () => {
        const harnessed = harness({
            draft: [note(1)],
            commit: async () => false,
        });
        commitDraft(harnessed.ctx, gesture([note(0)]), [0]);
        await Promise.resolve();
        expect(harnessed.draftRef.current).not.toBeNull();
    });

    it("没有位移 ⇒ 不提交，草稿照常清掉", async () => {
        const same = [note(0)];
        const harnessed = harness({ draft: same, commit: async () => true });
        commitDraft(harnessed.ctx, gesture(same), [0]);
        await Promise.resolve();
        expect(harnessed.commitOps).not.toHaveBeenCalled();
        expect(harnessed.draftRef.current).toBeNull();
    });
});
