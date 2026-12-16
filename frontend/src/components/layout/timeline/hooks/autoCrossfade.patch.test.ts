/**
 * `computeAutoCrossfadePatch` 的回归测试。
 *
 * 【为什么需要它】提交路径（trim / seek-drag / gain-crossfade）拿到的是**预览之后**
 * 的 session：auto 值已经被预览写成目标值。`computeAutoCrossfadeUpdates` 是差量
 * 形态（next === current 就不产出），此时会返回空数组 —— 所以提交必须用「目标
 * patch」而不是差量。这里钉住：
 * 1. 预览后 current 已等于目标 ⇒ 仍产出字段（不是差量）；
 * 2. 完全包含 ⇒ 0（不是重叠量）；
 * 3. 无重叠 ⇒ 0（按 affectedSides 的「曾受影响」判定）；
 * 4. clear-only 不新建（有重叠且当前为 0 ⇒ 仍是 0）。
 */
import { describe, expect, test } from "vitest";

import type { SessionState } from "../../../../features/session/sessionSlice";
import {
    computeAutoCrossfadePatch,
    computeAutoCrossfadeUpdates,
    mergeAutoFadePatch,
} from "./autoCrossfade";

type Clip = {
    id: string;
    trackId: string;
    startSec: number;
    lengthSec: number;
    autoFadeInSec?: number;
    autoFadeOutSec?: number;
};

function sessionOf(clips: Clip[]): SessionState {
    return { clips } as unknown as SessionState;
}

describe("computeAutoCrossfadePatch", () => {
    test("重叠目标值：即使当前 auto 已等于目标也产出字段（目标不是差量）", () => {
        // 预览之后的状态：auto 已经等于重叠量。差量函数此时返回空数组。
        const session = sessionOf([
            { id: "a", trackId: "t", startSec: 0, lengthSec: 2, autoFadeOutSec: 0.5 },
            { id: "b", trackId: "t", startSec: 1.5, lengthSec: 2, autoFadeInSec: 0.5 },
        ]);
        expect(computeAutoCrossfadeUpdates(session, ["a"])).toEqual([]);

        const patch = computeAutoCrossfadePatch(session, ["a"]);
        expect(patch.get("a")).toEqual({ autoFadeOutSec: 0.5 });
        expect(patch.get("b")).toEqual({ autoFadeInSec: 0.5 });
    });

    test("完全包含 ⇒ 0（不是重叠量）", () => {
        const session = sessionOf([
            { id: "outer", trackId: "t", startSec: 0, lengthSec: 5, autoFadeOutSec: 0.2 },
            { id: "inner", trackId: "t", startSec: 1, lengthSec: 1 },
        ]);
        const patch = computeAutoCrossfadePatch(session, ["outer"]);
        expect(patch.get("outer")?.autoFadeOutSec).toBe(0);
        expect(patch.get("inner")?.autoFadeInSec).toBe(0);
    });

    test("无重叠 ⇒ 0（编辑前受影响的一侧被清掉）", () => {
        const session = sessionOf([
            { id: "a", trackId: "t", startSec: 0, lengthSec: 2, autoFadeOutSec: 0.3 },
            { id: "b", trackId: "t", startSec: 5, lengthSec: 2 },
        ]);
        const patch = computeAutoCrossfadePatch(session, ["a"], {
            a: { fadeIn: false, fadeOut: true },
        });
        expect(patch.get("a")?.autoFadeOutSec).toBe(0);
    });

    test("clear-only 不新建：有重叠且当前为 0 ⇒ 仍是 0", () => {
        const session = sessionOf([
            { id: "a", trackId: "t", startSec: 0, lengthSec: 2, autoFadeOutSec: 0 },
            { id: "b", trackId: "t", startSec: 1.5, lengthSec: 2 },
        ]);
        const patch = computeAutoCrossfadePatch(session, ["a"], undefined, undefined, "clear-only");
        expect(patch.get("a")?.autoFadeOutSec).toBe(0);
        expect(patch.get("b")?.autoFadeInSec).toBe(0);
    });

    test("clear-only 仍会清掉失去重叠的一侧", () => {
        const session = sessionOf([
            { id: "a", trackId: "t", startSec: 0, lengthSec: 2, autoFadeOutSec: 0.3 },
            { id: "b", trackId: "t", startSec: 5, lengthSec: 2 },
        ]);
        const patch = computeAutoCrossfadePatch(
            session,
            ["a"],
            { a: { fadeIn: false, fadeOut: true } },
            undefined,
            "clear-only",
        );
        expect(patch.get("a")?.autoFadeOutSec).toBe(0);
    });
});

describe("mergeAutoFadePatch", () => {
    test("已有 update 的 clip 合并字段，没有的追加一条", () => {
        const updates: Array<{
            clipId: string;
            startSec?: number;
            autoFadeOutSec?: number;
            autoFadeInSec?: number;
        }> = [{ clipId: "a", startSec: 2 }];
        mergeAutoFadePatch(
            updates,
            new Map([
                ["a", { autoFadeOutSec: 0.5 }],
                ["b", { autoFadeInSec: 0.25 }],
            ]),
        );
        expect(updates).toEqual([
            { clipId: "a", startSec: 2, autoFadeOutSec: 0.5 },
            { clipId: "b", autoFadeInSec: 0.25 },
        ]);
    });
});
