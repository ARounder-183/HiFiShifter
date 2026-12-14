/**
 * 自动交叉淡化**随几何同事务提交**的回归测试。
 *
 * 场景：拖拽预览已经把本地 auto fade 写成目标值。提交时如果仍按"本地差分"
 * 生成更新，会得到空数组，后端旧值永远不更新；若拆成第二条 bulk 请求，松手
 * 瞬间又会先回灌旧 auto fade 再改回来。这里钉住：
 * 1. 开启自动交叉淡化时，提交目标必须**强制包含**所有受影响 clip 的最终值；
 * 2. 合并进几何更新时不得丢失几何字段，且邻居 clip 只带 auto fade 字段。
 */
import { describe, expect, test } from "vitest";

import {
    computeAutoCrossfadeCommitUpdates,
    mergeAutoFadeUpdatesIntoClipUpdates,
} from "./autoCrossfade";

function sessionWithClips(clips: Array<Record<string, unknown>>) {
    return { clips } as never;
}

describe("computeAutoCrossfadeCommitUpdates", () => {
    test("开启时即使本地预览值已等于目标值，也返回受影响 clip 的最终 auto fade", () => {
        const session = sessionWithClips([
            {
                id: "a",
                trackId: "t",
                startSec: 0,
                lengthSec: 1,
                autoFadeInSec: 0,
                autoFadeOutSec: 0.5,
            },
            {
                id: "b",
                trackId: "t",
                startSec: 0.5,
                lengthSec: 1,
                autoFadeInSec: 0.5,
                autoFadeOutSec: 0,
            },
        ]);
        const updates = computeAutoCrossfadeCommitUpdates(
            session,
            ["a"],
            { a: { fadeIn: false, fadeOut: true } },
            undefined,
            true,
        );
        expect(updates).toContainEqual({
            clipId: "a",
            autoFadeInSec: 0,
            autoFadeOutSec: 0.5,
        });
        expect(updates).toContainEqual({
            clipId: "b",
            autoFadeInSec: 0.5,
            autoFadeOutSec: 0,
        });
    });

    test("关闭时只返回需要清 0 的脱离侧，不强行写回", () => {
        const session = sessionWithClips([
            {
                id: "a",
                trackId: "t",
                startSec: 0,
                lengthSec: 1,
                autoFadeInSec: 0.2,
                autoFadeOutSec: 0.3,
            },
        ]);
        const updates = computeAutoCrossfadeCommitUpdates(
            session,
            ["a"],
            { a: { fadeIn: false, fadeOut: true } },
            { a: { fadeIn: true, fadeOut: true } },
            false,
        );
        expect(updates).toEqual([{ clipId: "a", autoFadeInSec: 0.2, autoFadeOutSec: 0 }]);
    });
});

describe("mergeAutoFadeUpdatesIntoClipUpdates", () => {
    test("几何更新保留原字段，自动淡化覆盖同一 clip 的两个值并追加邻居", () => {
        const merged = mergeAutoFadeUpdatesIntoClipUpdates(
            [{ clipId: "a", startSec: 1, lengthSec: 2 }],
            [
                { clipId: "a", autoFadeInSec: 0.1, autoFadeOutSec: 0.2 },
                { clipId: "b", autoFadeInSec: 0.3, autoFadeOutSec: 0 },
            ],
        );
        expect(merged).toEqual([
            {
                clipId: "a",
                startSec: 1,
                lengthSec: 2,
                autoFadeInSec: 0.1,
                autoFadeOutSec: 0.2,
            },
            { clipId: "b", autoFadeInSec: 0.3, autoFadeOutSec: 0 },
        ]);
    });
});
