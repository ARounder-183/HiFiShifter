import { test } from "vitest";

import reducer, { bumpParamsEpoch } from "./sessionSlice.ts";
import { shouldAdvanceParamsEpoch } from "./sessionSlice/helpersTimeline.ts";
import { readTimelinePatch } from "./sessionSlice/timelinePatch.ts";

test("features/session/sessionSlice.paramsEpoch.test.ts scripted checks", async () => {
    function assertEqual(actual: unknown, expected: unknown, label: string): void {
        const actualJson = JSON.stringify(actual);
        const expectedJson = JSON.stringify(expected);
        if (actualJson !== expectedJson) {
            throw new Error(`${label}: expected ${expectedJson}, received ${actualJson}`);
        }
    }

    const base = reducer(undefined, { type: "@@INIT" });
    const next = reducer(base, bumpParamsEpoch());

    assertEqual(
        next.paramsEpoch,
        Number(base.paramsEpoch) + 1,
        "bumpParamsEpoch increments the parameter refresh epoch",
    );

    // 同一个参数模型版本再次出现 ⇒ 不推进；版本变了或没有版本号 ⇒ 推进。
    assertEqual(shouldAdvanceParamsEpoch(7, 7), false, "同一个参数版本不得重取");
    assertEqual(shouldAdvanceParamsEpoch(8, 7), true, "参数版本变化必须重取");
    assertEqual(shouldAdvanceParamsEpoch(null, 7), true, "旧后端没有版本号时必须保守推进");
    assertEqual(shouldAdvanceParamsEpoch(7, undefined), true, "第一次见到版本号时必须推进");

    // 规约层必须把 snake_case 的字段读出来；漏读等于这个闸门永远不生效。
    const parsed = readTimelinePatch({ tracks: [], revision: 3, params_revision: 9 });
    assertEqual(parsed?.paramsRevision, 9, "params_revision 必须进入补丁");
    const legacy = readTimelinePatch({ tracks: [], revision: 3 });
    assertEqual(legacy?.paramsRevision, null, "缺字段必须表示旧后端");
});
