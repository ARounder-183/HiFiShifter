import { test } from "vitest";

import reducer, { bumpParamsEpoch, setTempoMap } from "./sessionSlice.ts";
import { shouldAdvanceParamsEpoch } from "./sessionSlice/helpersTimeline.ts";
import { readTimelinePatch } from "./sessionSlice/timelinePatch.ts";
import { setProjectBaseScaleRemote, setProjectCustomScaleRemote } from "./thunks/projectThunks.ts";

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

    // ── 基准音阶 / 自定义音阶：不推进 paramsEpoch，但状态与 Tempo Map 0 点镜像要更新 ──
    const tempoMap = {
        points: [
            { id: "a", positionSec: 0, bpm: 120, timeSignature: null, scale: null },
            { id: "b", positionSec: 4, bpm: 120, timeSignature: null, scale: null },
        ],
    };
    const withMap = reducer(base, setTempoMap(tempoMap as never));
    assertEqual(withMap.project.baseScale, "C", "起点：默认基准音阶 C");
    assertEqual(withMap.tempoMap?.points[0].scale ?? null, null, "起点：0 点尚无音阶数据");

    const baseScaleChanged = reducer(
        withMap,
        setProjectBaseScaleRemote.fulfilled(
            {
                ok: true,
                project: {
                    base_scale: "G",
                    use_custom_scale: false,
                    custom_scale: null,
                    dirty: true,
                },
            } as never,
            "req-base",
            "G",
        ),
    );
    assertEqual(baseScaleChanged.project.baseScale, "G", "baseScale 已更新");
    assertEqual(
        baseScaleChanged.paramsEpoch,
        withMap.paramsEpoch,
        "基准音阶变化不得推进 paramsEpoch",
    );
    assertEqual(
        baseScaleChanged.tempoMap?.points[0].scale?.key ?? null,
        "G",
        "Tempo Map 0 点音阶镜像已更新",
    );

    const customScaleChanged = reducer(
        withMap,
        setProjectCustomScaleRemote.fulfilled(
            {
                ok: true,
                project: {
                    use_custom_scale: true,
                    custom_scale: {
                        id: "custom-1",
                        name: "MyScale",
                        notes: [0, 1, 3, 5, 7, 8, 10],
                    },
                    dirty: true,
                },
            } as never,
            "req-custom",
            { id: "custom-1", name: "MyScale", notes: [0, 1, 3, 5, 7, 8, 10] },
        ),
    );
    assertEqual(customScaleChanged.project.useCustomScale, true, "useCustomScale 已更新");
    assertEqual(
        customScaleChanged.paramsEpoch,
        withMap.paramsEpoch,
        "自定义音阶变化不得推进 paramsEpoch",
    );
    assertEqual(
        customScaleChanged.tempoMap?.points[0].scale?.notes?.length ?? 0,
        7,
        "Tempo Map 0 点自定义音阶镜像已更新",
    );
});
