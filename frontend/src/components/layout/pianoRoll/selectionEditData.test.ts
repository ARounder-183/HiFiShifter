import { expect, test, vi } from "vitest";

vi.mock("../../../services/api", () => ({
    paramsApi: {
        getParamFrames: vi.fn(),
        setParamFrames: vi.fn(),
    },
}));

import { paramsApi } from "../../../services/api";
import {
    buildMultiRangeEditPlan,
    buildPresentBitmap,
    buildSelectionDragDense,
    fetchFullResCurve,
    pvCoversFullRes,
    selectionDragRange,
    uploadFullResCurve,
    uploadFullResCurveSegments,
} from "./selectionEditData.js";
import type { ParamViewSegment } from "./types";

/**
 * 这里的断言锁住的是「选区拖动」的两条不变量：
 *   1. dense 数组是逐帧索引的（values[k] 对应第 startFrame + k 帧），
 *      否则与 setParamFrames 的逐帧写回语义对不上；
 *   2. 降采样（stride > 1）的 pv 绝不能被当成可编辑数据，
 *      否则会把低分辨率的值写回后端、覆盖掉全分辨率曲线。
 */
test("components/layout/pianoRoll/selectionEditData.test.ts scripted checks", async () => {
    function assertEqual(actual: unknown, expected: unknown, label: string): void {
        if (actual !== expected) {
            throw new Error(`${label}: expected ${String(expected)}, received ${String(actual)}`);
        }
    }

    // ── pvCoversFullRes ──────────────────────────────────────────────────
    const pv = (startFrame: number, stride: number, edit: number[]): ParamViewSegment => ({
        key: "k",
        framePeriodMs: 5.8,
        startFrame,
        stride,
        referenceKind: "source_curve",
        orig: edit.slice(),
        edit,
    });

    // stride=1 且完整覆盖 → 可直接切片（零 IPC 快路径）
    assertEqual(pvCoversFullRes(pv(100, 1, [1, 2, 3, 4, 5]), 101, 103), true, "covers stride1");
    // 覆盖边界
    assertEqual(pvCoversFullRes(pv(100, 1, [1, 2, 3, 4, 5]), 100, 104), true, "covers full");
    // 超出右边界 → 不覆盖
    assertEqual(pvCoversFullRes(pv(100, 1, [1, 2, 3, 4, 5]), 100, 105), false, "beyond right");
    // 超出左边界 → 不覆盖
    assertEqual(pvCoversFullRes(pv(100, 1, [1, 2, 3, 4, 5]), 99, 104), false, "beyond left");
    // 关键：stride>1 属于降采样数据，必须重新取全分辨率，不能拿来编辑
    assertEqual(pvCoversFullRes(pv(100, 4, [1, 2, 3, 4, 5]), 100, 116), false, "decimated pv");
    // 空 pv / null
    assertEqual(pvCoversFullRes(null, 0, 1), false, "null pv");
    assertEqual(pvCoversFullRes(pv(0, 1, []), 0, 1), false, "empty pv");

    // ── selectionDragRange ───────────────────────────────────────────────
    // 纯上下拖动（frameDelta = 0）：范围 = 选区 ± 边缘扩展
    {
        const r = selectionDragRange({
            origStartFrame: 1000,
            origValuesLength: 100,
            frameDelta: 0,
            extraEdgeFrames: 10,
        });
        assertEqual(r.startFrame, 990, "y-drag start");
        assertEqual(r.endFrame, 1109, "y-drag end");
    }
    // 带 X 位移：范围要覆盖「原位置 ∪ 新位置」
    {
        const r = selectionDragRange({
            origStartFrame: 1000,
            origValuesLength: 100,
            frameDelta: 50,
            extraEdgeFrames: 0,
        });
        assertEqual(r.startFrame, 1000, "x-drag start");
        assertEqual(r.endFrame, 1149, "x-drag end");
    }
    // 负向位移
    {
        const r = selectionDragRange({
            origStartFrame: 1000,
            origValuesLength: 100,
            frameDelta: -40,
            extraEdgeFrames: 0,
        });
        assertEqual(r.startFrame, 960, "x-drag negative start");
        assertEqual(r.endFrame, 1099, "x-drag negative end");
    }
    // 起点被夹到 0，不能出现负帧
    {
        const r = selectionDragRange({
            origStartFrame: 5,
            origValuesLength: 10,
            frameDelta: -20,
            extraEdgeFrames: 8,
        });
        assertEqual(r.startFrame, 0, "clamped to 0");
    }
    // 空选区
    {
        const r = selectionDragRange({
            origStartFrame: 500,
            origValuesLength: 0,
            frameDelta: 0,
            extraEdgeFrames: 4,
        });
        assertEqual(r.startFrame, 500, "empty selection start");
        assertEqual(r.endFrame, 500, "empty selection end");
    }

    // ── buildSelectionDragDense：逐帧索引 + 只改选区内 ────────────────────
    {
        // sourceAt 返回帧号本身，方便直接验证索引语义
        const built = buildSelectionDragDense({
            sourceAt: (frame) => frame,
            origValues: [10, 20, 30],
            origStartFrame: 100,
            frameDelta: 0,
            extraEdgeFrames: 2,
            transform: (orig) => orig + 5,
        });
        // 选区 [100,102]，向两侧各扩 2 帧 → [98,104]，共 7 帧
        assertEqual(built.startFrame, 98, "dense start");
        assertEqual(built.endFrame, 104, "dense end");
        assertEqual(built.values.length, 7, "dense length");
        // 选区外保持原值（98,99 与 103,104）
        assertEqual(built.values[0], 98, "context before");
        assertEqual(built.values[1], 99, "context before 2");
        assertEqual(built.values[5], 103, "context after");
        assertEqual(built.values[6], 104, "context after 2");
        // 选区内被变换：10→15, 20→25, 30→35，且落在正确的帧上
        assertEqual(built.values[2], 15, "frame 100");
        assertEqual(built.values[3], 25, "frame 101");
        assertEqual(built.values[4], 35, "frame 102");
    }

    // ── X 位移：值落到新位置，原位置回填当前值 ────────────────────────────
    {
        const built = buildSelectionDragDense({
            sourceAt: (frame) => frame,
            origValues: [10, 20],
            origStartFrame: 100,
            frameDelta: 3,
            extraEdgeFrames: 0,
            transform: (orig) => orig + 1,
        });
        // 原位置 [100,101] ∪ 新位置 [103,104] → [100,104]
        assertEqual(built.startFrame, 100, "moved start");
        assertEqual(built.endFrame, 104, "moved end");
        assertEqual(built.values.join(","), "100,101,102,11,21", "moved values");
    }

    // ── 预览 / 提交一致性：数据源同为全分辨率时结果必须完全一致 ────────────
    // 这条断言保证「用户拖出来的线」与「写回后端的数据」是同一条。
    {
        const full = [1, 2, 3, 4, 5, 6, 7, 8];
        const args = {
            origValues: [3, 4, 5],
            origStartFrame: 2,
            frameDelta: 0,
            extraEdgeFrames: 1,
            transform: (orig: number) => orig * 2,
        };
        const fromFull = buildSelectionDragDense({
            ...args,
            sourceAt: (frame) => full[frame] ?? 0,
        });
        // 模拟 pv 恰好以 stride=1 覆盖同一区间时的切片
        const pvSlice = full.slice(1, 7);
        const fromPv = buildSelectionDragDense({
            ...args,
            sourceAt: (frame) => pvSlice[frame - 1] ?? 0,
        });
        assertEqual(fromFull.values.join(","), fromPv.values.join(","), "preview == commit");
    }

    // ── buildMultiRangeEditPlan：多段独立 + 断层保持原值 ──────────────────
    {
        // 帧号即基准值：未写入的帧应当仍是基准值（等价于未改动）
        const plan = buildMultiRangeEditPlan({
            ranges: [
                { startFrame: 100, endFrame: 104 },
                { startFrame: 200, endFrame: 204 },
            ],
            valuesAt: (i) => Array.from({ length: 5 }, () => (i === 0 ? 10 : 20)),
            sourceAt: (frame) => frame,
        });
        // 段互不相连且无边缘淡化 → 两个独立片段，缝隙 [105,199] 完全不写
        assertEqual(plan.length, 2, "two pieces");
        assertEqual(plan[0].startFrame, 100, "piece0 start");
        assertEqual(plan[0].endFrame, 104, "piece0 end");
        assertEqual(plan[1].startFrame, 200, "piece1 start");
        assertEqual(plan[1].values.join(","), "20,20,20,20,20", "piece1 values");
        assertEqual(plan[0].values.join(","), "10,10,10,10,10", "piece0 values");
    }
    // 边缘淡化：窗口向两侧扩展，扩展帧回到基准值
    {
        const plan = buildMultiRangeEditPlan({
            ranges: [{ startFrame: 100, endFrame: 104 }],
            valuesAt: () => [10, 10, 10, 10, 10],
            sourceAt: (frame) => frame,
            edgeHalfSpanAt: () => 2,
            transformAt: (_i, _index, sourceValue) => sourceValue,
        });
        assertEqual(plan[0].startFrame, 98, "edge-extended start");
        assertEqual(plan[0].endFrame, 106, "edge-extended end");
        // 扩展区的基准值仍在（淡化权重为 0 时保持不变）
        assertEqual(plan[0].values[0], 98, "pre-edge base value preserved");
        assertEqual(plan[0].values[plan[0].values.length - 1], 106, "post-edge base value");
    }
    // X 位移：写入窗口覆盖「原位 ∪ 落地位」，原位回填基准值
    {
        const plan = buildMultiRangeEditPlan({
            ranges: [{ startFrame: 10, endFrame: 12 }],
            frameDelta: 5,
            valuesAt: () => [1, 2, 3],
            sourceAt: (frame) => frame,
        });
        assertEqual(plan.length, 1, "merged into one piece");
        assertEqual(plan[0].startFrame, 10, "moved window start");
        assertEqual(plan[0].endFrame, 17, "moved window end");
        // 12,13,14 是原值（未改动），15..17 是移动后的选区值
        assertEqual(plan[0].values.join(","), "10,11,12,13,14,1,2,3", "moved values");
    }
    // 位移后两段落地位重叠 → 合并为一个写入片段（后写覆盖先写，确定性）
    {
        const plan = buildMultiRangeEditPlan({
            ranges: [
                { startFrame: 0, endFrame: 1 },
                { startFrame: 4, endFrame: 5 },
            ],
            frameDelta: 3,
            valuesAt: (i) => (i === 0 ? [1, 1] : [2, 2]),
            sourceAt: (frame) => frame,
        });
        assertEqual(plan.length, 1, "overlapping landings merge");
        assertEqual(plan[0].startFrame, 0, "merged start");
        assertEqual(plan[0].endFrame, 8, "merged end");
        // 段 1 落在 [3,4]（值 1），段 2 落在 [7,8]（值 2），其余为基准值
        assertEqual(plan[0].values.join(","), "0,1,2,1,1,5,6,2,2", "overlap last-writer-wins");
    }
    // 无段可用值（例如尚未取到全分辨率数据）→ 不产生任何实际变更（窗口回填基准值）
    {
        const plan = buildMultiRangeEditPlan({
            ranges: [{ startFrame: 0, endFrame: 3 }],
            valuesAt: () => null,
            sourceAt: (frame) => frame,
        });
        assertEqual(plan.length, 1, "window still materialised");
        assertEqual(plan[0].values.join(","), "0,1,2,3", "base values untouched");
    }
    // 空选区
    assertEqual(
        buildMultiRangeEditPlan({ ranges: [], valuesAt: () => [1], sourceAt: () => 0 }).length,
        0,
        "empty ranges no plan",
    );
});

/**
 * 多段回写的「整批一个撤销点」纪律：
 * 后端 set_param_frames 的 checkpoint 是「写入前先快照时间线」，因此一次
 * 用户操作（可能跨多段、多块）只能有**一个** checkpoint=true —— 否则撤销
 * 需要按多次才能回到操作前。
 */
test("components/layout/pianoRoll/selectionEditData.test.ts uploadFullResCurveSegments checks", async () => {
    const mockedSet = vi.mocked(paramsApi.setParamFrames);
    mockedSet.mockReset();
    mockedSet.mockResolvedValue({ ok: true } as never);

    // 两段：各一段，首段打撤销点、次段不打
    mockedSet.mockClear();
    await uploadFullResCurveSegments({
        trackId: "t1",
        param: "pitch",
        segments: [
            { startFrame: 100, values: [1, 2, 3] },
            { startFrame: 500, values: [4, 5] },
        ],
    });
    const calls = mockedSet.mock.calls;
    if (calls.length !== 2) throw new Error(`expected 2 writes, got ${calls.length}`);
    if (calls[0][2] !== 100 || calls[0][4] !== true) {
        throw new Error(`first write mismatch: ${JSON.stringify(calls[0])}`);
    }
    if (calls[1][2] !== 500 || calls[1][4] !== false) {
        throw new Error(`second write must not checkpoint: ${JSON.stringify(calls[1])}`);
    }

    // 单段跨块（> CHUNK_FRAMES）：仅首块 checkpoint=true
    mockedSet.mockClear();
    await uploadFullResCurveSegments({
        trackId: "t1",
        param: "pitch",
        segments: [{ startFrame: 0, values: new Array<number>(40_000).fill(1) }],
    });
    const chunkCalls = mockedSet.mock.calls;
    if (chunkCalls.length !== 2) throw new Error(`expected 2 chunks, got ${chunkCalls.length}`);
    if (chunkCalls[0][4] !== true || chunkCalls[1][4] !== false) {
        throw new Error("only the first chunk may checkpoint");
    }
    if (chunkCalls[0][3].length !== 32_768) {
        throw new Error(`unexpected chunk size ${chunkCalls[0][3].length}`);
    }

    // 全空片段：不产生任何写入（不会白打撤销点）
    mockedSet.mockClear();
    await uploadFullResCurveSegments({
        trackId: "t1",
        param: "pitch",
        segments: [{ startFrame: 0, values: [] }],
    });
    if (mockedSet.mock.calls.length !== 0) throw new Error("empty segments must not write");
});

test("fetchFullResCurve forceAuthority bypasses the pv fast path", async () => {
    const mockedGet = vi.mocked(paramsApi.getParamFrames);
    mockedGet.mockReset();
    mockedGet.mockResolvedValue({
        ok: true,
        edit: [10, 11, 12],
        edit_sentinel: [false, false, false],
        authority_revision: 7,
        geometry_revision: 2,
        geometry_signature: "sig",
    } as never);
    const pv: ParamViewSegment = {
        key: "k",
        framePeriodMs: 5,
        startFrame: 0,
        stride: 1,
        referenceKind: "source_curve",
        orig: [1, 2, 3],
        edit: [1, 2, 3],
    };

    mockedGet.mockClear();
    const fast = await fetchFullResCurve({
        trackId: "t1",
        param: "pitch",
        startFrame: 0,
        endFrame: 2,
        paramView: pv,
    });
    expect(mockedGet).not.toHaveBeenCalled();
    expect(fast.authorityRevision).toBeUndefined();

    const forced = await fetchFullResCurve({
        trackId: "t1",
        param: "pitch",
        startFrame: 0,
        endFrame: 2,
        paramView: pv,
        forceAuthority: true,
    });
    expect(mockedGet).toHaveBeenCalledTimes(1);
    expect(forced.authorityRevision).toBe(7);
    expect(forced.geometryRevision).toBe(2);
    expect(forced.geometrySignature).toBe("sig");
    expect(forced.values).toEqual([10, 11, 12]);
});

test("fetchFullResCurve carries the backend edited bitmap", async () => {
    const mockedGet = vi.mocked(paramsApi.getParamFrames);
    mockedGet.mockReset();
    mockedGet.mockResolvedValue({
        ok: true,
        edit: [1, 2, 3],
        edited: [false, true, false],
        edit_sentinel: [false, false, false],
        authority_revision: 1,
        geometry_revision: 1,
        geometry_signature: "sig",
    } as never);

    const withoutBitmap = await fetchFullResCurve({
        trackId: "t1",
        param: "pitch",
        startFrame: 10,
        endFrame: 12,
        forceAuthority: true,
    });
    // 预览取数不请求 `edited`，避免为长选区多分配一份布尔数组。
    expect(withoutBitmap.edited).toBeUndefined();

    const res = await fetchFullResCurve({
        trackId: "t1",
        param: "pitch",
        startFrame: 10,
        endFrame: 12,
        forceAuthority: true,
        withEdited: true,
    });
    expect(res.edited).toEqual([false, true, false]);
});

test("buildPresentBitmap keeps existing edits and avoids materializing context", () => {
    const source = [0, 1, 2, 3, 4, 5];
    const edited = [false, true, false, false, false, false];
    const values = [0, 1, 2.5, 3, 4, 5];
    const present = buildPresentBitmap({
        startFrame: 100,
        values,
        sourceAt: (frame) => source[frame - 100],
        editedAt: (frame) => edited[frame - 100],
        sentinelAt: (frame) => frame === 105,
    });
    // 未改动的基线帧不物化；既有显式编辑保留；值变化的帧写为编辑；
    // dyn 的未画帧永远不写显式编辑。
    expect(present).toEqual([false, true, true, false, false, false]);
});

test("buildPresentBitmap falls back to all-present when the bitmap is missing", () => {
    const present = buildPresentBitmap({
        startFrame: 0,
        values: [1, 2, 3],
        sourceAt: () => 1,
        editedAt: () => undefined,
    });
    // 缺位无法区分"未编辑"与"已编辑"：保守整窗显式，绝不能删掉既有编辑。
    expect(present).toEqual([true, true, true]);
});

test("uploadFullResCurve writes the supplied present bitmap per chunk", async () => {
    const mockedSet = vi.mocked(paramsApi.setParamFrames);
    mockedSet.mockReset();
    mockedSet.mockResolvedValue({ ok: true } as never);

    await uploadFullResCurve({
        trackId: "t1",
        param: "pitch",
        startFrame: 0,
        values: [1, 2, 3],
        present: [false, true, false],
    });
    expect(mockedSet).toHaveBeenCalledTimes(1);
    expect(mockedSet.mock.calls[0][5]).toEqual([false, true, false]);
});

/**
 * 多块全分辨率读遇到并发写入时必须**整轮重读**，而不是把
 * `Conflict: parameter curve changed during read` 抛给用户。
 *
 * 【为什么这条重要】`authority_revision` 是进程全局计数，任何无关的参数写入
 * 都会让它前进。旧实现直接失败 —— 用户看到的是"有时能提交、有时报参数块操作
 * 失败"。这里用两次返回不同 revision 的 mock 钉住重试。
 */
test("fetchFullResCurve retries the whole read when windows disagree on the revision", async () => {
    const mocked = vi.mocked(paramsApi.getParamFrames);
    mocked.mockReset();
    // 第一轮：两块 revision 不同（模拟中途有后台写入）。
    mocked.mockResolvedValueOnce({
        ok: true,
        edit: [1, 2],
        edit_sentinel: [],
        authority_revision: 10,
        geometry_revision: 1,
        geometry_signature: "g",
    } as never);
    mocked.mockResolvedValueOnce({
        ok: true,
        edit: [3, 4],
        edit_sentinel: [],
        authority_revision: 11,
        geometry_revision: 1,
        geometry_signature: "g",
    } as never);
    // 第二轮：一致。
    mocked.mockResolvedValueOnce({
        ok: true,
        edit: [5, 6],
        edit_sentinel: [],
        authority_revision: 12,
        geometry_revision: 1,
        geometry_signature: "g",
    } as never);
    mocked.mockResolvedValueOnce({
        ok: true,
        edit: [7, 8],
        edit_sentinel: [],
        authority_revision: 12,
        geometry_revision: 1,
        geometry_signature: "g",
    } as never);

    const result = await fetchFullResCurve({
        trackId: "root",
        param: "pitch",
        startFrame: 0,
        // 两个 chunk（CHUNK_FRAMES = 32768）。
        endFrame: 40_000,
        forceAuthority: true,
    });
    expect(mocked).toHaveBeenCalledTimes(4);
    expect(result.authorityRevision).toBe(12);
    // 重读必须覆盖缓冲区：第一轮的值不能残留。
    expect(result.values[0]).toBe(5);
    expect(result.values[1]).toBe(6);
    expect(result.values[32_768]).toBe(7);
    expect(result.values[32_769]).toBe(8);
});
