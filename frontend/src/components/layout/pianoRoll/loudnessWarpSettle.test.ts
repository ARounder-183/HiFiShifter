/**
 * 拖拽响度映射的收尾判据回归。
 *
 * 钉住的缺陷：提交回包在「手势结束」dispatch 之前就已让 paramsEpoch 前进并
 * 发起新的响度快照取数 —— 新几何的快照可能先于手势结束落地。旧实现此时
 * 仍会把它重定为基准键，于是手势结束后 `warpSettled` 永远为假：映射留在
 * 新快照上把基线再乘一次增益比（gainScale²），上界被压到 gainScale 倍，
 * 表现为「松手后参数编辑器波形比拖拽时小很多，保存重进才恢复」。
 */
import { describe, expect, it } from "vitest";

import { isWarpSettled, shouldRebaseWarpBasis } from "./loudnessWarpSettle";

describe("拖拽响度映射的基准冻结", () => {
    it("空闲时基准跟随最新快照", () => {
        expect(
            shouldRebaseWarpBasis({
                basisKey: "k1",
                snapshotKey: "k2",
                settling: false,
                gestureInFlight: false,
            }),
        ).toBe(true);
    });

    it("拖拽期间同键快照仍可接任基准（后端几何被冻结时的重取）", () => {
        expect(
            shouldRebaseWarpBasis({
                basisKey: "k1",
                snapshotKey: "k1",
                settling: false,
                gestureInFlight: true,
            }),
        ).toBe(true);
    });

    it("★ 提交后的新几何快照先于手势结束落地：不得重定基准，收尾判据仍能命中", () => {
        // 按下时快照键 k1；提交回包触发的取数先于 endClipGeometryPreview 落地，
        // 带回新几何的键 k2。若把它重定为基准，收尾判据就永远为假。
        const rebase = shouldRebaseWarpBasis({
            basisKey: "k1",
            snapshotKey: "k2",
            settling: false,
            gestureInFlight: true,
        });
        expect(rebase).toBe(false);
        // 手势结束（settling）后，k2 相对冻结的基准 k1 判为「已追上」。
        expect(
            isWarpSettled({
                settling: true,
                basisKey: "k1",
                snapshotKey: "k2",
                basisSnapshot: {},
                snapshot: {},
            }),
        ).toBe(true);
    });

    it("收尾等待期间不再重定基准", () => {
        expect(
            shouldRebaseWarpBasis({
                basisKey: "k1",
                snapshotKey: "k2",
                settling: true,
                gestureInFlight: false,
            }),
        ).toBe(false);
    });

    it("键不可用时退化为快照对象身份", () => {
        const a = {};
        const b = {};
        expect(
            isWarpSettled({
                settling: true,
                basisKey: null,
                snapshotKey: null,
                basisSnapshot: a,
                snapshot: a,
            }),
        ).toBe(false);
        expect(
            isWarpSettled({
                settling: true,
                basisKey: null,
                snapshotKey: null,
                basisSnapshot: a,
                snapshot: b,
            }),
        ).toBe(true);
    });
});
