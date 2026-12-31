/**
 * 拖拽响度映射的收尾判据回归：手势期间键变化冻结基准，快照键一旦相对冻结基准
 * 变化即同批撤下映射（避免「新基线 × 旧映射」的 gainScale² 闪烁帧）。
 */
import { describe, expect, it } from "vitest";

import { isWarpSettled, isWarpWindowOpen, shouldRebaseWarpBasis } from "./loudnessWarpSettle";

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

    it("★ 手势期间键因提交先落地变化：不得重定基准，收尾判据立即命中", () => {
        expect(
            shouldRebaseWarpBasis({
                basisKey: "k1",
                snapshotKey: "k2",
                settling: false,
                gestureInFlight: true,
            }),
        ).toBe(false);
        expect(
            isWarpSettled({
                settling: false,
                basisKey: "k1",
                snapshotKey: "k2",
                basisSnapshot: {},
                snapshot: {},
            }),
        ).toBe(true);
    });
});

describe("拖拽响度映射的收尾判据", () => {
    it("手势结束后，键已变的新快照当批撤映射", () => {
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

    it("★ 提交回包先于手势结束落地 k2：同批撤映射，不留 gainScale² 闪烁帧", () => {
        const basisKey: string | null = "k1";
        let gestureInFlight = true;
        expect(
            shouldRebaseWarpBasis({
                basisKey,
                snapshotKey: "k2",
                settling: false,
                gestureInFlight,
            }),
        ).toBe(false);
        expect(basisKey).toBe("k1");
        // 新键快照落地时立即撤下映射，无需等结束 dispatch 的下一帧。
        expect(
            isWarpSettled({
                settling: false,
                basisKey,
                snapshotKey: "k2",
                basisSnapshot: {},
                snapshot: {},
            }),
        ).toBe(true);
        gestureInFlight = false;
        expect(gestureInFlight).toBe(false);
    });

    it("同键快照不撤映射（拖拽期间后端几何仍被冻结）", () => {
        expect(
            isWarpSettled({
                settling: false,
                basisKey: "k1",
                snapshotKey: "k1",
                basisSnapshot: {},
                snapshot: {},
            }),
        ).toBe(false);
    });

    it("键不可用时退化为快照对象身份变化", () => {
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

describe("拖拽映射窗口（手势结束 dispatch 之后、权威快照落地之前的空档）", () => {
    it("★ 手势已结束但本地 origin 还在：窗口仍算开着，不得重定基准", () => {
        const windowOpen = isWarpWindowOpen({
            previewActive: false,
            previewWasActive: false,
            originHeld: true,
        });
        expect(windowOpen).toBe(true);
        // 旧实现只看 preview → gestureInFlight=false → 基准被重定到新快照，warpSettled
        // 永远为假。窗口开着时应当冻结基准、由新键快照当批判 settled。
        expect(
            shouldRebaseWarpBasis({
                basisKey: "k1",
                snapshotKey: "k2",
                settling: false,
                gestureInFlight: windowOpen,
            }),
        ).toBe(false);
        expect(
            isWarpSettled({
                settling: false,
                basisKey: "k1",
                snapshotKey: "k2",
                basisSnapshot: {},
                snapshot: {},
            }),
        ).toBe(true);
    });

    it("preview 在飞 / 刚结束（effect 尚未跑）都算窗口开着；全空才算关上", () => {
        expect(
            isWarpWindowOpen({ previewActive: true, previewWasActive: false, originHeld: false }),
        ).toBe(true);
        expect(
            isWarpWindowOpen({ previewActive: false, previewWasActive: true, originHeld: false }),
        ).toBe(true);
        expect(
            isWarpWindowOpen({ previewActive: false, previewWasActive: false, originHeld: false }),
        ).toBe(false);
    });
});

describe("键不可用（baselineKey 为 null）时的基准身份判据", () => {
    it("同一快照对象可接任基准；换了对象就必须冻结基准让 settled 命中", () => {
        const basis = {};
        const next = {};
        expect(
            shouldRebaseWarpBasis({
                basisKey: null,
                snapshotKey: null,
                basisSnapshot: basis,
                snapshot: basis,
                settling: false,
                gestureInFlight: true,
            }),
        ).toBe(true);
        expect(
            shouldRebaseWarpBasis({
                basisKey: null,
                snapshotKey: null,
                basisSnapshot: basis,
                snapshot: next,
                settling: false,
                gestureInFlight: true,
            }),
        ).toBe(false);
        expect(
            isWarpSettled({
                settling: false,
                basisKey: null,
                snapshotKey: null,
                basisSnapshot: basis,
                snapshot: next,
            }),
        ).toBe(true);
    });
});
