/**
 * ★ 行格栅的不变量（I41 / I42 / I43）。
 *
 * 【要钉死什么】旧实现的 `topOf(pitch)` 在两个分支里是**两种语义**（一个返回上缘、
 * 一个返回下缘），于是 `planGrid` 与 `planProfileColumns` 各对一半，误差恒为一个
 * 半音。这条文件只做一件事：证明"行上边界"在任何模式、任何 dpr 下都只有一种含义，
 * 且块高恒定、相邻行不重叠。
 */
import { describe, expect, it } from "vitest";

import {
    absolutePitchRange,
    resolvePitchLattice,
    resolveViewportPitchLattice,
    type PitchLattice,
} from "./pitchLattice";
import { pitchValueToY } from "../previewProjection";
import { ROW_GAP_PHYSICAL_PX } from "../../../utils/devicePixelLine";

const DPRS = [1, 1.25, 1.5, 2, 2.5];
const RANGE = { min: 36, max: 84 };

function normalized(heightPx: number, dpr: number, pitchRange = RANGE): PitchLattice {
    return resolvePitchLattice({
        axis: { mode: "normalized", pitchRange },
        heightPx,
        dpr,
    });
}

function absolute(heightPx: number, dpr: number, valueCenter = 60, valueSpan = 24): PitchLattice {
    return resolvePitchLattice({
        axis: { mode: "absolute", valueCenter, valueSpan },
        heightPx,
        dpr,
    });
}

/** 落在设备像素边界上的判据（浮点容差按 dpr 放大，避免 0.1+0.2 式误报）。 */
function isDeviceAligned(value: number, dpr: number): boolean {
    const physical = value * dpr;
    return Math.abs(physical - Math.round(physical)) < 1e-6 * Math.max(1, dpr);
}

describe("I41 · 行上边界只有一个定义", () => {
    it("两种模式下 edgePx 都是**行 p 的上边界**", () => {
        for (const dpr of DPRS) {
            const heightPx = 400;
            // 归一化：与旧实现同一条公式，但统一成 `pitch + 1`。
            const norm = normalized(heightPx, dpr, { min: 48, max: 72 });
            const pad = Math.min(heightPx * 0.25, Math.max(1, heightPx * 0.06));
            const usable = Math.max(1, heightPx - pad * 2);
            const span = 24;
            for (const pitch of [48, 55, 60, 71]) {
                const expected = pad + (1 - (pitch + 1 - 48) / span) * usable;
                expect(Math.abs(norm.edgePx(pitch) - expected)).toBeLessThanOrEqual(
                    0.5 / dpr + 1e-9,
                );
            }
            // 绝对：与钢琴键**同一函数、同一入参**。
            const abs = absolute(heightPx, dpr, 60, 24);
            for (const pitch of [48, 55, 60, 71]) {
                const expected = pitchValueToY(pitch + 1, 60, 24, heightPx);
                expect(Math.abs(abs.edgePx(pitch) - expected)).toBeLessThanOrEqual(
                    0.5 / dpr + 1e-9,
                );
            }
        }
    });

    it("centerPx 是两条边界的算术中点（不是第三条公式）", () => {
        for (const dpr of DPRS) {
            const lattice = normalized(300, dpr);
            for (let pitch = lattice.firstPitch + 1; pitch < lattice.lastPitch; pitch += 1) {
                const midpoint = (lattice.edgePx(pitch) + lattice.edgePx(pitch - 1)) / 2;
                expect(lattice.centerPx(pitch)).toBeCloseTo(midpoint, 9);
            }
        }
    });

    it("音高越大 y 越小（方向不会在某个分支里翻掉）", () => {
        for (const lattice of [normalized(400, 1), absolute(400, 1)]) {
            for (let pitch = lattice.firstPitch + 1; pitch <= lattice.lastPitch; pitch += 1) {
                expect(lattice.edgePx(pitch)).toBeLessThanOrEqual(lattice.edgePx(pitch - 1));
            }
        }
    });
});

describe("I42 · 行边界与块上缘都落在物理像素上", () => {
    it("任意 dpr 下 edgePx / topPx 都是整数个物理像素", () => {
        for (const dpr of DPRS) {
            for (const lattice of [normalized(400, dpr), absolute(400, dpr), normalized(37, dpr)]) {
                for (let pitch = lattice.firstPitch; pitch <= lattice.lastPitch; pitch += 1) {
                    expect(
                        isDeviceAligned(lattice.edgePx(pitch), dpr),
                        `edge ${pitch} @ ${dpr}`,
                    ).toBe(true);
                    expect(
                        isDeviceAligned(lattice.topPx(pitch), dpr),
                        `top ${pitch} @ ${dpr}`,
                    ).toBe(true);
                }
            }
        }
    });

    it("块高是整数个物理像素（同一预览内每块一样高）", () => {
        for (const dpr of DPRS) {
            for (const heightPx of [24, 40, 100, 400]) {
                const lattice = normalized(heightPx, dpr);
                expect(isDeviceAligned(lattice.blockHeightPx, dpr)).toBe(true);
                for (let pitch = lattice.firstPitch; pitch <= lattice.lastPitch; pitch += 1) {
                    expect(lattice.bottomPx(pitch) - lattice.topPx(pitch)).toBeCloseTo(
                        lattice.blockHeightPx,
                        9,
                    );
                }
            }
        }
    });
});

describe("I43 · 块由两条共享边界给出，且不与邻行重叠", () => {
    it("非压缩模式：块完全落在自己那一行里", () => {
        for (const dpr of DPRS) {
            // 400 / 48 半音 = 8.33 CSS px 行距 ⇒ 任何 dpr 下都不压缩。
            for (const heightPx of [400, 800]) {
                const lattice = normalized(heightPx, dpr);
                expect(lattice.compressed).toBe(false);
                for (let pitch = lattice.firstPitch; pitch <= lattice.lastPitch; pitch += 1) {
                    const tolerance = 0.5 / dpr + 1e-9;
                    expect(lattice.topPx(pitch)).toBeGreaterThanOrEqual(
                        lattice.edgePx(pitch) - tolerance,
                    );
                    expect(lattice.bottomPx(pitch)).toBeLessThanOrEqual(
                        lattice.edgePx(pitch - 1) + tolerance,
                    );
                }
            }
        }
    });

    it("非压缩模式：相邻行的块**不重叠**，且缝宽恒为 ROW_GAP_PHYSICAL_PX", () => {
        for (const dpr of DPRS) {
            const lattice = normalized(400, dpr);
            expect(lattice.compressed).toBe(false);
            const gap = ROW_GAP_PHYSICAL_PX / dpr;
            for (let pitch = lattice.firstPitch + 1; pitch <= lattice.lastPitch; pitch += 1) {
                const separation = lattice.topPx(pitch - 1) - lattice.bottomPx(pitch);
                expect(separation).toBeGreaterThanOrEqual(gap - 1e-9);
            }
        }
    });

    it("压缩模式：行跨度 < 3 物理像素时不画缝，块连成一条**均匀**的带", () => {
        // 48 个半音挤进 40px：行距 0.83px ⇒ 压缩。
        const lattice = normalized(40, 1);
        expect(lattice.compressed).toBe(true);
        const heights = new Set<number>();
        for (let pitch = lattice.firstPitch; pitch <= lattice.lastPitch; pitch += 1) {
            heights.add(Math.round((lattice.bottomPx(pitch) - lattice.topPx(pitch)) * 1e6) / 1e6);
        }
        // 均匀：整份格栅只有一个块高（旧实现在这里产出 2–3 种，读作"粗细不一"）。
        expect(heights.size).toBe(1);
    });

    it("块心与行心的差不超过 1 个物理像素（居中取整的代价）", () => {
        for (const dpr of DPRS) {
            const lattice = normalized(400, dpr);
            for (let pitch = lattice.firstPitch; pitch <= lattice.lastPitch; pitch += 1) {
                const blockCenter = lattice.topPx(pitch) + lattice.blockHeightPx / 2;
                expect(Math.abs(blockCenter - lattice.centerPx(pitch))).toBeLessThanOrEqual(
                    1 / dpr + 1e-9,
                );
            }
        }
    });
});

describe("绝对轴的夹取与 pitchValueToY 同源", () => {
    it("absolutePitchRange 复刻 pitchValueToY 的夹取", () => {
        const cases = [
            { center: 60, span: 24 },
            { center: 0, span: 48 },
            { center: 127, span: 48 },
            { center: 60, span: 200 },
        ];
        for (const { center, span } of cases) {
            const range = absolutePitchRange(center, span);
            const safeSpan = Math.max(1e-6, Math.min(127, span));
            // 上下两端都必须落在 pitchValueToY 的 0 / height 上（同一夹取）。
            const top = pitchValueToY(range.max, center, span, 100);
            const bottom = pitchValueToY(range.min, center, span, 100);
            expect(top).toBeCloseTo(0, 6);
            expect(bottom).toBeCloseTo(100, 6);
            expect(range.max - range.min).toBeCloseTo(safeSpan, 9);
        }
    });
});

describe("卷帘线性轴与预览轴共用同一个构造点", () => {
    it("resolveViewportPitchLattice 的行边界 = (topPitch − (p + 1)) × row", () => {
        const rowHeightPx = 12;
        const scrollTopPx = 96;
        const topPitch = 128 - scrollTopPx / rowHeightPx;
        const lattice = resolveViewportPitchLattice({
            scrollTopPx,
            rowHeightPx,
            heightPx: 480,
            dpr: 1,
            firstPitch: 40,
            lastPitch: 100,
        });
        for (const pitch of [40, 60, 100]) {
            const expected = (topPitch - (pitch + 1)) * rowHeightPx;
            expect(Math.abs(lattice.edgePx(pitch) - expected)).toBeLessThanOrEqual(0.5 + 1e-9);
        }
        // 行高是整数像素 ⇒ 块高恒为 rowHeight − 1（一条物理像素的缝）。
        expect(lattice.compressed).toBe(false);
        expect(lattice.blockHeightPx).toBe(rowHeightPx - ROW_GAP_PHYSICAL_PX);
    });
});
