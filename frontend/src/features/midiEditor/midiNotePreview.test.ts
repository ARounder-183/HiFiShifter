/** 预览 LOD：blocks / grid / profile 与纵向几何（行格栅）。 */
import { describe, expect, it } from "vitest";

import { planMidiNotePreview } from "./midiNotePreview";
import {
    MIDI_PREVIEW_LOD_BLOCKS_ENTER,
    MIDI_PREVIEW_MAX_COLUMNS,
    resolvePitchLattice,
    type PitchLattice,
    type PreviewWindow,
} from "./projection";
import { pitchValueToY } from "./previewProjection";
import type { MidiNoteOccurrence } from "../../components/layout/timeline/runtime/midiNoteGeometry";

function occurrence(
    startSec: number,
    endSec: number,
    note: number,
    overrides: Partial<MidiNoteOccurrence> = {},
): MidiNoteOccurrence {
    return {
        startSec,
        endSec,
        note,
        velocity: 100,
        channel: 0,
        muted: false,
        ...overrides,
    };
}

const RANGE = { min: 36, max: 84 };

function denseFixture(count: number, durationSec: number): MidiNoteOccurrence[] {
    return Array.from({ length: count }, (_, index) => {
        const start = (index / count) * durationSec;
        return occurrence(start, start + 0.08, 36 + (index % 48), {
            channel: index % 16,
        });
    });
}

/**
 * 覆盖 `[0, widthPx]` 的窗口：一列 = 一个物理像素（dpr = 1）。
 *
 * 【为什么测试里手写而不是调 `resolvePreviewWindow`】这里要的是"给定宽度与列数"的
 * 纯量化格，不带视口/滚动/边距那一套；窗口解析本身由 `previewWindow.test.ts` 钉。
 */
function windowOver(widthPx: number, dpr = 1): PreviewWindow {
    // 与 `resolvePreviewWindow` 的空窗口一致：宽度 0 表示"没有可见范围"。
    if (!(widthPx > 0)) {
        return { leftPx: 0, widthPx: 0, columns: 1, columnCssPx: 1, degraded: false };
    }
    const columns = Math.max(1, Math.min(MIDI_PREVIEW_MAX_COLUMNS, Math.round(widthPx * dpr)));
    return {
        leftPx: 0,
        widthPx: columns / dpr,
        columns,
        columnCssPx: 1 / dpr,
        degraded: false,
    };
}

function latticeFor(heightPx: number, pitchRange = RANGE, dpr = 1): PitchLattice {
    return resolvePitchLattice({
        axis: { mode: "normalized", pitchRange },
        heightPx,
        dpr,
    });
}

/** 归一化轴的预览（时间轴 / 卷帘预览的形态）。 */
function plan(args: {
    occurrences: readonly MidiNoteOccurrence[];
    widthPx: number;
    heightPx: number;
    pitchRange?: { min: number; max: number };
    pxPerSec: number;
}) {
    return planMidiNotePreview({
        occurrences: args.occurrences,
        window: windowOver(args.widthPx),
        lattice: latticeFor(args.heightPx, args.pitchRange ?? RANGE),
        pxPerSec: args.pxPerSec,
    });
}

describe("planMidiNotePreview", () => {
    it("稀疏音符 ⇒ blocks，纵向落在 body 内", () => {
        const preview = plan({
            occurrences: [occurrence(0, 0.5, 60), occurrence(0.6, 1, 64)],
            widthPx: 200,
            heightPx: 40,
            pxPerSec: 100,
        });
        expect(preview.mode).toBe("blocks");
        if (preview.mode !== "blocks") return;
        expect(preview.blocks).toHaveLength(2);
        for (const block of preview.blocks) {
            expect(block.topPx).toBeGreaterThanOrEqual(0);
            expect(block.topPx + block.heightPx).toBeLessThanOrEqual(40);
            expect(block.widthPx).toBeGreaterThanOrEqual(1.25);
        }
        expect(preview.blocks[0]!.topPx).toBeGreaterThan(preview.blocks[1]!.topPx);
    });

    it("1000 音符 / 1645px ⇒ grid，runs 有上限且墨量 <= 35%", () => {
        const preview = plan({
            occurrences: denseFixture(1000, 82),
            widthPx: 1645,
            heightPx: 40,
            pxPerSec: 20,
        });
        expect(preview.mode).toBe("grid");
        if (preview.mode !== "grid") return;
        expect(preview.runs.length).toBeLessThanOrEqual(1000);
        const ink = preview.runs.reduce((sum, run) => sum + run.widthPx * run.heightPx, 0);
        expect(ink / (1645 * 40)).toBeLessThanOrEqual(0.35);
        for (const run of preview.runs) {
            expect(run.heightPx).toBeLessThan(40);
        }
    });

    it("40px 宽 ⇒ profile，每列最多一条带与一条中线", () => {
        const preview = plan({
            occurrences: denseFixture(1000, 82),
            widthPx: 40,
            heightPx: 40,
            pxPerSec: 20,
        });
        expect(preview.mode).toBe("profile");
        if (preview.mode !== "profile") return;
        expect(preview.columns.length).toBeLessThanOrEqual(40);
        for (const column of preview.columns) {
            expect(column.heightPx).toBeGreaterThan(0);
            expect(column.centerPx).toBeGreaterThanOrEqual(0);
        }
    });

    it("阈值仍是每像素音符数（宽片段 blocks、窄片段降级）", () => {
        const occurrences = Array.from({ length: 100 }, (_, index) =>
            occurrence(index * 0.01, index * 0.01 + 0.005, 60),
        );
        const wide = plan({ occurrences, widthPx: 1000, heightPx: 40, pxPerSec: 1000 });
        const narrow = plan({ occurrences, widthPx: 40, heightPx: 40, pxPerSec: 40 });
        expect(wide.mode).toBe("blocks");
        expect(narrow.mode).toBe("profile");
        expect(100 / 40).toBeGreaterThan(MIDI_PREVIEW_LOD_BLOCKS_ENTER);
    });

    it("越界音符先被裁掉", () => {
        const preview = plan({
            occurrences: [occurrence(-5, 0.2, 60), occurrence(0.9, 5, 64)],
            widthPx: 100,
            heightPx: 40,
            pxPerSec: 100,
        });
        expect(preview.mode).toBe("blocks");
        if (preview.mode !== "blocks") return;
        expect(preview.blocks).toHaveLength(2);
        expect(preview.blocks[0]!.leftPx).toBeGreaterThanOrEqual(0);
        expect(preview.blocks[1]!.leftPx).toBeLessThanOrEqual(100);
    });

    it("完全在片段之外的音符被丢弃", () => {
        const preview = plan({
            occurrences: [occurrence(200, 201, 60)],
            widthPx: 100,
            heightPx: 40,
            pxPerSec: 1,
        });
        expect(preview).toEqual({ mode: "blocks", blocks: [] });
    });

    it("零宽 / 零高返回空，不产出 NaN", () => {
        expect(
            plan({ occurrences: [occurrence(0, 1, 60)], widthPx: 0, heightPx: 40, pxPerSec: 100 }),
        ).toEqual({ mode: "blocks", blocks: [] });
        expect(
            plan({ occurrences: [occurrence(0, 1, 60)], widthPx: 100, heightPx: 0, pxPerSec: 100 }),
        ).toEqual({ mode: "blocks", blocks: [] });
    });

    it("同一输入两次逐字段相等", () => {
        const args = {
            occurrences: denseFixture(200, 10),
            widthPx: 600,
            heightPx: 60,
            pxPerSec: 60,
        } as const;
        expect(plan(args)).toEqual(plan(args));
    });

    /*
     * ★ I44 / I45：**一列 = 一个物理像素**，量化与片段宽度无关。
     *
     * 旧实现的列数 = `min(4096, ceil(widthPx))`，而 `widthPx` 是整条片段的宽度 ——
     * 于是"一列多宽"随片段长度变化，长片段在缩小后整块内容往左偏。
     */
    it("★ 列数由窗口给出：同一段内容在更宽的窗口里只是**更细**，不是更偏", () => {
        // 1 枚/像素以上 ⇒ 两个窗口都落在 grid 档（密度阈值与窗口宽度无关）。
        const occurrences = denseFixture(3000, 6);
        const narrow = plan({ occurrences, widthPx: 300, heightPx: 60, pxPerSec: 50 });
        const wide = plan({ occurrences, widthPx: 3000, heightPx: 60, pxPerSec: 500 });
        expect(narrow.mode).toBe("grid");
        expect(wide.mode).toBe("grid");
        if (narrow.mode !== "grid" || wide.mode !== "grid") return;
        expect(narrow.columns).toBe(300);
        expect(wide.columns).toBe(3000);
        // 每条 run 的左缘都落在自己的列格上（整数倍列宽）。
        for (const run of wide.runs) {
            const columns = Math.round(run.leftPx / 1);
            expect(Math.abs(run.leftPx - columns)).toBeLessThan(1e-9);
        }
    });

    it("★ 分桶对称：run 左缘与音符真实左缘的差 ≤ 半列", () => {
        const occurrences = [occurrence(0.51, 0.6, 60), occurrence(0.73, 0.8, 62)];
        const preview = plan({ occurrences, widthPx: 100, heightPx: 60, pxPerSec: 100 });
        if (preview.mode === "blocks") return;
        expect(preview.mode).toBe("grid");
        if (preview.mode !== "grid") return;
        const expected = [51, 73];
        for (const run of preview.runs) {
            const truth = expected.some((px) => Math.abs(run.leftPx - px) <= 0.5);
            expect(truth, `run.leftPx=${run.leftPx} 不在任何音符的 ±半列内`).toBe(true);
        }
    });
});

describe("planMidiNotePreview · 行格栅（v3）", () => {
    it("块高由**行高**决定，不由画布高度决定", () => {
        const thin = resolvePitchLattice({
            axis: { mode: "absolute", valueCenter: 65, valueSpan: 10 },
            heightPx: 20,
            dpr: 1,
        });
        const thick = resolvePitchLattice({
            axis: { mode: "absolute", valueCenter: 65, valueSpan: 10 },
            heightPx: 200,
            dpr: 1,
        });
        expect(thin.rowHeightPx).toBeCloseTo(2, 6);
        expect(thick.rowHeightPx).toBeCloseTo(20, 6);
        expect(thin.blockHeightPx).toBeGreaterThanOrEqual(1.8);
        expect(thin.blockHeightPx).toBeLessThanOrEqual(2.2);
        expect(thick.blockHeightPx).toBeGreaterThanOrEqual(18);
        expect(thick.blockHeightPx).toBeLessThanOrEqual(19);
    });

    it("块心与行心同一函数（绝对模式，误差 ≤ 半个物理像素）", () => {
        const lattice = resolvePitchLattice({
            axis: { mode: "absolute", valueCenter: 60, valueSpan: 24 },
            heightPx: 300,
            dpr: 1,
        });
        for (const pitch of [48, 55, 60, 72]) {
            const expected = pitchValueToY(pitch + 0.5, 60, 24, 300);
            expect(Math.abs(lattice.centerPx(pitch) - expected)).toBeLessThanOrEqual(0.5 + 1e-9);
            // 块以行心为中心：上缘到行心的距离 = 半个块高（± 半个物理像素的取整）。
            expect(
                Math.abs(
                    lattice.centerPx(pitch) - lattice.topPx(pitch) - lattice.blockHeightPx / 2,
                ),
            ).toBeLessThanOrEqual(0.5 + 1e-9);
        }
    });

    it("grid 的行 = 半音，且每条 run 都坐在行上缘", () => {
        const preview = plan({
            occurrences: denseFixture(1000, 82),
            widthPx: 1645,
            heightPx: 40,
            pxPerSec: 20,
        });
        expect(preview.mode).toBe("grid");
        if (preview.mode !== "grid") return;
        expect(preview.rows).toBe(49);
        const lattice = latticeFor(40, { min: 36, max: 84 });
        const tops = new Set<number>();
        for (let pitch = lattice.firstPitch; pitch <= lattice.lastPitch; pitch += 1) {
            tops.add(Math.round(lattice.topPx(pitch) * 1e6) / 1e6);
        }
        for (const run of preview.runs) {
            expect(tops.has(Math.round(run.topPx * 1e6) / 1e6)).toBe(true);
        }
    });

    it("同一内容在 3 档缩放下**纵向纹理相同**（只改横向分辨率）", () => {
        const notes = Array.from({ length: 8 }, (_, index) =>
            occurrence(index * 0.5, index * 0.5 + 0.4, 60 + index),
        );
        const build = (pxPerSec: number, widthPx: number) =>
            plan({
                occurrences: notes,
                widthPx,
                heightPx: 120,
                pitchRange: { min: 56, max: 72 },
                pxPerSec,
            });
        const a = build(20, 160);
        const b = build(80, 640);
        const c = build(320, 2560);
        for (const preview of [a, b, c]) expect(preview.mode).toBe("blocks");
        if (a.mode !== "blocks" || b.mode !== "blocks" || c.mode !== "blocks") return;
        expect(a.blocks.map((x) => [x.topPx, x.heightPx])).toEqual(
            b.blocks.map((x) => [x.topPx, x.heightPx]),
        );
        expect(b.blocks.map((x) => [x.topPx, x.heightPx])).toEqual(
            c.blocks.map((x) => [x.topPx, x.heightPx]),
        );
    });

    it("profile 的带宽不小于一行（高音不会被吞掉）", () => {
        const preview = plan({
            occurrences: denseFixture(1000, 82),
            widthPx: 40,
            heightPx: 40,
            pitchRange: { min: 36, max: 84 },
            pxPerSec: 20,
        });
        expect(preview.mode).toBe("profile");
        if (preview.mode !== "profile") return;
        const lattice = latticeFor(40, { min: 36, max: 84 });
        for (const column of preview.columns) {
            expect(column.heightPx).toBeGreaterThanOrEqual(lattice.rowHeightPx - 1e-6);
        }
    });
});

/*
 * ── I-P5：块高由**行高**决定，且一枚音符永远是一条细带 ──────────────────────
 *
 * 报告 3 的可见症状是"细线变成厚块"：同一条片段在操作前后块高从 ~4px 跳到 28px。
 * 成因是音域从 ~82 个半音塌成 2 个 —— 行高随之从 ~1px 涨到 ~35px，块高撞上绝对
 * 上限 28px。这条矩阵把"跨度 → 块高"钉死，其中 1 / 2 个半音的退化输入必须与
 * 12 个半音**逐值相同**（最小跨度规则），而真实宽音域按真实范围收窄。
 */
describe("pitchLattice · 音域跨度 → 块高（I-P5）", () => {
    const HEIGHT = 60;
    const blockHeightFor = (span: number): number =>
        resolvePitchLattice({
            axis: { mode: "normalized", pitchRange: { min: 60, max: 60 + span } },
            heightPx: HEIGHT,
            dpr: 1,
        }).blockHeightPx;

    it("1 / 2 个半音被撑到 12：三者块高逐值相同", () => {
        expect(blockHeightFor(1)).toBe(blockHeightFor(12));
        expect(blockHeightFor(2)).toBe(blockHeightFor(12));
    });

    it("12 个半音 ≈ body/12：一条细带，不是厚块", () => {
        const height = blockHeightFor(12);
        expect(height).toBeGreaterThanOrEqual(3);
        expect(height).toBeLessThan(5);
    });

    it("真实宽音域按真实范围（不放大）", () => {
        expect(blockHeightFor(48)).toBeLessThan(blockHeightFor(12));
        expect(blockHeightFor(128)).toBeLessThanOrEqual(blockHeightFor(48));
    });

    it("任何跨度下都不超过 body 的 34%", () => {
        for (const span of [1, 2, 12, 48, 128]) {
            expect(blockHeightFor(span)).toBeLessThanOrEqual(HEIGHT * 0.34 + 1e-9);
        }
    });

    it("最小跨度撑开时以原中心为中心（内容落在 body 中央附近）", () => {
        const lattice = resolvePitchLattice({
            axis: { mode: "normalized", pitchRange: { min: 60, max: 61 } },
            heightPx: 100,
            dpr: 1,
        });
        // 撑开后的范围是 55..67；行心 60 落在 body 中央附近（不是贴着底边）。
        expect(Math.abs(lattice.centerPx(60) - 50)).toBeLessThan(8);
    });

    it("绝对模式（参数编辑器）不被最小跨度改写：用户缩放是用户的", () => {
        const lattice = resolvePitchLattice({
            axis: { mode: "absolute", valueCenter: 61, valueSpan: 2 },
            heightPx: 100,
            dpr: 1,
        });
        // 2 个半音铺满 100px ⇒ 行高 50px，而不是被撑到 12 个半音。
        expect(lattice.rowHeightPx).toBeCloseTo(50, 6);
    });
});
