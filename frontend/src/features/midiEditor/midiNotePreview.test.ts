/** 预览 LOD：blocks / grid / profile 与几何边界。 */
import { describe, expect, it } from "vitest";

import {
    MIDI_NOTE_PREVIEW_BLOCKS_MAX_NOTES_PER_PX,
    pitchRows,
    planMidiNotePreview,
} from "./midiNotePreview";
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

describe("planMidiNotePreview", () => {
    it("稀疏音符 ⇒ blocks，纵向落在 body 内", () => {
        const preview = planMidiNotePreview({
            occurrences: [occurrence(0, 0.5, 60), occurrence(0.6, 1, 64)],
            widthPx: 200,
            heightPx: 40,
            pitchRange: RANGE,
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
        const preview = planMidiNotePreview({
            occurrences: denseFixture(1000, 82),
            widthPx: 1645,
            heightPx: 40,
            pitchRange: RANGE,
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
        const preview = planMidiNotePreview({
            occurrences: denseFixture(1000, 82),
            widthPx: 40,
            heightPx: 40,
            pitchRange: RANGE,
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
        const wide = planMidiNotePreview({
            occurrences,
            widthPx: 1000,
            heightPx: 40,
            pitchRange: RANGE,
            pxPerSec: 1000,
        });
        const narrow = planMidiNotePreview({
            occurrences,
            widthPx: 40,
            heightPx: 40,
            pitchRange: RANGE,
            pxPerSec: 40,
        });
        expect(wide.mode).toBe("blocks");
        expect(narrow.mode).toBe("profile");
        expect(100 / 40).toBeGreaterThan(MIDI_NOTE_PREVIEW_BLOCKS_MAX_NOTES_PER_PX);
    });

    it("越界音符先被裁掉", () => {
        const preview = planMidiNotePreview({
            occurrences: [occurrence(-5, 0.2, 60), occurrence(0.9, 5, 64)],
            widthPx: 100,
            heightPx: 40,
            pitchRange: RANGE,
            pxPerSec: 100,
        });
        expect(preview.mode).toBe("blocks");
        if (preview.mode !== "blocks") return;
        expect(preview.blocks).toHaveLength(2);
        expect(preview.blocks[0]!.leftPx).toBeGreaterThanOrEqual(0);
        expect(preview.blocks[1]!.leftPx).toBeLessThanOrEqual(100);
    });

    it("完全在片段之外的音符被丢弃", () => {
        const preview = planMidiNotePreview({
            occurrences: [occurrence(200, 201, 60)],
            widthPx: 100,
            heightPx: 40,
            pitchRange: RANGE,
            pxPerSec: 1,
        });
        expect(preview).toEqual({ mode: "blocks", blocks: [] });
    });

    it("零宽 / 零高返回空，不产出 NaN", () => {
        expect(
            planMidiNotePreview({
                occurrences: [occurrence(0, 1, 60)],
                widthPx: 0,
                heightPx: 40,
                pitchRange: RANGE,
                pxPerSec: 100,
            }),
        ).toEqual({ mode: "blocks", blocks: [] });
    });

    it("同一输入两次逐字段相等", () => {
        const args = {
            occurrences: denseFixture(200, 10),
            widthPx: 600,
            heightPx: 60,
            pitchRange: RANGE,
            pxPerSec: 60,
        } as const;
        expect(planMidiNotePreview(args)).toEqual(planMidiNotePreview(args));
    });
});

describe("planMidiNotePreview · 行高几何（v2）", () => {
    const rowsOf = (heightPx: number, pitchRange: { min: number; max: number }) =>
        pitchRows({ heightPx, pitchRange, rowHeightPx: 1 });

    it("块高由**行高**决定，不由画布高度决定", () => {
        // 绝对模式：height / span = 行高。
        expect(rowsOf(20, { min: 60, max: 70 }).rowHeightPx).toBeCloseTo(2, 6);
        expect(rowsOf(200, { min: 60, max: 70 }).rowHeightPx).toBeCloseTo(20, 6);
        const thin = rowsOf(20, { min: 60, max: 70 }).blockHeightPx;
        const thick = rowsOf(200, { min: 60, max: 70 }).blockHeightPx;
        expect(thin).toBeGreaterThanOrEqual(1.8);
        expect(thin).toBeLessThanOrEqual(2.2);
        expect(thick).toBeGreaterThanOrEqual(18);
        expect(thick).toBeLessThanOrEqual(19);
    });

    it("块心与行心同一函数（绝对模式）", () => {
        const rows = rowsOf(300, { min: 48, max: 72 });
        for (const pitch of [48, 55, 60, 72]) {
            expect(rows.centerOf(pitch)).toBeCloseTo(pitchValueToY(pitch + 0.5, 60, 24, 300), 6);
            // 行体上缘 = 行心 - 半个行高（行心在 pitch+0.5，上缘在 pitch+1）。
            expect(rows.topOf(pitch)).toBeCloseTo(rows.centerOf(pitch) - rows.rowHeightPx / 2, 6);
        }
    });

    it("grid 的行 = 半音（行数 = 音域内整数半音数）", () => {
        const preview = planMidiNotePreview({
            occurrences: denseFixture(1000, 82),
            widthPx: 1645,
            heightPx: 40,
            pitchRange: { min: 36, max: 84 },
            pxPerSec: 20,
        });
        expect(preview.mode).toBe("grid");
        if (preview.mode !== "grid") return;
        expect(preview.rows).toBe(49);
        // 相邻半音行之间没有缝、也不重叠。
        const rows = pitchRows({ heightPx: 40, pitchRange: { min: 36, max: 84 } });
        const tops = preview.runs
            .filter((run) => run.leftPx === 0)
            .map((run) => run.topPx)
            .sort((a, b) => a - b);
        for (let index = 1; index < tops.length; index += 1) {
            const gap = tops[index]! - tops[index - 1]!;
            expect(Math.abs(gap - rows.rowHeightPx)).toBeLessThan(0.51);
        }
    });

    it("同一内容在 3 档缩放下**纵向纹理相同**（只改横向分辨率）", () => {
        const notes = Array.from({ length: 8 }, (_, index) =>
            occurrence(index * 0.5, index * 0.5 + 0.4, 60 + index),
        );
        const build = (pxPerSec: number, widthPx: number) =>
            planMidiNotePreview({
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
        const preview = planMidiNotePreview({
            occurrences: denseFixture(1000, 82),
            widthPx: 40,
            heightPx: 40,
            pitchRange: { min: 36, max: 84 },
            pxPerSec: 20,
        });
        expect(preview.mode).toBe("profile");
        if (preview.mode !== "profile") return;
        const rows = pitchRows({ heightPx: 40, pitchRange: { min: 36, max: 84 } });
        for (const column of preview.columns) {
            expect(column.heightPx).toBeGreaterThanOrEqual(rows.rowHeightPx - 1e-6);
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
describe("pitchRows · 音域跨度 → 块高（I-P5）", () => {
    const HEIGHT = 60;
    const blockHeightFor = (span: number): number =>
        pitchRows({ heightPx: HEIGHT, pitchRange: { min: 60, max: 60 + span } }).blockHeightPx;

    it("1 / 2 个半音被撑到 12：三者块高逐值相同", () => {
        expect(blockHeightFor(1)).toBeCloseTo(blockHeightFor(12), 6);
        expect(blockHeightFor(2)).toBeCloseTo(blockHeightFor(12), 6);
    });

    it("12 个半音 ≈ body/12：一条细带，不是厚块", () => {
        const height = blockHeightFor(12);
        expect(height).toBeGreaterThan(3);
        expect(height).toBeLessThan(5);
    });

    it("真实宽音域按真实范围（不放大）", () => {
        expect(blockHeightFor(48)).toBeLessThan(blockHeightFor(12));
        expect(blockHeightFor(128)).toBeLessThanOrEqual(blockHeightFor(48) + 1e-9);
    });

    it("任何跨度下都不超过 body 的 34%", () => {
        for (const span of [1, 2, 12, 48, 128]) {
            expect(blockHeightFor(span)).toBeLessThanOrEqual(HEIGHT * 0.34 + 1e-9);
        }
    });

    it("最小跨度撑开时以原中心为中心（内容落在 body 中央附近）", () => {
        const rows = pitchRows({ heightPx: 100, pitchRange: { min: 60, max: 61 } });
        // 撑开后的范围是 55..67；行心 60 落在 body 中央附近（不是贴着底边）。
        expect(Math.abs(rows.centerOf(60) - 50)).toBeLessThan(8);
    });

    it("绝对模式（参数编辑器）不被最小跨度改写：用户缩放是用户的", () => {
        const rows = pitchRows({
            heightPx: 100,
            pitchRange: { min: 60, max: 62 },
            rowHeightPx: 50,
        });
        // 2 个半音铺满 100px ⇒ 行高 50px，而不是被撑到 12 个半音。
        expect(rows.rowHeightPx).toBeCloseTo(50, 6);
    });
});
