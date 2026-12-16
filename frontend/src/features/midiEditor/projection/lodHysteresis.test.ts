/**
 * ★ LOD 的迟滞与手势冻结（I46）。
 *
 * 【要钉死什么】旧实现是单阈值链（`notesPerPx <= 0.5` → blocks，`columns < 48` →
 * profile）。三种模式的**厚度规则完全不同**，而"每像素多少枚音符"在 Slip 拖动期间
 * 逐帧变化 —— 于是一条片段会在"细横条"与"厚色带"之间反复切换。
 */
import { describe, expect, it } from "vitest";

import {
    MIDI_PREVIEW_LOD_BLOCKS_ENTER,
    MIDI_PREVIEW_LOD_BLOCKS_EXIT,
    MIDI_PREVIEW_LOD_PROFILE_ENTER_COLUMNS,
    MIDI_PREVIEW_LOD_PROFILE_EXIT_COLUMNS,
    resolvePreviewLod,
    type PreviewLodMode,
} from "./lodHysteresis";

function lod(notesPerPx: number, columns: number, previous: PreviewLodMode | null = null) {
    return resolvePreviewLod({ notesPerPx, columns, previous, frozen: false });
}

describe("没有历史时按阈值直判", () => {
    it("稀疏 ⇒ blocks；密集且够宽 ⇒ grid；密集但很窄 ⇒ profile", () => {
        expect(lod(0.1, 1000)).toBe("blocks");
        expect(lod(0.9, 1000)).toBe("grid");
        expect(lod(0.9, 40)).toBe("profile");
        // 恰好落在阈值上不算"超过"。
        expect(lod(MIDI_PREVIEW_LOD_BLOCKS_ENTER, 1000)).toBe("blocks");
        expect(lod(0.9, MIDI_PREVIEW_LOD_PROFILE_ENTER_COLUMNS)).toBe("grid");
    });
});

describe("迟滞带内不翻转", () => {
    it("blocks → grid 需要超过**高**阈值；grid → blocks 需要低于**低**阈值", () => {
        const mid = (MIDI_PREVIEW_LOD_BLOCKS_ENTER + MIDI_PREVIEW_LOD_BLOCKS_EXIT) / 2;
        expect(lod(mid, 1000, "blocks")).toBe("blocks");
        expect(lod(mid, 1000, "grid")).toBe("grid");
        expect(lod(MIDI_PREVIEW_LOD_BLOCKS_ENTER + 1e-6, 1000, "blocks")).toBe("grid");
        expect(lod(MIDI_PREVIEW_LOD_BLOCKS_EXIT - 1e-6, 1000, "grid")).toBe("blocks");
    });

    it("grid ↔ profile 同样有两条阈值", () => {
        const mid =
            (MIDI_PREVIEW_LOD_PROFILE_ENTER_COLUMNS + MIDI_PREVIEW_LOD_PROFILE_EXIT_COLUMNS) / 2;
        expect(lod(0.9, mid, "grid")).toBe("grid");
        expect(lod(0.9, mid, "profile")).toBe("profile");
        expect(lod(0.9, MIDI_PREVIEW_LOD_PROFILE_ENTER_COLUMNS - 1, "grid")).toBe("profile");
        expect(lod(0.9, MIDI_PREVIEW_LOD_PROFILE_EXIT_COLUMNS, "profile")).toBe("grid");
    });

    it("★ 抖动输入（阈值带内来回）永远不翻转", () => {
        const low = MIDI_PREVIEW_LOD_BLOCKS_EXIT + 0.01;
        const high = MIDI_PREVIEW_LOD_BLOCKS_ENTER - 0.01;
        let mode: PreviewLodMode | null = "blocks";
        for (let index = 0; index < 200; index += 1) {
            mode = lod(index % 2 === 0 ? low : high, 1000, mode);
            expect(mode).toBe("blocks");
        }
    });
});

describe("手势冻结", () => {
    it("frozen 时恒等返回上一次的形态（哪怕阈值早已越过）", () => {
        for (const previous of ["blocks", "grid", "profile"] as const) {
            expect(
                resolvePreviewLod({
                    notesPerPx: 100,
                    columns: 1,
                    previous,
                    frozen: true,
                }),
            ).toBe(previous);
        }
    });

    it("没有历史时 frozen 没有可冻结的东西：按阈值直判", () => {
        expect(
            resolvePreviewLod({ notesPerPx: 0.1, columns: 1000, previous: null, frozen: true }),
        ).toBe("blocks");
    });
});

describe("退化输入不产出 NaN / 崩溃", () => {
    it("非法密度与列数都退回 blocks", () => {
        // 非有限密度按 0 处理（安全侧：逐枚画，绝不可能挂死）。
        expect(lod(Number.NaN, 1000)).toBe("blocks");
        expect(lod(Number.POSITIVE_INFINITY, 1000)).toBe("blocks");
        // 非法列数按 1 处理 ⇒ 窄到只能画轮廓。
        expect(lod(0.9, Number.NaN)).toBe("profile");
    });
});
