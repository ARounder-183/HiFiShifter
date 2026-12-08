/**
 * ★ 监控边界：试听掩码**只**能影响编辑器音符画布与试听发声。
 *
 * 这是一个"不会报错的错误"：把 `preview.channels` 传进时间轴预览或音高参考曲线，
 * 代码照样跑、画面照样动 —— 但那意味着保存的工程在不同监听状态下显示不同内容，
 * 导出结果也会随 UI 的 solo 变化。只能靠源码门禁守住。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

const ROOT = "src";

function read(relativePath: string): string {
    return readFileSync(join(ROOT, relativePath), "utf8");
}

/** 这些表面是**内容视图**，绝不能读监听状态。 */
const CONTENT_SURFACES = [
    "components/layout/timeline/runtime/timelineCanvasRenderer.ts",
    "features/midiEditor/pitchCurve.ts",
    "features/midiEditor/midiCurveDomain.ts",
    "features/midiEditor/pitchLinePath.ts",
    "components/layout/pianoRoll/MidiNotePreviewCanvas.tsx",
    "components/layout/pianoRoll/clipPitchOverlay.ts",
];

describe("监控边界", () => {
    for (const surface of CONTENT_SURFACES) {
        it(`${surface} 不读试听掩码`, () => {
            const source = read(surface);
            expect(source).not.toContain("preview.channels");
            expect(source).not.toContain("preview?.channels");
            expect(source).not.toContain("MidiPreviewSettings");
        });
    }

    it("只有画布 / 试听控制器 / 设置对话框 / 工具条可以读掩码", () => {
        const allowed = [
            // 画布的数据袋子（掩码 → 画布的注入点；卷帘的 DOM 结构不再读掩码）。
            "components/layout/midiEditor/useMidiNotesCanvasData.ts",
            "components/layout/midiEditor/MidiEditorToolbar.tsx",
            // 试听参数并进设置对话框的「试听」节（一个子系统一个表面）。
            "components/layout/midiEditor/MidiSettingsDialog.tsx",
            "features/midiEditor/audition.ts",
        ];
        for (const file of allowed) {
            expect(read(file)).toMatch(/channels/);
        }
    });

    it("试听是监控：只读 take 上点击音符也要发声", () => {
        /*
         * 旧实现把 `startAudition` 放在 `if (!canWrite) return;` **之后**：只读 take
         * （非活动 take、只读宿主）上点音符完全不响，用户以为音频引擎坏了。
         * 试听是监控，不受写权限约束（I1）。
         */
        const handlers = read("components/layout/midiEditor/useMidiEditorCanvasHandlers.ts");
        /*
         * 【为什么从命中标记往后数】同一个文件里还有别处的 `if (!canWrite) return;`
         * （框选 / 绘制）。要钉的是"命中音符那一段里，试听在守卫**之前**"。
         */
        const markerAt = handlers.indexOf("const auditioned = base[hit.index];");
        expect(markerAt, "找不到点击试听").toBeGreaterThan(-1);
        const auditionAt = handlers.indexOf("startAudition(auditioned.note", markerAt);
        const guardAt = handlers.indexOf("if (!canWrite) return;", markerAt);
        expect(auditionAt, "命中音符后必须试听").toBeGreaterThan(markerAt);
        expect(guardAt, "只读守卫必须仍在（只是移到试听之后）").toBeGreaterThan(markerAt);
        expect(auditionAt, "试听必须在只读守卫之前").toBeLessThan(guardAt);
    });

    it("控制器行栈不读试听掩码（它画的是内容，不是监听）", () => {
        // 行栈是本轮新增的表面：控制器曲线属于内容，任何监听状态都不得影响它。
        for (const name of ["MidiLaneStack.tsx", "MidiLaneLabel.tsx"]) {
            const lane = read("components/layout/midiEditor/" + name);
            expect(lane, name).not.toContain("preview");
        }
    });

    it("时间轴预览不按试听状态改色（只见内容）", () => {
        const renderer = read("components/layout/timeline/runtime/timelineCanvasRenderer.ts");
        expect(renderer).not.toContain("audible");
        expect(renderer).not.toContain("isChannelAudible");
    });
});
