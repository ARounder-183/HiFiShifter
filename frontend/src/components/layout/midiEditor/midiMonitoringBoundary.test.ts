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
    "components/layout/timeline/runtime/midiPitchCurve.ts",
    "components/layout/pianoRoll/MidiNoteOverlay.tsx",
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
            "components/layout/midiEditor/MidiEditorArea.tsx",
            "components/layout/midiEditor/MidiEditorToolbar.tsx",
            "components/layout/midiEditor/MidiPreviewSettingsDialog.tsx",
            "features/midiEditor/audition.ts",
        ];
        for (const file of allowed) {
            expect(read(file)).toMatch(/channels/);
        }
    });

    it("时间轴预览不按试听状态改色（只见内容）", () => {
        const renderer = read("components/layout/timeline/runtime/timelineCanvasRenderer.ts");
        expect(renderer).not.toContain("audible");
        expect(renderer).not.toContain("isChannelAudible");
    });
});
