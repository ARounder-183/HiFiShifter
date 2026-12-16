/**
 * 静态门禁 **G-ONE-DROP-OWNER**：一次拖放只有一个接收者，且由位置决定（I26）。
 *
 * 【为什么是静态门禁而不是 DOM 测试】"哪个面板接住这次拖放"取决于三个真实矩形与
 * 两条异步事件通道（Tauri 原生 / HTML5）。在 jsdom 里伪造它们只能验证伪造本身；
 * 而真正会退化的东西是**形状**：某个通道又自己写了一遍矩形包含判断。
 */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

// vitest 的 cwd 是 `frontend/`；这里不用 `process.cwd()` —— `src/` 下的测试不依赖
// Node 全局类型（与 `midiEditorChrome.test.ts` 同一口径）。
const FRONTEND_SRC = join("src");

function source(relative: string): string {
    return readFileSync(join(FRONTEND_SRC, relative), "utf8");
}

/** 剥掉注释：头注里**解释**了旧写法，断言只能看代码。 */
function code(relative: string): string {
    return source(relative)
        .replace(/\/\*[\s\S]*?\*\//g, "")
        .replace(/\/\/.*$/gm, "");
}

describe("G-ONE-DROP-OWNER", () => {
    it("判据只有一份实现", () => {
        const region = code("features/timeline/dropRegion.ts");
        const symbols = [
            "export function resolveDropRegion(",
            "export function resolveDropTarget(",
            "export function dropRectContains(",
        ];
        for (const symbol of symbols) {
            expect(region, "dropRegion 少了 " + symbol).toContain(symbol);
        }
    });

    it("三条通道都问同一个判据", () => {
        const channels = [
            "components/layout/timeline/hooks/useTimelineDragDrop.ts",
            "components/layout/timeline/hooks/useTimelineFileDrop.ts",
            "components/layout/pianoRoll/panel/useMidiImport.ts",
        ];
        for (const file of channels) {
            expect(existsSync(join(FRONTEND_SRC, file)), file + " 不存在").toBe(true);
            expect(code(file), file + " 没有走共享判据").toContain("resolveDropRegion(");
        }
    });

    it("没有人再自己写一遍矩形包含判断", () => {
        /*
         * 旧写法是逐字段比较：`detail.clientX >= bounds.left && ...`。它"看起来对"，
         * 但每个通道各有一份，于是轨道头没有接收者、参数编辑器与时间轴同时认领。
         */
        const channels = [
            "components/layout/timeline/hooks/useTimelineDragDrop.ts",
            "components/layout/timeline/hooks/useTimelineFileDrop.ts",
        ];
        for (const file of channels) {
            expect(code(file), file + " 又自己写了矩形包含判断").not.toMatch(
                /clientX\s*[<>]=\s*bounds\.left/,
            );
        }
        expect(
            code("components/layout/pianoRoll/panel/useMidiImport.ts"),
            "参数编辑器又自己写了矩形包含判断",
        ).not.toContain("isPointOverParamEditor");
    });

    it("HTML5 通道挂在面板根：轨道头也是接收者", () => {
        const panel = code("components/layout/TimelinePanel.tsx");
        expect(panel).toContain("onDragOver={handleTimelineDragOver}");
        expect(panel).toContain("onDrop={handleTimelineDrop}");
        /*
         * 落点几何必须来自视口与轨道头两个矩形，不能来自事件目标：面板根的左缘是
         * 轨道头左缘，用它算 x 会让落点整体偏移一个轨道头宽度。
         */
        const drop = code("components/layout/timeline/hooks/useTimelineFileDrop.ts");
        expect(drop).toContain("viewRect()");
        expect(drop).toContain("headerRect()");
        expect(drop).not.toContain("currentTarget");
    });
});
describe("G-DROP-PLAYHEAD-LIVE", () => {
    /*
     * 轨道头的落点是"播放头"，而播放头在播放时 30 Hz 变化。面板的会话选集刻意
     * **忽略**它（`TIMELINE_VOLATILE_SESSION_KEYS`）—— 于是"渲染期捕获成一个
     * prop"会让这个值冻结在上一次因为别的字段变化而重渲染的那一刻：播放中拖一个
     * .mid 到轨道头，落点成了几秒前的位置。
     *
     * 判据：这条通道拿到的必须是一个**读的时候才取值**的 getter。
     */
    it("HTML5 通道的播放头是 getter，不是渲染期快照", () => {
        const drop = code("components/layout/timeline/hooks/useTimelineFileDrop.ts");
        expect(drop).toContain("playheadSec: () => number;");
        expect(drop).toContain("playheadSec: playheadSec(),");
        expect(drop).toContain("target?.startSec ?? playheadSec()");
        const panel = code("components/layout/TimelinePanel.tsx");
        expect(panel).toContain("playheadSec: () => sessionRef.current.playheadSec ?? 0,");
    });

    it("原生通道读的是同一份实时会话（不是渲染期值）", () => {
        const native = code("components/layout/timeline/hooks/useTimelineDragDrop.ts");
        expect(native).toContain("playheadSec: sessionRef.current.playheadSec");
    });
});
describe("G-NO-HARDCODED-DROP-LENGTH", () => {
    /*
     * 伪影宽度曾经对 MIDI 是一个字面量 `2`。它看起来"只是个预览"，实际后果是：
     * 拖入一段 8 秒的素材，用户看到一个两秒宽的方块，松手之后它突然变成八秒。
     * 拖放预览的全部意义就是"先看看它落在哪、有多长"。
     */
    it("三条拖放通道里没有写死的秒数", () => {
        const files = [
            "components/layout/timeline/hooks/useTimelineDragDrop.ts",
            "components/layout/timeline/hooks/useTimelineFileDrop.ts",
            "components/layout/fileBrowserPanel/useFileBrowserDrag.ts",
        ];
        for (const file of files) {
            const text = code(file);
            expect(text, file + " 又把伪影宽度写死了").not.toMatch(/durationSec:\s*2\b/);
            /*
             * 三个通道的用法不同：两个拖放通道读"已经探到的值"并触发探测，
             * 文件浏览器面板直接 await 探针。共同点是**都只从这一层拿宽度**。
             */
            const usesSharedProbe = [
                "probeDropPreviewDuration(",
                "readDropPreviewDuration(",
                "ensureDropPreviewDuration(",
            ].some((symbol) => text.includes(symbol));
            expect(usesSharedProbe, file + " 没有走共享探针").toBe(true);
        }
    });

    it("探测层有回落值，且音频与 MIDI 各走一条", () => {
        const probe = code("features/timeline/dropPreviewDuration.ts");
        expect(probe).toContain("MIDI_DROP_PREVIEW_FALLBACK_SEC");
        expect(probe).toContain("readMidiFileSummary");
        expect(probe).toContain("getAudioFileInfo");
    });
});
