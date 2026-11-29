/**
 * ★ 门禁：MIDI 编辑器与参数编辑器**共用同一套 chrome 度量**。
 *
 * ## 防的是什么
 *
 * 设计文档 §2.2 把"与参数编辑器同构"写成了一条可判定的度量契约：
 * 工具条 26px、标尺 `RULER_BASE_HEIGHT_PX`、底部自绘滚动条
 * `PARAM_EDITOR_BOTTOM_BAR_PX`、左列 `AXIS_W`。四项里任何一项被**重新发明**
 * （再写一个 26、再写一个 48、再写一个 56），两个面板并排时就会差 1–2px。
 *
 * 这种错位的特点是：**截图里看得见，代码里看不见**。旧 MIDI 编辑器正是这样
 * 长出自己的第二套度量的 —— 它有自己的画布高度算式（`size.h - 72`）、自己的
 * 网格、自己的行高，于是"看得见的位置"和"点得到的位置"分了家。
 *
 * ## 这条门禁检查什么
 *
 * 不检查像素，检查**有没有第二个真值**：
 *
 * 1. 卷帘的四个度量必须从共享模块**引用**，不得写字面量；
 * 2. 工具条必须走 `AppToolbar height="compact"`（与 `PanelToolbar` 同一个原语）；
 * 3. 预算表本身（26 + 48 + 8 = 82）必须仍是文档写下的那四个数。
 *
 * 第 3 条是有意为之的"绊脚石"：改这四个数不是错，但改完必须同时改设计文档
 * §3.2 的高度预算与本章的注释 —— 否则下一个人读到的预算就是假的。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { AXIS_W, PARAM_EDITOR_BOTTOM_BAR_PX } from "../pianoRoll/constants";

// vitest 的 cwd 是 `frontend/`（与 `gestureFocusGuard.adoption.test.ts` 同一口径）；
// 这里不用 `process.cwd()` —— `src/` 下的测试不依赖 Node 全局类型。
const ROOT = join("src");
const MIDI_DIR = join(ROOT, "components", "layout", "midiEditor");

function source(relPath: string): string {
    return readFileSync(join(ROOT, relPath), "utf8");
}

function midiSource(name: string): string {
    return readFileSync(join(MIDI_DIR, name), "utf8");
}

describe("MIDI 编辑器与参数编辑器的 chrome 同源", () => {
    it("★ 卷帘的四个度量都来自共享模块", () => {
        const area = midiSource("MidiEditorArea.tsx");
        // 左列宽与底部滚动条：与参数编辑器同一个常量文件。
        expect(area).toContain("AXIS_W");
        expect(area).toContain("PARAM_EDITOR_BOTTOM_BAR_PX");
        expect(area).toContain('from "../pianoRoll/constants"');
        // 标尺高度：与参数编辑器、时间轴同一个函数（Tempo 行可见时会变高）。
        expect(area).toContain("timeRulerHeightPx");
        expect(area).toContain('from "../timeline/rulerHeight"');
        // 琴键列：同一个 AXIS_W，因此两个面板左缘对齐时内容区起点重合。
        expect(midiSource("MidiEditorKeys.tsx")).toContain('from "../pianoRoll/constants"');
    });

    it("★ 工具条走的是 AppToolbar 的 compact 档，不是自写高度", () => {
        const toolbar = midiSource("MidiEditorToolbar.tsx");
        expect(toolbar).toContain("<AppToolbar");
        expect(toolbar).toContain('height="compact"');
        // 自写高度是最容易悄悄跑偏的一步：一旦出现就是第二套度量。
        expect(toolbar).not.toMatch(/height:\s*\d/);
        expect(toolbar).not.toMatch(/height:\s*"\d+px"/);
    });

    it("★ chrome 文件里没有新的像素字面量（26 / 48 / 56）", () => {
        // 只查 CSS 属性形状的字面量：SVG 路径数据与 MIDI 音高数字不算。
        const cssLiteral = /(?:height|width|minHeight|maxHeight|minWidth|maxWidth):\s*\d/;
        for (const name of [
            "MidiEditorToolbar.tsx",
            "MidiEditorArea.tsx",
            "MidiEditorKeys.tsx",
            "MidiEditorPanel.tsx",
        ]) {
            const text = midiSource(name);
            const offenders = text
                .split("\n")
                .map((line, index) => ({ line, number: index + 1 }))
                .filter((entry) => cssLiteral.test(entry.line));
            expect(
                offenders.map((entry) => name + ":" + String(entry.number)),
                "这些地方把度量写成了字面量，请改用共享常量",
            ).toEqual([]);
        }
    });

    /*
     * ★ 这三条钉的是 2026-11-30 在真实浏览器（`?mock=1` + dev-shot）里发现的三个
     * 缺陷。它们全都**不是**类型错误、也不在 jsdom 能覆盖的范围里：
     *
     * 1. 画布量自己 ⇒ 循环定义（画布尺寸来自视口，视口尺寸来自量画布）⇒ 停在 1×1，
     *    卷帘一片空白，只有琴键列与力度 lane 正常。
     * 2. 视口 API 每次渲染都是新对象 ⇒ 进 effect 依赖 ⇒ 每次渲染后重跑 ⇒ 它 setState
     *    ⇒ 再渲染 ⇒ `Maximum update depth exceeded`。
     * 3. 横向滚动条只让右列让出 8px ⇒ 琴键列比卷帘高 8px，lane 标签比 lane 低 8px。
     */
    it("★ 画布不量自己：视口尺寸只由滚动容器给出", () => {
        const canvas = midiSource("MidiEditorNotesCanvas.tsx");
        expect(
            canvas.includes("reportCanvasSize"),
            "画布又在量自己的尺寸了 —— 那会让卷帘永远停在 1×1（见上方注释 1）",
        ).toBe(false);
        const viewport = readFileSync(join(MIDI_DIR, "useMidiEditorViewport.ts"), "utf8");
        expect(
            viewport.includes("scroller.clientWidth"),
            "视口尺寸必须来自滚动容器的 clientWidth（与参数编辑器同一口径）",
        ).toBe(true);
        expect(
            viewport.includes("new ResizeObserver"),
            "滚动容器变化要靠 ResizeObserver 跟上",
        ).toBe(true);
    });

    it("★ 视口 API 不得进 effect 依赖（它每次渲染都是新对象）", () => {
        const model = midiSource("useMidiEditorModel.ts");
        // 依赖数组以 `viewportApi` 结尾 ⇒ 每次渲染都变 ⇒ effect 每帧重跑。
        const offenders = model
            .split("\n")
            .map((line, index) => ({ line, number: index + 1 }))
            .filter((entry) => /\[[^\]]*,\s*viewportApi\s*\]/.test(entry.line));
        expect(
            offenders.map((entry) => String(entry.number)),
            "把 viewportApi 放进依赖数组会让 effect 每次渲染都重跑（见上方注释 2）",
        ).toEqual([]);
        expect(model.includes("viewportRef.current"), "命令式调用应走 viewportRef.current").toBe(
            true,
        );
    });

    it("★ 两列都让出横向滚动条那一行（否则琴键列高 8px）", () => {
        const area = midiSource("MidiEditorArea.tsx");
        const paddings = area.match(/paddingBottom: PARAM_EDITOR_BOTTOM_BAR_PX/g) ?? [];
        expect(paddings.length, "左列与右列都要 padding-bottom（见上方注释 3）").toBe(2);
        // 水平条是整块区域的绝对定位浮层，不是右列里的 flex 子项。
        expect(area).toContain("absolute bottom-0 left-0 right-0 z-20");
    });

    it("固定 chrome 的预算仍是 26 + 48 + 8 = 82（设计文档 §3.2）", () => {
        // 标尺：从共享模块的源码里读声明值（不 import，避免把 Tempo 行组件拖进
        // node 环境；这条断言的对象就是"声明值"本身）。
        const rulerSource = source(join("components", "layout", "timeline", "rulerHeight.ts"));
        const rulerMatch = /RULER_BASE_HEIGHT_PX\s*=\s*(\d+)/.exec(rulerSource);
        expect(rulerMatch, "rulerHeight.ts 里找不到 RULER_BASE_HEIGHT_PX 的声明").not.toBeNull();
        const rulerHeight = Number(rulerMatch?.[1]);

        // 工具条：`--qt-bar-compact` 令牌（桌面主题）。
        const css = source("index.css");
        expect(css, "index.css 里找不到 --qt-bar-compact: 26px").toContain(
            "--qt-bar-compact: 26px",
        );
        const toolbarHeight = 26;

        expect(rulerHeight).toBe(48);
        expect(PARAM_EDITOR_BOTTOM_BAR_PX).toBe(8);
        expect(AXIS_W).toBe(56);
        expect(toolbarHeight + rulerHeight + PARAM_EDITOR_BOTTOM_BAR_PX).toBe(82);
    });
});
