/**
 * 工具条 / 交互保真（从 `midiEditorChrome.test.ts` 拆出，见 I639）。
 *
 * 拆分只按表面分组，不改断言：失败时文件名直接说明是哪一块表面。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
    MIDI_DIR,
    MIDI_MODEL_FILES,
    midiProductFiles,
    sourceCorpus,
    source,
    midiSource,
    commandRegistrySource,
    stripSourceComments,
} from "../../../test/midiEditorChromeHarness";
describe("MIDI 交互保真（读数 / 播放头 / 吸附 / lane）", () => {
    it("G1 读数层零 useState", () => {
        expect(midiSource("useMidiReadout.ts")).not.toContain("React.useState");
    });

    it("G2 读数层只写 transform，不写 left/top", () => {
        const readout = midiSource("useMidiReadout.ts");
        expect(readout).not.toContain(".style.left");
        expect(readout).not.toContain(".style.top");
        // 定位数学只有一份：shared/readoutOverlay → pointerOverlayStyle。
        expect(readout).toContain("readoutTransform");
        const shared = source("components/layout/shared/readoutOverlay.ts");
        expect(shared).toContain("pointerOverlayStyle");
        expect(shared).toContain("READOUT_OVERLAY_CLASS");
    });

    it("G3 琴键悬停 effect 不再依赖随指针变化的标识", () => {
        const keys = midiSource("MidiEditorKeys.tsx");
        expect(keys).not.toContain("readout.axis");
        expect(keys).toContain("readout.showAxis");
    });

    it("G4 播放头不再 stroke", () => {
        const overlay = midiSource("MidiPlayheadOverlay.tsx");
        expect(overlay).not.toContain("ctx.stroke(");
        expect(overlay).toContain("fillRect");
    });

    it("G5 播放头几何来自共享函数", () => {
        /*
         * 叠加层不直接调 `playheadLineLeftViewportPx` 了 —— 落点判据统一收进
         * `planMidiPlayhead`（I27）。这条仍然钉"几何来自共享函数"，只是把
         * "共享"认在判据层：判据自己不许多算一遍，叠加层也不许绕开判据。
         */
        const overlay = midiSource("MidiPlayheadOverlay.tsx");
        expect(overlay).toContain("planMidiPlayhead");
        expect(overlay).toContain("wholeDevicePxLength");
        expect(midiSource("midiPlayheadPlacement.ts")).toContain("playheadLineLeftViewportPx");
    });

    it("G6 播放头叠加层必须有 ResizeObserver", () => {
        expect(midiSource("MidiPlayheadOverlay.tsx")).toContain("ResizeObserver");
    });

    it("G7 不再有常驻的冲突提示；写回声与延后重读都在", () => {
        /*
         * 这三件事都住在会话层（读 / 写 / 乐观事务）。门禁因此按**语义**定位文件，
         * 而不是钉死在某个 hook 的文件名上 —— 否则每次拆分都要改门禁，门禁就会
         * 退化成"文件名清单"。
         */
        const session = midiSource("useMidiTakeSession.ts");
        expect(session).toContain("writeEchoRef");
        expect(session).toContain("deferredRefreshRef");
        expect(session).toContain("midi_notice_resynced");
        // 常驻冲突片必须彻底消失：全目录都不许再出现那个键。
        for (const name of midiProductFiles()) {
            expect(midiSource(name), name).not.toContain("midi_conflict_reloaded");
        }
    });

    it("G8 lane 高度只来自设置，不再有模块常量", () => {
        for (const name of midiProductFiles()) {
            expect(midiSource(name), name).not.toContain("MIDI_LANE_HEIGHT_PX");
        }
        // 行栈从**行栈门面**来，不再从面板模型的扁平字段来（见 midiModelTypes）。
        // 高度是每一条 lane 的属性：渲染前按预算压一次（`fitMidiLaneHeights`）。
        const area = midiSource("MidiEditorArea.tsx");
        expect(area).toContain("lanes.laneSpecs");
        // 预算与压缩住在行栈高度的 hook 里（卷帘的 DOM 结构只剩布局）。
        const height = midiSource("useMidiLaneStackHeight.ts");
        expect(height).toContain("fitMidiLaneHeights");
        // 预算必须走空间契约（I301），而不是"面板减 chrome"的裸算术：
        // 后者允许行栈吃掉整个面板，卷帘被压成 0。
        expect(height).toContain("laneStackBudget");
        // 判据本身也只有一份（浏览器验收读这个 dataset，不重算 0.4）。
        expect(height).toContain("laneStackFitsRoll");
        expect(midiSource("MidiEditorArea.tsx")).toContain("data-hs-midi-lane-budget");
    });

    it("G9 lane 内边距字面量只在 midiLaneGeometry", () => {
        for (const name of [
            "MidiVelocityLane.tsx",
            "MidiExpressionLane.tsx",
            "midiLaneModel.ts",
            "useMidiEditorModel.ts",
        ]) {
            // 头注里**解释**了旧实现的那两个数字，断言只看代码。
            const text = stripSourceComments(midiSource(name));
            expect(text, name).not.toContain("LANE_PADDING_PX = 6");
            expect(text, name).not.toContain("laneHeight - 12");
        }
        expect(midiSource("midiLaneGeometry.ts")).toContain("MIDI_LANE_PADDING_PX");
    });

    it("G10 隐藏 lane 不再追加状态词", () => {
        for (const name of midiProductFiles()) {
            expect(midiSource(name), name).not.toContain("midi_lane_tooltip_hidden");
        }
    });

    it("G11 设置按钮在命令位、带 caret", () => {
        const toolbar = midiSource("MidiEditorToolbar.tsx");
        const settings = toolbar.indexOf('control="midiSettings"');
        const channel = toolbar.indexOf('control="midiChannelFilter"');
        expect(settings).toBeGreaterThan(channel);
        const block = toolbar.slice(Math.max(0, settings - 300), settings + 400);
        expect(block).toContain("menuCaret");
    });

    it("G12 吸附判定必须经 latch", () => {
        /*
         * 吸附判定分两处：按下时冻结（画布入口），终点实时（手势状态机）。
         * 两处都必须走 `midiSnapLatch`，谁也不许自己写一条吸附不等式。
         */
        expect(midiSource("useMidiEditorCanvasHandlers.ts")).toContain("latchSnap");
        // 终点实时的那一半住在手势表里（见 midiGestureTable 的 drawMove）。
        const table = midiSource("midiGestureTable.ts");
        expect(table).toContain("liveEndLatch");
        expect(table).toContain("startLatch");
    });

    it("G13 音符悬停读数复用 hitNote", () => {
        // 悬停层单独成 hook：下标、读数、重算路径三者在这里汇合。
        const hover = midiSource("useMidiEditorHover.ts");
        expect(hover).toContain("midiNoteHoverLines");
        expect(hover).toContain("showNoteHoverAt");
        expect(hover).toContain("hitNote");
        // 面板只负责把手势状态告诉悬停层，不自己算命中。
        expect(midiSource("useMidiEditorModel.ts")).toContain("useMidiEditorHover");
    });

    it("G14 新颜色 token 在配色表里声明", () => {
        const colors = midiSource("midiEditorColors.ts");
        expect(colors).toContain("snapGuideLocked");
        expect(colors).toContain("scaleRowBand");
    });
});

describe("MIDI 编辑器与参数编辑器的 chrome 同源 · 一", () => {
    it("★ 卷帘的四个度量都来自共享模块", () => {
        const area = midiSource("MidiEditorArea.tsx");
        expect(area).toContain("AXIS_W");
        expect(area).toContain("PARAM_EDITOR_BOTTOM_BAR_PX");
        expect(area).toContain('from "../pianoRoll/constants"');
        expect(area).toContain("timeRulerHeightPx");
        expect(area).toContain('from "../timeline/rulerHeight"');
        expect(midiSource("MidiEditorKeys.tsx")).toContain('from "../pianoRoll/constants"');
    });

    it("★ 两个面板的工具条外壳是同一个字符串", () => {
        const shared = source(join("components", "layout", "shared", "editorToolbar.ts"));
        expect(shared).toContain("h-qt-bar-main");
        expect(shared).toContain("bg-qt-base");
        expect(shared).toContain("export const EDITOR_TOOLBAR_CLASS");
        // 参数编辑器与 MIDI 编辑器都 import 它 —— 不是两处各写一遍。
        for (const file of [
            join("components", "layout", "pianoRoll", "panel", "ParamToolbar.tsx"),
            join("components", "layout", "midiEditor", "MidiEditorToolbar.tsx"),
        ]) {
            const text = source(file);
            expect(text, file).toContain("EDITOR_TOOLBAR_CLASS");
            expect(text, file).not.toContain('className="h-qt-bar-main bg-qt-base');
        }
    });

    it("★ 工具条按钮与图标全部走项目原语", () => {
        const toolbar = midiSource("MidiEditorToolbar.tsx");
        // 按钮：AppIconButton / TransportIconButton（不是 20px 的 PanelToolbarButton）。
        expect(toolbar).toContain("AppIconButton");
        expect(toolbar).toContain("TransportIconButton");
        expect(toolbar).not.toContain("<PanelToolbarButton");
        expect(toolbar).not.toContain("shared/PanelToolbar");
        // 图标：Radix（不写 width/height，由 AppIconButton 注入 --qt-icon-md）。
        expect(toolbar).toContain("@radix-ui/react-icons");
        expect(toolbar).not.toMatch(/<svg/);
        // 不再有「⋯」兜底菜单。
        expect(toolbar).not.toContain("overflowEntries");
        expect(toolbar).not.toContain("MoreIcon");
        // 走的是 Flex，不是强制 compact 密度的 AppToolbar。
        expect(toolbar).not.toContain("AppToolbar height");
    });

    it("★ 工具条里的下拉一律显式 fullWidth={false}", () => {
        const toolbar = midiSource("MidiEditorToolbar.tsx");
        const selects = toolbar.split("<AppSelect").length - 1;
        const explicit = toolbar.split("fullWidth={false}").length - 1;
        expect(selects, "工具条里应有下拉（网格）").toBeGreaterThan(0);
        expect(explicit, "每个 AppSelect 都要显式关掉 fullWidth（否则它会抢满整行）").toBe(selects);
    });

    it("★ chrome 文件里没有新的像素字面量（26 / 48 / 56）", () => {
        // 只查非零的 CSS 属性形状字面量：`minWidth: 0` 这类 flex 复位不算度量。
        const cssLiteral = /(?:height|width|minHeight|maxHeight|minWidth|maxWidth):\s*[1-9]/;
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
     * ★ 这三条钉的是 2026-11-30 在真实浏览器（?mock=1 + dev-shot）里发现的三个
     * 缺陷。它们全都**不是**类型错误、也不在 jsdom 能覆盖的范围里：
     *
     * 1. 画布量自己 ⇒ 循环定义（画布尺寸来自视口，视口尺寸来自量画布）⇒ 停在 1×1，
     *    卷帘一片空白，只有琴键列与力度 lane 正常。
     * 2. 视口 API 每次渲染都是新对象 ⇒ 进 effect 依赖 ⇒ 每次渲染后重跑 ⇒ 它 setState
     *    ⇒ 再渲染 ⇒ Maximum update depth exceeded。
     * 3. 横向滚动条只让右列让出 8px ⇒ 琴键列比卷帘高 8px，lane 标签比 lane 低 8px。
     */
    it("★ 画布不量自己：视口尺寸只由滚动容器给出", () => {
        const canvas = midiSource("MidiEditorNotesCanvas.tsx");
        expect(
            canvas.includes("reportCanvasSize"),
            "画布又在量自己的尺寸了 —— 那会让卷帘永远停在 1×1（见上方注释 1）",
        ).toBe(false);
        const viewport = readFileSync(join(MIDI_DIR, "useMidiViewportState.ts"), "utf8");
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
        const offenders: string[] = [];
        for (const name of MIDI_MODEL_FILES) {
            for (const [index, line] of midiSource(name).split("\n").entries()) {
                if (/\[[^\]]*,\s*viewportApi\s*\]/.test(line))
                    offenders.push(name + ":" + (index + 1));
            }
        }
        expect(
            offenders,
            "把 viewportApi 放进依赖数组会让 effect 每次渲染都重跑（见上方注释 2）",
        ).toEqual([]);
        expect(
            midiSource("useMidiEditorViewportWiring.ts").includes("viewportRef.current"),
            "命令式调用应走 viewportRef.current",
        ).toBe(true);
    });

    it("★ 横向滚动条那一行由**一块占位**让出（不是两列各写一份 padding）", () => {
        /*
         * 旧实现给左右两列各写一份 `paddingBottom`：一个布局事实靠"记得写两遍"
         * 来成立，漏一条就是琴键列比卷帘高 8px。现在它是根节点的**一个真实 flex
         * 子项** —— 两列之上、行栈之下，谁也不会少让。
         */
        const area = midiSource("MidiEditorArea.tsx");
        expect(area.match(/paddingBottom: PARAM_EDITOR_BOTTOM_BAR_PX/g) ?? []).toHaveLength(0);
        expect(area.match(/height: PARAM_EDITOR_BOTTOM_BAR_PX/g) ?? []).toHaveLength(2);
        expect(area).toContain("absolute bottom-0 left-0 right-0 z-20");
    });

    /*
     * ★ 2026-12-02：截图里"卷帘一片空白、只剩 C3/C2"的两个结构性根因。
     *
     * 1. sticky 视口层的宽高来自**量测镜像**（初值 0 ⇒ 1×1），于是网格与音符全画进
     *    一个 1px 的盒子；力度 lane 在层外，所以它照常显示 —— 这正是截图的形状。
     * 2. 琴键用镜像的 viewportHeightPx 算可见音高，却用自己的 rect 算 y，
     *    两个高度分叉时只画得出 1–2 个键，而 C 音名仍按真实高度画。
     */
    it("★ sticky 视口层由 CSS 决定宽高，不再读量测镜像", () => {
        const area = midiSource("MidiEditorArea.tsx");
        expect(area).toContain('className="sticky left-0 top-0 h-full w-full overflow-hidden"');
        expect(area).not.toMatch(/width:\s*viewportApi\.canvasWidthPx/);
        expect(area).not.toMatch(/height:\s*viewportApi\.canvasHeightPx/);
        // spacer 必须减去视口高：sticky 元素仍占布局位置（否则多出一整屏可滚范围）。
        // 尺寸由视口内核写入（它是唯一知道 live 内容高度的地方）。
        expect(area).toContain("viewportApi.setSpacer");
        const kernel = readFileSync(join(MIDI_DIR, "midiViewportKernel.ts"), "utf8");
        expect(kernel).toContain("contentHeightPx(view) - view.viewportHeightPx");
    });

    it("★ 琴键的可见音高范围与投影用同一个 height", () => {
        const keys = midiSource("MidiEditorKeys.tsx");
        expect(keys).toContain("viewportHeightPx: height");
        expect(keys).toContain("visiblePitchBounds(view)");
        expect(keys).toContain("yOfPitch(view,");
        expect(keys).not.toMatch(/const local: MidiViewport/);
    });

    it("★ 琴键颜色必须把 0..1 的实例通道换算成 0..255", () => {
        expect(midiSource("MidiEditorKeys.tsx")).toContain("* 255");
    });

    it("★ 标尺 seek 必须做源域 → 工程域映射", () => {
        /*
         * 映射与吸附的**唯一**实现是 midiSeekTarget（标尺拖动与空白单击共用）。
         * 传输层从模型里拆出去之后（useMidiTransport），这条门禁跟着搬家 —— 但它
         * 量的仍然是"面板里有没有第二条把源秒直接当工程秒写进去的路径"。
         */
        const transport = midiSource("useMidiTransport.ts");
        expect(transport).toContain("resolveMidiSourceSeek");
        /*
         * seek 走 `seekTargetForSource`（I202）：**不钳制**、Loop **保留当前圈**。
         *
         * 旧实现先钳到片段两端再映射，于是"点 6 秒、光标画在 4 秒"—— 往返不闭合。
         * 现在两个方向都是全域线性的（Loop 取模），钳制这件事在代码里已经不存在，
         * 所以这里断言的是"没有第二种写法"。
         */
        expect(midiSource("midiSeekTarget.ts")).toContain("seekTargetForSource(");
        expect(midiSource("midiSeekTarget.ts")).not.toContain("sourceToProject(");
        expect(midiSource("midiSeekTarget.ts")).not.toContain("sourceToProjectClamped(");
        const model = midiSource("useMidiEditorModel.ts");
        // 两条路径都只经传输层，模型自己不再直接写播放头。
        expect(model).not.toContain("dispatch(setPlayheadSec(sec))");
        expect(model).not.toContain("seekPlayhead(sec)");
        // 空白单击（模型）与标尺（传输）用的是同一个纯函数。
        expect(model).toContain("seekToSource");
    });

    /*
     * ★ 2026-12-02 的交互审计（设计文档 §1.9 的 A1–A6）。
     *
     * 这六条全都不是类型错误：滚轮处理器定义了但没挂、方向键处理写在永远不会被调用的
     * 地方、光标根本没有、中键平移缺失、拖到边缘不滚、琴键不发声。它们共同的特征是
     * "代码看起来有"，所以只能用源码门禁钉住。
     */
    it("★ 滚轮真的挂在滚动容器上（非被动监听）", () => {
        const area = midiSource("MidiEditorArea.tsx");
        expect(area).toContain("useNonPassiveWheel");
        // 卷帘表面走六表面矩阵的 roll 分支（标尺 / 琴键 / 滚动条各走自己的）。
        expect(area).toContain('handleSurfaceWheel("roll"');
        expect(area).toContain("ref={setScroller}");
        // 分类逻辑只有一份（六表面矩阵），且读键位设置。
        const wheel = midiSource("midiWheelMatrix.ts");
        expect(wheel).toContain("resolveMidiWheel");
        expect(wheel).toContain("isModifierActive");
    });

    it("★ 方向键不在滚动容器里处理（全局捕获先命中，那里是死代码）", () => {
        const area = midiSource("MidiEditorArea.tsx");
        expect(area).not.toContain('case "ArrowLeft"');
        expect(area).not.toContain('case "ArrowRight"');
        expect(area).not.toContain('case "ArrowUp"');
        // 无选区时的滚动必须由 nudge 命令自己做（命令声明见 `midiCommands/velocity.ts`）。
        expect(commandRegistrySource()).toContain("MIDI_ARROW_SCROLL_PX");
        expect(midiSource("midiEditorFlatModel.ts")).toContain("seekClipEdge");
    });

    it("★ 光标、平移、边缘滚屏、试听都接线了", () => {
        const model = midiSource("useMidiEditorModel.ts");
        // 手势状态机：光标策略、边缘滚屏、中键平移的滚动写入。
        const machine = midiSource("useMidiEditorGestures.ts");
        // 边缘滚屏的装配已经拆到 midiGestureEdgeScroll（状态机只关心"这一帧"）。
        const edgeScroll = midiSource("midiGestureEdgeScroll.ts");
        expect(edgeScroll).toContain("export function createMidiEdgeScrollDriver");
        // 视口写入只有这一处（状态机拿到的是"要不要滚"，不是"滚到哪"）。
        expect(edgeScroll).toContain("scrollToPx");
        expect(machine).not.toContain("scrollToPx");
        expect(machine).toContain("createMidiEdgeScrollDriver");
        // 光标策略只在画布入口算（命中边缘 = ew-resize 之类）。
        expect(midiSource("useMidiEditorCanvasHandlers.ts")).toContain("midiCursorFor");
        /*
         * 试听单独成 hook：它必须走前端的 WebAudio（与参数编辑器琴键同一实现），
         * 那条"永远不会进导出"的性质只由这一份实现保证。
         */
        const audition = midiSource("useMidiAudition.ts");
        expect(audition).toContain("pianoKeySound");
        expect(audition).toContain("MidiAuditionController");
        expect(model).toContain("useMidiAudition");
        // 中键平移：button === 1 且不改数据（判定在纯函数里，见 resolveMidiGestureKind）。
        expect(midiSource("midiGesturePlanner.ts")).toContain("args.button === 1");
        // 琴键试听五条收尾（含窗口失焦）。
        const keys = midiSource("MidiEditorKeys.tsx");
        // 琴键发声走面板的试听控制器（设置开关 / 增益 / 音色都对它生效）。
        expect(keys).toContain("audition.start");
        expect(keys).toContain('window.addEventListener("blur"');
    });

    it("★ 菜单渲染层不再产生第二行说明", () => {
        /*
         * 与 ClipContextMenu 同一条约定：禁用项只有灰态，没有 description。
         *
         * 【为什么现在查两个文件】菜单项已经直接是 `AppMenuItemSpec`（见
         * `midiMenuModel`），不再有 `midiMenuSpecs` 那层适配 —— 于是"谁可能塞进
         * 第二行说明"只剩模型与渲染端两处。
         */
        for (const name of ["midiMenuModel.ts", "MidiEditorMenu.tsx"]) {
            const text = midiSource(name);
            expect(text, name + " 里出现了第二行说明").not.toContain("description:");
            expect(text, name + " 里出现了 hint").not.toContain("hint:");
        }
    });

    /*
     * ★ 2026-12-03 的交互审计（用户报告的第 4、6、7 条）。
     *
     * 这一组的共同特征：**删掉的东西比加上的多**。它们全都是"某个机制只剩一个消费者"
     * 或"左键被菜单占用"，在类型上完全合法，只能从源码形状上钉住。
     */
    it("★ 工具条接的是共享 gauge，且内容不依赖档位", () => {
        /*
         * 【为什么这条取代了"只有两级"】旧版本地写了一套两级让位，还把它锁进了门禁 ——
         * 而项目早就有一份经过实战的 `toolbarGauge`（同一任务内逐级试、写回 DOM 无中间态、
         * 字体变化重测、指针按下期间不测量）。现在两块编辑器共用同一台 gauge，
         * 档位表各自声明（`midiToolbarSlots.ts`）。
         *
         * 这条门禁只钉三件事：接的是共享实现、档位来自常量表、**没有任何
         * `tier < N ? … : …`**（条件渲染会让判据变成自反馈并开始振荡）。
         */
        const toolbar = midiSource("MidiEditorToolbar.tsx");
        expect(toolbar).toContain("useToolbarOverflowTier");
        expect(toolbar).toContain("MIDI_TOOLBAR_TIERS");
        expect(toolbar).toContain("ToolbarSlot");
        expect(toolbar).toContain("data-toolbar-tier");
        // 铁律：内容与档位无关。允许出现的只有 `tier={tier}` 与 `data-toolbar-tier`；
        // 出现 `tier < N` / `tier > N` 就说明有地方按档位决定"渲染什么"。
        expect(toolbar).not.toMatch(/tier\s*[<>]=?\s*\d/);
        // 目标的两种形态都常挂载（不是"窄了才渲染另一个组件"）。
        expect(toolbar).toContain('variant="breadcrumb"');
        expect(toolbar).toContain('variant="icon"');
        // 旧的两级实现必须彻底消失（含它的测试与专用溢出组件）。
        expect(() => midiSource("midiToolbarTier.ts")).toThrow();
        expect(() => midiSource("MidiToolbarOverflow.tsx")).toThrow();
        // 档位表是纯常量，且「⋯」与第一个让位槽位同级（否则那一级是空档）。
        const slots = midiSource("midiToolbarSlots.ts");
        expect(slots).toContain("MIDI_TOOLBAR_TIERS");
        expect(slots).toMatch(/overflowShowAt:\s*3/);
        expect(slots).toMatch(/targetName:\s*3/);
    });

    it("★ 文案不拼接、不用英文兜底字面量", () => {
        /*
         * `t("a") + " · " + t("b")` 与 `.replace("{n}", …)` 在各语系里都会拼出错误的
         * 标点（英文半角点、中文全角点），而 `t?.(…) ?? "English"` 会让整句在
         * 四种语言里永远是英文。两条都必须走模板键（`tVars`）。
         */
        const stripComments = (text: string) =>
            text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
        const offenders: string[] = [];
        for (const name of midiProductFiles()) {
            const code = stripComments(midiSource(name));
            const hits = [
                ...(code.match(/t\("[a-z0-9_]+"\)\s*\+/g) ?? []),
                ...(code.match(/\+\s*" · "/g) ?? []),
                ...(code.match(/\+\s*" \/ "/g) ?? []),
                ...(code.match(/\.replace\(\s*"\{/g) ?? []),
                ...(code.match(/\?\?\.?\(?\s*"[A-Z][^"]*"\s*[,)]/g) ?? []),
            ];
            if (hits.length > 0) offenders.push(name + ": " + hits.join(", "));
        }
        expect(offenders, "文案必须走 tVars / 模板键（见 i18n 风格指南 §3.3）").toEqual([]);
    });

    it("★ 修饰键全部来自键位表：没有裸 shiftKey / ctrlKey / altKey 判定", () => {
        /*
         * 写死 Shift / Ctrl / Alt 的后果是"设置里改了，只有这一处不听话"——
         * 可发现性最差的一类缺陷。所有修饰键必须经 `isModifierActive(binding, event)`。
         *
         * 【允许的两种形状】
         * 1. 事件形状类型里的字段声明（`readonly altKey: boolean;`）—— 那不是判定；
         * 2. 滚轮矩阵（`midiWheelMatrix`）：它按"按住了哪几个修饰键"的组合决定缩放 /
         *    滚动，是六表面的**组合语义**，不是某条命令的绑定，因此不进键位表。
         */
        const ALLOWED = new Set(["midiWheelMatrix.ts"]);
        const stripComments = (text: string) =>
            text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
        const offenders: string[] = [];
        for (const name of midiProductFiles()) {
            if (ALLOWED.has(name)) continue;
            const code = stripComments(midiSource(name));
            const hits = code.match(/\.(?:shiftKey|ctrlKey|altKey|metaKey)\b/g) ?? [];
            if (hits.length > 0) offenders.push(name + ": " + hits.join(", "));
        }
        expect(offenders, "修饰键判定必须走 isModifierActive(绑定, event)").toEqual([]);
        // 三条新绑定都必须真的被读过（不是登记完就忘）。
        for (const action of [
            "modifier.noteValueOnly",
            "modifier.transportSeek",
            "modifier.noteErase",
            "modifier.noteVelocityRamp",
        ]) {
            expect(sourceCorpus(), action + " 没有任何消费者").toContain('"' + action + '"');
        }
    });

    it("★ 焦点环：MIDI 目录里没有 outline-none / outline-hidden", () => {
        /*
         * 焦点环是键盘可达性的唯一视觉凭据。在类名里写 `outline-none` 会编译成
         * `outline: 2px solid transparent` 的**简写**且带 `:focus`，优先级高于
         * index.css 里那些显式环规则 —— 琴键列踩过这个坑（环被整体改写成透明），
         * 卷帘容器也踩过。棘轮 0：新代码不许再写。
         */
        const stripComments = (text: string) =>
            text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
        for (const name of midiProductFiles()) {
            const source = stripComments(midiSource(name));
            expect(source, name + " 里不得出现 outline-none / outline-hidden").not.toMatch(
                /outline-(?:none|hidden)/,
            );
        }
        // 两个键盘表面都必须有一条显式环规则（同一个文件、同一套令牌）。
        const css = source("index.css");
        expect(css).toContain("[data-hs-midi-keys]:focus-visible");
        expect(css).toContain("[data-hs-midi-scroller]:focus-visible");
    });

    it("★ 检查器是卷帘内的右轨，不是无界浮层", () => {
        /*
         * 旧实现是 `absolute top-14 right-3` + `max-h-[60vh]`：60vh 是**视口**高度的
         * 比例，面板 220px 高时浮层会溢出到面板之外。而且它恰好绕过了"禁止有界滚动盒"
         * 那条门禁（正则只匹配 px）。现在它绑定卷帘盒子（inset-y-0）并参与 flex 布局。
         */
        const rail = midiSource("MidiNoteInspectorRail.tsx");
        // 头注里**解释**了旧写法，因此断言必须看剥掉注释的代码。
        const railCode = rail.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
        expect(railCode).toContain("inset-y-0");
        expect(railCode).toContain("min-h-0");
        expect(railCode).toContain("flex-1");
        expect(railCode).not.toContain("max-h-[");
        expect(railCode).not.toContain("top-14");
        // 它必须挂在**卷帘盒子**里（MidiEditorArea），不是面板根节点。
        expect(midiSource("MidiEditorArea.tsx")).toContain("<MidiNoteInspectorRail");
        expect(midiSource("MidiEditorPanel.tsx")).not.toContain("<MidiNoteInspectorRail");
        // 旧的浮层组件必须彻底消失。
        expect(() => midiSource("MidiNoteInspectorDialog.tsx")).toThrow();
    });

    it("★ Esc 只有一个出口：window 级 keydown 只允许面板模型注册", () => {
        /*
         * 同一 target 上的两个捕获监听按注册顺序执行，`stopPropagation` 拦不住
         * 同 target 的另一个 —— 一次 Esc 会同时关检查器并清空选区。
         *
         * 【唯一例外：修饰键按住探针】吸附按钮要在拖动中按住免吸附键时当场变灰，
         * 而"按住"是一个**状态**，只能靠 keydown + keyup 成对跟踪。命令分发永远
         * 不需要 keyup，所以"成对注册了 keyup"就是探针的机械特征；再要求它一个字
         * 都不提 Escape，就排除了"探针皮、命令心"。例外也**只许有一条** —— 出现
         * 第二条就该问"为什么不共用同一个探针"。
         */
        const stripComments = (text: string) =>
            text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
        const offenders: string[] = [];
        const probes: string[] = [];
        // 唯一出口：接线层（`useMidiEditorWiring` 里的 Esc 监听）。模型本体不注册监听。
        for (const name of midiProductFiles()) {
            if (name === "useMidiEditorWiring.ts") continue;
            const source = stripComments(midiSource(name));
            const hits = source.match(/window\.addEventListener\(["']keydown["']/g) ?? [];
            if (hits.length === 0) continue;
            const isHeldProbe =
                /window\.addEventListener\(["']keyup["']/.test(source) && !/Escape/.test(source);
            if (isHeldProbe) probes.push(name);
            else offenders.push(name);
        }
        expect(offenders).toEqual([]);
        /*
         * 两条探针：吸附按钮（`midiSnapVisual`）与来源旁通（`useMidiEditorViewportWiring`）。
         * 两者都是"按住 = 一个状态"，都必须成对注册 keyup —— 这是探针的机械特征。
         * 出现第三条就该问"为什么不共用同一个探针"。
         */
        expect(probes).toEqual(["midiSnapVisual.ts", "useMidiEditorViewportWiring.ts"]);
        // 层栈是唯一出口。
        expect(midiSource("useMidiEditorWiring.ts")).toContain("popTopMidiLayer");
        expect(midiSource("midiLayerStack.ts")).toContain("export function popTopMidiLayer");
    });

    it("★ 上下文菜单是层栈的一层，且随绑定一起关闭", () => {
        /*
         * 【为什么菜单必须进层栈】全局快捷键分发器在 window 捕获阶段就命中裸 Esc
         * （`midiEditor.deselect`）并 `stopPropagation()`，菜单自己的 `document`
         * 监听永远收不到 —— 用户看到的是"Esc 关不掉菜单，选区却被清空了"。
         *
         * 【为什么换绑定要关菜单】菜单是指针锚定的弹出表面，上面每条命令都指向
         * "打开那一刻的那个片段"。绑定一换，旧菜单里的"删除 / 量化"就会作用到
         * 另一份内容上。
         */
        // 层栈登记搬进了唯一的菜单入口（MidiContextMenu），不再由每个调用方各写一次。
        expect(midiSource("MidiContextMenu.tsx")).toContain("pushMidiLayer");
        expect(midiSource("MidiEditorMenu.tsx")).toContain("<MidiContextMenu");
        const menuHook = midiSource("useMidiEditorMenu.ts");
        expect(menuHook).toContain("[bindingKey]");
        expect(menuHook).toContain("setMenu(null)");
    });

    it("★ 同一时刻至多一个对话框：一个联合 + 一个挂载点", () => {
        /*
         * 旧实现是 11 个布尔 + 11 个常挂的 `AppDialog`：头注写着"一次只开一个"，
         * 但没有任何代码执行它。现在状态是一个可辨识联合，渲染只有 `MidiDialogHost`
         * 一处 —— 叠层从结构上不可能。
         */
        const dialogs = midiSource("midiDialogs.ts");
        const kinds = Array.from(
            new Set(
                Array.from(dialogs.matchAll(/readonly kind: "([a-zA-Z]+)"/g)).map(
                    (match) => match[1]!,
                ),
            ),
        ).filter((kind) => kind !== "none");
        expect(kinds.length).toBeGreaterThanOrEqual(11);

        // 每一种 kind 都在 host 的 switch 里有分支。
        const host = midiSource("MidiDialogHost.tsx");
        for (const kind of kinds) {
            expect(host, "MidiDialogHost 缺少分支：" + kind).toContain(`case "${kind}"`);
        }

        // 面板不再自己挂对话框（唯一挂载点是 host）。
        const panel = midiSource("MidiEditorPanel.tsx");
        expect(panel).toContain("<MidiDialogHost");
        expect(panel).not.toContain("<AppDialog");
        for (const component of [
            "MidiSettingsDialog",
            "MidiPreviewSettingsDialog",
            "MidiQuantizeDialog",
            "MidiTransposeDialog",
            "MidiLegatoDialog",
            "MidiHumanizeDialog",
            "MidiVelocityDialog",
            "MidiTimeStretchDialog",
            "MidiPitchSourceDialog",
            "MidiPitchSourceBakeDialog",
            // 「片段」页由右轨承载（见 G-NO-READONLY-MODAL），面板不直接挂它。
            "MidiClipInfoPanel",
        ]) {
            expect(panel, "面板不该直接挂 " + component).not.toContain("<" + component);
        }

        // 11 个布尔必须彻底消失。
        expect(() => midiSource("midiEditorDialogs.ts")).toThrow();
        expect(() => midiSource("useMidiEditorDialogState.ts")).toThrow();
    });

    it("★ 组件只读自己的门面：除了组合根，没人拿到整个模型", () => {
        /*
         * 旧模型是一百多个字段的**单一对象**：工具条、卷帘、琴键、控制器行、检查器
         * 全部拿同一份。后果不是"类型不好看"，而是边界不存在 —— 任何一个组件都能
         * 顺手读一个不属于它的字段，于是"这个值为什么是旧的"永远查不出来。
         *
         * 现在只有组合根导入模型；每个组件声明自己那一扇窗（`midiModelTypes`）。
         */
        const stripComments = (text: string) =>
            text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
        /** 允许导入面板模型的三个文件：模型自身、门面表、组合根。 */
        const allowed = new Set([
            "useMidiEditorModel.ts",
            "midiModelTypes.ts",
            "MidiEditorPanel.tsx",
        ]);
        const offenders: string[] = [];
        for (const name of midiProductFiles()) {
            if (allowed.has(name)) continue;
            if (/from "\.\/useMidiEditorModel"/.test(stripComments(midiSource(name)))) {
                offenders.push(name);
            }
        }
        expect(offenders, "只有组合根可以导入面板模型").toEqual([]);

        const panel = stripComments(midiSource("MidiEditorPanel.tsx"));
        expect(panel).toContain("const { shell, toolbar, roll, lanes, dialogs, readout } = model;");

        /** 每个组件声明的那一扇窗（缺一条，"只读自己的门面"就退化成口号）。 */
        const windows: readonly (readonly [string, string])[] = [
            ["MidiEditorToolbar.tsx", "toolbar: MidiToolbarModel"],
            ["MidiEditorToolbar.tsx", "shell: MidiShellModel"],
            ["MidiEditorArea.tsx", "roll: MidiRollModel"],
            ["MidiEditorArea.tsx", "lanes: MidiLanesModel"],
            ["MidiLaneStack.tsx", "lanes: MidiLanesModel"],
            ["MidiLaneLabel.tsx", "lanes: MidiLanesModel"],
            ["MidiNoteInspectorRail.tsx", "roll: MidiRollModel"],
            ["MidiSettingsMenu.tsx", "toolbar: MidiToolbarModel"],
        ];
        for (const [file, marker] of windows) {
            expect(stripComments(midiSource(file)), file + " 必须声明自己的门面").toContain(marker);
        }

        // 字段归属表是唯一真值：模型返回的每个字段都必须登记（编译期断言钉住这一点）。
        const facades = midiSource("midiModelTypes.ts");
        expect(facades).toContain("AssertNoOrphanField");
        // 显式接口：每扇窗口的字段都写出来，不再靠 Pick + 字段名常量表。
        expect(facades).toContain("export interface MidiRollModel {");
        expect(facades).not.toContain("MIDI_FACADE_FIELDS");
    });
});
