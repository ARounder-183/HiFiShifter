/**
 * 投影 / 线语言 / 菜单（从 `midiEditorChrome.test.ts` 拆出，见 I639）。
 *
 * 拆分只按表面分组，不改断言：失败时文件名直接说明是哪一块表面。
 */
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
    ROOT,
    MIDI_DIR,
    midiProductFiles,
    source,
    midiSource,
    midiViewportSource,
    midiStateSource,
    midiProductTree,
    commandActionsSource,
    stripSourceComments,
} from "../../../test/midiEditorChromeHarness";
describe("投影 / 循环区 / 线语言（I41–I52）", () => {
    const PROJECTION_DIR = join(ROOT, "features", "midiEditor", "projection");

    /** 目录下的产品源文件（测试与门禁自身不算）。 */
    function productFilesIn(dir: string): string[] {
        return readdirSync(dir)
            .filter((name) => /\.(ts|tsx)$/.test(name) && !/\.test\./.test(name))
            .sort();
    }

    it("G-ONE-ROW-EDGE：行上边界只有一个实现（I41）", () => {
        /*
         * 旧实现的 `pitchRows().topOf` 在两个分支里是两种语义，两个消费者各对一半，
         * 误差恒为一个半音。现在纵向几何只允许出现在 projection/pitchLattice。
         */
        const preview = stripSourceComments(
            source(join("features", "midiEditor", "midiNotePreview.ts")),
        );
        for (const symbol of ["topOf", "centerOf", "pitchValueToY"]) {
            expect(preview, "midiNotePreview 又自己算了一遍纵向几何：" + symbol).not.toContain(
                symbol,
            );
        }
        // 行高只能**读**格栅，不能自己除出来。
        expect(preview).toContain("lattice.rowHeightPx");
        const lattice = stripSourceComments(
            source(join("features", "midiEditor", "projection", "pitchLattice.ts")),
        );
        expect(lattice).toContain("edgeDevice");
        expect(lattice).toContain("blockDevicePx");
        expect(lattice).toContain("centerRawPx");
        // 预览层必须**调**它，否则上一条只是"没人用"。
        expect(preview).toContain("lattice.topPx(");
        expect(preview).toContain("lattice.blockHeightPx");
    });

    it("G-WINDOWED-PREVIEW：预览按**可见窗口**规划，不按片段宽度（I44）", () => {
        const model = stripSourceComments(
            source(join("components", "layout", "timeline", "runtime", "timelineCanvasModel.ts")),
        );
        expect(model).toContain("clipLeftPx");
        expect(model).toContain("viewportWidthPx");
        expect(model).toContain('surface: "timeline"');
        expect(model, "又按片段宽度规划了预览").not.toContain("widthPx: item.width");
        const canvas = stripSourceComments(
            source(join("components", "layout", "pianoRoll", "MidiNotePreviewCanvas.tsx")),
        );
        expect(canvas).toContain("clipLeftPx");
        expect(canvas).toContain('surface: "param"');
        expect(canvas, "又按片段宽度规划了预览").not.toContain("widthPx: clipWidthPx");
        // 列格只在 projection/previewWindow 里解析，且只有一个调用点。
        expect(
            stripSourceComments(source(join("features", "midiEditor", "clipPreview.ts"))),
        ).toContain("resolvePreviewWindow(");
        expect(
            stripSourceComments(
                source(join("features", "midiEditor", "projection", "previewWindow.ts")),
            ),
        ).toContain("export function resolvePreviewWindow(");
    });

    it("G-SYMMETRIC-BUCKET：列号分桶对称（I45）", () => {
        const sweep = stripSourceComments(
            source(join("features", "midiEditor", "midiGridSweep.ts")),
        );
        expect(sweep, "扫描线又用 floor 分桶（单向偏左）").not.toContain("/ widthPx) * columns");
        expect(sweep).toContain("function columnOf(");
        expect(sweep).toContain("Math.round(raw)");
        const preview = stripSourceComments(
            source(join("features", "midiEditor", "midiNotePreview.ts")),
        );
        expect(preview).toContain("columnOf(");
        expect(preview, "轮廓模式又用 floor 分桶").not.toContain(
            "(note.startPx / widthPx) * columns",
        );
    });

    it("G-LOD-HYSTERESIS：LOD 阈值只在 projection/lodHysteresis（I46）", () => {
        const lod = stripSourceComments(
            source(join("features", "midiEditor", "projection", "lodHysteresis.ts")),
        );
        for (const symbol of [
            "MIDI_PREVIEW_LOD_BLOCKS_ENTER",
            "MIDI_PREVIEW_LOD_BLOCKS_EXIT",
            "MIDI_PREVIEW_LOD_PROFILE_ENTER_COLUMNS",
            "MIDI_PREVIEW_LOD_PROFILE_EXIT_COLUMNS",
        ]) {
            expect(lod, "lodHysteresis 少了 " + symbol).toContain(symbol);
        }
        const preview = stripSourceComments(
            source(join("features", "midiEditor", "midiNotePreview.ts")),
        );
        expect(preview).toContain("resolvePreviewLod(");
        expect(preview, "midiNotePreview 又写了一遍密度阈值").not.toContain("NOTES_PER_PX");
        expect(preview, "midiNotePreview 又写了一遍最小列数").not.toContain("MIN_GRID_COLUMNS");
    });

    it("G-NO-LOOP-TILING：卷帘不画循环重复（I48）", () => {
        const offenders: string[] = [];
        for (const name of productFilesIn(MIDI_DIR)) {
            const code = stripSourceComments(midiSource(name));
            for (const marker of ["k * cycle", "totalCycles", "loopNotes"]) {
                if (code.includes(marker)) offenders.push(name + ": " + marker);
            }
        }
        expect(offenders, "卷帘又把同一份内容按周期平移重画了").toEqual([]);
        // 每圈虚线也必须消失（画布上只剩草稿边界那一种虚线）。
        expect(stripSourceComments(midiSource("MidiEditorNotesCanvas.tsx"))).not.toContain(
            "strokeDashedColumn",
        );
    });

    it("G-TAKE-ONLY-SURFACE：编辑器只画 take，没有任何窗口/循环面（§17）", () => {
        /*
         * 上一轮撤掉循环括号之后，编辑器里还留着一条「3px 只读取用带」。它回答的是
         * 「这条片段取用 take 的哪一段」—— 一个**放置**问题。Slip 几下之后它会与
         * 音符彻底分离（窗口被挪到 take 之外，画布还在 take 上），用户看到的是一条
         * 无从解释的线：既不是内容、也不能拖、还不知道自己代表哪一圈。
         *
         * 现在的规则是一句话：**编辑器上没有任何东西表达窗口**。
         *
         * 窗口只剩一个消费者：光标换算（点击 take 的某一秒 → 播放头落在工程哪儿）。
         * 它是看不见的算术，不产出任何 DOM、颜色或文案。
         */
        const banned = [
            "MidiPlayedWindowBand",
            "data-hs-midi-played-window",
            "resolvePlayedWindow",
            "isOutsidePlayedWindow",
            "midi_readout_beyond",
            "midi_item_end_loop_disabled",
            "midi_pitch_source_outside",
        ];
        const offenders: string[] = [];
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            for (const marker of banned) {
                if (code.includes(marker)) offenders.push(name + ": " + marker);
            }
        }
        expect(offenders, "编辑器又长出一条窗口/循环面").toEqual([]);

        // 那一套模块必须**整份消失**：留着就是第二份「哪一段在播」的答案。
        const features = readdirSync(join(ROOT, "features", "midiEditor"));
        expect(features, "playedWindow 还在").not.toContain("playedWindow.ts");
        const live = midiProductFiles();
        expect(live, "取用带组件还在").not.toContain("MidiPlayedWindowBand.tsx");

        /*
         * 画布 / 编辑域 / 适配三处只读 take：本函数根本没有窗口入参，所以「Slip 一
         * 下画布整块跳」这一类错位不可能再写出来。
         */
        const extent = stripSourceComments(source(join("features", "midiEditor", "takeExtent.ts")));
        expect(extent, "takeExtent 又开始读片段窗口了").not.toContain("ClipConsumption");
        expect(extent).toContain("resolveTakeExtent(");
        const derivedCode = stripSourceComments(midiSource("useMidiEditorDerived.ts"));
        const at = derivedCode.indexOf("resolveTakeExtent({");
        expect(at, "useMidiEditorDerived 没有解析画布域").toBeGreaterThan(-1);
        // 调用点与它后面紧随的依赖表里都不许出现窗口。
        expect(derivedCode.slice(at, at + 260), "又给画布喂了窗口").not.toContain("window:");
        // 模型不再自己解析 take 范围：编辑域 = 画布域（见 G-ONE-WINDOW）。
        expect(stripSourceComments(midiSource("useMidiEditorModel.ts"))).not.toContain(
            "resolveTakeExtent(",
        );
        // 悬停读数只说音符自己的事实。
        expect(stripSourceComments(midiSource("useMidiEditorHover.ts"))).not.toContain(
            "consumption",
        );
    });

    it("G-LOOP-ONE-TRUTH：循环只有一个事实（I307）", () => {
        /*
         * 【这一条本轮反过来了】上一版的门禁叫「编辑器不承载循环」：循环是**放置**
         * 语义，作者只能是时间轴。方向是对的（编辑器不该发明自己的周期 / 圈数），
         * 结论错了 —— 用户调循环的时机永远是"我正在这个面板里听它"，回时间轴改一次
         * 再回来，播放头已经不在原处了。
         *
         * 现在的判据是**一个事实**：编辑器可以有一个开关，但它读写的必须是片段自己的
         * `clip.loopEnabled`（经 `toggleClipLoop` 那条唯一写路径）。"自己发明一套周期"
         * 仍然一个符号都不许出现。
         */
        const banned = [
            "loopCycle",
            "sourceEndForCycle",
            "lengthForRepeats",
            "setItemCycle",
            "setItemRepeats",
            "fitCycleToContent",
            "loopAudition",
            "MidiLoopBracket",
            "×K",
        ];
        const offenders: string[] = [];
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            for (const marker of banned) {
                if (code.includes(marker)) offenders.push(name + ": " + marker);
            }
        }
        expect(offenders, "编辑器又自己发明了一套循环语义").toEqual([]);
        /*
         * 一个事实：循环状态**不在设置里**（设置是编辑器自己的偏好，循环属于片段）。
         * 它在编辑器里只出现两次：读 `clip.loopEnabled`，写 `toggleClipLoop`。
         */
        expect(
            stripSourceComments(source(join("features", "midiEditor", "settings.ts"))),
        ).not.toContain("loopEnabled");
        expect(stripSourceComments(midiSource("midiCommands/view.ts"))).toContain(
            "toggleClipLoop({",
        );
        for (const name of midiProductFiles()) {
            if (name === "midiCommands/view.ts") continue;
            expect(
                stripSourceComments(midiSource(name)),
                name + " 自己写了一份循环写入",
            ).not.toContain("setClipsStateBulkRemote(");
        }
        // 组件不得自己发 `set_clip_state`：写回只能走模型的回调。
        for (const name of ["MidiEditorArea.tsx"]) {
            expect(
                stripSourceComments(midiSource(name)),
                name + " 直接发 set_clip_state",
            ).not.toContain("setClipStateRemote(");
        }
    });

    it("G-ITEM-END-A11Y：末端把手不存在，也没有替代它的键盘契约", () => {
        expect(() => midiSource("MidiItemEndBand.tsx")).toThrow();
        expect(() => midiSource("MidiItemEndBand.test.tsx")).toThrow();
        const area = stripSourceComments(midiSource("MidiEditorArea.tsx"));
        expect(area).not.toContain("MidiItemEndBand");
        expect(area).not.toContain("midi_item_end");
        expect(area).not.toContain("itemEndBlock");
    });

    it("G-LINE-LANGUAGE：行缝只有物理像素一份，虚线只在白名单（I52）", () => {
        // 行缝常量只在 utils/devicePixelLine 声明，其他文件只能 import。
        expect(source(join("utils", "devicePixelLine.ts"))).toContain(
            "export const ROW_GAP_PHYSICAL_PX",
        );
        for (const name of ["midiViewport.ts", "MidiEditorNotesCanvas.tsx"]) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 又声明了一份行缝").not.toContain("MIDI_ROW_GAP_PX");
            expect(code, name + " 又声明了一份最小块高").not.toContain("MIDI_NOTE_MIN_HEIGHT_PX");
        }
        // 虚线（strokeDashedColumn）只允许出现在草稿边界与它自己的实现里。
        const dashed: string[] = [];
        for (const name of productFilesIn(MIDI_DIR)) {
            if (name === "MidiItemBoundary.tsx") continue;
            if (stripSourceComments(midiSource(name)).includes("strokeDashedColumn")) {
                dashed.push(name);
            }
        }
        expect(dashed, "虚线只表示「推断 / 草稿」，不能用来表示「另一份内容」").toEqual([]);
    });

    /*
     * ★ 表面契约（S-01 / S-03 / S-08 / S-13 / S-14）。
     *
     * 这一组不检查像素，检查的是"同一个概念在几个地方各有一份实现"。每一条都对应
     * 一个**现场看到过的错位**：标尺刻度密度不同、控制器行的刻度与柱子错开、
     * 同一个数字出现两次、两个面板的名字不成对、两排按钮间距不一样。
     */
    it("G-RULER-TICKS-ONE-RESOLVER：卷帘标尺与时间轴同一份刻度解析（S-01）", () => {
        /*
         * 【为什么密度看起来不同却**不是**缺陷】卷帘的刻度密度由它自己的
         * `pxPerSec` 与 take 的 BPM 决定（见 `useMidiViewportState` 的
         * `tickAxis`）。同一段工程在卷帘里显示"32 小节一个标签"、在时间轴里
         * "16 小节一个"，唯一的含义是**两个视图的缩放不同** —— 而刻度**解析器**
         * 必须是同一个。这条门禁钉的就是后者。
         */
        const viewport = stripSourceComments(midiSource("useMidiViewportState.ts"));
        expect(viewport).toContain("buildTimelineTicks(");
        // 控制器行不得自建刻度：它读视口的同一份（行带从模型里取，行栈只负责遍历）。
        expect(stripSourceComments(midiSource("MidiLaneStack.tsx"))).toContain(
            "viewportApi.timelineTicks",
        );
        // 卷帘目录里不得出现第二份刻度生成（手写循环拼刻度）。
        for (const name of productFilesIn(MIDI_DIR)) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 自己拼了刻度").not.toMatch(/ticks\.push\(/);
        }
    });

    it("G-LANE-AXIS-ON-LEFT：值刻度只在左侧轴列，且与参数编辑器同源（S-03 / I92）", () => {
        /*
         * 问题 2 的整条链路：同一个数曾经画在画布**右缘**、右对齐、内缩 10px，而
         * 参数编辑器的值刻度在**左列**、左对齐、`x = 6`、10px、0.55。同一个数在
         * 两个面板里两个位置、两种对齐 —— 用户找不到刻度，只能靠猜。
         *
         * 现在值刻度只在行带左侧的轴列里，而且**规则只有一份**：字号与端点夹取
         * 直接从参数编辑器的字形模块 import，不复制常量。
         */
        const axis = stripSourceComments(midiSource("laneAxis.ts"));
        expect(axis, "字号必须直接引用参数编辑器的那一个").toContain(
            "AXIS_TICK_LABEL_FONT_SIZE_PX",
        );
        expect(axis, "端点夹取必须直接引用参数编辑器的那个函数").toContain(
            "axisTickLabelAnchorBounds",
        );
        expect(axis, "刻度又右对齐了").not.toContain('textAlign = "right"');
        expect(axis).not.toContain("labelRightPx");
        expect(axis).not.toContain("LANE_SCALE_INSET_PX");
        /*
         * 两块绘图区画布不得再写**刻度**（刻度在轴列，数据在绘图区）。
         *
         * 唯一的例外是控制器行的**空行提示**：它是"这块空白能怎么操作"的一句话，
         * 只在这一行什么都没有时出现，有内容就消失。它不是刻度，也不参与命中 ——
         * 因此这里按"最多一次 fillText，且必须是空行提示"来断言，而不是一刀切。
         */
        for (const name of ["MidiVelocityLane.tsx", "MidiExpressionLane.tsx"]) {
            const code = stripSourceComments(midiSource(name));
            const fillTexts = code.match(/fillText[(]/g) ?? [];
            expect(fillTexts.length, name + " 又在画布里写刻度了").toBeLessThanOrEqual(1);
            if (fillTexts.length === 1) {
                expect(code, name + " 里的文字不是空行提示").toContain("fillText(emptyHint");
            }
            expect(code).not.toContain("drawLaneScale(");
            expect(code).not.toContain("laneSurface(");
        }
        // 行带的头部里不得再有刻度（那会与轴列抢同一块像素）。
        const header = stripSourceComments(midiSource("MidiLaneStack.tsx"));
        expect(header).not.toContain("data-hs-midi-lane-scale");
        expect(header, "标签位置又被 flex 接管了").not.toContain("justify-between");
        /*
         * 画布侧：**参考线只有一份**（`laneReferenceLines`），力度行、控制器行与
         * 轴列三处都读它 —— 于是"左边一条线都没有、右边三条线照画"在结构上不可能。
         *
         * 上一版三处各说一套：力度行写死 `[127, 64, 0]`，控制器行走
         * `midiLaneReferenceValues`，轴列按高度把线一起降级掉（轴列 < 24px 时
         * `labels.length === 0 ⇒ return`），行带被压到 `tight` 时轴列整列空白。
         */
        for (const name of ["MidiVelocityLane.tsx", "MidiExpressionLane.tsx"]) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 没有读唯一的参考线表").toContain("laneReferenceLines(");
            expect(code, name + " 又写死了参考值").not.toMatch(/\[\s*127\s*,\s*64\s*,\s*0\s*\]/);
        }
        expect(
            stripSourceComments(midiSource("laneAxis.ts")),
            "参考线的 y 必须来自同一个公式",
        ).toContain("midiLaneValueToY(");
        expect(stripSourceComments(midiSource("MidiVelocityLane.tsx"))).toContain(
            "velocityValueToY(",
        );
        expect(
            stripSourceComments(midiSource("midiLaneModel.ts")),
            "力度分支不再复用同一个公式",
        ).toContain("velocityValueToY(");
    });

    it("G-READOUT-NOT-CHIP：读数槽删除，状态行只写结论", () => {
        expect(() => midiSource("MidiSelectionReadout.tsx")).toThrow();
        const toolbar = stripSourceComments(midiSource("MidiEditorToolbar.tsx"));
        expect(toolbar).not.toContain("midi_note_count");
        expect(toolbar).not.toContain("data-hs-midi-selection-readout");
        // 状态行整条消失：读数与状态都不在面板里。
        expect(() => midiSource("MidiStatusLine.tsx")).toThrow();
    });

    it("G-EDITOR-NAMES-PAIRED：两个编辑器的名字成对（S-13）", () => {
        /*
         * 停靠标签曾经是「Editor」与「MIDI Note Editor」：同一类窗口里一个没有名字、
         * 一个有名字。现在两边都是完整名词，而且菜单里**成对**出现。
         */
        for (const loc of ["en-US", "zh-CN", "zh-TW", "ja-JP", "ko-KR"]) {
            const catalog = readFileSync(join(ROOT, "i18n", loc + ".ts"), "utf8");
            const value = (key: string): string => {
                const match = new RegExp("^    " + key + ': "(.*)",$', "m").exec(catalog);
                if (!match) throw new Error(loc + " 缺少 " + key);
                return match[1]!;
            };
            const param = value("panel_editor");
            const midi = value("panel_midi_editor");
            expect(param.length, loc + " 的参数编辑器没有名字").toBeGreaterThan(3);
            expect(midi.length, loc + " 的 MIDI 编辑器没有名字").toBeGreaterThan(3);
            expect(param, loc + " 两个编辑器同名").not.toBe(midi);
            // 菜单项与面板标题同源（同一句话），否则用户看到两个名字。
            expect(value("menu_view_param_editor"), loc + " 菜单与面板不同名").toBe(param);
            expect(value("menu_view_midi_editor"), loc + " 菜单与面板不同名").toBe(midi);
        }
        /*
         * 两个编辑器的入口在「窗口」二级菜单（停靠面板清单，标签直接用
         * panel_editor / panel_midi_editor）。「视图」一级菜单不再重复列出它们
         * —— 用户反馈该入口冗余。
         */
        const menuBar = readFileSync(join(ROOT, "components", "layout", "MenuBar.tsx"), "utf8");
        expect(menuBar).not.toContain("menu_view_param_editor");
        expect(menuBar).not.toContain("menu_view_midi_editor");
    });

    it("G-TOOLBAR-GAP-SHARED：两个面板的工具条间距是同一个常量（S-14）", () => {
        const shared = source(join("components", "layout", "shared", "editorToolbar.ts"));
        expect(shared).toContain("export const EDITOR_TOOLBAR_GAP");
        for (const file of [
            "midiEditor/MidiEditorToolbar.tsx",
            "pianoRoll/panel/ParamToolbar.tsx",
        ]) {
            const code = stripSourceComments(source(join("components", "layout", file)));
            expect(code, file + " 没有用共享间距").toContain("EDITOR_TOOLBAR_GAP");
            expect(code, file + " 又写死了间距").not.toMatch(/gap="[0-9]"/);
        }
    });

    it("G-COLOR-MODE-ONE-RESOLVER：着色模式的判定只有一处（F-06）", () => {
        /*
         * 画布只问"这一枚是什么颜色"。模式表、色相、明度全在 `noteColor`。
         * 一旦画布自己 `if (mode === ...)`，就会有第二份模式表 —— 而"三选一"的
         * 第二份表必然在某次加模式时漏掉一个分支（画布与设置对话框说的不是一件事）。
         */
        const canvas = stripSourceComments(midiSource("MidiEditorNotesCanvas.tsx"));
        expect(canvas).toContain("d.noteColor(note)");
        expect(canvas, "画布自己判了模式").not.toMatch(/noteColorMode|"velocity"|"pitch"/);
        const color = stripSourceComments(source(join("features", "midiEditor", "noteColor.ts")));
        expect(color).toContain("MIDI_NOTE_COLOR_MODES");
        // 身份色仍然只有一份：模式模块转调它，不复制它。
        expect(color).toContain("channelPaint(");
        expect(color, "noteColor 复制了通道调色板").not.toContain("hsl(" + "212, 70");
    });

    it("G-NOTE-LENGTH-LABEL：时值标签只由一个纯函数产生（F-05）", () => {
        const color = stripSourceComments(source(join("features", "midiEditor", "noteColor.ts")));
        expect(color).toContain("export function noteLengthLabel");
        // 画布不得自己拼 "1/N"：乐理换算在纯模块里，画布只拿字符串。
        // （只查**字符串字面量**：`1 / dpr` 这类算术是另一回事。）
        const canvas = stripSourceComments(midiSource("MidiEditorNotesCanvas.tsx"));
        expect(canvas).not.toContain('"1/"');
        expect(canvas).not.toContain("'1/'");
        expect(canvas).toContain("formatNoteLength(");
        // 面板把它接到设置与 BPM 上（唯一接线点：画布的数据袋子）。
        const data = stripSourceComments(midiSource("useMidiNotesCanvasData.ts"));
        expect(data).toContain("noteLengthLabel(");
        expect(data).toContain("noteLabelsShowsLength(");
    });

    it("G-QUANTIZE-PREVIEW-SAME-MATH：预览与提交是同一份算术（F-02）", () => {
        /*
         * "预览说会到这里、提交后却到了那里"比没有预览更糟。因此预览**调用**
         * `quantizeNotesLocal`，不自己算 `snapSec`。
         */
        const preview = stripSourceComments(
            source(join("features", "midiEditor", "quantizePreview.ts")),
        );
        expect(preview).toContain("quantizeNotesLocal(");
        expect(preview, "预览自己又算了一遍吸附").not.toContain(".snapSec(");
        // 画布只画结果：它不得再算一次量化。
        const canvas = stripSourceComments(midiSource("MidiEditorNotesCanvas.tsx"));
        expect(canvas).toContain("d.quantizePreview");
        expect(canvas).not.toContain("quantizeNotesLocal");
        expect(canvas).not.toContain(".snapSec(");
        // 模型是唯一规划点。
        const model = stripSourceComments(midiSource("useMidiEditorWiring.ts"));
        expect(model).toContain("planQuantizePreview(");
    });

    it("G-ONE-ENTRY：预览只有一个入口与一个缓存所有者", () => {
        /*
         * 两个表面都必须走 buildMidiClipPreview；缓存键必须含 surface（分槽，I51）。
         */
        const clipPreview = stripSourceComments(
            source(join("features", "midiEditor", "clipPreview.ts")),
        );
        expect(clipPreview).toContain("previewCacheKeyOf(clip.id, surface)");
        expect(clipPreview).toContain("surface: MidiPreviewSurface");
        // projection 目录只放纯几何：不碰 DOM / React / Redux。
        for (const name of productFilesIn(PROJECTION_DIR)) {
            const code = stripSourceComments(readFileSync(join(PROJECTION_DIR, name), "utf8"));
            for (const forbidden of ["document.", "window.", "React", "useSelector"]) {
                expect(code, name + " 不是纯几何模块：" + forbidden).not.toContain(forbidden);
            }
        }
    });
});

describe("MIDI 编辑器与参数编辑器的 chrome 同源 · 三", () => {
    it("G-READOUT-OWNER：读数优先级只有一张表", () => {
        const readout = stripSourceComments(midiSource("useMidiReadout.ts"));
        expect(readout).not.toContain("lastShownKindRef");
        expect(readout).not.toContain("gestureActiveRef");
        expect(readout).toContain("decideMidiReadoutOwner");
        const owner = midiSource("midiReadoutOwner.ts");
        expect(owner).toContain("MIDI_READOUT_OWNER_TABLE");
        expect(owner).toContain("readoutNodeHiddenBy");
        // 24 格逐条断言在它自己的测试里（表少一格就是少一条契约）。
        expect(midiSource("midiReadoutOwner.test.ts")).toContain("24 格");
    });

    /*
     * ★ 2026-12-07 的第二组：**片段边界只有一个真值**（I14）。
     *
     * 旧实现里 `clip.length_sec` 与 `MidiTakeData.length_sec` 是两个互不投影的数：
     * 末端手柄改后者，时间轴画前者。于是"拖了没反应"——在插件里更糟，下一轮
     * `project_host_item_geometry_locked` 还会用宿主的 `D_LENGTH` 把它覆盖回去。
     *
     * 这两条门禁钉的是形状：MIDI 目录里不许再**构造** `set_length`，边界也不许
     * 再从 take 里取。
     */
    it("G-TAKE-LENGTH-SINGLE-WRITE：内容长度只有一个写入口", () => {
        /*
         * `set_length` 写的是 `MidiTakeData.length_sec`（内容长度 / 循环周期），
         * 与 `clip.length_sec`（放置长度）无关。上一轮为了堵住"用 MIDI 补丁改片段
         * 长度"把它整条禁掉，代价是内容长度再也没有写入口 —— 用户只能看着它，改不了。
         *
         * 现在它回来了，但只允许出现在**一个**函数里：`commitTakeLength`。
         * 两处各自拼补丁，迟早会有一处忘记走 `resolveTakeLength`。
         */
        const offenders: string[] = [];
        for (const name of midiProductTree()) {
            const code = stripSourceComments(midiSource(name));
            if (!code.includes('type: "set_length"')) continue;
            if (name !== join("midiCommandActions", "view.ts")) offenders.push(name);
        }
        expect(offenders, "内容长度只能由 commitTakeLength 写入").toEqual([]);

        const commands = stripSourceComments(commandActionsSource());
        // 签名是 `async`（返回"这一改真的落库了吗"，见 takeLengthDisplay）。
        const at = commands.indexOf("export async function commitTakeLength(");
        expect(at, "找不到内容长度写入口").toBeGreaterThan(-1);
        const body = commands.slice(at, at + 2400);
        expect(body).toContain('type: "set_length"');
        expect(body).toContain("resolveTakeLength(");
        // 返回值是显示层的第三层：`false` = 什么都没写。
        expect(body, "commitTakeLength 必须回答这一改写没写").toContain("Promise<boolean>");
        // 内容长度不是片段长度：MIDI 目录不得去写 clip。
        for (const name of midiProductFiles()) {
            expect(stripSourceComments(midiSource(name)), name + " 直接改片段长度").not.toContain(
                "setClipStateRemote(",
            );
        }
        // 变体仍然存在于共享类型里（旧撤销记录要能反序列化）。
        expect(source(join("features", "midiEditor", "types.ts"))).toContain('type: "set_length"');
    });

    it("G-CANVAS-NOT-ITEM：画布域来自 take / 工程 / 草稿，不是片段窗口", () => {
        const derived = stripSourceComments(midiSource("useMidiEditorDerived.ts"));
        expect(derived).toContain("canvasLengthSec");
        /*
         * 画布的世界**只由这条 take 决定**（I203）。工程末端与片段窗口都不得进来：
         * 前者是"别的片段伸到多远"，后者是"这条片段被放在哪"—— 两个都是放置语义，
         * 而画布画的是内容。
         */
        expect(derived, "画布又开始读工程末端了").not.toContain("projectLengthSec");
        expect(derived, "画布又开始读片段窗口了").not.toContain("consumption");
        const target = stripSourceComments(midiSource("midiItemTarget.ts"));
        expect(target).toContain("boundary.lengthSec");
        expect(target).toContain("MIDI_DRAFT_ITEM_BARS");
        expect(target).not.toContain("projectLengthSec");
        expect(target).not.toContain("resolveItemEndResizeBlock");
        expect(stripSourceComments(midiSource("useMidiEditorModel.ts"))).not.toContain(
            "setClipStateRemote(",
        );
    });

    /*
     * ★ 2026-12-07 的第三组：**水平范围只有一份**（与时间轴 / 参数编辑器同一个函数）。
     *
     * 旧实现自造了一套：`contentWidth = 片段长 × 缩放 + 32`、
     * `maxScrollLeft = contentWidth − viewport`。并排放在同一个窗口里时，MIDI 与时间轴
     * 的右端行为、滚到底的位置、滚动条几何没有一处相同。
     *
     * 现在上限 = 内容宽（`resolveTimelineScrollRange` 的语义），右侧多出一整屏。
     */
    it("G-ONE-RANGE：水平范围只有一份", () => {
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 又自己算了一遍滚动上限（应当走 midiScrollRange）").not.toMatch(
                /contentWidthPx\s*-\s*\w*[Ww]idthPx/,
            );
        }
        const viewport = stripSourceComments(midiSource("midiViewport.ts"));
        expect(viewport).toContain("resolveTimelineScrollRange");
        expect(viewport).toContain("export function midiScrollRange");
        expect(viewport).toContain("export function midiContentWidthPx");
        // 三个消费者都走它。
        for (const name of ["midiViewportController.ts", "useMidiViewportState.ts"]) {
            expect(midiSource(name), name + " 没有走共享范围").toContain("midiScrollRange");
        }
        // 滚动条几何三处（写入 / 拖拽 / 点轨道）共用一份，且走共享内容尺寸口径。
        const scrollbar = midiSource("midiScrollbar.ts");
        expect(scrollbar).toContain("scrollbarContentSizePx");
        // 几何的三个消费者（每帧同步 / 水平拖拽 / 竖直拖拽）住在滚动条 hook 里。
        const areaScrollbars = midiSource("useMidiAreaScrollbars.ts");
        expect(areaScrollbars).toContain("midiScrollbarGeometry");
        expect(
            (areaScrollbars.match(/midiScrollbarGeometry\(/g) ?? []).length,
        ).toBeGreaterThanOrEqual(3);
    });

    /*
     * ★ 缩放的两条共享契约：锚点策略与聚焦事件。
     *
     * 工具条上的「基于播放光标缩放」与缩放按钮都是**会话级**能力。MIDI 面板自己
     * 写一份缩放算术、又不监听那个事件，结果是"改了设置只有时间轴听话"和
     * "面板聚焦在 MIDI 上，缩放的却是别的面板"。
     */
    it("G-SHARED-ZOOM：锚点走共享解析器，聚焦事件真的接上", () => {
        const viewport = stripSourceComments(midiViewportSource());
        // 锚点策略（指针 / 播放头 / 画面外校正）只有一份实现。
        expect(viewport).toContain("resolveHorizontalWheelZoom");
        expect(viewport).not.toContain("anchorSec * next");
        const state = midiSource("useMidiViewportState.ts");
        expect(state).toContain("hifi:zoomTimelineFocus");
        // 必须判活跃实例：面板可以开多个，不判的话一次缩放会打中全部。
        expect(state).toContain("isActiveMidiEditorRoot");
        // 会话开关必须被读过（否则"设置里改了，只有这一处不听话"）。
        expect(midiSource("useMidiEditorModel.ts")).toContain("playheadZoomEnabled");
    });

    /*
     * ★ 2026-12-07 的第四组：**空编辑器就是编辑器**。
     *
     * 旧实现三处早退把空态掐死（`if (!snapshotRef.current) return`），于是工具条上
     * 的写入命令全都在，画布却一个动作都做不了。现在交互门槛问的是"载入完了没有"，
     * 不是"有没有内容"。
     */
    it("G-DRAFT-EDITABLE：空态可交互，草稿有原点", () => {
        const handlers = stripSourceComments(midiSource("useMidiEditorCanvasHandlers.ts"));
        // 交互门槛不再是"有没有快照"。
        expect(handlers).not.toContain("snapshotRef");
        expect(handlers).toContain("interactive");
        // 载入态是唯一的不交互理由（骨架屏正在画）。
        expect(stripSourceComments(midiSource("useMidiTakeSession.ts"))).toContain("loading");
        expect(midiSource("useMidiEditorInteraction.ts")).toContain("interactive: !loading");
        // 草稿原点参与源域 → 工程域映射。
        expect(stripSourceComments(midiSource("midiSeekTarget.ts"))).toContain("draftConsumption");
        expect(midiSource("useMidiEditorModel.ts")).toContain("readDraftStartSec");
        // 空画布没有任何居中说明（旧的那句「双击添加音符」本身就是错的）。
        for (const name of midiProductFiles()) {
            expect(stripSourceComments(midiSource(name))).not.toContain("midi_canvas_empty_hint");
        }
    });

    /*
     * ★ 草稿在**第一次写入**时物化 —— 而物化是**一个命令**。
     *
     * 旧实现把"画下第一枚音符"拆成两条命令（建片段 + 写音符），于是操作记录里出现
     * 两条撤销、物化期间画布盖着"载入中"、视图还跳了一下。现在内容跟着创建命令
     * 一起落库，因此：
     *
     * 1. 草稿分支**不得**调 `beginCommit` / `flushCommit`（那两次调用属于"已经有
     *    一条 take"的路径，草稿态没有快照可做 CAS）；
     * 2. 物化路径**不得**拉全量时间线，也不得轮询快照（回包自带三样东西）；
     * 3. 绑定键必须精确到 take（`clipId|takeId`），否则"不中置音高"永远命中不了。
     */
    it("G-DRAFT-MATERIALIZE：物化在 commitOps 里，且只发一个写命令", () => {
        const session = stripSourceComments(midiSource("useMidiTakeSession.ts"));
        // 草稿分支是一条独立的提交链（串行），而不是"先物化再立 pending"。
        const draftChain = session.slice(session.indexOf("const draftWrite"));
        expect(draftChain.length, "找不到草稿提交分支").toBeGreaterThan(0);
        expect(draftChain).toContain("materialize(");
        expect(draftChain).not.toContain("await ensureItem()");
        // 内容随创建命令一起走。
        expect(session).toContain("init: MidiTakeInit");
        expect(session).toContain("readDraftCreation");
        // 零重载：物化函数体内不拉全量时间线、不轮询快照、不按名字猜片段。
        const materialize = session.slice(
            session.indexOf("const materialize"),
            session.indexOf("const adoptCreated"),
        );
        expect(materialize.length, "找不到物化实现").toBeGreaterThan(0);
        expect(materialize).not.toContain("fetchTimeline");
        expect(materialize).not.toContain("clip.name ===");
        expect(materialize).toContain("imported_clip_id");
        expect(session).not.toContain("waitForSnapshot");
        // 绑定键精确到 take。
        expect(session).toContain("midiSessionBindingKey(created.clipId, created.takeId)");
        expect(session).not.toContain("midiSessionBindingKey(created.clipId, null)");
        // 旧 hook 已经并入会话层（物化只有一处实现）。
        expect(() => midiSource("useMidiDraftItem.ts")).toThrow();
        // 草稿没有实体，也没有任何边界线 / 末端把手。
        expect(() => midiSource("MidiItemBoundary.tsx")).toThrow();
        expect(() => midiSource("MidiItemEndBand.tsx")).toThrow();
    });

    /*
     * ★ 轨道选择器的标题由**模式**决定，不由"目标"决定。
     *
     * 用户报障的第 6 条引用的那句原文 ——「导入 MIDI 为音高参考块」—— 就是旧实现
     * 在「MIDI 片段」目标下仍然显示音高参考块标题的产物：标题分支按 `currentTarget`
     * 分，而 `midiTake` 与 `pitchRef` 共用了同一支。目标本身已经是对话框里的一个
     * 控件，标题再复述一遍只会复述错。
     */
    it("G-PICKER-ONE-JOB：轨道选择器只挑轨道，标题由模式决定", () => {
        const dialog = source(join("components", "layout", "MidiTrackSelectDialog.tsx"));
        for (const dead of [
            "midi_import_clip_title",
            "midi_import_clip_desc",
            "midi_create_clip",
        ]) {
            expect(dialog, "对话框里还有按目标分叉的旧文案：" + dead).not.toContain(dead);
        }
        /*
         * 【门禁从"有目标控件"翻转为"没有目标概念"】目标 / 角色 / tempo map
         * 都已经搬走：角色是内容属性，tempo map 是工程级命令。选择器里再出现
         * 这三个词，就说明有分支被搬回来了。
         */
        for (const gone of ["importTarget", "pitchRef", "midiTake"]) {
            expect(dialog, "轨道选择器里又出现了导入目标概念：" + gone).not.toContain(gone);
        }
        // 标题 / 描述 / 主按钮读同一张 mode 表。
        expect(dialog).toContain("MODE_TEXT");
        expect(dialog).toContain("tf(text.title)");
        expect(dialog).toContain("tf(text.button)");
        expect(dialog).toContain("split:");
    });

    /*
     * ★ 2026-12-08 的第一组：**一个时间域**（I15 / G-ONE-WINDOW）。
     *
     * 编辑器的 x 轴是 take 源域秒；`clip.lengthSec` 是工程域秒。两者只在
     * rate = 1、sourceStart = 0、不裁剪、不 Loop 时恰好相等 —— 旧实现拿后者直接
     * 与 `note.startSec` 比较，于是变速 / 裁剪 / 倒放 / Loop 的片段上边界线、
     * 越界阴影、fitLength、zoomToFit 全部错位。
     *
     * 这条门禁钉的是"**只有一个翻译点**"：除 `midiItemTarget`（解析窗口）、
     * `midiEditorTarget`（把绑定 Take 投影成窗口）与 `useMidiTransport`（定位
     * 播放头，本来就是工程域）之外，任何文件都不许直接读 `clip.lengthSec`；
     * 边界必须从 `consumption` / `itemBoundsOf` 来。
     */
    it("G-ONE-WINDOW：工程长度只在三个时间域翻译点出现", () => {
        // useMidiTransport 算的是"播放头跳到片段末尾"的工程位置，从不与音符比较；
        // midiEditorTarget 是**唯一**把 Clip 字段翻译成 Take 窗口的地方。
        const allowed = new Set([
            "midiEditorTarget.ts",
            "midiItemTarget.ts",
            "useMidiTransport.ts",
        ]);
        const offenders: string[] = [];
        for (const name of midiProductFiles()) {
            if (allowed.has(name)) continue;
            const code = stripSourceComments(midiSource(name));
            if (/clip\.lengthSec/.test(code)) offenders.push(name);
        }
        expect(offenders, "clip.lengthSec 必须经 ClipConsumption 投影（I15）").toEqual([]);

        // 翻译点自己必须仍然读它，否则上面那条是空的。
        expect(stripSourceComments(midiSource("midiItemTarget.ts"))).toContain(
            "boundary.lengthSec",
        );
        expect(stripSourceComments(midiSource("midiItemTarget.ts"))).toContain(
            "resolveClipConsumption(",
        );

        /*
         * 【为什么这里查的是"没有 readRegion"】画布画的是 **take**，不是"这条片段
         * 取用的那一段"。它一旦读回一个区间，就必然要拿那个区间做压暗 / 打斜线 /
         * 换透明度 —— 而那三件事都在说"这块不属于你"。画布只画音符。
         */
        const canvas = stripSourceComments(midiSource("MidiEditorNotesCanvas.tsx"));
        expect(canvas, "画布又读回一个区间了").not.toContain("readRegion");
        expect(canvas, "画布又画区外遮罩了").not.toContain("consumeMask");
        /*
         * 夹取只发生在漏斗里：插入走"放不下就丢"，变换走"钉进时间范围"。
         * 两条都在 `midiEditorState`，因为边界只有 [0, MIDI_TIME_MAX_SEC] 这一处。
         */
        const state = stripSourceComments(midiStateSource());
        expect(state).toContain("pinNotesToTimeRange(");
        expect(state).toContain("clampNotesToTimeRange(");
        expect(state).toContain("MIDI_TIME_MAX_SEC");
        // 新建音符必须与手势预览收**同一个**边界（没有第二个参数可传）。
        const commands = stripSourceComments(commandActionsSource());
        const createNoteAt = commands.slice(
            commands.indexOf("export function createNoteAt("),
            commands.indexOf("export function selectAdjacentNote("),
        );
        expect(createNoteAt, "createNoteAt 没找到").not.toBe("");
        expect(createNoteAt, "新建音符又按片段窗口截断了").not.toContain("consumption.passEndSec");
        expect(createNoteAt, "新建音符又收了一个派生边界").not.toContain("editBounds");
        expect(stripSourceComments(midiSource("MidiEditorArea.tsx"))).not.toContain(
            "readItemWindow",
        );
    });

    /*
     * ★ 2026-12-08 的第二组：**一张音乐网格**（I18 / G-ONE-GRID）。
     *
     * 显示走 `buildTimelineTicks`（认 Tempo Map、认 Swing），编辑走
     * `gridSecFor(editorBpm, grid)`（常量、直线）。Swing 一开，"看到的格子"与
     * "吸到的格子"必然错开。现在吸附 / 绘制 / 量化 / 控制器点共用 `MidiMusicalGrid`；
     * 片段末端另用 `MidiProjectGrid`，两者不得互换。
     */
    it("G-ONE-GRID：编辑网格只有一张，且没有裸 gridSec 乘法", () => {
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 又用回了常量网格").not.toContain("gridSecFor(");
            expect(code, name + " 又出现了裸 gridSec 吸附").not.toMatch(
                /snapSec\([^)]*,\s*gridSec\s*\)/,
            );
            expect(code, name + " 又用除法算格点").not.toMatch(
                /Math\.round\([^)]*\/\s*gridSec\s*\)/,
            );
        }
        // 三个入口收的是网格对象，不是秒数。
        for (const name of ["midiSnapLatch.ts", "midiNotePlans.ts", "midiExpressionEdit.ts"]) {
            expect(stripSourceComments(midiSource(name)), name).toContain("MidiMusicalGrid");
        }
        // 编辑网格只有音乐网格；片段末端不再有第二张工程网格。
        const derived = stripSourceComments(midiSource("useMidiEditorDerived.ts"));
        expect(derived).toContain("createMidiMusicalGrid");
        expect(derived).not.toContain("createMidiProjectGrid");
    });

    /*
     * ★ 2026-12-10 的第一组：**播放头只有一个落点判据**（I27）。
     *
     * 四个消费者（标尺线 / 标尺箭头 / lane 线 / 画布线）各写各的判据时，它们不会
     * 同时错 —— 于是"画布没了、标尺还在"，或者"源域没有值时标尺线停在旧像素"。
     * 后一种就是用户报的残影：它不是"忘了擦"，是"两条写入路径只有一条在擦"。
     *
     * 这条门禁钉两件事：
     * 1. 驱动与叠加层都必须调 `planMidiPlayhead(`；
     * 2. 它们都不许再自己写边缘判据（`left < -1` 这种）。
     */
    it("G-PLAYHEAD-ONE-PLACEMENT：播放头只有一个落点判据", () => {
        for (const name of ["MidiPlayheadDriver.tsx", "MidiPlayheadOverlay.tsx"]) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 没有走共享落点判据").toContain("planMidiPlayhead(");
            expect(code, name + " 又自己写了一遍视口边缘判据").not.toMatch(/left\s*[<>]\s*-?\d/);
        }
        // 判据本身必须是纯函数：不读 DOM、不读 DPR、不自己算线宽。
        const placement = stripSourceComments(midiSource("midiPlayheadPlacement.ts"));
        expect(placement).toContain("export function planMidiPlayhead(");
        expect(placement).toContain("export function applyPlayheadDom(");
        expect(placement).not.toContain("readDevicePixelRatio");
        expect(placement).not.toContain("document.");
        // 两个分支都要表态：只写 left 不写 display 就是残影。
        expect(placement).toContain('el.style.display = "none"');
        expect(placement).toContain('el.style.display = ""');
        // 挂载首帧必须显式同步一次（订阅只保证"下一次"）。
        expect(stripSourceComments(midiSource("MidiPlayheadDriver.tsx"))).toContain(
            "React.useLayoutEffect(",
        );
    });

    /*
     * ★ 2026-12-10 的第二组：**片段末端只有一个数**（I23）。
     *
     * "片段到哪儿结束"曾经有四个互不相干的答案：边界层画 `sourceEndSec`、末端
     * 手柄把锚点放 `sourceEndSec`、消费窗口用 `[ss, se]`、收口到内容用
     * `maxEnd - ss`。前三者在**正放非 Loop** 上恰好一致 —— 所以这个错误只在
     * 倒放片段（边界线画在起点那一侧）和 Loop 片段（拖长之后第 2 圈被当成越界）
     * 上可见。
     *
     * 门禁钉的是形状：两个"末端"消费者都必须读 `midiItemEndSourceSec`，
     * 而"末端不能拖"的三种理由必须只剩一种。
     */
    it("G-ITEM-END-ONE-NUMBER：末端读数与把手一起消失", () => {
        for (const name of [
            "MidiItemBoundary.tsx",
            "MidiItemEndBand.tsx",
            "MidiItemEndBand.test.tsx",
        ]) {
            expect(() => midiSource(name), name + " 仍然存在").toThrow();
        }
        const toolbar = stripSourceComments(midiSource("MidiEditorToolbar.tsx"));
        expect(toolbar).not.toContain("midi_item_end");
        expect(toolbar).not.toContain("midi_readout_length");
    });

    /*
     * ★ 2026-12-10 的第三组：**吸附瞬态有主人**（I24）。
     *
     * 工具条的吸附按钮曾经只有一个亮度来源：`snapEnabled`。用户按住免吸附键开始
     * 拖动时，那个值仍然为真 —— 按钮亮着，这一次拖动却一个格都不吸。反过来，
     * MIDI 的手势收尾会去清**时间轴**的吸附竖线，因为登记表里只有一个深度。
     *
     * 门禁钉两件事：登记表按主人分域（并且只有时间轴能清时间轴的高亮）；MIDI 的
     * 三个手势入口都必须成对登记，按钮只读"有效"这一个值。
     */
    it("G-SNAP-GESTURE-SCOPED：吸附瞬态按主人分域，按钮读的是自己那一份", () => {
        const snap = stripSourceComments(source(join("utils", "timelineSnapping.ts")));
        expect(snap).toContain('export type SnapGestureOwner = "timeline" | "midi";');
        expect(snap).toContain("const snapGestureDepth: Record<SnapGestureOwner, number>");
        // 只有时间轴的手势能把时间轴的高亮清掉（MIDI 不许替别人擦桌子）。
        expect(snap).toContain('owner === "timeline" && snapGestureDepth.timeline === 0');

        /*
         * MIDI 的**编辑**手势入口：登记与收口必须成对出现。
         *
         * 【为什么 `midiRulerSeek.ts` 不在名单里了】标尺拖动是**导航**，它不吸附
         * 任何东西（I30）。旧实现登记了 `beginSnapGesture("midi")`，于是拖标尺时
         * 工具条的吸附按钮翻灰 —— 一个"正在吸附"的视觉承诺，而这次拖动一个格点
         * 都不会吸。导航登记吸附手势本身就是那个谎。
         */
        for (const name of ["midiInteractionScope.ts"]) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 没有登记 MIDI 吸附手势").toContain('beginSnapGesture("midi")');
            expect(code, name + " 登记了却没有收口").toContain('endSnapGesture("midi")');
        }
        const rulerSeek = stripSourceComments(midiSource("midiRulerSeek.ts"));
        expect(rulerSeek, "标尺拖动是导航，不该登记吸附手势").not.toContain("SnapGesture");
        expect(rulerSeek, "标尺拖动不该清吸附高亮（它没有画过）").not.toContain(
            "clearSnapHighlights",
        );

        // 按钮只有一个亮度来源，且它来自"有效"而不是"开关"。
        const menu = stripSourceComments(midiSource("MidiSnapMenu.tsx"));
        expect(menu).toContain("data-hs-midi-snap-effective");
        expect(menu).toContain("active={effective}");
        expect(menu).not.toContain("active={enabled}");

        // 求值点只有一个：手势（自己那一份）+ 修饰键 + 同一条 computeEffectiveSnap。
        const visual = stripSourceComments(midiSource("midiSnapVisual.ts"));
        expect(visual).toContain('isSnapGestureActive("midi")');
        expect(visual).toContain("computeEffectiveSnap(");
        expect(visual).toContain("isModifierActive(");
        // 工具条不许自己再写一条吸附不等式。
        expect(stripSourceComments(midiSource("MidiEditorToolbar.tsx"))).not.toContain(
            "computeEffectiveSnap(",
        );

        // 修饰键的说明只在设置对话框里说一次（工具条上不再有那句提示）。
        expect(stripSourceComments(midiSource("MidiEditorToolbar.tsx"))).not.toContain(
            "midi_snap_modifier_hint",
        );
        expect(stripSourceComments(midiSource("MidiSettingsDialog.tsx"))).toContain(
            "midi_settings_snap_modifier",
        );
    });

    /*
     * ★ 2026-12-10 的第四组：**准入与效果同源**（I25）。
     *
     * `selectionChannels` 的 `useMemo` 依赖过 `baseNotes()` 与 `selectedIndices()` ——
     * 两者都是"读 ref 的稳定回调"，身份恒定。拿它们当依赖等于宣布"选区不会变"：
     * 选中三枚通道 2 的音符，菜单里的"仅以选中通道为来源"仍然灰着，而快捷键走另一
     * 条路径真的动手了。同一条病还有第二个出口：命令层自己又扫了一遍下标算掩码。
     */
});
