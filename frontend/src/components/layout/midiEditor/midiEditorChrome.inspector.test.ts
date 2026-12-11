/**
 * 音高来源 / 检查器 / 身份（从 `midiEditorChrome.test.ts` 拆出，见 I639）。
 *
 * 拆分只按表面分组，不改断言：失败时文件名直接说明是哪一块表面。
 */
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { AXIS_W, PARAM_EDITOR_BOTTOM_BAR_PX } from "../pianoRoll/constants";
import {
    ROOT,
    MIDI_DIR,
    midiProductFiles,
    walkSources,
    countMatches,
    corpusTokenCounts,
    sourceFiles,
    strippedSource,
    source,
    midiSource,
    midiGestureSource,
    midiViewportSource,
    midiProductTree,
    stripSourceComments,
} from "../../../test/midiEditorChromeHarness";
describe("音高来源只有一个模型（I20）", () => {
    /** 仓库根：vitest 的 cwd 是 `frontend/`。 */
    const repo = join("..");
    const kernelSrc = join(repo, "backend", "hifishifter-kernel", "src");
    const read = (path: string) => readFileSync(path, "utf8");

    it("midi_extract.rs 不存在（提取不再搬家）", () => {
        expect(existsSync(join(kernelSrc, "state", "midi_extract.rs"))).toBe(false);
    });

    it("MidiTakeRole 只出现在迁移代码里", () => {
        const offenders: string[] = [];
        for (const file of walkSources(kernelSrc)) {
            if (file.endsWith("midi_take.rs")) continue;
            const text = read(file);
            if (/MidiTakeRole/.test(text)) offenders.push(file);
        }
        // 插件侧的旧存档迁移也允许读它（一次性，随后清空）。
        const allowed = ["state_channel.rs"];
        expect(
            offenders.filter((file) => !allowed.some((name) => file.endsWith(name))),
            "MidiTakeRole 是只读迁移类型，新代码不得再读它",
        ).toEqual([]);
    });

    it("压平只有一份实现（midi_take.rs）", () => {
        const offenders: string[] = [];
        for (const file of walkSources(kernelSrc)) {
            if (file.endsWith("midi_take.rs")) continue;
            if (/flatten_with|flatten_to_note_events/.test(read(file))) offenders.push(file);
        }
        expect(offenders, "第二份 flatten 必然与内核漂移").toEqual([]);
    });

    it("前端不再有第二份压平或第二棵音高参考树", () => {
        expect(existsSync(join(MIDI_DIR, "MidiPitchReferenceDialog.tsx"))).toBe(false);
        expect(existsSync(join(MIDI_DIR, "MidiPitchReferenceExtractDialog.tsx"))).toBe(false);
        expect(existsSync(join(ROOT, "features", "midiEditor", "pitchReference.ts"))).toBe(false);
        expect(existsSync(join(ROOT, "features", "midiEditor", "pitchReferenceExtract.ts"))).toBe(
            false,
        );
        expect(existsSync(join(MIDI_DIR, "MidiPitchSourceDialog.tsx"))).toBe(false);
        expect(existsSync(join(MIDI_DIR, "MidiPitchSourceBakeDialog.tsx"))).toBe(true);
    });

    it("派生线只有一份投影：逐段几何已被帧曲线取代", () => {
        /*
         * 第五轮之前这里还有第二个文件（`midiPitchSourcePaint`）自己算"段到线"的
         * 几何，两个缺陷（空隙连成斜线、线画在行下缘）都出自它。现在只剩三层：
         * `pitchRow`（规则）→ `pitchCurve`（帧）→ `pitchLinePath`（折线）。
         */
        expect(existsSync(join(MIDI_DIR, "midiPitchSourcePaint.ts"))).toBe(false);
        /*
         * 三层仍各只有一份：规则（`derivePitchRow`）→ 帧（`getCachedMidiCurve`）→
         * 折线（`planPitchLine`）。它们现在住在 `midiCanvasLayers` —— 画布的
         * 非音符图层从 `MidiEditorNotesCanvas` 拆了出去，判据跟着它走。
         */
        const layers = read(join(MIDI_DIR, "midiCanvasLayers.ts"));
        expect(layers).toContain("planPitchLine");
        expect(layers).toContain("derivePitchRow");
        expect(layers).toContain("getCachedMidiCurve");
        const canvas = read(join(MIDI_DIR, "MidiEditorNotesCanvas.tsx"));
        expect(canvas).toContain("paintPitchSourceLine(");
    });
});

describe("MIDI 编辑器与参数编辑器的 chrome 同源 · 二", () => {
    it("★ 命令只有一张表：菜单 / 快捷键都由注册表生成", () => {
        /*
         * 旧实现有四份手写清单：1273 行的 `switch`、按组手写的菜单项、再抄一遍的
         * 菜单栏段、以及一张"为什么这条没进菜单栏"的豁免表。四份互相校验靠人，
         * 于是"菜单能做、快捷键不能""能力关了但按钮还在"每加一条命令都会复发。
         */
        const stripComments = (text: string) =>
            text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
        const specs = midiSource("midiCommandSpecs.ts");
        /*
         * 装配点只负责"齐不齐"：`satisfies Record<…>` 保证联合的每个成员都在。
         * "有没有多余的键"由每个主题文件各自的 `Partial` 约束在**写下的那一刻**挡住
         * （对象字面量的多余属性检查），因此两张网各管一个方向。
         */
        expect(specs).toContain("satisfies Record<MidiEditCommand, MidiCommandSpec>");
        for (const group of [
            "edit",
            "transform",
            "file",
            "velocity",
            "select",
            "view",
            "pitchSource",
            "lane",
        ]) {
            expect(
                midiSource(join("midiCommands", group + ".ts")),
                group + " 的命令文件不再逐条校验键名",
            ).toContain("as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>");
        }
        // 豁免表与键位映射表由注册表生成（不是第四、第五份清单）。
        expect(specs).toContain("export const MIDI_COMMAND_ACTION_IDS");

        // 命令层不再是一个上千行的 switch。
        const commands = stripComments(midiSource("useMidiCommands.ts"));
        expect(commands).not.toContain("switch (");
        expect(commands).toContain("midiCommandSpec(command).run(");
        // 方案的目标是 < 200 行；留几行余量给格式化。
        expect(commands.split("\n").length).toBeLessThan(210);

        // 右键菜单由注册表生成：不再手写 command: "…" 清单。
        const menuModel = stripComments(midiSource("midiMenuModel.ts"));
        expect(menuModel).toContain("midiCommandSpec");
        const menuLayout = stripComments(midiSource("midiMenuLayout.ts"));
        // 唯一允许的字面量是值域表：三条值域（通道 / 力度档 / 控制器值）各自
        // 指向一条命令，取值与标签偏移都写在表里，不在排版表里。
        expect((menuLayout.match(/command: "/g) ?? []).length).toBeLessThanOrEqual(3);
        expect(menuLayout).toContain("VALUE_SUBMENUS");

        // 命令词表只有一处声明。
        for (const name of midiProductFiles()) {
            if (name === "midiCommandSpecs.ts") continue;
            expect(stripComments(midiSource(name)), name).not.toContain(
                "export type MidiEditCommand =",
            );
        }
    });

    it("★ 编辑菜单不再发布 / 读取 MIDI 面板状态", () => {
        expect(existsSync(join(MIDI_DIR, "midiMenuBarSection.ts"))).toBe(false);
        expect(existsSync(join(MIDI_DIR, "midiEditorCommandState.ts"))).toBe(false);
        const panel = midiSource("MidiEditorPanel.tsx");
        expect(panel).not.toContain("setMidiEditorUi");
        expect(panel).not.toContain("registerMidiPlayheadReader");
        expect(source("components/layout/MenuBar.tsx")).not.toContain("midiEditorUi");
    });

    it("★ 手势只有一张表：移动与收尾按种类穷尽", () => {
        /*
         * 旧实现是 900 多行 hook 里的一条 `if (gesture.kind === …)` 长链 —— 移动一条、
         * 收尾一条，两处各自 10 个分支。读的人要同时记住两张分支表才知道"拖到一半
         * 按 Esc 会怎样"，加一种手势要改两个地方、漏一个也不会有任何报错。
         */
        const table = midiSource("midiGestureTable.ts");
        const gesture = midiGestureSource();
        // 穷尽性：联合的每一种 kind 都必须有一条，且每条只接受自己那一支的类型。
        expect(table).toContain('satisfies { readonly [K in MidiGesture["kind"]]');
        /*
         * 卷帘表只收**卷帘**手势；力度三种与控制器三种在行栈表里（见
         * `midiLaneGestureTable`）。两张表各自穷尽自己的联合。
         */
        const kindRow = (kind: string) => new RegExp('^\\s+"?' + kind + '"?: \\{$', "m");
        for (const kind of [
            "empty",
            "draw",
            "move",
            "resize-left",
            "resize-right",
            "copy-move",
            "erase",
            "menu",
        ]) {
            expect(table, "卷帘手势表里缺少 " + kind).toMatch(kindRow(kind));
        }
        const laneTable = midiSource("midiLaneGestureTable.ts");
        // Prettier 会把 `satisfies {` 拆行，因此只钉"按 kind 穷尽的映射"这一句。
        expect(laneTable).toContain("satisfies {");
        expect(laneTable).toContain('[K in MidiLaneGesture["kind"]]');
        for (const kind of [
            "velocity",
            "velocity-ramp",
            "velocity-paint",
            // 控制器行与卷帘音符**同一套语法**：空白按下先进入"还没决定"的一支，
            // 越过 4px 才升级成绘制；按在点上先进入"选中"，拖动才移动。
            "expression-empty",
            "expression-stroke",
            "expression-point",
            "expression-erase",
        ]) {
            expect(laneTable, "行栈手势表里缺少 " + kind).toMatch(kindRow(kind));
        }
        // 两张表 = 两个联合：卷帘表里不得再出现力度 / 控制器手势。
        expect(table).not.toContain('"velocity":');
        expect(table).not.toContain("expression-stroke");
        // 状态机只做派发，不再按种类写 if 链（头注解释旧实现，断言只看代码）。
        const machine = midiSource("useMidiEditorGestures.ts");
        const machineCode = stripSourceComments(machine);
        expect(machineCode).not.toMatch(/if \(gesture\.kind === /);
        expect(machineCode).not.toMatch(/switch \(gesture\.kind\)/);
        expect(machineCode).toContain("MIDI_GESTURE_TABLE[gesture.kind]");
        // 越过阈值的那一次副作用（光标 / 多选收拢）也住在表里。
        expect(table).toContain("onDragStart?: (gesture: G");
        expect(gesture).toContain("function collapseSelectionOnDrag");
        expect(table).toContain("function beginRightDrag");
        expect(machineCode).toContain("handler.onDragStart?.(");
        /*
         * 状态机保持薄：悬停真值与边缘滚屏都已拆出去。
         *
         * 【为什么是 440 而不是 430】本轮给它加了两样东西：一条
         * `midiGestureExtendsTime` 判据（只有会产生更远内容的手势才推可滚上限）
         * 与它的一行说明。真正防"状态机变胖"的是上面那三条**结构性**断言
         * （没有按 kind 的 if 链 / 只有一张派发表 / onDragStart 也住在表里）——
         * 行数只是它们的一个粗略代理，别让它拦住一条正确的新判据。
         */
        expect(machine.split("\n").length).toBeLessThan(440);
        // 三条优先级住在纯函数里（Alt > 中键 > 右键 > 左键）。
        expect(midiSource("midiGesturePlanner.ts")).toContain(
            "export function resolveMidiGestureKind",
        );
        expect(midiSource("midiGesturePlanner.test.ts")).toContain("按下的优先级");
    });

    it("★ 菜单只有一个条目类型：MIDI 不再有第二套菜单数据", () => {
        /*
         * 旧实现有自己的 `MidiMenuEntry`，外加一个 `toMenuSpecs` 适配层把它搬成
         * `AppMenuItemSpec`：两份字段一一对应，于是"适配层忘了搬一个字段"永远只能
         * 靠人眼发现（`description` 就是这样在时间轴菜单里被漏掉过一次）。
         *
         * 现在模型直接产出 `AppMenuItemSpec`，分隔线收敛也只有共享的一份。
         */
        for (const name of midiProductFiles()) {
            // 头注里**解释**了旧实现，因此断言必须看剥掉注释的代码。
            const text = stripSourceComments(midiSource(name));
            expect(text, name + " 又定义了第二套菜单条目类型").not.toContain(
                "interface MidiMenuEntry",
            );
            expect(text, name + " 又出现了适配层").not.toContain("toMenuSpecs");
            expect(text, name + " 又出现了本地分隔线收敛").not.toContain("collapseMidiMenuEntries");
        }
        expect(midiSource("midiMenuModel.ts")).toContain("AppMenuItemSpec");
        /*
         * 控制器行菜单**不再有第二棵树**（F-03 / I16）：`midiLaneContextMenu.ts`
         * 是 193 行手写条目清单，键名 / 标签 / 顺序 / 分隔线 / 禁用条件全在注册表
         * 之外。它已经删除 —— 四个控制器行表面现在只是同一棵树的另外四个表面。
         */
        expect(existsSync(join(MIDI_DIR, "midiLaneContextMenu.ts"))).toBe(false);
        // 收敛规则只有一份，住在共享菜单原语里。
        expect(source("ui/menuSpecs.ts")).toContain("export function collapseMenuSeparators");
        // 音符 / 空白 / 控制器行三处菜单走同一个渲染器。
        // 菜单原语只在唯一入口里出现（G-MENU-PORTAL 的判据，见 Task 20）。
        expect(midiSource("MidiContextMenu.tsx")).toContain("AppContextMenu");
        expect(midiSource("MidiEditorPanel.tsx")).toContain("<MidiEditorMenu");
    });

    it("★ 工具条上的按钮一律不进 Tab 序（与参数编辑器同一条）", () => {
        /*
         * 同一条工具条里混两套 Tab 序，用户按 Tab 会在半途掉进"某个按钮"，再按一次又
         * 跳出去。参数编辑器的判据是"工具条上的按钮全部 `tabIndex={-1}`"：它们是
         * "用快捷键或鼠标操作的工具"，不是表单控件。
         */
        const toolbar = midiSource("MidiEditorToolbar.tsx");
        /*
         * 【为什么按"起点切片"而不是正则配整段】按钮里有 `icon={<SliderIcon />}` 这类
         * 嵌套 JSX，非贪婪匹配会停在那个内层 `/>` 上，切出一段没有 tabIndex 的假样本。
         * 从每个按钮的起点切到下一个按钮的起点，才是"整个元素"。
         */
        const starts = [...toolbar.matchAll(/<(?:AppIconButton|TransportIconButton)\b/g)].map(
            (match) => match.index ?? 0,
        );
        expect(starts.length).toBeGreaterThan(3);
        for (let index = 0; index < starts.length; index += 1) {
            const segment = toolbar.slice(starts[index], starts[index + 1] ?? toolbar.length);
            expect(segment, "工具条按钮必须 tabIndex={-1}").toContain("tabIndex={-1}");
        }
    });

    it("★ 控制器行按钮：左键显隐、右键菜单（左键绝不打开菜单）", () => {
        const toolbar = midiSource("MidiEditorToolbar.tsx");
        // 左键做的是显隐；`setLaneOpen` 只能出现在 onContextMenu 里。
        expect(toolbar).toContain("setLaneVisible");
        const onClickBlocks = toolbar
            .split("onClick={")
            .slice(1)
            .map((chunk) => chunk.slice(0, chunk.indexOf("}")));
        expect(onClickBlocks.some((block) => block.includes("setLaneOpen"))).toBe(false);
        expect(toolbar).toContain("onContextMenu");
    });

    it("★ 通道过滤按钮同样：左键切换、右键矩阵", () => {
        const toolbar = midiSource("MidiEditorToolbar.tsx");
        expect(toolbar).toContain("toggleChannelFilter");
        const onClickBlocks = toolbar
            .split("onClick={")
            .slice(1)
            .map((chunk) => chunk.slice(0, chunk.indexOf("}")));
        expect(onClickBlocks.some((block) => block.includes("setChannelOpen"))).toBe(false);
    });

    it("★ 控制器行菜单里没有「隐藏」，只读标注只由往返能力位决定", () => {
        const menu = midiSource("midiLaneMenu.ts");
        expect(menu).not.toContain("lane-none");
        expect(menu).not.toContain("midi_lane_none");
        /*
         * 控制器行可写之后，"只读"不再是这条菜单的固定事实：它只在
         * `notesAndControllersOnly`（含 sys_ex / meta）时出现。写死
         * `midi_readonly_host` 会让可写形态也标着"只读" —— 谎报能力。
         */
        expect(menu).toContain("notesAndControllersOnly");
        expect(menu).toContain("midi_lane_roundtrip_partial");
        expect(menu).not.toContain("midi_readonly_host");
    });

    it("★ 读数受「弹出展示参数」控制，且走共享原语", () => {
        // 开关只有一处来源：会话里的 showParamValuePopup。
        expect(midiSource("useMidiEditorModel.ts")).toContain("showParamValuePopup");
        // MIDI 与参数编辑器取**同一个**类名常量，不再各写一份 Tailwind 串。
        const readout = midiSource("MidiReadout.tsx");
        expect(readout).toContain("READOUT_OVERLAY_CLASS");
        const shared = source("components/layout/shared/readoutOverlay.ts");
        expect(shared).toContain("bg-qt-panel");
        expect(shared).toContain("text-qt-xs");
        // 参数编辑器也必须消费同一份原语（否则又是两份实现）。
        const editorArea = source("components/layout/pianoRoll/panel/EditorArea.tsx");
        expect(editorArea).toContain("READOUT_OVERLAY_CLASS");
        expect(editorArea).toContain("readoutTransform");
        expect(editorArea).not.toContain("pointerOverlayStyle");
    });

    it("★ 没有裸秒读数（调试输出不是产品文案）", () => {
        for (const name of [
            "useMidiEditorModel.ts",
            "MidiVelocityLane.tsx",
            "MidiExpressionLane.tsx",
            "MidiEditorKeys.tsx",
        ]) {
            const text = midiSource(name);
            expect(text, `${name} 里还有 toFixed(3) 形式的读数`).not.toContain("toFixed(3)");
        }
    });

    it("★ 内核只有一个写入者：没有 zoomBy / scrollBy / setScroll", () => {
        const kernel = midiSource("midiViewportKernel.ts");
        expect(kernel).toContain("commit(target: MidiViewportCommit): MidiFrame;");
        for (const symbol of ["zoomBy", "zoomVerticalBy", "scrollBy", "setScroll"]) {
            expect(kernel, `内核不该再有策略入口 ${symbol}`).not.toContain(symbol + "(");
        }
    });

    it("★ 缩放的算术在纯函数里（不碰 DOM），且每次写入都带 reason", () => {
        const viewport = midiViewportSource();
        for (const name of ["planZoom", "planZoomVertical", "planScrollTo", "planFitRange"]) {
            expect(viewport).toContain(`export function ${name}`);
        }
        // 规划函数是纯的：不认识 scroller / DOM。
        const planners = viewport.slice(viewport.indexOf("export function planZoom("));
        expect(planners).not.toContain("scroller");
        expect(planners).not.toContain("getBoundingClientRect");
        // 写入目标必须带 reason（事务、诊断与门禁都读它）。
        expect(viewport).toMatch(/readonly reason: MidiViewportReason;/);
    });

    it("★ 缩放必须走事务：内核写入发生在 layout effect 里", () => {
        const hook = midiSource("useMidiViewportState.ts");
        // 合帧 → 一次不可中断的提交 → layout effect 落地。
        expect(hook).toContain("flushSync");
        expect(hook).toContain("requestAnimationFrame");
        expect(hook).toContain("kernel.commit(pending)");
        expect(hook).toMatch(
            /useLayoutEffect\(\(\) => \{\s*if \(!commitArmedRef\.current\) return;/,
        );
    });

    /*
     * ★ 2026-12-03 的第二组：**死代码与未本地化的文案**。
     *
     * D13/D14 的共同特征是"代码看起来有、实际没人用"：第二套命中测试（按秒容差、
     * floor 音高）、第二套创建/移动/缩放、只服务测试的导出。它们不是类型错误，
     * 也不会被任何用例覆盖 —— 任何人 import 错一个就得到"点不准"。
     *
     * D15 的共同特征是"文案在代码里拼"：全角冒号、裸秒、裸 BPM、min/maj。
     * 五语言界面里它们永远只有一种写法。
     */
    it("★ 没有硬编码的全角冒号与裸单位（本地化只走模板键）", () => {
        const banned = ['"："', "toFixed(3)", '" s"'];
        for (const name of midiProductFiles()) {
            const text = midiSource(name);
            for (const marker of banned) {
                expect(
                    text.includes(marker),
                    name + " 里出现了 " + marker + " —— 文案必须走 tVars 模板键与时间格式化器",
                ).toBe(false);
            }
        }
    });

    /*
     * ★ 零消费者导出（D13 / D14 的复发防线）。
     *
     * 判据是"**真的没人用**"，而不是"没有被测试用"：模块内部自用也算消费者（一个
     * 常量在自己的模块里被取模用到，就没必要为了它编一条豁免）。只有既不跨文件、
     * 也不在本文件里出现的导出才算死代码。
     *
     * 豁免清单必须逐条写理由 —— 一条无理由的豁免等于把门禁关掉一格。
     */
    it("★ MIDI 目录里没有零消费者的导出", () => {
        const EXEMPT: Record<string, string> = {
            noteHandles: "阶段 0 只加不接：handle 体系在阶段 1 接线后删除本豁免",
            handleAt: "阶段 0 只加不接：handle 体系在阶段 1 接线后删除本豁免",
            indicesOfHandles: "阶段 0 只加不接：handle 体系在阶段 1 接线后删除本豁免",
            handlesOfIndices: "阶段 0 只加不接：handle 体系在阶段 1 接线后删除本豁免",
            remapHandles: "阶段 0 只加不接：handle 体系在阶段 1 接线后删除本豁免",
            // 不是死代码，是**规格**：它记录"哪些命令刻意不进任何菜单、为什么"。
            // 读者是门禁 `midiMenuBarSection.test.ts`（G9 的完备性断言）与下一个
            // 加命令的人；产品代码里再有一个读者反而是错的（它不该影响渲染）。
        };
        const corpusCounts = corpusTokenCounts();
        const offenders: string[] = [];
        /*
         * 目录级扫描（含拆分出来的子目录）：注册表 / 命令实现 / 手势处理器都已经
         * 搬进 `midiCommands/` 与 `midiCommandActions/`，只扫顶层会让它们整片消失
         * 在门禁之外 —— 而"拆出去的文件没人管"正是这类门禁最常见的失效方式。
         */
        for (const name of midiProductTree()) {
            const text = midiSource(name);
            // 只查**运行时**导出（函数 / 常量 / 类）。类型与接口是编译期契约：
            // 它们常常只在实现里以对象字面量的形式被用到，名字根本不出现。
            const re = /^export\s+(?:async\s+)?(?:function|const|let|class)\s+([A-Za-z0-9_]+)/gm;
            let match: RegExpExecArray | null;
            while ((match = re.exec(text)) != null) {
                const symbol = match[1]!;
                if (symbol in EXEMPT) continue;
                // 本文件里除声明之外还有引用 ⇒ 模块内部自用，不算死代码。
                if (countMatches(text, symbol) > 1) continue;
                // 语料里的出现次数减去本文件里的声明与自用；剩下的才是"别人在用"。
                const elsewhere = (corpusCounts.get(symbol) ?? 0) - countMatches(text, symbol);
                if (elsewhere > 0) continue;
                offenders.push(name + ": " + symbol);
            }
        }
        expect(
            offenders,
            "这些导出没有任何消费者（跨文件或本文件自用都没有）。删掉它，或把它接上真实调用点",
        ).toEqual([]);
    });
    /*
     * ★ 2026-12-03 的第三组：**身份、绘制时序、内容盒**。
     *
     * 这三条都不是类型错误，也都"看起来在工作"：
     * - 选中态从来没上过屏（状态存 handle、绘制查值键）；
     * - 画布永远读上一次提交的 data（passive 赋值 + layout 绘制）；
     * - 首次打开时 spacer 没有尺寸（内容盒只由 commit 写）。
     */
    it("★ 绘制层不得自己拼身份键（只收下标）", () => {
        for (const name of [
            "MidiEditorNotesCanvas.tsx",
            "MidiVelocityLane.tsx",
            "MidiExpressionLane.tsx",
        ]) {
            const text = midiSource(name);
            for (const symbol of ["noteKey", "noteId", "midiNoteIdentity"]) {
                expect(
                    text.includes(symbol),
                    name + " 里出现了 " + symbol + " —— 绘制层只允许收 ReadonlySet<number>",
                ).toBe(false);
            }
        }
    });

    it("★ 七块画布都走同一个图层原语（DPR / 尺寸 / 订阅 / 提交后重绘）", () => {
        /*
         * 旧实现每块画布各写一遍同样的 25–35 行：量尺寸、算设备像素、改 backing
         * store、取上下文、设变换、清屏、注册订阅、在 layout 阶段画第一帧。抄六遍的
         * 后果不是"代码难看"，而是**时序可能不一样**：有一块把 `dataRef` 的赋值放进
         * passive effect，于是它永远画上一帧的数据。
         *
         * 现在只有 `shared/canvasLayer` 知道这些事；画布只提供"画什么"。
         *
         * 第七块是**值轴**（`MidiLaneAxisCanvas`）：它必须与柱子同帧重绘，因此不能
         * 是一块"自己取上下文、自己读 dpr"的手工画布。
         */
        const canvases = [
            "MidiEditorNotesCanvas.tsx",
            "MidiEditorKeys.tsx",
            "MidiVelocityLane.tsx",
            "MidiExpressionLane.tsx",
            "MidiPlayheadOverlay.tsx",
            "MidiLaneAxisCanvas.tsx",
        ];
        for (const name of canvases) {
            const text = midiSource(name);
            expect(text, name + " 没有接共享图层原语").toContain("useCanvasLayer(");
            expect(text, name + " 又自己取了 2D 上下文").not.toContain('getContext("2d")');
            expect(text, name + " 又自己读了 DPR").not.toContain("readDevicePixelRatio");
        }
        const layer = source("components/layout/shared/canvasLayer.ts");
        // 赋值与绘制在同一个 layout effect 里，且顺序是"先赋值后绘制"。
        expect(layer).toMatch(
            /useLayoutEffect\(\(\) => \{\s*dataRef\.current = data;[\s\S]{0,120}?repaint\(\);\s*\}\);/,
        );
        expect(layer).toContain("readDevicePixelRatio");
        expect(layer).toContain("setTransform(dpr, 0, 0, dpr, 0, 0)");
        // 琴键列按依赖重绘：选中一个音符不该重画 128 个键（D-25）。
        expect(midiSource("MidiEditorKeys.tsx")).toContain("deps:");
    });

    it("★ 内容盒由四个入口写：attach / setSize / setLengthSec / commit", () => {
        const kernel = midiSource("midiViewportKernel.ts");
        expect(kernel).toContain("const writeContentBox = ()");
        /*
         * 从一个签名切到它之后的一段代码。
         *
         * 【为什么是 1600 而不是更紧的边界】它要覆盖的是"这个方法体里有没有调用
         * `writeContentBox`"，而不是精确到某个括号 —— 按括号切会在任何一次
         * 缩进/注释变化时假红。窗口足够大即可：这几个方法体都远短于 1600 字符。
         */
        const bodyOf = (signature: string): string => {
            const start = kernel.indexOf(signature);
            if (start < 0) return "";
            return kernel.slice(start, start + 1600);
        };
        expect(bodyOf("attach(parts) {")).toContain("writeContentBox()");
        expect(bodyOf("setLengthSec(next) {")).toContain("writeContentBox()");
        expect(bodyOf("setSize(nextWidth, nextHeight) {")).toContain("writeContentBox()");
        expect(bodyOf("const commit = (target: MidiViewportCommit)")).toContain(
            "writeContentBox()",
        );
        // writePosition 只负责滚动位置 —— 它再写尺寸就又变回"单一写者"了。
        const position = bodyOf("const writePosition = (left: number, top: number)");
        expect(position).not.toContain("spacer.style.width");
        expect(position).not.toContain("spacer.style.height");
    });

    it("★ 画布与力度行读 readSelected()，不再有 selectedIds", () => {
        for (const name of ["MidiEditorNotesCanvas.tsx", "MidiVelocityLane.tsx"]) {
            const text = midiSource(name);
            expect(text, name + " 里还有 selectedIds").not.toContain("selectedIds");
            expect(text, name + " 没有读 readSelected()").toContain("readSelected()");
        }
    });
    /*
     * ★ 2026-12-03 的第四组：**同一件事只有一个真值**。
     *
     * D11 / D12 都是"两处各写一份"：通道 16 位有三套 UI、lane 名有两处三元式。
     * 它们在类型上都合法，在单语言界面里也都读得通 —— 只有切到另一种语言、或者
     * 加第 17 个通道概念时才会分叉。因此只能钉在源码形状上。
     */
    it("★ lane 名只有一处计算（工具条与标签都调 midiLaneLabel）", () => {
        const labels = source(join("features", "midiEditor", "labels.ts"));
        expect(labels).toContain("export function midiLaneLabel(");
        for (const name of ["MidiEditorToolbar.tsx", "MidiLaneLabel.tsx"]) {
            const text = midiSource(name);
            expect(text, name + " 没有调 midiLaneLabel").toContain("midiLaneLabel(");
            // 两个分支的文案键不得在调用点重新出现（那就是第二份三元式）。
            expect(text, name + " 里又写了一份 lane 名").not.toContain("midi_velocity_lane");
            expect(text, name + " 里又写了一份 lane 名").not.toContain(
                "midi_expression_pitch_bend",
            );
        }
    });

    it("★ 16 位通道表只在一处定义（features/midiEditor/channels.ts）", () => {
        const channels = source(join("features", "midiEditor", "channels.ts"));
        expect(channels).toContain("export const MIDI_CHANNEL_COUNT = 16;");
        expect(channels).toContain("export const MIDI_CHANNEL_INDICES");
        for (const name of midiProductFiles()) {
            const text = midiSource(name);
            expect(text, name + " 里又手写了一遍 16 个通道").not.toContain("length: 16");
            expect(text, name + " 里又手写了一遍通道掩码位").not.toContain("1 << channel");
        }
        // 两个 UI 形态都从同一份数据渲染。
        const matrix = midiSource("MidiChannelMatrix.tsx");
        expect(matrix).toContain("MIDI_CHANNEL_INDICES");
        expect(matrix).toContain("midiChannelBit");
    });

    it("G-NO-PANEL-STATUS：MIDI 面板里没有常驻状态（状态属于应用底部状态栏）", () => {
        /*
         * 旧实现把错误 / 只读 / 隐藏通道 / 来源 / 草稿五类结论塞进左下角一片
         * `MidiStatusLine`，而且只显示**第一条**。它与应用底部状态栏重复，又长期
         * 占着画布的一角（面板 220px 高时，那一角就是一条音符）。
         *
         * 现在：面板里没有任何状态 chrome；notice / error 走 `utils/appNoticeBus`。
         */
        expect(() => midiSource("MidiStatusLine.tsx")).toThrow();
        expect(() => midiSource("midiStatus.ts")).toThrow();
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 又挂了一片面板状态").not.toContain("MidiStatusLine");
            expect(code, name + " 又收集了一遍面板状态").not.toContain("collectMidiStatuses");
            expect(code, name + " 又写了空画布提示").not.toContain("midi_canvas_empty_hint");
        }
        // 提示的唯一出口是应用状态栏的总线。
        expect(stripSourceComments(midiSource("useMidiTakeSession.ts"))).toContain("notifyPanel(");
    });

    it("★ 编辑菜单不再有 MIDI 段", () => {
        const menuBar = source(join("components", "layout", "MenuBar.tsx"));
        expect(menuBar).not.toContain("midiMenuBarEntries");
        expect(menuBar).not.toContain("hifi:midiEditOp");
        expect(menuBar).not.toContain("MIDI_COMMAND_ACTION_IDS");
    });

    it("固定 chrome 的预算仍是 32 + 48 + 8 = 88（设计文档 §3.1）", () => {
        const rulerSource = source(join("components", "layout", "timeline", "rulerHeight.ts"));
        const rulerMatch = /RULER_BASE_HEIGHT_PX\s*=\s*(\d+)/.exec(rulerSource);
        expect(rulerMatch, "rulerHeight.ts 里找不到 RULER_BASE_HEIGHT_PX 的声明").not.toBeNull();
        const rulerHeight = Number(rulerMatch?.[1]);

        const css = source("index.css");
        expect(css, "index.css 里找不到 --qt-bar-main: 32px").toContain("--qt-bar-main: 32px");
        const toolbarHeight = 32;

        expect(rulerHeight).toBe(48);
        expect(PARAM_EDITOR_BOTTOM_BAR_PX).toBe(8);
        expect(AXIS_W).toBe(56);
        expect(toolbarHeight + rulerHeight + PARAM_EDITOR_BOTTOM_BAR_PX).toBe(88);
    });

    /*
     * ★ 2026-12-07 的第一组：**瞬态只有一个收口**（I13）。
     *
     * 用户报障的九条里有三条落在同一件事上：松手之后屏幕上还剩东西（气泡 / 选择框 /
     * 吸附线）。它们的共同根因不是"某处忘了清"，而是**清理散在六条代码路径里**：
     * 草稿在每个 onRelease、框选预览在 clearMarqueePreview、框选矩形与吸附线只在
     * 快照到达时、读数只有行栈、光标只有平移。于是"松手后还剩什么"取决于这一次
     * 有没有产生宿主往返。
     *
     * 这条门禁钉的是**形状**：两个手势机与两张手势表里不许再出现任何"清瞬态"的
     * 语句。想清瞬态，只能调 `midiInteractionScope`。
     */
    it("G-ONE-SCOPE：清瞬态的语句只出现在收口模块", () => {
        /** 不许自己清瞬态的文件：两个手势机 + 两张手势表 + 选区 + 内容层。 */
        const mustDelegate = [
            "useMidiEditorGestures.ts",
            "useMidiEditorLaneGestures.ts",
            "midiGestureTable.ts",
            "midiLaneGestureTable.ts",
            "useMidiEditorSelection.ts",
            "useMidiEditorContent.ts",
        ];
        const forbidden = [
            "hidePointer",
            "marqueeRef.current = null",
            "snapGuideRef.current = null",
        ];
        for (const name of mustDelegate) {
            const code = stripSourceComments(midiSource(name));
            for (const marker of forbidden) {
                expect(code, name + " 自己清了瞬态（" + marker + "）").not.toContain(marker);
            }
        }
        // 收口模块必须真的持有这三样（否则上一条会因为"谁都没清"而通过）。
        const scope = stripSourceComments(midiSource("midiInteractionScope.ts"));
        expect(scope).toContain("hidePointer");
        expect(scope).toContain("marqueeRef.current = null");
        expect(scope).toContain("snapGuideRef.current = null");
        // 两个手势机都只通过它收尾。
        for (const name of ["useMidiEditorGestures.ts", "useMidiEditorLaneGestures.ts"]) {
            expect(midiSource(name), name + " 没有走收口").toContain("interactionScope.end(");
        }
    });

    /*
     * ★ 手势表的键必须与联合**逐一相等**。
     *
     * 曾经有一个 `marquee` 种类：联合里有、表里有，判定函数从不返回它 —— 于是那
     * 一条永远执行不到。死分支比缺分支更坏：它让人以为左键在空白处也能框选。
     */
    it("G-NO-DEAD-GESTURE：手势表的键与联合逐一相等", () => {
        const state = midiSource("midiGestureState.ts");
        const union = /export type MidiGestureKind =([\s\S]*?);/.exec(state)?.[1] ?? "";
        const kinds = Array.from(union.matchAll(/"([a-z-]+)"/g)).map((match) => match[1]!);
        expect(kinds.length).toBeGreaterThanOrEqual(8);
        const table = midiSource("midiGestureTable.ts");
        // 只有顶格（4 空格）的键是手势种类；更深的是每种手势自己的字段。
        const tableKinds = Array.from(table.matchAll(/^ {4}"?([a-z][a-z-]*)"?: \{$/gm)).map(
            (match) => match[1]!,
        );
        expect(tableKinds.sort()).toEqual([...kinds].sort());
        // 左键在空白处只有"绘制"一种语义，框选只走右键。
        expect(kinds).not.toContain("marquee");
    });

    /*
     * ★ 读数优先级只有**一张表**。
     *
     * 旧实现把优先级写成三处隐式判据（`suppressed` 表达式、`lastShownKindRef`
     * 守卫、`gestureActiveRef` 早退），合起来漏掉了"手势结束后只藏悬停"那一格 ——
     * 气泡因此永久留在画布上。现在只有 `MIDI_READOUT_OWNER_TABLE`。
     */
});

describe("身份与投影", () => {
    /*
     * 【为什么要显式超时】这条门禁要**遍历全仓源文件**（约 800 个）做形状扫描。
     * 默认的 5s 在并行跑 700+ 个测试文件时会撞线 —— 而它扫的东西与负载无关。
     * 给足余量，让"红"只表示真的有两个身份判据。
     */
    it("G-IDENTITY-ONE-RESOLVER：身份只有一个判据", () => {
        const identity = stripSourceComments(
            source(join("features", "midiEditor", "previewIdentity.ts")),
        );
        expect(identity).toContain("export function resolveMidiPreviewIdentity");
        /*
         * 判据是"**同时**决定内容种类、又读来源开关"：那正是"我自己判断这条片段是
         * 什么"的形态，也正是四个表面各说一套的成因。
         *
         * 只出现其中一个字段是正当的：变更检测问"内容变了没有"，新建片段写默认值，
         * 菜单项读"这条 take 是不是来源"—— 它们都不回答"长什么样"。
         */
        for (const file of sourceFiles()) {
            if (file.endsWith(join("features", "midiEditor", "previewIdentity.ts"))) continue;
            if (file.endsWith(join("utils", "clipContentKind.ts"))) continue;
            const code = strippedSource(file);
            // 只认**读取**（`.midiPitchSource`）：类型声明与文档不算判断。
            const both =
                code.includes("resolveClipContentKind(") && /\.midiPitchSource\b/.test(code);
            expect(both, file + " 自己判断了「内容种类 + 来源」—— 身份判据只能有一处").toBe(false);
        }
        /*
         * 【第二个判据：连函数都不许存在】上一轮的写法是"除身份判据外不许调用
         * 旧判据函数" —— 于是那个函数一直躺在 `clipContentKind.ts` 里，
         * 下一个人只要"合法地"从身份判据里调一次，就会以为它仍然是被维护的 API。
         * 它其实有两个调用点、各自绕过了身份判据（报告 7 的 N-08）。
         *
         * 现在判据只剩一个：这个符号在全仓任何地方都不该出现（含它原来的定义处）。
         */
        // 名字在运行时拼出来：门禁自己也要能通过"这个符号不存在"的扫描。
        const deadName = String.fromCharCode(
            105,
            115,
            80,
            105,
            116,
            99,
            104,
            83,
            111,
            117,
            114,
            99,
            101,
            67,
            108,
            105,
            112,
        );
        for (const file of sourceFiles()) {
            expect(strippedSource(file).includes(deadName), file + " 还在判「是不是来源」").toBe(
                false,
            );
        }
    }, 20_000);

    it("G-PREVIEW-LOD：时间轴与参数编辑器共用 buildMidiClipPreview", () => {
        const model = stripSourceComments(
            source(join("components", "layout", "timeline", "runtime", "timelineCanvasModel.ts")),
        );
        expect(model).toContain("buildMidiClipPreview(");
        expect(model).not.toContain("buildMidiNoteOccurrences(");
        const canvas = stripSourceComments(
            source(join("components", "layout", "pianoRoll", "MidiNotePreviewCanvas.tsx")),
        );
        expect(canvas).toContain("buildMidiClipPreview(");
        expect(canvas).not.toContain("buildMidiNoteOccurrences(");
        expect(canvas).not.toContain("sourceEndSec");
        expect(canvas).not.toContain("loopPeriodSec");
        const preview = stripSourceComments(
            source(join("features", "midiEditor", "midiNotePreview.ts")),
        );
        expect(preview).not.toContain("density");
        expect(preview).toContain('mode: "grid"');
        expect(preview).toContain('mode: "profile"');
    });

    /*
     * ── G-LOOP-HEAD：片段起点已在响的尾音，判据只有一处 ────────────────────
     *
     * 现场：一条 Loop 片段（周期 = 内容长度）左缘向右修剪 0.3s。相位落在
     * [0, 0.3) 的音符随之回绕到周期末端 —— 越过片段末端，于是整块从预览里消失；
     * 而试听（`midi_preview::note_age` 的"年龄 ∈ [0, 长度)"）里它们照常在响。
     *
     * 判据只有一条：**源位置落在音符内部就发声**。它此前被写了两遍（前端音符
     * 几何一次、内核四个平铺点各一次），每一份都只看"这一圈从哪儿开始"，于是
     * 五处一起漏掉了"上一圈溢回"的那一段。现在：
     *
     * 1. 前端音符几何补上 `lead`（相位 + 长度越过周期 ⇒ 上一圈还有尾音）；
     * 2. 前端曲线只剩**一个环**（不再有"第 0 圈不环绕"的特例）；
     * 3. 内核四个平铺点（音高回退 / 实时引擎 / MIDI 导出 / 分析调度）全部走
     *    `LoopNotePlacement::write_ranges`，谁也不许自己再写一遍平铺。
     */
    it("G-LOOP-HEAD：Loop 平铺包含「上一圈溢回」，且判据只有一处", () => {
        const geometry = stripSourceComments(
            source(join("components", "layout", "timeline", "runtime", "midiNoteGeometry.ts")),
        );
        expect(geometry).toContain("phase - period + duration");

        const curve = stripSourceComments(
            source(join("features", "midiEditor", "midiCurveDomain.ts")),
        );
        // 首圈特例已经删除：每一圈（含第 0 圈）读同一个环。
        expect(curve).not.toContain("patternPushLinear");
        expect(curve).toContain("pushWrapped(ring");

        for (const file of [
            join("..", "backend", "hifishifter-kernel", "src", "state", "clips.rs"),
            join("..", "backend", "hifishifter-kernel", "src", "midi_export.rs"),
            join("..", "backend", "hifishifter-kernel", "src", "pitch_analysis", "schedule.rs"),
            join("..", "backend", "src-tauri", "src", "audio_engine", "engine.rs"),
        ]) {
            const text = readFileSync(file, "utf8");
            expect(text, file + " 没有走 write_ranges").toContain("placement.write_ranges(");
            expect(text, file + " 还在自己平铺").not.toContain("placement.first_start_frame");
        }
        // 判据本身住在 model.rs：少了 `lead` 就等于少了上一圈。
        const model = readFileSync(
            join("..", "backend", "hifishifter-kernel", "src", "state", "model.rs"),
            "utf8",
        );
        expect(model).toContain("pub fn write_ranges");
        expect(model).toContain("let lead = (first + len - cycle).max(0);");
    });

    it("G-PARTICIPATION-PAINTED：画布用同一个判据决定参与状态", () => {
        const canvas = stripSourceComments(midiSource("MidiEditorNotesCanvas.tsx"));
        expect(canvas).toContain("pitchSourceParticipation(");
        expect(canvas).toContain("PITCH_MASKED_ALPHA");
        // 通道位运算只允许出现在 channels / pitchRow / pitchSource 里。
        expect(canvas).not.toContain("options.channels &");
        expect(canvas).not.toContain("1 << note.channel");
    });

    it("G-PARAM-MIDI-CANVAS：参数编辑器的 MIDI 层是 canvas，不是 4000 个 div", () => {
        expect(
            existsSync(join(ROOT, "components", "layout", "pianoRoll", "MidiNoteOverlay.tsx")),
        ).toBe(false);
        const canvas = readFileSync(
            join(ROOT, "components", "layout", "pianoRoll", "MidiNotePreviewCanvas.tsx"),
            "utf8",
        );
        expect(canvas).toContain("<canvas");
        expect(canvas).toContain("pointer-events-none");
        // 【本轮的新契约】预览层只认渲染视口（`panel/renderViewport.ts`），
        // 不得再订阅手势总线，也不得自己构造时间轴 —— 那两条正是
        // 「参数编辑器 MIDI 投影水平与竖直都偏移」的根因。
        expect(canvas).toContain("subscribeRenderViewport");
        expect(canvas).not.toContain("GestureViewportBus");
        expect(canvas).not.toContain("createTimelineAxis");
        // 不许在渲染体里为每枚音符建 DOM 节点。
        expect(canvas).not.toContain(".map((note)");
    });

    it('G-CURVE-SENTINEL："无音高"是 NaN，不是 0', () => {
        /*
         * 逐帧曲线的填充已搬到 `midiCurveDomain`（区间 + 逐帧扫描）。判据跟着
         * 实现走，但**两个文件都要查**：曲线生成与投影分居两处时，任何一处用
         * `0` 当哨兵都会让 C-1 整段消失。
         */
        const curve = stripSourceComments(source(join("features", "midiEditor", "pitchCurve.ts")));
        const domain = stripSourceComments(
            source(join("features", "midiEditor", "midiCurveDomain.ts")),
        );
        expect(domain).toContain("Number.NaN");
        expect(curve + domain).not.toMatch(/curve\[i\] > 0/);
        expect(curve + domain).not.toMatch(/curve\[frame\] <= 0/);
    });

    it("G-ACTIVE-ROOT-CLAIMED：面板挂载即认领活跃实例", () => {
        const model = stripSourceComments(midiSource("useMidiEditorWiring.ts"));
        expect(model).toContain("setActiveMidiEditorRoot(root)");
        expect(model).toContain("readActiveMidiEditorRoot() == null");
    });

    it("G-NO-MENU-BAR：菜单栏模块已删除，编辑菜单不引用 MIDI", () => {
        expect(existsSync(join(MIDI_DIR, "midiMenuBarSection.ts"))).toBe(false);
        const menuBar = source("components/layout/MenuBar.tsx");
        expect(menuBar).not.toContain("midiMenuBarEntries");
        expect(menuBar).not.toContain("MIDI_COMMAND_ACTION_IDS");
        expect(menuBar).not.toContain("midiEditorUi");
    });

    it("G-PITCH-COUNT-LABELS：派生行计的是**段**，不是音符", () => {
        for (const locale of ["zh-CN", "zh-TW", "en-US", "ja-JP", "ko-KR"]) {
            const catalog = readFileSync(join(ROOT, "i18n", locale + ".ts"), "utf8");
            const line = catalog
                .split("\n")
                .find((entry) => entry.includes("midi_pitch_source_bake_summary"));
            expect(line, locale + " 里没有那条摘要").toBeDefined();
            expect(line, locale + " 仍然把段数说成音符数").not.toMatch(
                /枚音符|個の派生音符|파생 노트|derived notes/,
            );
        }
    });
});
