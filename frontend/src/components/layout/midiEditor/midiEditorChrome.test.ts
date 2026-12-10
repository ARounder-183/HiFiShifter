/**
 * ★ 门禁：MIDI 编辑器与参数编辑器**共用同一套 chrome 度量与同一套原语**。
 *
 * ## 防的是什么
 *
 * 两个面板并排时，工具条高 32px、按钮 24×24、图标 14px、标尺 48px、左轴 56px、
 * 底部滚动条 8px。任何一项被**重新发明**（再写一个 26、再画一个 12px 的 SVG、
 * 再做一个 20px 的按钮），并排时就会差 1–6px。
 *
 * 这种错位的特点是：**截图里看得见，代码里看不见**。旧 MIDI 编辑器正是这样
 * 长出第二套度量的 —— 26px 的 compact 工具条、20px 的 PanelToolbarButton、
 * 12px 的手绘填充图标，于是"它看起来像另一个应用里的东西"。
 *
 * ## 这条门禁检查什么
 *
 * 不检查像素，检查**有没有第二个真值**：
 *
 * 1. 外壳 class 必须来自 `EDITOR_TOOLBAR_CLASS`（两个面板同一个字符串）；
 * 2. 按钮必须走 `AppIconButton` / `TransportIconButton`，图标必须是 Radix 节点；
 * 3. 四个共享度量必须从共享模块**引用**，不得写字面量；
 * 4. 预算表本身（32 + 48 + 8 = 88）必须仍是文档写下的那四个数。
 */
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { AXIS_W, PARAM_EDITOR_BOTTOM_BAR_PX } from "../pianoRoll/constants";
import { messages } from "../../../i18n/messages";

/** 中文词典（门禁检查的是**文案**，不是键名）。 */
const ZH = messages["zh-CN"] as unknown as Record<string, string>;

// vitest 的 cwd 是 `frontend/`（与 `gestureFocusGuard.adoption.test.ts` 同一口径）；
// 这里不用 `process.cwd()` —— `src/` 下的测试不依赖 Node 全局类型。
const ROOT = join("src");
const MIDI_DIR = join(ROOT, "components", "layout", "midiEditor");

/** MIDI 目录里的**产品**源文件（测试与门禁自身不算）。 */
function midiProductFiles(): string[] {
    return readdirSync(MIDI_DIR)
        .filter((name) => /\.(ts|tsx)$/.test(name) && !/\.test\./.test(name))
        .sort();
}

/**
 * 面板模型的**装配文件**：`useMidiEditorModel.ts` 与它的六份拆分。
 *
 * 【为什么门禁要一组文件而不是一个文件】拆分之后"某个事实住在哪一份"是随时可以
 * 变的实现细节；门禁要问的是"它还在面板模型这一组里吗"。反过来，把门禁钉死在
 * 某一个文件名上，任何一次拆分都会让门禁红 —— 而它想守的东西其实没变。
 */
const MIDI_MODEL_FILES = [
    "useMidiEditorModel.ts",
    "useMidiEditorCapabilities.ts",
    "useMidiEditorSession.ts",
    "useMidiEditorViewportWiring.ts",
    "useMidiEditorWiring.ts",
    "useMidiEditorInteraction.ts",
    "midiEditorFlatModel.ts",
];

/** 递归收集 `src/` 下全部 TS 源文件。 */
function walkSources(dir: string, out: string[] = []): string[] {
    for (const entry of readdirSync(dir)) {
        const full = join(dir, entry);
        if (statSync(full).isDirectory()) {
            if (entry !== "node_modules") walkSources(full, out);
        } else if (/\.tsx?$/.test(entry) && !/\.test\./.test(entry)) {
            out.push(full);
        }
    }
    return out;
}

let corpusCache: string | null = null;

/**
 * 全部**非测试**源文件拼成的一份语料。
 *
 * 【为什么拼成一份】零消费者检查要为约两百个导出各扫一遍全仓；逐文件读会把
 * 700+ 个文件读两百遍。拼一次、扫两百次，成本从 O(n·m) 降到 O(n + m)。
 */
function sourceCorpus(): string {
    if (corpusCache == null) {
        corpusCache = walkSources(ROOT)
            .map((file) => readFileSync(file, "utf8"))
            .join("\n");
    }
    return corpusCache;
}

function countMatches(text: string, name: string): number {
    const re = new RegExp("\\b" + name + "\\b", "g");
    return (text.match(re) ?? []).length;
}

/**
 * 语料里每个标识符出现多少次（一次扫描建表）。
 *
 * 【为什么不能逐个符号去扫语料】零消费者门禁要为约两百个导出各扫一遍全仓
 * （几兆字符）。两百次正则扫下来单条用例就要 4.7 秒 —— 而它要的只是"这个
 * 名字在别处出现过没有"。扫一遍建表、之后 O(1) 查，成本从 O(符号数 × 语料)
 * 降到 O(语料 + 符号数)。
 *
 * 【等价性】`\b名字\b` 与"按 [A-Za-z0-9_] 切词后计数"对标识符是同一件事：
 * JS 的 \b 只在 \w 与非 \w 之间成立，而导出名本身只含 \w 字符。
 */
let corpusCountsCache: Map<string, number> | null = null;

function corpusTokenCounts(): Map<string, number> {
    if (corpusCountsCache === null) {
        const counts = new Map<string, number>();
        for (const token of sourceCorpus().match(/[A-Za-z0-9_]+/g) ?? []) {
            counts.set(token, (counts.get(token) ?? 0) + 1);
        }
        corpusCountsCache = counts;
    }
    return corpusCountsCache;
}

/**
 * 全部源文件路径（记忆一次）。
 *
 * 【为什么要记】有两条门禁要**遍历全部源文件**做形状扫描（身份判据、零消费者
 * 导出）。每次 `readdirSync` + `statSync` 走 700+ 个文件，在并行跑的测试进程里
 * 会把 5s 的用例超时线撞破 —— 而它扫的东西一模一样。
 */
let sourceFilesCache: string[] | null = null;

function sourceFiles(): string[] {
    if (sourceFilesCache == null) sourceFilesCache = walkSources(ROOT);
    return sourceFilesCache;
}

/** 剥掉注释后的源码（按文件记忆：重复剥注释是这些门禁里最贵的一步）。 */
const strippedSourceCache = new Map<string, string>();

function strippedSource(file: string): string {
    const hit = strippedSourceCache.get(file);
    if (hit !== undefined) return hit;
    const text = stripSourceComments(readFileSync(file, "utf8"));
    strippedSourceCache.set(file, text);
    return text;
}

function source(relPath: string): string {
    return readFileSync(join(ROOT, relPath), "utf8");
}

function midiSource(name: string): string {
    return readFileSync(join(MIDI_DIR, name), "utf8");
}

/**
 * 命令注册表的**全部**源文件（装配点 + `midiCommands/` 下的八个主题文件）。
 *
 * 【为什么门禁要一组文件而不是一个文件】注册表按主题分成八个文件之后，"某条命令
 * 住哪一份"是随时可以变的实现细节；门禁要问的是"它还在注册表里吗"。钉死在某一个
 * 文件名上，下一次拆分就会让门禁红 —— 而它想守的东西其实没变。
 */
/** 控制器行的六个事件处理器（指针 / 菜单与键盘两份）。 */
function laneHandlerSource(): string {
    return (
        midiSource("useMidiLanePointerHandlers.ts") +
        "\n" +
        midiSource("useMidiLaneMenuHandlers.ts")
    );
}

/** 卷帘手势：表 + 收尾（两者按名字对外是一份）。 */
function midiGestureSource(): string {
    return midiSource("midiGestureTable.ts") + "\n" + midiSource("midiGestureRelease.ts");
}

/** 视口：投影 + 变更计划（两者按名字对外是一份）。 */
function midiViewportSource(): string {
    return midiSource("midiViewport.ts") + "\n" + midiSource("midiViewportPlans.ts");
}

/** 音符状态层：计划器 + 状态（两者按名字对外是一份）。 */
function midiStateSource(): string {
    return midiSource("midiEditorState.ts") + "\n" + midiSource("midiNotePlans.ts");
}

/** MIDI 目录（含拆分后的子目录）里的**产品**源文件，带相对路径。 */
function midiProductTree(rel = ""): string[] {
    const dir = join(MIDI_DIR, rel);
    const out: string[] = [];
    for (const entry of readdirSync(dir)) {
        const child = rel === "" ? entry : join(rel, entry);
        if (statSync(join(MIDI_DIR, child)).isDirectory()) {
            out.push(...midiProductTree(child));
            continue;
        }
        if (/\.(ts|tsx)$/.test(entry) && !/\.test\./.test(entry)) out.push(child);
    }
    return out.sort();
}

/**
 * 命令实现的**全部**源文件（再导出的 barrel + `midiCommandActions/` 的七份）。
 *
 * 【为什么门禁要一组文件】实现按主题拆开之后，"某个函数住在哪一份"是随时可以变的
 * 实现细节；门禁要问的是"它还在命令实现这一组里吗"。与 `commandRegistrySource` 同理。
 */
function commandActionsSource(): string {
    const dir = join(MIDI_DIR, "midiCommandActions");
    return [
        midiSource("midiCommandActions.ts"),
        ...readdirSync(dir)
            .filter((name) => name.endsWith(".ts"))
            .sort()
            .map((name) => readFileSync(join(dir, name), "utf8")),
    ].join("\n");
}

function commandRegistrySource(): string {
    const dir = join(MIDI_DIR, "midiCommands");
    return [
        midiSource("midiCommandSpecs.ts"),
        ...readdirSync(dir)
            .filter((name) => name.endsWith(".ts"))
            .sort()
            .map((name) => readFileSync(join(dir, name), "utf8")),
    ].join("\n");
}

/**
 * 剥掉注释后的源码。
 *
 * 【为什么需要】这些门禁防的是"**又写了一遍**旧实现"，而头注里往往正在解释
 * 旧实现长什么样。断言必须只看代码，否则"解释旧实现"会被当成"又做了一次"。
 */
function stripSourceComments(text: string): string {
    return text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
}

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
        // 行栈从**行栈门面**来，不再从面板模型的扁平字段来（见 midiModelFacades）。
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

/*
 * ★ 门禁：**一个音高来源**（I20）与**一个压平实现**。
 *
 * 这些断言读的是**后端**源码。它们防的不是"写错一行"，而是"模型被悄悄退回去"：
 * 角色枚举一旦复活，"既是内容又是参考"就又要靠复制片段来表达，而那条路上的
 * 每一份拷贝都会与源内容分叉。
 */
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
        expect(existsSync(join(MIDI_DIR, "MidiPitchSourceDialog.tsx"))).toBe(true);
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

describe("MIDI 编辑器与参数编辑器的 chrome 同源", () => {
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
        // 源的两种形态都常挂载（不是"窄了才渲染另一个组件"）。
        expect(toolbar).toContain('variant="select"');
        expect(toolbar).toContain('variant="icon"');
        // 旧的两级实现必须彻底消失（含它的测试与专用溢出组件）。
        expect(() => midiSource("midiToolbarTier.ts")).toThrow();
        expect(() => midiSource("MidiToolbarOverflow.tsx")).toThrow();
        // 档位表是纯常量，且「⋯」与第一个让位槽位同级（否则那一级是空档）。
        const slots = midiSource("midiToolbarSlots.ts");
        expect(slots).toContain("MIDI_TOOLBAR_TIERS");
        expect(slots).toMatch(/overflowShowAt:\s*3/);
        expect(slots).toMatch(/sourceName:\s*3/);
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
         * 现在只有组合根导入模型；每个组件声明自己那一扇窗（`midiModelFacades`）。
         */
        const stripComments = (text: string) =>
            text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
        /** 允许导入面板模型的三个文件：模型自身、门面表、组合根。 */
        const allowed = new Set([
            "useMidiEditorModel.ts",
            "midiModelFacades.ts",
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
        const facades = midiSource("midiModelFacades.ts");
        expect(facades).toContain("AssertNoOrphanField");
        expect(facades).toContain(
            "satisfies Record<string, readonly (keyof MidiEditorModelFlat)[]>",
        );
    });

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
        for (const name of ["midiViewportKernel.ts", "useMidiViewportState.ts"]) {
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
    it("G-SELECTION-CHANNELS-LIVE：通道派生只依赖选中的那几枚音符", () => {
        const model = stripSourceComments(midiSource("useMidiEditorWiring.ts"));
        const start = model.indexOf("const selectionChannels =");
        expect(start, "接线层里没有 selectionChannels").toBeGreaterThan(-1);
        const rest = model.slice(start);
        const stop = rest.indexOf("\n\n");
        const memo = (stop === -1 ? rest : rest.slice(0, stop)).replace(/\s+/g, " ");
        expect(memo).toContain("selectionChannelsOf(selectedNotes)");
        expect(memo).toContain("[selectedNotes]");
        // 三个"身份恒定"的读取器都不许再当依赖。
        for (const forbidden of ["selectedIndices", "baseNotes", "contentHash"]) {
            expect(memo, forbidden + " 又回到了依赖里").not.toContain(forbidden);
        }
        // 派生只有一份实现，住在纯函数里。
        expect(source(join("features", "midiEditor", "channels.ts"))).toContain(
            "export function selectionChannelsOf(",
        );
    });

    it("G-PITCH-SOURCE-ENTRY：冷启动不是一片灰，掩码与准入同源", () => {
        const specs = stripSourceComments(commandRegistrySource());
        /*
         * 取最高音 / 取最低音**没有** disabled：来源关着时点它 = 以这条规则打开来源。
         * 断言看的是条目自身的文本块 —— 整份注册表里其它条目当然有 disabled。
         */
        for (const command of ["pitchSourceHighest", "pitchSourceLowest"]) {
            const start = specs.indexOf("    " + command + ": {");
            expect(start, command + " 不在注册表里").toBeGreaterThan(-1);
            const end = specs.indexOf("\n    },", start);
            const body = specs.slice(start, end);
            expect(body, command + " 仍然被 !pitchSource 挡住").not.toContain("disabled");
        }
        // "仅以选中音符为来源"会改音符 ⇒ 插件里整项消失（能力不可用 ⇒ 整项消失）。
        expect(specs).toContain("state.caps.canMuteOthers");
        // 命令层不再自己扫下标：掩码只来自注入的那个数组。
        const actions = stripSourceComments(commandActionsSource());
        expect(actions).toContain("pitchSourceChannelMask(ctx.selectionChannels)");
        expect(actions, "命令层又自己扫了一遍下标算掩码").not.toContain("notes[index]?.channel");
        // 注入的是**值**，不是读取器。
        expect(stripSourceComments(midiSource("midiEditorFlatModel.ts"))).toContain(
            "        selectionChannels,",
        );
    });

    /*
     * ★ 2026-12-10 的第五组：**工具条上的音高来源按钮只有一个盒子**（D-09）。
     *
     * 按钮最容易写成的样子是"自己列一遍规则"：左键翻一个布尔、右键列三条硬编码项。
     * 那样一来注册表改一次（比如新增"烘焙"），工具条就悄悄落后一格，而没有任何东西
     * 会报错。门禁钉的是形状：左键走注册表命令，右键渲染 `midiSubmenuEntries`。
     */
    it("G-PITCH-SOURCE-BUTTON：按钮不列第二份清单", () => {
        const button = stripSourceComments(midiSource("MidiPitchSourceButton.tsx"));
        // 它只负责画：条目由调用方给，命令名一个都不许出现。
        expect(button).toContain("items");
        for (const command of [
            "pitchSourceHighest",
            "pitchSourceLowest",
            "pitchSourceFromChannels",
            "pitchSourceEnabled",
        ]) {
            expect(button, "按钮里出现了命令名 " + command).not.toContain(command);
        }

        const toolbar = stripSourceComments(midiSource("MidiEditorToolbar.tsx"));
        expect(toolbar).toContain("<MidiPitchSourceButton");
        // 左键 = 注册表命令（与磁铁按钮之于 toggleMidiSnap 同一条规矩）。
        expect(toolbar).toContain('runCommand("pitchSourceEnabled")');
        // 右键 = 同一个盒子。
        expect(toolbar).toContain("toolbar.pitchSourceMenuEntries");

        const menu = stripSourceComments(midiSource("useMidiEditorMenu.ts"));
        expect(menu).toContain('midiSubmenuEntries("pitchSource", "toolbarOverflow"');

        // 音符长度（M-01）与网格同档：同一类控件不再分居两处。
        expect(toolbar).toContain('control="midiNoteLength"');
        const gridSlot = toolbar.indexOf('control="midiGrid"');
        const lengthSlot = toolbar.indexOf('control="midiNoteLength"');
        expect(gridSlot).toBeGreaterThan(-1);
        expect(lengthSlot).toBeGreaterThan(gridSlot);
    });
});

/*
 * ★ 第五轮：**吸附只作用于编辑，导航永远连续**（I30）。
 *
 * 这一组门禁的共同形状是"类型里没有，所以写不出来"。它们不检查行为，检查的是
 * **判据的形状**：一旦有人把网格塞回导航函数的签名，这里当场变红。
 */
describe("I30 吸附的作用域", () => {
    it("G-SEEK-NEVER-SNAPS：导航函数不读网格，也不读吸附开关", () => {
        for (const name of ["midiSeekTarget.ts", "midiRulerSeek.ts"]) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 读吸附开关").not.toMatch(/snapEnabled/);
            expect(code, name + " 读音乐网格").not.toMatch(/MidiMusicalGrid/);
            expect(code, name + " 调网格吸附").not.toMatch(/\.snapSec\(/);
            expect(code, name + " 读免吸附修饰键").not.toMatch(/noSnap/);
        }
        // 没有第二个消费者 ⇒ 整个函数删除，而不是留着"以后可能有人用"。
        const seek = stripSourceComments(midiSource("midiSeekTarget.ts"));
        expect(seek).not.toContain("snapMidiSourceSec");
    });

    it("G-SNAP-GESTURE-EDIT-ONLY：只有编辑手势能登记吸附", () => {
        /*
         * 白名单是**穷举**的：登记吸附 = 声明"这个手势是编辑"，而编辑手势必须
         * 在松手时提交一次（一个撤销单元）。新加一项就要回答"它提交什么"。
         *
         * | 文件 | 手势 | 提交 |
         * |---|---|---|
         * | `midiInteractionScope` | 卷帘内的全部音符手势 | `commitNotes` / `commitOps` |
         * | `MidiItemEndBand` | 拖片段末端（改长度 = 圈数） | `set_clip_state.lengthSec` |
         * | `useMidiEditorLaneGestures` | 力度柱 / 控制器点 | `set_midi_take` 的 expression |
         */
        const allowed = new Set([
            "midiInteractionScope.ts",
            "MidiItemEndBand.tsx",
            "useMidiEditorLaneGestures.ts",
        ]);
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            if (!code.includes("beginSnapGesture")) continue;
            expect(allowed.has(name), name + " 登记了吸附手势，但它不是编辑手势").toBe(true);
        }
    });

    it("G-NOTE-CLICK-NO-SEEK：seekToSource 只被空白单击调用", () => {
        const code = stripSourceComments(midiGestureSource());
        // 唯一的**调用**在 releaseAsBlankClick 里（类型声明不算调用）。
        const calls = code.match(/ctx\.seekToSource\(/g) ?? [];
        expect(calls).toHaveLength(1);
        const blank = code.slice(code.indexOf("function releaseAsBlankClick"));
        const blankBody = blank.slice(0, blank.indexOf("\n}\n"));
        expect(blankBody).toContain("ctx.seekToSource(");
        const note = code.slice(code.indexOf("function releaseAsNoteClick"));
        const noteBody = note.slice(0, note.indexOf("\n}\n"));
        expect(noteBody).not.toContain("seekToSource");
    });

    it("G-RANGE-ANCHOR-PRESERVED：范围选择的锚点不被按下点覆盖", () => {
        const code = stripSourceComments(midiSource("useMidiEditorCanvasHandlers.ts"));
        const writes = code.match(/selectionAnchorRef\.current =/g) ?? [];
        expect(writes.length).toBeGreaterThan(0);
        // 每一处写锚点都必须在"不是范围选择"的分支里。
        for (const match of code.matchAll(/if \((!)?mods\.rangeSelectActive\) \{/g)) {
            expect(match[1], "锚点写在了范围选择分支里").toBe("!");
        }
        expect(code).toContain("if (!mods.rangeSelectActive)");
    });

    it("G-ESC-SINGLE：Esc 归面板所有时全局分发器让路", () => {
        const dispatcher = stripSourceComments(
            source(join("features", "keybindings", "useKeybindings.ts")),
        );
        expect(dispatcher).toContain("midiEditorOwnsEscape()");
        expect(dispatcher).toContain("midiEditor.deselect");
        const root = stripSourceComments(midiSource("midiEditorActiveRoot.ts"));
        expect(root).toContain("export function claimMidiEscape");
        expect(root).toContain("export function midiEditorOwnsEscape");
        // 面板必须真的认领，否则声明永远为假。
        expect(stripSourceComments(midiSource("useMidiEditorWiring.ts"))).toContain(
            "claimMidiEscape()",
        );
    });

    it("G-SNAP-VIA-TARGETS：吸附落点经过目标集合，而不是只认识网格", () => {
        /*
         * 【装饰器住在哪里】`withMidiSnapTargets` 的唯一调用点是 `midiGestureSnap.ts`
         * 的 `snapGridFor` —— 手势表与时间伸缩两处都从那里取网格。判据因此分两半：
         * 装饰器只有一份；**没有任何 planner 直接拿裸网格**。
         */
        const snap = stripSourceComments(midiSource("midiGestureSnap.ts"));
        expect(snap).toContain("withMidiSnapTargets(");
        expect(snap).toContain("export function snapGridFor(");
        const gesture = stripSourceComments(midiSource("midiGestureTable.ts"));
        expect(gesture).toContain("snapGridFor(gesture, ctx)");
        expect(gesture.match(/grid: ctx\.grid/g) ?? []).toHaveLength(0);
        // 四个 planner 调用点（移动 / 左拉伸 / 右拉伸 / 复制移动）+ 时间伸缩。
        const consumers =
            (gesture.match(/grid: snapGridFor\(gesture, ctx\)/g) ?? []).length +
            (
                stripSourceComments(midiSource("midiGestureStretch.ts")).match(
                    /snapGridFor\(gesture, ctx\)/g,
                ) ?? []
            ).length;
        expect(consumers).toBeGreaterThanOrEqual(5);
        // 目标集合只在 `snapTargets` 里构造。
        const targets = stripSourceComments(
            source(join("features", "midiEditor", "snapTargets.ts")),
        );
        expect(targets).toContain("export function collectMidiSnapCandidates");
        expect(targets).toContain("export function nearestMidiSnap");
        expect(targets).toContain("export function withMidiSnapTargets");
    });

    it("G-UNITS-DECLARED：三个对话框里的每个数值字段都声明了单位", () => {
        for (const name of [
            "MidiTransformDialogs.tsx",
            "MidiVelocityDialog.tsx",
            "MidiTimeStretchDialog.tsx",
        ]) {
            const code = stripSourceComments(midiSource(name));
            /*
             * 每个 `<AppNumberField` 都必须带 `unit`。这条检查很笨，但"某个字段忘了
             * 写单位"正是 I32 要防的那件事 —— 而漏写不会报错，只会让用户看到一个
             * 没有量纲的数字。
             */
            const fields = code.split("<AppNumberField").slice(1);
            expect(fields.length, name + " 里没有数值字段？").toBeGreaterThan(0);
            for (const field of fields) {
                const head = field.slice(0, field.indexOf("/>") + 2);
                expect(head, name + " 里有一个没写单位的数值字段").toContain("unit=");
            }
            // 毫秒只允许作为**辅助读数**（`formatSecondsHint` 的输出），不是提交值。
            expect(code, name + " 里还有以毫秒提交的字段").not.toContain('unit="milliseconds"');
        }
        // 音乐单位的取值与网格下拉同一份（13 档），不是第二份字面量。
        const transform = stripSourceComments(midiSource("MidiTransformDialogs.tsx"));
        expect(transform).toContain("MIDI_GRID_SIZE_CHOICES");
        expect(transform).toContain("formatSecondsHint(");
        expect(transform).toContain("percentOfStepToSec(");
    });

    it("G-SELECTION-SCOPE：六条选择命令都经过作用域判据", () => {
        const specs = stripSourceComments(commandRegistrySource());
        const actions = stripSourceComments(midiSource("midiCommandActions.ts"));
        // 全选 / 反选 / 按音高 / 按通道 / 按力度 / 按长度。
        for (const fn of ["selectableIndices(", "scopedSelection(", "invertScopedSelection("]) {
            expect(specs + actions, "六条选择命令里缺了 " + fn).toContain(fn);
        }
        // 旧的"整表反选"已删除：它会选中隐藏通道。
        expect(specs).not.toContain("invertIndices(");
        expect(actions).not.toContain("invertIndices(");
    });
});

/*
 * ★ 第五轮：**身份 / 投影 / 参与**三条不变量的静态门禁（I28 / I29 / I31 / I33）。
 *
 * 与 I30 那一组同一形状：检查的不是行为，而是"判据有几个"。
 */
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
         * `isPitchSourceClip`" —— 于是那个函数一直躺在 `clipContentKind.ts` 里，
         * 下一个人只要"合法地"从身份判据里调一次，就会以为它仍然是被维护的 API。
         * 它其实有两个调用点、各自绕过了身份判据（报告 7 的 N-08）。
         *
         * 现在判据只剩一个：这个符号在全仓任何地方都不该出现（含它原来的定义处）。
         */
        for (const file of sourceFiles()) {
            expect(
                strippedSource(file).includes("isPitchSourceClip"),
                file + " 还在判「是不是来源」",
            ).toBe(false);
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

/*
 * ★ 第七轮：**一个投影、一个循环区、一套线语言**（I41–I52）。
 *
 * 这一组的共同形状是"某个量有两个来源"。它们全都在类型上合法、在放大时看起来
 * 正确，只在缩小时、在 Loop 片段上、在 Slip 拖动中才显形 —— 因此只能从源码形状上
 * 钉住"第二份实现不存在"。
 */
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
        expect(stripSourceComments(midiSource("MidiLaneRow.tsx"))).toContain(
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
        const header = stripSourceComments(midiSource("MidiLaneLabel.tsx"));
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
        const menuBar = readFileSync(join(ROOT, "components", "layout", "MenuBar.tsx"), "utf8");
        expect(menuBar).toContain("menu_view_param_editor");
        expect(menuBar).toContain("menu_view_midi_editor");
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

describe("第八轮：Take 表面 / 文本工具条 / 三向框选 / 三面板手势", () => {
    it("G-TOOLBAR-SELECT-LABELS：选择器必须有可见名词，图标按钮仍然只有 tooltip", () => {
        /*
         * 上一轮把"图标按钮不要文字"错误地推广到了 ComboBox：网格与默认长度只剩
         * 一个值（`1/16`），没有任何名词，用户只能靠悬停猜它是什么。
         *
         * 现在两类控件两条规则：
         * - 选择器 / 字段：`hs-type-muted` 名词 + 值并排；
         * - 图标按钮：只有图标与 tooltip。
         */
        const toolbar = stripSourceComments(midiSource("MidiEditorToolbar.tsx"));
        expect(toolbar).toContain("<AppSelect");
        expect(toolbar).toContain("<AppIconButton");
        expect(toolbar).toContain('emphasis="accent"');
        expect(toolbar).not.toContain("<ToolbarField");
        expect(toolbar).not.toContain("<ToolbarOptionButton");
        expect(toolbar).not.toContain("MidiSelectionReadout");
        // 三个选择器 / 字段都带可见名词（内容长度字段在自己的组件里，同样是行内名词）。
        const takeLength = stripSourceComments(midiSource("MidiTakeLengthField.tsx"));
        expect(takeLength).toContain("hs-type-muted");
        expect(
            (toolbar.match(/hs-type-muted/g)?.length ?? 0) +
                (takeLength.match(/hs-type-muted/g)?.length ?? 0),
        ).toBeGreaterThanOrEqual(3);
        expect(toolbar).toContain('data-toolbar-control="midiGrid"');
        expect(toolbar).toContain('data-toolbar-control="midiNoteLength"');
        expect(takeLength).toContain('data-toolbar-control="midiTakeLength"');
        // 图标按钮仍然不带可见文字：`AppIconButton` 的 label 只在 tooltip / aria。
        for (const control of ["midiLane", "midiPreview", "midiChannelFilter", "midiSettings"]) {
            expect(toolbar, control + " 缺了标准图标按钮").toContain(control);
        }
        // 吸附 / 音高来源是自带菜单的图标按钮组件（同样只有 tooltip）。
        expect(toolbar).toContain("<MidiSnapMenu");
        expect(toolbar).toContain("<MidiPitchSourceButton");
    });

    it("G-LANE-NO-MIN-ROLL：行高预算不再保留卷帘最小高", () => {
        /*
         * 旧实现扣掉 160px 留给卷帘，于是 220px 的面板只剩约 60px 给整栈控制器行：
         * 用户想把力度行拖高，手柄却在中途停住，而屏幕上明明还有空间。
         *
         * 现在唯一的限制是面板的物理高度（否则左右两列会错位）；单行上限 320 仍在。
         */
        const lanes = stripSourceComments(source(join("features", "midiEditor", "lanes.ts")));
        expect(lanes).not.toContain("minRollPx");
        expect(lanes).toContain(
            "export function midiLaneHeightBudget(panelHeightPx: number, chromePx: number)",
        );
        const label = stripSourceComments(midiSource("MidiLaneLabel.tsx"));
        // 拖动上限仍是**单行物理上限**：面板矮时也不该拒绝这一次拖动。
        expect(label).toContain("max={MIDI_LANE_HEIGHT.max}");
        /*
         * 但**提交**要夹到当前预算：否则存进去的是 320，渲染时又被压回预算 ——
         * 用户松手看到行高回弹，而设置里留下一个屏幕从未显示过的数（I85）。
         * 提交归行带管（它同时知道"这一行"与"整份行栈"）。
         */
        const row = stripSourceComments(midiSource("MidiLaneRow.tsx"));
        // 提交时的预算夹取走**唯一**算法（`fittedLaneHeight`），不再自己写一遍
        // `fitMidiLaneHeights(...).find(...)`。
        expect(row).toContain("fittedLaneHeight(");
        expect(row).toContain("maxStackPx");
    });

    it("G-TAKE-LENGTH-ONE-NAME：一个量只有一个界面名字", () => {
        /*
         * 同一个量曾经有两个名字：工具条叫「原长」，信息对话框叫「内容长度」。
         * 用户看到两个词、以为是两件事 —— 而它们是同一个字段
         * （`MidiTakeData.lengthSec`）。
         */
        expect(ZH.midi_take_length).toBe(ZH.midi_info_content_length);
        // 旧名字不得再出现在任何 MIDI 源文件里（注释也算：注释会变成下一轮的术语）。
        const offenders: string[] = [];
        for (const name of midiProductFiles()) {
            if (midiSource(name).includes("原长")) offenders.push(name);
        }
        for (const name of readdirSync(join(ROOT, "features", "midiEditor"))) {
            if (!/\.(ts|tsx)$/.test(name) || /\.test\./.test(name)) continue;
            if (readFileSync(join(ROOT, "features", "midiEditor", name), "utf8").includes("原长")) {
                offenders.push(name);
            }
        }
        expect(offenders, "「原长」这个旧名字又回来了").toEqual([]);
        // 三条旧文案已删除（它们要么解释语义、要么描述一个不再存在的状态）。
        for (const key of [
            "midi_take_length_hint",
            "midi_take_length_needs_clip",
            "midi_take_length_readout",
        ]) {
            expect(ZH[key], key + " 应该已被删除").toBeUndefined();
        }
    });

    it("G-NO-PROSE-TOOLTIP：tooltip 不写解释", () => {
        /*
         * 工具条的 tooltip 只回答"这个控件是什么 / 这一下会发生什么"。曾经有一条
         * 36 字的解释（"原长是这条 take 的内容长度与循环周期；它不改变片段在时间轴
         * 上的长度"）—— 那是说明书，不是提示。
         *
         * 判据：MIDI 编辑器消费的每一个 tooltip 文案，中文里不得出现分号或句号。
         * 一句话读完就该结束；需要第二句，说明它不该在 tooltip 里。
         */
        const keys = new Set<string>();
        for (const name of midiProductFiles()) {
            const text = midiSource(name);
            for (const hit of text.matchAll(/tooltip/gi)) {
                // tooltip 的表达式可能跨行：取它后面一小段窗口里的所有 t("…")。
                const window = text.slice(hit.index, hit.index + 260);
                for (const key of window.matchAll(/t\("([a-zA-Z0-9_]+)"\)/g)) {
                    keys.add(key[1]!);
                }
            }
        }
        expect(keys.size).toBeGreaterThan(10);
        const offenders = [...keys].filter((key) => /[；。]/.test(ZH[key] ?? ""));
        expect(offenders, "tooltip 里出现了整句解释").toEqual([]);
        /*
         * 第二刀：**手势说明**也不属于 tooltip。
         *
         * 「拖动调整控制器行高度（双击复位）」把两件事说了两遍：拖动是抓手唯一能做的
         * 事（不需要说），双击复位由 `DockGutter` 的 onReset 承担（写进 tooltip 只是
         * 把同一个动作再说一遍）。现在它只写「调整行高」。
         */
        const gestureProse = [...keys].filter((key) => /拖动|双击|按住|点击/.test(ZH[key] ?? ""));
        expect(gestureProse, "tooltip 里出现了手势说明").toEqual([]);
    });

    it("G-TAKE-LENGTH-UNIT：字段读数必须带单位", () => {
        /*
         * 裸数字不是"简洁"，是没有本地化：`0.050` 分不清是秒、小节还是毫秒。
         * 读数只允许经 `takeLengthField` 产出（它决定什么时候补后缀）。
         */
        const field = stripSourceComments(
            source(join("features", "midiEditor", "takeLengthField.ts")),
        );
        expect(field).toContain("export function takeLengthFieldLabel(");
        const derived = stripSourceComments(midiSource("useMidiEditorDerived.ts"));
        expect(derived).toContain("takeLengthFieldLabel(");
        /*
         * 【字段换成数值输入之后单位从哪来】它是 `AppNumberField`，单位由 `suffix`
         * 显式给出（`midi_take_length_unit_suffix`）—— 比"读数函数顺手补后缀"更强：
         * 一个没有后缀的数字字段在类型上就不成立。
         */
        const takeLengthField = stripSourceComments(midiSource("MidiTakeLengthField.tsx"));
        expect(takeLengthField).toContain("<AppNumberField");
        expect(takeLengthField).toContain('suffix={t("midi_take_length_unit_suffix")}');
        // 字段自己不得退回"裸时长"读数。
        expect(takeLengthField).not.toContain("readoutDuration(");
    });

    it("G-TAKE-LENGTH-REACHABLE：窄面板下内容长度仍可达", () => {
        /*
         * 字段本身在让位档位 6 就消失（与"默认长度"同档）。如果「⋯」里没有它，
         * 窄面板下这个数就**完全不可达** —— 用户能看到标尺上的线，却改不动。
         */
        const toolbar = stripSourceComments(midiSource("MidiEditorToolbar.tsx"));
        /*
         * 「⋯」的条目现在住在 `midiOverflowMenu`（它是纯函数，见 I128）——
         * 判据本身不变：窄面板下必须仍然有一个"内容长度"盒子。
         */
        expect(toolbar).toContain("buildMidiOverflowMenu(");
        const overflow = stripSourceComments(midiSource("midiOverflowMenu.ts"));
        expect(overflow).toContain('key: "take-length"');
        // 条目本身在**共享的那一份**里（见 G-TAKE-LENGTH-MENU-ONE）。
        expect(overflow).toContain("buildTakeLengthMenu(");
        /*
         * 【为什么"可达"这件事不再需要对话框】同一个数现在有两个直接操作：标尺手柄
         * 与工具条字段；而窄面板下「⋯」里的三条**落点**命令仍然一次到位。曾经还有
         * 第四项「编辑…」，它打开一个只读写同一个值的模态框 —— 已删除。
         */
        expect(toolbar).not.toContain("openTakeLengthDialog");
        expect(toolbar).not.toContain("takeLengthEditorOpen");
        const field = stripSourceComments(midiSource("MidiTakeLengthField.tsx"));
        expect(field).toContain("commitTakeLength");
        expect(field).toContain("disabled={!writable}");
        const menu = stripSourceComments(midiSource("takeLengthMenu.ts"));
        expect(menu).toContain('"midi_take_length_to_content"');
        expect(menu).toContain('"midi_take_length_from_selection"');
        expect(menu).toContain('"midi_take_length_to_playhead"');
        // 第四项「编辑…」已退役：菜单在两个表面上完全相同，词条也一并删除。
        expect(menu).not.toContain("onEdit");
    });

    it("G-TAKE-LENGTH-MENU-ONE：内容长度的菜单只有一份（I104）", () => {
        /*
         * 手柄右键 2 条、工具条 4 条：同一个量两个不同构的菜单。用户看不出哪个才是
         * 完整的，而"两处各写一遍"这件事在测试里看不出来 —— 它们都"能打开一个菜单"。
         */
        const menu = stripSourceComments(midiSource("takeLengthMenu.ts"));
        expect(menu).toContain("export function buildTakeLengthMenu(");
        /* 允许的非菜单消费者：只有 `takeLengthMenu.ts` 自己。 */
        for (const name of midiProductFiles()) {
            if (name === "takeLengthMenu.ts") continue;
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 自己写了内容长度菜单条目").not.toContain(
                'label: t("midi_take_length_to_content")',
            );
        }
        // 两处都必须调它：标尺手柄与工具条「⋯」。
        expect(stripSourceComments(midiSource("MidiTakeLengthHandle.tsx"))).toContain(
            "buildTakeLengthMenu(",
        );
        expect(stripSourceComments(midiSource("midiOverflowMenu.ts"))).toContain(
            "buildTakeLengthMenu(",
        );
    });

    it("G-INFO-READONLY：片段信息只读（而且不再是一个对话框）", () => {
        /*
         * 整张表 13 行全是"这条 take 是什么"的事实，只有"内容长度"一行曾经是
         * 输入框，旁边还并排着同一个数的第二份读数。信息 = 只读；写入口只有两个
         * （工具条字段、标尺手柄）。
         *
         * 【为什么它现在叫「片段信息」而不是「信息对话框」】它已经搬进右轨的
         * 「片段」页（I304）：只读内容不该用模态挡住它描述的东西。
         */
        const info = stripSourceComments(midiSource("MidiClipInfoPanel.tsx"));
        expect(info).not.toContain("AppNumberField");
        expect(info).not.toContain("commitTakeLength");
        expect(info).toContain("midi_info_content_length");
        // 面板里不许出现对话框（它由右轨承载）。
        expect(info).not.toContain("AppDialog");
        // 旧的两个只读模态已经删除：文件不存在，引用也不存在。
        expect(existsSync(join(MIDI_DIR, "MidiInfoDialog.tsx"))).toBe(false);
        expect(existsSync(join(MIDI_DIR, "MidiEventListDialog.tsx"))).toBe(false);
    });

    it("G-NO-READONLY-MODAL：面板里没有只读模态（I304）", () => {
        /*
         * 【它防的是什么】「片段信息」与「事件列表」曾经各是一个**只有一个关闭按钮**
         * 的 `AppDialog`：整张表全是只读事实，却要用一个模态挡住它描述的画布。
         * 用户在模态里读到"播放窗口只到 8 秒"，抬头却看不见标尺。
         *
         * 【判据】面板目录里不存在 `actions` 恰好只有一项、且那一项是 `close` 的
         * 对话框。判据看的是**形状**，不是文件名：下一个"只读对话框"换个名字也拦得住。
         *
         * 【为什么要再问"里面有没有可编辑控件"】设置对话框也是"只有一个关闭按钮"
         * —— 它的每个字段**就地生效**（改完即写、没有确定 / 取消），因此那个关闭
         * 按钮不是"唯一能做的事"，而是"离开"。只读模态的形状是"只有一个关闭按钮
         * **且**没有任何可编辑控件"，两者缺一不可。
         */
        const offenders: string[] = [];
        let scanned = 0;
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            let from = 0;
            for (;;) {
                const at = code.indexOf("actions={[", from);
                if (at < 0) break;
                from = at + 1;
                const end = code.indexOf("]}", at);
                if (end < 0) continue;
                scanned += 1;
                const body = code.slice(at, end);
                const ids = body.match(/id:\s*"[^"]+"/g) ?? [];
                if (ids.length !== 1 || !ids[0]!.includes('"close"')) continue;
                // 有可编辑控件 ⇒ 它是"就地生效"的编辑对话框，不是只读模态。
                const EDITABLE = [
                    "AppNumberField",
                    "AppTextField",
                    "AppSelect",
                    "AppSwitchRow",
                    "AppSegmentedControl",
                    "AppSlider",
                ];
                if (EDITABLE.some((primitive) => code.includes(primitive))) continue;
                offenders.push(name + ":" + String(code.slice(0, at).split("\n").length));
            }
        }
        expect(scanned, "一个对话框动作表都没扫到：判据失效了").toBeGreaterThan(5);
        expect(offenders, "这些对话框只有一个关闭按钮 —— 只读内容应当进右轨").toEqual([]);
    });

    it("G-KEYS-FOCUS-KEYBOARD-ONLY：焦点带只由键盘触发", () => {
        /*
         * 那条带的语义是"↑/↓ 现在停在哪一行"。它曾经挂在 `focus` 上，而 Chromium
         * 在 mousedown 时就会给可聚焦元素发 focus —— 于是点一下琴键（只想听个音）
         * 也会留下一条不会消失的高亮带。
         */
        const keys = stripSourceComments(midiSource("MidiEditorKeys.tsx"));
        expect(keys, "焦点带又被 focus 事件点亮了").not.toContain('addEventListener("focus"');
        // 指针一按下就收掉；键盘操作里才点亮。
        expect(keys).toContain('addEventListener("pointerdown", onPointerDown)');
        expect(keys).toContain("keyboardFocusRef.current = true");
        expect(keys).toContain("keyboardFocusRef.current = false");
        // "这一列有焦点"仍由 :focus-visible 的焦点环回答。
        expect(keys).not.toContain("outline-none");
    });

    it("G-LANE-NO-SELECTION-BAND：选择不铺背景", () => {
        /*
         * 控制器行曾经按选中音符的时间区间铺**整行高**的半透明矩形。力度柱本身
         * 已经按选中上色 —— 同一件事画了两遍，其中一遍盖住网格、也答不出"是哪
         * 一根柱"。控制器行（CC / 弯音）更不该有：一个 CC 点可以跨越十枚音符，
         * "哪些点属于选中音符"不是一个可定义的问题。
         */
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 又画了选择带").not.toContain("drawLaneSelectionBands");
            expect(code, name + " 又声明了选择带颜色").not.toContain("laneSelectionBand");
        }
        // 力度行的选择只剩"柱子上色"这一种表达。
        expect(stripSourceComments(midiSource("MidiVelocityLane.tsx"))).toContain(
            "velocityBarSelected",
        );
        /*
         * 控制器行仍然不接收**音符**选择：一个 CC 点可以跨越十枚音符，"哪些点属于
         * 选中音符"不是一个可定义的问题。
         *
         * 它有自己的**点选择**（readSelectedPointIndex）：那是一个点、一个环，
         * 不是一条铺满行高的带子 —— 两者不是同一件事，这里分开断言。
         */
        const expression = stripSourceComments(midiSource("MidiExpressionLane.tsx"));
        expect(expression).not.toContain("readSelected(");
        expect(expression).not.toContain("readSelectedNotes");
        expect(expression).not.toContain("readNotes");
        expect(expression).toContain("readSelectedPointIndex");
        expect(expression).toContain("MIDI_EXPRESSION_POINT_HALO_PX");
    });

    it("G-VELOCITY-FLOOR-ZERO：力度增减只有一个实现，下限 0", () => {
        /*
         * 两份实现、两个下限：卷帘的 0 与力度行的 1。用户在力度行里把力度调到 0 是
         * 不可能的（「设为力度 0」静默变成 1），而在卷帘里可以 —— 同一个量两条规则。
         */
        const commands = stripSourceComments(commandActionsSource());
        // 力度路径上不得再出现"下限 1"。
        expect(commands, "力度又被夹到 1 了").not.toMatch(/Math\.max\(1,\s*Math\.min\(127/);
        expect(commands, "第二份 ±力度 实现又回来了").not.toContain(
            "export function laneChangeVelocity(",
        );
        // 唯一的实现收作用域做参数。
        expect(commands).toContain("export async function changeVelocity(");
        expect(commands).toContain("indices?: readonly number[]");
        // 两条菜单命令都只是"作用域 = 命中的柱"的转发。
        const specs = stripSourceComments(commandRegistrySource());
        expect(specs).toContain("laneMenuBarIndices(ctx)");
        expect(specs).not.toContain("laneChangeVelocity");
    });

    it("G-VELOCITY-HIT-IS-RECT：力度柱的命中是矩形，涂抹是唯一看列的地方", () => {
        /*
         * 旧命中只看 x（注释写着「纵向不参与」），于是指针停在柱子**上方**的空白里也
         * 抓着那根柱：光标是 ns-resize、气泡写着「力度 100」，按下就改值。
         *
         * 而 lane 的纵轴是力度值 —— **柱子的高度就是它的值**，柱子上方那块空白没有值。
         * 现在按下 / 悬停 / 双击 / 右键一律走按点命中；只有"涂抹"可以只看列
         * （它的语义是"我按在空白里，横着扫过去"）。
         */
        const layout = stripSourceComments(midiSource("midiVelocityLayout.ts"));
        expect(layout).toContain("VELOCITY_BAR_HIT_SLOP_PX");
        expect(layout).toContain("VELOCITY_BAR_MIN_HIT_PX");
        expect(layout, "旧的两层命中又回来了").not.toContain("export function hitVelocityBar(");

        // 按列命中只允许出现在一次调用点上：涂抹。
        const offenders: string[] = [];
        for (const name of midiProductFiles()) {
            // 定义文件不算调用点（它当然要写一次自己的名字）。
            if (name === "midiVelocityLayout.ts") continue;
            const code = stripSourceComments(midiSource(name));
            const uses = (code.match(/velocityBarAtColumnX\(/g) ?? []).length;
            if (uses === 0) continue;
            const allowed = name === "midiLaneGestureTable.ts" ? 1 : 0;
            if (uses > allowed) offenders.push(name + " × " + String(uses));
        }
        expect(offenders, "按列命中只允许涂抹用").toEqual([]);

        // 手势层四处（按下 / 悬停 / 双击 / 右键）都走按点命中。
        const gestures = stripSourceComments(laneHandlerSource());
        expect((gestures.match(/velocityBarAtPoint\(/g) ?? []).length).toBeGreaterThanOrEqual(3);
        expect(gestures).not.toContain("velocityBarAtColumnX(");
        // 柱子高度、命中、双击预填三处共用同一个"柱子的值"。
        expect(stripSourceComments(midiSource("MidiVelocityLane.tsx"))).toContain(
            "velocityBarValue(",
        );
        expect(layout).toContain("export function velocityBarValue(");
    });

    it("G-LANE-ONE-NODE：一条行带只有一个 DOM 节点", () => {
        /*
         * 旧实现把同一条行拆成**两个**兄弟子树（左列标签 + 右列画布），靠"两边写同一个
         * heightPx"逐像素对齐。于是一个布局事实要靠"记得写两遍"来成立；只要一边多出
         * 1px，第 N 行的刻度就与第 N 行的柱子错开。
         */
        const offenders: string[] = [];
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            if (!/data-hs-midi-lane-row={/.test(code)) continue;
            if (name !== "MidiLaneRow.tsx") offenders.push(name);
        }
        expect(offenders, "data-hs-midi-lane-row 只允许出现在行带里").toEqual([]);
        for (const name of midiProductFiles()) {
            expect(stripSourceComments(midiSource(name)), name + " 还有两列结构").not.toContain(
                "data-hs-midi-lane-surface",
            );
        }
        // 拖着写 DOM 的那一侧也只写一个节点。
        const height = stripSourceComments(midiSource("useMidiLaneStackHeight.ts"));
        expect(height).toContain("querySelector<HTMLElement>(`[data-hs-midi-lane-row=");
        expect(height, "又遍历两棵树了").not.toContain("querySelectorAll<HTMLElement>");
    });

    it("G-NO-EDIT-BOUNDS：编辑器没有编辑域上界（I99）", () => {
        /*
         * 编辑域曾经是 [0, canvasLengthSec]，而画布长度 = max(内容, 工程, 4 小节) +
         * 1 小节。用户从没设过它；它还会跟着工程里**别的片段**变长。四处生效：
         * planDrawNote / planMoveNotes / planResizeNotes / newNoteHere。
         *
         * 唯一的边界现在是 MIDI_TIME_MAX_SEC（24 小时，物理）。
         */
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 又造了一个编辑域").not.toContain("editBounds");
            expect(code, name + " 又造了一个编辑域").not.toContain("MidiItemBounds");
            expect(code, name + " 又有了越界提示").not.toContain("ignored-beyond-item");
            expect(code, name + " 又有了越界提示").not.toContain("midi_notice_beyond_item");
        }
        // 上界只有一个数，且它与内容长度的物理上限是同一个。
        const takeLength = stripSourceComments(
            source(join("features", "midiEditor", "takeLength.ts")),
        );
        expect(takeLength).toContain("export const MIDI_TIME_MAX_SEC = MIDI_TAKE_LENGTH.max");
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 自己发明了时间上界").not.toContain("86_400");
        }
    });

    it("G-TAKE-LENGTH-DISPLAY：手柄的显示值有三层（I97）", () => {
        /*
         * 只有 `drag ?? committed` 时，松手那一帧读回的是**旧的已提交值**：线先闪回
         * 原位，等 React 把乐观层渲染出来再跳到新位。第三层（pending）就是那段时间里
         * 屏幕上的值。
         */
        const handle = stripSourceComments(midiSource("MidiTakeLengthHandle.tsx"));
        expect(handle).toContain("takeLengthDisplayValue");
        expect(handle).toContain("beginTakeLengthDrag");
        expect(handle).toContain("endTakeLengthDrag");
        expect(handle).toContain("settleTakeLengthDisplay");
        expect(handle).toContain("abandonTakeLengthDisplay");
        // 两层读取必须绝迹。
        expect(handle, "两层显示值回来了").not.toContain("draftRef.current ??");
        // 纯函数那一侧：状态机只有那两个字段。
        const display = stripSourceComments(
            source(join("features", "midiEditor", "takeLengthDisplay.ts")),
        );
        expect(display).toContain("readonly drag: number | null");
        expect(display).toContain("readonly pending: number | null");
    });

    it("G-LANE-GRIP-FULL-WIDTH：抓手是行带顶边的**整宽** 6px 带", () => {
        /*
         * 行栈里曾经有两个"看起来能拖"的东西：真正起作用的 DockGutter，和旁边
         * 一条 24×3 的圆角短杠（pointer-events-none）。实测短杠的下半截落在命中区
         * 之外 —— 抓住它等于抓空。用户看到"一条短杠 + 一条分隔线"，于是"有时候
         * 能拖、有时候不能"。
         */
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 又画了一条装饰短杠").not.toContain("MIDI_LANE_GRIP_BAR");
            expect(code, name + " 又算了一份抓手矩形").not.toContain("laneGripRect");
        }
        const label = stripSourceComments(midiSource("MidiLaneLabel.tsx"));
        // 抓手带里只有 DockGutter 一个子元素 —— 没有任何 pointer-events-none 的装饰。
        expect(label).not.toContain("pointer-events-none absolute left-1/2");
        // 命中区上下各 3px 居中在行的顶边上（视觉的线在哪，命中区就在哪）。
        expect(label).toContain("top: -MIDI_LANE_GRIP_PX / 2");
        /*
         * 【为什么"整宽"要单独钉】`left-0 right-0` 的宽度来自**包含块**。它挂在
         * 56px 的标签列里时就是"左上角一个很短的抓手"（用户报的原始现象）。
         */
        expect(label).toContain("absolute left-0 right-0");
        const row = stripSourceComments(midiSource("MidiLaneRow.tsx"));
        expect(row).toContain("<LaneGrip");
        // 行带不得裁剪：抓手上下各 3px 越界，裁了第一条行就只剩一半。
        const rowBand = row.slice(
            row.indexOf("data-hs-midi-lane-row"),
            row.indexOf("<MidiLaneHeader"),
        );
        expect(rowBand, "行带把抓手裁掉了").not.toContain("overflow-hidden");
    });

    it("G-LANE-NO-HEIGHT-MENU：行高只有抓手一个入口（I96）", () => {
        /*
         * 抓手能拖到 [min, max] 的任意高度，而三档菜单只能表达三个值 —— 用户拖到
         * 73px 之后打开菜单，三个 radio 一个都不亮：菜单在说"这条行的高度不属于这
         * 三档里的任何一个"，而它同时又不给第四档。
         */
        const menu = stripSourceComments(midiSource("midiLaneMenu.ts"));
        expect(menu).not.toContain("lane-height");
        expect(menu).not.toContain("setLaneHeight");
        const actions = stripSourceComments(midiSource("MidiLaneLabel.tsx"));
        expect(actions).not.toContain("setLaneHeight:");
        // i18n 那三条文案也不该还活着。
        for (const key of [
            "midi_lane_height",
            "midi_lane_height_compact",
            "midi_lane_height_standard",
            "midi_lane_height_tall",
        ]) {
            expect(ZH[key], key + " 应该已被删除").toBeUndefined();
        }
    });

    it("G-PARAM-ALL-MIDI：参数编辑器映射全部 MIDI 片段", () => {
        const canvas = stripSourceComments(
            source(join("components", "layout", "pianoRoll", "MidiNotePreviewCanvas.tsx")),
        );
        expect(canvas).not.toContain("rootTrackId");
        expect(canvas).not.toContain("previewScope");
        expect(canvas).toContain("MAX_PARAM_MIDI_CLIPS");
        const settings = stripSourceComments(source(join("features", "midiEditor", "settings.ts")));
        expect(settings).not.toContain("previewScope");
        // 焦点仍然被传进来（它只决定浓度与绘制顺序）。
        expect(canvas).toContain("focusedClipId");
    });

    it("G-SELECTION-ONE-TRUTH：Clip 描边只读选中集合", () => {
        /*
         * 旧实现是 `selectedClipId === id || multiSelectedClipIds.includes(id)` ——
         * 两个真值加一个"或"。Ctrl 框选把 multi 清空之后，最后点击的那条 clip
         * 仍然靠 `selectedClipId` 留着描边：用户看到的是"框选全取消了，还剩一个"。
         */
        const host = stripSourceComments(
            source(
                join("components", "layout", "timeline", "kernel", "host", "timelineKernelHost.ts"),
            ),
        );
        expect(host).toContain("selected: d.selectedClipIds.includes(clip.id)");
        expect(host, "描边又用两个真值做或了").not.toContain("d.selectedClipId === clip.id ||");
        // 选择只有一份快照；两个旧字段是投影。
        const types = stripSourceComments(
            source(join("features", "session", "sessionSlice", "types.ts")),
        );
        expect(types).toContain("clipSelection: ClipSelectionSnapshot");
        const slice = stripSourceComments(source(join("features", "session", "sessionSlice.ts")));
        expect(slice).toContain("function writeClipSelection(");
        expect(slice).toContain("state.multiSelectedClipIds = [...snapshot.ids]");
        expect(slice).toContain("state.selectedClipId = snapshot.primaryId");
    });

    it("G-MARQUEE-EFFECTIVE：框选预览就是最终选择", () => {
        /*
         * 旧实现画的是原始命中集。Ctrl 框选的最终结果是"旧集合与命中集的对称差"，
         * 于是框选期间**已选中的音符反而变暗、未选中的变亮**，松手后又翻回来。
         */
        const selection = stripSourceComments(midiSource("useMidiEditorSelection.ts"));
        expect(selection).toContain("effective");
        expect(selection).toContain("mergeMarqueeIndices(");
        expect(selection).toContain("marqueeRef.current?.effective ?? selectedIndexSetRef.current");
        const canvas = stripSourceComments(midiSource("MidiEditorNotesCanvas.tsx"));
        expect(canvas, "画布又拿命中集覆盖有效选择了").not.toContain("preview ?? d.readSelected()");
        expect(canvas).toContain("d.readSelected()");
        /*
         * 力度行的**选中柱**读同一份有效选择（框选期间实时更新）。
         *
         * 控制器行没有这一条：它不表达"选中"（见 G-LANE-NO-SELECTION-BAND）。
         */
        const velocity = stripSourceComments(midiSource("MidiVelocityLane.tsx"));
        expect(velocity).toContain("readSelected");
        expect(velocity).toContain("velocityBarSelected");
        expect(stripSourceComments(midiSource("MidiLaneRow.tsx"))).toContain(
            "readSelected={lanes.readSelected}",
        );
    });

    it("G-SHIFT-RANGE：Shift 点击 / 框选都是范围替换", () => {
        const table = stripSourceComments(midiGestureSource());
        expect(table).toContain("function releaseAsRangeSelection(");
        // 两条收尾都必须调它：空白与音符。
        const blank = table.slice(table.indexOf("function releaseAsBlankClick("));
        expect(blank.slice(0, 400)).toContain("releaseAsRangeSelection(");
        const note = table.slice(table.indexOf("function releaseAsNoteClick("));
        expect(note.slice(0, 400)).toContain("releaseAsRangeSelection(");
        // 框选提交没有 "add" 分支。
        expect(stripSourceComments(midiSource("midiSelection.ts"))).not.toContain('"add"');
        expect(stripSourceComments(midiSource("useMidiEditorSelection.ts"))).not.toContain('"add"');
    });

    it("G-DRAW-NO-VERTICAL-SCROLL：绘制手势只有水平轴", () => {
        const policy = stripSourceComments(
            source(join("features", "midiEditor", "drawAxisPolicy.ts")),
        );
        expect(policy).toContain('case "draw":');
        expect(policy).toContain('case "empty":');
        const edge = stripSourceComments(midiSource("midiGestureEdgeScroll.ts"));
        expect(edge).toContain("resolveAxes");
    });

    it("G-MARQUEE-ONE-VISUAL：时间轴与 MIDI 共用 hs-marquee-box", () => {
        expect(midiSource("MidiMarqueeOverlay.tsx")).toContain("hs-marquee-box");
        const host = stripSourceComments(
            source(
                join("components", "layout", "timeline", "kernel", "host", "timelineKernelHost.ts"),
            ),
        );
        expect(host).toContain("hs-marquee-box");
        const canvas = stripSourceComments(midiSource("MidiEditorNotesCanvas.tsx"));
        expect(canvas).not.toContain("selectionBand");
        expect(canvas).not.toContain("readMarquee");
    });

    it("G-MARQUEE-CURSOR：右键框选用 crosshair，手势移动不写 grabbing", () => {
        const handlers = stripSourceComments(midiSource("useMidiEditorCanvasHandlers.ts"));
        expect(handlers).not.toContain('applyCursor("grabbing"');
        expect(midiSource("midiGestureTable.ts")).toContain('applyCursor("crosshair"');
    });

    it("G-MARQUEE-GLYPH：两个表面用同一套符号提示，没有文本", () => {
        const host = stripSourceComments(
            source(
                join("components", "layout", "timeline", "kernel", "host", "timelineKernelHost.ts"),
            ),
        );
        const overlay = stripSourceComments(midiSource("MidiMarqueeOverlay.tsx"));
        expect(host).toContain("marqueeModeGlyph(");
        expect(overlay).toContain("marqueeModeGlyph(");
        expect(host).not.toContain("marquee_mode_");
        expect(overlay).not.toContain("marquee_mode_");
        expect(overlay).not.toContain("useI18n");
        // 普通框选不留空胶囊：样式层用 :empty 收掉 badge。
        expect(source("index.css")).toContain(".hs-marquee-box__badge:empty");
    });

    it("G-MARQUEE-LIVE-POINTER：模式切换按当前指针重算", () => {
        // 框选与音符拖动共用**一台**约束循环器（见 `constraintCycler`）。
        const cycler = stripSourceComments(
            source(join("features", "selection", "constraintCycler.ts")),
        );
        // 左键在右键拖拽中只以 pointermove 的 buttons 跃迁到达。
        expect(cycler).toContain('addEventListener("pointermove"');
        expect(cycler).toContain("PRIMARY_BUTTON_BIT");
        // 装了 pointermove 的手势必须有失焦收尾（见 gestureFocusGuard 门禁）。
        expect(cycler).toContain("registerDragAbort(");
        const host = stripSourceComments(
            source(
                join("components", "layout", "timeline", "kernel", "host", "timelineKernelHost.ts"),
            ),
        );
        expect(host).toContain("dragAutoScrollEvent ?? event");
        expect(host).toContain("onChanged: (pointer)");
        const gestures = stripSourceComments(midiSource("midiGestureTable.ts"));
        expect(gestures).toContain("onChanged: (pointer)");
    });

    it("G-NO-EMPTY-LANE-CREATE：双击空白不再创建 MIDI 片段", () => {
        expect(existsSync(join("features", "midiEditor", "emptyLaneClip.ts"))).toBe(false);
        for (const name of [
            join("components", "layout", "TimelinePanel.tsx"),
            join("components", "layout", "timeline", "kernel", "TimelineKernelView.tsx"),
            join("components", "layout", "timeline", "kernel", "host", "timelineKernelHost.ts"),
            join("components", "layout", "timeline", "hooks", "useTimelineMidiActions.ts"),
        ]) {
            const code = stripSourceComments(source(name));
            expect(code, name + " 仍保留空白双击建片段").not.toContain("onEmptyLaneDoubleClick");
            expect(code, name + " 仍保留空白双击建片段").not.toContain("handleCreateEmptyMidiClip");
            expect(code, name + " 仍保留空白双击建片段").not.toContain("planEmptyLaneMidiClip");
        }
    });

    it("G-MARQUEE-MODES：三模式与两个切换入口都存在", () => {
        expect(
            stripSourceComments(source(join("features", "selection", "marqueeMode.ts"))),
        ).toContain("export function nextMarqueeMode");
        expect(
            stripSourceComments(source(join("features", "selection", "constraintCycler.ts"))),
        ).toContain("installConstraintCycler");
        expect(midiSource("midiGestureState.ts")).toContain("marqueeMode: MarqueeMode");
    });

    it("G-PARAM-MIDI-SURFACE-FRAME：预览只消费主画布的 surfaceFrame", () => {
        const canvas = stripSourceComments(
            source(join("components", "layout", "pianoRoll", "MidiNotePreviewCanvas.tsx")),
        );
        expect(canvas).toContain("surfaceFrame");
        expect(canvas).not.toContain("resolvePitchLattice");
        // canvas 是 replaced element：没有 h-full w-full 时布局尺寸会随
        // canvas.width 反向放大，整层音符分形消失。
        expect(canvas).toContain("h-full w-full");
        expect(
            stripSourceComments(
                source(join("features", "midiEditor", "projection", "surfaceFrame.ts")),
            ),
        ).toContain("resolvePianoRollSurfaceFrame");
    });

    it("G-MIDDLE-PAN-ONE-CURSOR：没有 body 光标，属性只在原语里写", () => {
        for (const name of midiProductFiles()) {
            const code = stripSourceComments(midiSource(name));
            expect(code, name + " 又写 body 光标").not.toContain(
                'document.body.style.cursor = "grabbing"',
            );
        }
        const pan = stripSourceComments(
            source(join("components", "layout", "shared", "middlePan.ts")),
        );
        expect(pan).toContain('MIDDLE_PAN_ATTR = "data-hs-middle-pan"');
        expect(pan).toContain("beginMiddlePan");
    });

    it("G-CLIP-FACTS-RANGE-ONLY：时间轴头部不再拼音符数", () => {
        const facts = stripSourceComments(source(join("features", "midiEditor", "clipFacts.ts")));
        expect(facts).not.toContain("formatCount");
        expect(facts).not.toContain("MIDI_FACTS_COUNT_MIN_WIDTH_PX");
        expect(facts).toContain("formatMidiClipFactsLabel");
    });

    it("G-READOUT-NO-STALE：收尾用 pointerup 事件坐标", () => {
        expect(midiSource("useMidiEditorGestures.ts")).toContain("resolveHoverAfterGesture");
    });

    /*
     * ★ 用户报障：**按住鼠标的那一刻读数消失**，拖起来才回来。
     *
     * 悬停读数与手势读数共用同一个节点，而手势读数要到第一次移动才产生。按下时
     * 若先把悬停读数藏掉，屏幕上就出现一个空洞。正确的形状是**移交**：
     * 收口先 `setGestureActive(true)`（原地接管，不藏），再 `clearHover()`（那一次
     * hideHover 被持有者表忽略）；没有读数的手势由 `midiGestureShowsReadout` 显式
     * 藏掉。画布自己再清一次悬停，就绕过了这条顺序。
     */
    it("G-READOUT-HANDOFF：按下移交悬停读数，不在画布上先藏", () => {
        const canvas = stripSourceComments(midiSource("useMidiEditorCanvasHandlers.ts"));
        // 只切"按下"那一段：离开画布仍然要清悬停（指针已经不在任何音符上了）。
        const pointerDown = canvas.slice(
            canvas.indexOf("const onCanvasPointerDown"),
            canvas.indexOf("const onCanvasPointerMove"),
        );
        expect(pointerDown.length).toBeGreaterThan(0);
        expect(pointerDown).not.toContain("clearHover();");
        const scope = stripSourceComments(midiSource("midiInteractionScope.ts"));
        // 顺序承重：先移交（不藏），再清悬停。
        const handover = scope.indexOf("readout.setGestureActive(true)");
        expect(handover).toBeGreaterThanOrEqual(0);
        expect(handover).toBeLessThan(scope.indexOf("clearHover();"));
        // 没有读数的手势必须显式藏掉（否则屏上会留下一枚已经被删掉的东西）。
        expect(scope).toContain("midiGestureShowsReadout(gesture.kind)");
        // 读数层：手势开始只切持有者，不再把悬停气泡藏掉。
        const readout = stripSourceComments(midiSource("useMidiReadout.ts"));
        const from = readout.indexOf("const setGestureActive");
        const to = readout.indexOf("React.useEffect(", from);
        const setGestureActive = readout.slice(from, to);
        expect(setGestureActive).not.toContain("hideNode");
        expect(setGestureActive).toContain('kind: "gesture"');
    });

    it("G-BOX-SELECT-AUTOSCROLL：时间轴框选进入自动滚屏表", () => {
        const drag = stripSourceComments(
            source(
                join("components", "layout", "timeline", "kernel", "input", "dragAutoScroll.ts"),
            ),
        );
        expect(drag).toContain('kind === "box-select"');
        expect(drag).toContain("marqueeMode");
    });
});

/*
 * ★ 2026-12-08 的第二组：**面板模型不能再长回两千行**。
 *
 * 拆分本身不是目的：目的是"读一层只需要读一个文件"。这条门禁守的是那个结果 ——
 * 任何一份重新长起来，阅读顺序就又会被淹掉一次。上限 700 是"一份文件能在一次
 * 屏幕滚动里读完"的经验值，比当时最大的那份（2046 行）小一个数量级。
 */
describe("门禁：面板模型的每一份都读得完", () => {
    it("G-TYPOGRAPHY-ROLES：面板不自己拼字号 + 颜色", () => {
        /*
         * 旧面板用 `text-qt-xs text-qt-text-muted` 手拼出"说明文字"：字号一档、颜色一档，
         * 两处各写一次。于是同一句话在检查器里是 12px、在对话框里是 11px，而"说明文字"
         * 这个角色在代码里根本不存在。`hs-type-caption` 是共享的角色类（见 index.css）。
         */
        const files = midiProductTree().map((name) => midiSource(name));
        expect(files.length).toBeGreaterThan(150);
        const offenders = files.filter((code) => /text-qt-xs text-qt-text-muted/.test(code));
        expect(offenders.length, "又手拼了字号 + 颜色").toBeLessThanOrEqual(0);
        /*
         * 命令带的分组标题 / 等宽必须走共享角色（它是命令索引的替代品）。
         *
         * 【为什么标题是 hs-menu__label 而不是 hs-type-section】它是一张**菜单形态**
         * 的浮层，分组标题就该与菜单里的分组标题同一个规格（11px / 600 / 弱化）。
         * hs-type-section 是面板分节标题（12px / 600），比菜单标题大一档 ——
         * 浮层里用面板标题会让"这一组"看起来比"这一项"重。
         */
        const palette = midiSource("MidiCommandPalette.tsx");
        expect(palette).toContain("hs-menu__label");
        expect(palette).toContain("hs-type-mono");
        // 行标签与"禁用 / 位置"列也必须走角色类，不得回到 hs-type-xs（不存在）。
        expect(palette).not.toContain("hs-type-xs");
    });

    it("G-CONTROL-TIER：文字按钮与图标按钮同一档", () => {
        /*
         * 图标按钮是 24px（`--qt-ctl-sm`）；文字按钮此前用同一个档位，于是"图标 + 文字"
         * 并排时文字那枚矮一截。两者现在都读 `--qt-ctl-md`（同一套控件档位）。
         */
        const toolbar = source(join("components", "layout", "shared", "PanelToolbar.tsx"));
        expect(toolbar).toContain("var(--qt-ctl-md)");
        // 真禁用：不是"看起来灰"。
        expect(toolbar).toContain("disabled={disabled}");
        expect(toolbar).toContain("aria-disabled");
    });

    it("G-MODEL-SIZE：两个 MIDI 目录的每个源文件都不超过 700 行", () => {
        /*
         * 【为什么从"四份装配文件"扩到"两个目录"】上一版只钉了模型的那四份，于是
         * 注册表、命令实现、手势处理器可以各自长到一千多行而门禁仍然绿 —— 而它们
         * 正是"改一个禁用条件要翻两千行"的那几份。判据必须是**目录级**的：不点名，
         * 才不会在拆分 / 改名之后静默失效。
         */
        const features = join(ROOT, "features", "midiEditor");
        const files = [
            ...midiProductTree().map((name) => join(MIDI_DIR, name)),
            ...readdirSync(features)
                .filter((name) => /\.(ts|tsx)$/.test(name) && !/\.test\./.test(name))
                .map((name) => join(features, name)),
        ];
        // 扫描下界：两个目录加起来必须真的读到一百多份文件。
        expect(files.length, "扫描的文件数不对：判据可能退化了").toBeGreaterThan(150);
        const offenders = files
            .map((file) => ({ file, lines: readFileSync(file, "utf8").split("\n").length }))
            .filter((entry) => entry.lines > 700);
        expect(offenders, "单文件超过 700 行（项目规范的 2 倍阈值）").toEqual([]);

        // 模型的四份装配文件仍在清单里（否则改名会让上面那条少扫四份）。
        for (const name of MIDI_MODEL_FILES) {
            expect(files, name + " 不在扫描范围里").toContain(join(MIDI_DIR, name));
        }
    });
});

/*
 * ★ 2026-12-08 的第二组：**一个时间律**（I200–I203）。
 *
 * 上一组（G-ONE-WINDOW）钉的是"工程长度只在两个翻译点出现"。这一组钉的是更底下的
 * 那一层：源域 ↔ 工程域的**换算**本身。
 *
 * | 门禁 | 防的是 |
 * |---|---|
 * | `G-CLIP-WINDOW-ONE-TRUTH` | 第四份窗口算术（每多一份，就多一个"改完内容长度还按旧的走"） |
 * | `G-TAKE-CYCLE` | 卷帘的周期又退回"存储的源窗口跨度" |
 * | `G-WORLD-IS-TAKE` | 画布的世界又由工程里**别的片段**决定 |
 */
describe("★ 门禁：一个时间律（I200–I203）", () => {
    /** 时间模型要扫描的源文件：两个 MIDI 目录 + 时间轴的 Loop 渲染。 */
    function timeModelFiles(): string[] {
        const files = midiProductFiles().map((name) => join(MIDI_DIR, name));
        const features = join(ROOT, "features", "midiEditor");
        for (const name of readdirSync(features)) {
            if (/\.(ts|tsx)$/.test(name) && !/\.test\./.test(name))
                files.push(join(features, name));
        }
        files.push(join(ROOT, "utils", "loopRender.ts"));
        return files;
    }

    it("G-CLIP-WINDOW-ONE-TRUTH：窗口算术只有一份（I200）", () => {
        const files = timeModelFiles();
        /*
         * 【扫描下界】正则失效时 `offenders` 会恒为空数组 —— 那就是一条永远绿的
         * 门禁。下界让"扫描本身没跑起来"也变成红。
         */
        expect(files.length).toBeGreaterThan(150);
        /*
         * 【唯一的例外】`midiCurveDomain` 里的 `srcTotalLen` 是**音高镜像的轴长**
         * （倒放时 `srcTotalLen − rel`），不是回绕周期。它与后端
         * `trim_and_resample_midi` 的镜像轴逐字对齐，换成"放置长度 × 速率"会
         * 在"调用方传进来的是存储窗口而不是派生窗口"时悄悄改行为。
         */
        const allowed = new Set([join(ROOT, "features", "midiEditor", "midiCurveDomain.ts")]);
        const offenders: string[] = [];
        for (const file of files) {
            if (allowed.has(file)) continue;
            const code = strippedSource(file);
            /*
             * 自己减出"源窗口跨度"就是第二份周期。唯一允许的地方是
             * `features/timeline/clipConsumption` —— 它不在扫描集里，因为它就是那份实现。
             */
            if (/source(?:Start|End)Sec\s*-\s*[\w.?!]*source(?:Start|End)Sec/.test(code)) {
                offenders.push(file);
            }
        }
        expect(offenders, "有人在自己减窗口跨度（那是第二份周期）").toEqual([]);

        /*
         * 退役的符号一个都不许留。留一个就是一个"以前这里有过东西"的钩子，
         * 而它会被挂回去。
         */
        const corpus = sourceCorpus();
        expect(corpus.length).toBeGreaterThan(100_000);
        for (const symbol of [
            "MidiItemWindow",
            "midiLoopCycleSec",
            "takeSecToProjectSec",
            "sourceToProjectClamped",
        ]) {
            expect(countMatches(corpus, symbol), symbol + " 应该已经退役").toBe(0);
        }
        // 而且唯一实现必须在它该在的地方。
        expect(strippedSource(join(ROOT, "features", "timeline", "clipConsumption.ts"))).toContain(
            "export function resolveClipConsumption(",
        );
    });

    it("G-TAKE-CYCLE：卷帘的周期来自 take 的内容长度（I201）", () => {
        const target = strippedSource(join(MIDI_DIR, "midiItemTarget.ts"));
        expect(target).toContain("resolveClipConsumption(");
        /*
         * 这一行就是那条缺陷的全部修复。少了它，周期只能退回"存储的源窗口跨度"
         * —— 改过内容长度之后它就是旧值，而界面上没有任何东西会说这件事。
         */
        expect(target).toContain("contentLengthSec: boundary.midiTakeLengthSec");
        // 目标里带的必须是消费描述（不是某个"窗口"）。
        expect(target).toContain("readonly consumption: ClipConsumption;");
    });

    it("G-WORLD-IS-TAKE：画布的世界只由这条 take 决定（I203）", () => {
        const derived = strippedSource(join(MIDI_DIR, "useMidiEditorDerived.ts"));
        expect(derived).toContain("canvasLengthSec");
        /*
         * 【为什么连能力层也查】算出来就一定会有人用。工程末端留在能力层里，
         * 下一个需要"一个比 take 大的数"的人会直接拿到它 —— 而那就是 320 秒的
         * 世界重新长出来的方式。
         */
        expect(derived, "画布又读工程末端了").not.toContain("projectLengthSec");
        expect(
            strippedSource(join(MIDI_DIR, "useMidiEditorCapabilities.ts")),
            "工程末端还在能力层里",
        ).not.toContain("projectLengthSec");
        // 画布长度的两条输入都必须在（下界：不是空实现）。
        expect(derived).toContain("MIDI_DRAFT_ITEM_BARS");
        expect(derived).toContain("takeExtent.endSec");
    });
});

/*
 * ★ 2026-12-08 的第三组：**一个量一个夹取**（I209）。
 *
 * 同一个物理量被两套夹取夹过，是"同一枚音符在两个路径上是两个值"的根源。这一组
 * 防的不是"某个函数算错了"，而是"**第二份定义又被写回来了**"。
 */
describe("★ 门禁：一个量一个夹取（I209）", () => {
    const CLAMPS = join(ROOT, "features", "midiEditor", "clamps.ts");

    /** 这些符号只允许在 `clamps.ts` 里被**定义**。 */
    const CANONICAL = [
        "clampNoteVelocity",
        "clampPitchValue",
        "clampChannelMask",
        "clampMidiChannel",
        "clampControllerValue",
    ];

    /** 这些旧名字不许再有第二份定义（保留的只是委托别名）。 */
    const RETIRED = ["clampVelocity", "clampPitch", "clampMask", "clampPitchSourceMask"];

    function midiFiles(): string[] {
        const files = midiProductFiles().map((name) => join(MIDI_DIR, name));
        const features = join(ROOT, "features", "midiEditor");
        for (const name of readdirSync(features)) {
            if (/\.(ts|tsx)$/.test(name) && !/\.test\./.test(name))
                files.push(join(features, name));
        }
        return files;
    }

    it("G-ONE-CLAMP：夹取函数只有一份定义（I209）", () => {
        const files = midiFiles();
        expect(files.length).toBeGreaterThan(150);
        const offenders: string[] = [];
        for (const file of files) {
            if (file === CLAMPS) continue;
            const code = strippedSource(file);
            for (const symbol of CANONICAL) {
                if (new RegExp("export function " + symbol + "\\(").test(code)) {
                    offenders.push(file + " 又定义了 " + symbol);
                }
            }
        }
        expect(offenders, "同一个量出现了第二份夹取").toEqual([]);

        /*
         * 退役的四个名字：允许"委托别名"（一行 return），不允许**函数体里有算术**。
         * 判据是"花括号里有没有 Math."，而不是"名字出现过没有" —— 名字出现过恰恰
         * 是我们要的（调用点都改成了它们）。
         */
        const withArithmetic: string[] = [];
        for (const file of files) {
            const code = strippedSource(file);
            for (const symbol of RETIRED) {
                const pattern = new RegExp(
                    "function " + symbol + "\\s*\\([^)]*\\)\\s*:?[^{]*\\{([\\s\\S]{0,400}?)\\}",
                );
                const body = pattern.exec(code)?.[1];
                if (body != null && /Math\./.test(body)) withArithmetic.push(file + " → " + symbol);
            }
        }
        expect(withArithmetic, "旧名字下面还藏着第二份算术").toEqual([]);

        // 而且那份唯一的实现必须真的在（扫描下界：不是空文件）。
        const clamps = strippedSource(CLAMPS);
        for (const symbol of CANONICAL) {
            expect(clamps, "clamps.ts 缺 " + symbol).toContain("export function " + symbol + "(");
        }
    });

    /*
     * ★ 2026-12-09：**字面量**也是第二份夹取（G-ONE-CLAMP-LITERAL）。
     *
     * 上一轮的门禁只查"有没有第二个同名函数"。于是 `Math.max(0, Math.min(127, …))`
     * 在两个 MIDI 目录里又写了 **34 处** —— 它们各自决定坏值怎么办（有的给 0、
     * 有的给 NaN、有的不取整），而门禁一直是绿的。
     *
     * 判据：除了 `clamps.ts`，产品代码里不许出现这三个模式中的任何一个。
     */
    it("G-ONE-CLAMP-LITERAL：物理域没有字面量夹取（I308）", () => {
        const files = midiFiles();
        const patterns = [
            /Math\.max\(\s*0\s*,\s*Math\.min\(\s*127/,
            /Math\.min\(\s*127\s*,\s*Math\.max\(\s*0/,
            /Math\.min\(\s*15\s*,\s*Math\.max\(\s*0/,
            /Math\.max\(\s*0\s*,\s*Math\.min\(\s*15/,
        ];
        const offenders: string[] = [];
        for (const file of files) {
            if (file === CLAMPS) continue;
            const code = strippedSource(file);
            for (const pattern of patterns) {
                const hit = pattern.exec(code);
                if (hit) offenders.push(file + " → " + hit[0]);
            }
        }
        expect(offenders, "又出现了字面量夹取（应当走 clamps.ts）").toEqual([]);
        // 扫描下界：两个目录加起来有上百个产品文件，正则失效时不许静默变绿。
        expect(files.length).toBeGreaterThan(150);
    });

    it("G-ONE-GRID-VOCABULARY：UI 能选出的网格 = 归一化接受的网格（I209）", () => {
        const settings = strippedSource(join(ROOT, "features", "midiEditor", "settings.ts"));
        /*
         * session 的词表有 21 档，MIDI 的控件只摆 13 档。用宽词表做归一化，手改过的
         * 配置可以写进一个**UI 选不出来**的值 —— 下拉框当场显示空白。
         */
        expect(settings).toContain("export function isMidiGridChoice(");
        expect(settings).toContain("grid: isMidiGridChoice(input.grid)");
        expect(settings).toContain("noteLength: isMidiGridChoice(input.noteLength)");
        // 两个设置字段都不许再用宽词表。
        expect(settings).not.toContain("grid: isGridSize(");
        expect(settings).not.toContain("noteLength: isGridSize(");
    });
});

/*
 * ★ 2026-12-09：**位置真实性、播放窗口与表面收敛**（I300–I313）。
 *
 * 这一组的每一条都对应一个用户报过、而 291 条浏览器验收 + 6925 条单测全绿时
 * 依然存在的缺陷。它们不是"再测一遍"，是**第一次**问"这个位置存不存在"。
 */
describe("★ 门禁：位置真实性 / 播放窗口 / 表面收敛（I300–I313）", () => {
    it("G-REACHABLE-SEEK：可达层存在且被单独测过（I300）", () => {
        const consumption = strippedSource(
            join(ROOT, "features", "timeline", "clipConsumption.ts"),
        );
        for (const symbol of [
            "projectToSourceInClip",
            "sourceToProjectInClip",
            "nearestReachableLap",
            "seekTargetForSource",
        ]) {
            expect(consumption, "缺 " + symbol).toContain("export function " + symbol + "(");
        }
        // 落点是 number | null —— "没有位置"必须能表达。
        expect(consumption).toContain("): number | null {");
        // 而且必须有专门的用例文件（扫描下界：判据不是"读了一段源码"）。
        expect(
            existsSync(join(ROOT, "features", "timeline", "clipConsumption.reachability.test.ts")),
            "可达层没有用例",
        ).toBe(true);
    });

    it("G-PLAYHEAD-EXISTS：播放头只在窗口之内存在（I301）", () => {
        const wiring = strippedSource(join(MIDI_DIR, "useMidiEditorViewportWiring.ts"));
        // 读取器必须走可达层，不许再全域换算。
        expect(wiring).toContain("projectToSourceInClip(");
        expect(wiring).not.toContain("projectToSource(clip");
        // 四个元素 + 徽标共用同一个 placement（见驱动）。
        const driver = strippedSource(join(MIDI_DIR, "MidiPlayheadDriver.tsx"));
        expect(driver).toContain("readPlayheadPlacement");
        expect(driver).toContain("applyLapBadgeDom(");
        // 用例存在（四个元素 display:none 的判据在那一份里）。
        expect(existsSync(join(MIDI_DIR, "MidiPlayheadDriver.test.tsx"))).toBe(true);
    });

    it("G-LAP-ONE-TRUTH：圈号只有一处来源（I302）", () => {
        /*
         * 七个调用点：标尺拖动 / 空白单击 / 网格步进 / 分割 / 粘贴锚点 /
         * 内容长度对齐 / 菜单与模型的 playheadInClip。任何一处退回全域换算，
         * 就会出现"同一句话两个入口两个答案"。
         */
        const callSites: Array<[string, string]> = [
            ["midiRulerSeek.ts", "resolveMidiSourceSeek"],
            ["midiSeekTarget.ts", "seekTargetForSource"],
            ["midiCommandActions/view.ts", "projectToSourceInClip"],
            ["midiCommandActions/notes.ts", "projectToSourceInClip"],
            ["midiCommandActions/context.ts", "projectToSourceInClip"],
            ["useMidiEditorModel.ts", "projectToSourceInClip"],
            ["useMidiEditorMenu.ts", "projectToSourceInClip"],
        ];
        for (const [name, symbol] of callSites) {
            const path = name.startsWith("midiCommandActions/")
                ? join(MIDI_DIR, "midiCommandActions", name.slice("midiCommandActions/".length))
                : join(MIDI_DIR, name);
            const code = strippedSource(path);
            expect(code, name + " 没有走可达层").toContain(symbol + "(");
            // 全域读取（`projectToSource(` 而不是 `projectToSourceInClip(`）不许回来。
            expect(code, name + " 又读回全域换算").not.toMatch(/[^n]projectToSource\(/);
        }
        /*
         * 【唯一的例外】鬼影层要读**邻居片段**的音符，它们可能落在本片段窗口之外，
         * 因此它必须用总层 —— 这一条把例外写下来，而不是让下一个人去猜。
         */
        const ghosts = strippedSource(join(MIDI_DIR, "midiGhostItems.ts"));
        expect(ghosts).toContain("projectToSource(");
    });

    it("G-WINDOW-BAND-ONLY：窗口只有一个表面（I312）", () => {
        for (const name of ["MidiWindowMarks.tsx", "midiWindowMarkPlan.ts"]) {
            expect(existsSync(join(MIDI_DIR, name)), name + " 仍然存在").toBe(false);
        }
        // 范围带是唯一实现，且由纯规划器驱动。
        const band = strippedSource(join(MIDI_DIR, "MidiPlayWindowBand.tsx"));
        expect(band).toContain("planMidiPlayWindow(");
        expect(band).toContain("data-hs-midi-play-window");
        // 而且它必须真的**挂在标尺里** —— 一个存在但不挂载的组件不是表面。
        expect(strippedSource(join(MIDI_DIR, "MidiEditorArea.tsx"))).toContain(
            "<MidiPlayWindowBand",
        );
        // 画布洗色读同一个规划器（不是第二份判据）。
        const data = strippedSource(join(MIDI_DIR, "useMidiNotesCanvasData.ts"));
        expect(data).toContain("planMidiPlayWindow(");
    });

    it("G-NO-LAYOUT-TAKEOVER：打开编辑器不改写布局（2026-12-10）", () => {
        /*
         * 2026-12-09 的版本在这里派发过 `toggleMaximizeActive`：目标窗体低于 420px
         * 就把整棵布局树换成编辑器自己 —— 时间轴因此从工作区里消失。用户报的现象是
         * 「一导入 MIDI 就关掉时间轴、把编辑器放大」，而根因不是导入：是"打开即给足"。
         *
         * 本产品是人声编辑工具：时间轴是主表面，MIDI 编辑器是副表面。**打开任何面板
         * 都不许改写工作台** —— 布局是用户排的，只有他能动（标题栏按钮 / 快捷键）。
         */
        const opener = strippedSource(join(ROOT, "features", "midiEditor", "openMidiEditor.ts"));
        for (const banned of ["toggleMaximizeActive", "maximizeActive", "maximized"]) {
            expect(opener, "openMidiEditor 又去动最大化了：" + banned).not.toContain(banned);
        }
        // 三步仍在：写绑定 → 开面板 → 聚焦。
        for (const step of ["setMidiEditorBinding(", "openPanel(", "focusForm("]) {
            expect(opener, "缺 " + step).toContain(step);
        }
        // 整片 MIDI 表面（面板产品文件 + features 层）都不许碰停靠系统的最大化。
        const surfaces = [
            ...midiProductFiles().map((name) => join(MIDI_DIR, name)),
            ...walkSources(join(ROOT, "features", "midiEditor")),
        ];
        for (const file of surfaces) {
            const text = strippedSource(file);
            expect(
                text.includes("toggleMaximizeActive") || text.includes("maximizeActive("),
                file + " 动了停靠系统的最大化 —— 打开面板不是改写布局的理由",
            ).toBe(false);
        }
        // 量高度的模块已经删掉：它唯一的用途就是上面那个判断。
        expect(
            existsSync(join(ROOT, "features", "dock", "formGeometry.ts")),
            "formGeometry 又回来了 —— 它是为「打开时量面板高度」而生的",
        ).toBe(false);
    });

    it("G-NO-DUPLICATE-TRANSPORT：工具条不重复全局传输（I306）", () => {
        const toolbar = strippedSource(join(MIDI_DIR, "MidiEditorToolbar.tsx"));
        for (const dead of ["playback.toggle", "playback.stop", "PlayIcon", "StopIcon"]) {
            expect(toolbar, "工具条又出现了 " + dead).not.toContain(dead);
        }
        // 定位留下（它是这个面板自己的动作），并且草稿态禁用。
        expect(toolbar).toContain("midi_transport_locate");
        expect(toolbar).toContain("disabled={shell.clip == null}");
        /*
         * 【没有面板名控件】窗口身份由 dock 标签回答；工具条里再写一次是纯重复，
         * 而且它是横向不足时第一个让位的东西 —— 一个永远先消失的标题不值得存在。
         */
        expect(toolbar, "工具条又出现了面板名控件").not.toContain("panel_midi_editor");
    });

    it("G-ONE-AUDITION-SURFACE：试听只有一个表面（I307）", () => {
        expect(existsSync(join(MIDI_DIR, "MidiPreviewSettingsDialog.tsx"))).toBe(false);
        const settings = strippedSource(join(MIDI_DIR, "MidiSettingsDialog.tsx"));
        // 六节里有一节叫"试听"，而且通道矩阵只出现在"通道"那一节。
        expect(settings).toContain('data-hs-midi-settings-section="sound"');
        /*
         * 【为什么是**一枚**】通道一节现在是一张**三列表**（听 / 看 / 写，I305）：
         * 两枚 4×4 是旧形状（可见一枚、试听一枚），它让"第 13 个是哪一位"
         * 在两枚矩阵之间可以不一致。
         */
        expect(settings.match(/<MidiChannelMatrix/g)?.length ?? 0).toBe(1);
        // 试听参数（增益 / 音色 / 复音）住在这里，不再是第二个对话框。
        for (const key of ["midi_preview_gain", "midi_preview_timbre", "midi_preview_polyphony"]) {
            expect(settings).toContain(key);
        }
        // 联合里没有 preview 这一支。
        const dialogs = strippedSource(join(MIDI_DIR, "midiDialogs.ts"));
        expect(dialogs).not.toContain('kind: "preview"');
        expect(dialogs).toContain("MidiSettingsSection");
    });

    it("G-DRAFT-WINDOW：草稿是未来的片段（I305）", () => {
        const model = strippedSource(join(MIDI_DIR, "useMidiEditorModel.ts"));
        // 物化长度 = max(草稿长度, 内容末端) —— 不是草稿长度本身。
        expect(model).toContain(
            "clampMidiItemLength(Math.max(draftLengthSec, derived.takeLengthSec))",
        );
        // 草稿消费描述带自己的工程域起点（定位与物化同一个窗口）。
        const target = strippedSource(join(MIDI_DIR, "midiItemTarget.ts"));
        expect(target).toContain("resolveDraftConsumption(draftLength, draftStart)");
        expect(target).toContain("readonly startSec: number;");
    });
});
