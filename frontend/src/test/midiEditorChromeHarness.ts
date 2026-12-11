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
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { messages } from "../i18n/messages";

/** 中文词典（门禁检查的是**文案**，不是键名）。 */
export const ZH = messages["zh-CN"] as unknown as Record<string, string>;

// vitest 的 cwd 是 `frontend/`（与 `gestureFocusGuard.adoption.test.ts` 同一口径）；
// 这里不用 `process.cwd()` —— `src/` 下的测试不依赖 Node 全局类型。
export const ROOT = join("src");
export const MIDI_DIR = join(ROOT, "components", "layout", "midiEditor");

/** MIDI 目录里的**产品**源文件（测试与门禁自身不算）。 */
export function midiProductFiles(): string[] {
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
export const MIDI_MODEL_FILES = [
    "useMidiEditorModel.ts",
    "useMidiEditorCapabilities.ts",
    "useMidiEditorSession.ts",
    "useMidiEditorViewportWiring.ts",
    "useMidiEditorWiring.ts",
    "useMidiEditorInteraction.ts",
    "midiEditorFlatModel.ts",
];

/** 递归收集 `src/` 下全部 TS 源文件。 */
export function walkSources(dir: string, out: string[] = []): string[] {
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
export function sourceCorpus(): string {
    if (corpusCache == null) {
        corpusCache = walkSources(ROOT)
            .map((file) => readFileSync(file, "utf8"))
            .join("\n");
    }
    return corpusCache;
}

export function countMatches(text: string, name: string): number {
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

export function corpusTokenCounts(): Map<string, number> {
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

export function sourceFiles(): string[] {
    if (sourceFilesCache == null) sourceFilesCache = walkSources(ROOT);
    return sourceFilesCache;
}

/** 剥掉注释后的源码（按文件记忆：重复剥注释是这些门禁里最贵的一步）。 */
const strippedSourceCache = new Map<string, string>();

export function strippedSource(file: string): string {
    const hit = strippedSourceCache.get(file);
    if (hit !== undefined) return hit;
    const text = stripSourceComments(readFileSync(file, "utf8"));
    strippedSourceCache.set(file, text);
    return text;
}

export function source(relPath: string): string {
    return readFileSync(join(ROOT, relPath), "utf8");
}

export function midiSource(name: string): string {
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
export function laneHandlerSource(): string {
    return (
        midiSource("useMidiLanePointerHandlers.ts") +
        "\n" +
        midiSource("useMidiLaneMenuHandlers.ts")
    );
}

/** 卷帘手势：表 + 收尾（两者按名字对外是一份）。 */
export function midiGestureSource(): string {
    return midiSource("midiGestureTable.ts") + "\n" + midiSource("midiGestureRelease.ts");
}

/** 视口：投影 + 变更计划（两者按名字对外是一份）。 */
export function midiViewportSource(): string {
    return midiSource("midiViewport.ts") + "\n" + midiSource("midiViewportPlans.ts");
}

/** 音符状态层：计划器 + 状态（两者按名字对外是一份）。 */
export function midiStateSource(): string {
    return midiSource("midiEditorState.ts") + "\n" + midiSource("midiNotePlans.ts");
}

/** MIDI 目录（含拆分后的子目录）里的**产品**源文件，带相对路径。 */
export function midiProductTree(rel = ""): string[] {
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
export function commandActionsSource(): string {
    const dir = join(MIDI_DIR, "midiCommandActions");
    return [
        midiSource("midiCommandActions.ts"),
        ...readdirSync(dir)
            .filter((name) => name.endsWith(".ts"))
            .sort()
            .map((name) => readFileSync(join(dir, name), "utf8")),
    ].join("\n");
}

export function commandRegistrySource(): string {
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
export function stripSourceComments(text: string): string {
    return text.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\/\/.*$/gm, "");
}
