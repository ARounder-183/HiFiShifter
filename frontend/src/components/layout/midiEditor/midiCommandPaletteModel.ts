/**
 * 命令带（`Ctrl+K`）的**纯模型**：行表、匹配、排序、禁用判据。
 *
 * # 它取代什么，不取代什么
 *
 * 取代 `commandIndex` 对话框 —— 那个索引列全了 81 条命令却**不能执行**：
 * 用户查到"人性化"没有键位，接下来仍然要去右键菜单里翻三层。REAPER 的 Actions
 * 窗口是可搜索、可执行、可绑键的；这里此前只抄了"列表"。
 *
 * 它**不**取代右键菜单（上下文入口）、工具条（高频控件）、快捷键（肌肉记忆）——
 * 四者是同一张注册表的四个投影，禁用态与标签全部来自注册表，不另写一套。
 *
 * # 为什么是纯函数
 *
 * "命令带里每一行都能执行、且禁用态与右键菜单同源"（I303）是一条**数据**判据。
 * 做成纯函数之后，测试可以直接断言"81 条命令全部出现""空选区时剪切禁用"，
 * 而不必去 DOM 里数行、猜颜色。
 *
 * # 排序规则
 *
 * 分数高者在前：完全相等 1000 / 前缀 800 / 词首 600 / 子串 400。
 * 同分按**分组次序**（`MIDI_COMMAND_GROUP_ORDER`），再按注册表次序 ——
 * 于是同一个查询在两次打开之间顺序稳定（"我上次在第二行点的那个"不会跑掉）。
 *
 * 查询同时匹配**标签**与**命令名**：标签是用户看到的词（中 / 英 / 日 / 韩），
 * 命令名是他在文档、日志、键位设置里看到的词（`quantize`）。只匹配一个，
 * 另一半用户就搜不到。
 */

import {
    MIDI_EDIT_COMMANDS,
    isMidiEditCommand,
    midiCommandLabelKey,
    midiCommandSpec,
    type MidiCommandGroup,
    type MidiCommandState,
    type MidiCommandSurface,
    type MidiEditCommand,
} from "./midiCommandSpecs";
import {
    MIDI_COMMAND_GROUP_ORDER,
    midiCommandGroupLabel,
    midiCommandWhere,
    midiCommandWhereLabel,
    type MidiCommandIndexWhere,
    type Translate,
} from "./midiCommandIndexModel";
import type { MidiMenuShortcuts } from "./midiMenuModel";

/**
 * 命令带**不是**右键菜单，但 `disabled(state, surface)` 的第二个参数必须有值。
 *
 * 【为什么传 `emptyMenu`】今天没有一条命令按表面分叉（`midiCommandSpec.disabled`
 * 的注释写着这一点）。显式取"空白右键"作参照，是给将来那条真的按表面分叉的命令
 * 留一个**看得见**的决定点 —— 到那时它会在这里被读到，而不是悄悄拿一个默认值。
 */
const PALETTE_REFERENCE_SURFACE: MidiCommandSurface = "emptyMenu";

/** 「最近」这一节的 id（组件据此给它一个稳定的 data 属性）。 */
export const MIDI_PALETTE_RECENT_SECTION = "recent";

/** 一行的全部事实。 */
export interface MidiPaletteRow {
    readonly command: MidiEditCommand;
    readonly label: string;
    /** 当前生效的键位；`null` = 没有绑定。 */
    readonly keys: string | null;
    readonly where: MidiCommandIndexWhere;
    /** 「位置」列的文案（已翻译）。 */
    readonly whereLabel: string;
    /**
     * 现在能不能执行。
     *
     * 【为什么禁用行仍然列出】"这个编辑器能做什么"与"现在能做什么"是两个问题。
     * 灰着列出回答前者，禁用回答后者 —— 与右键菜单**同一条判据**
     * （`spec.visible` / `spec.disabled`），不另写一套。
     */
    readonly disabled: boolean;
    readonly group: MidiCommandGroup;
}

export interface MidiPaletteSection {
    /** `"recent"` 或分组名；查询非空时是 `"results"`。 */
    readonly id: string;
    readonly label: string;
    readonly rows: readonly MidiPaletteRow[];
}

/** 匹配分数（0 = 不匹配）。 */
export function midiPaletteScore(text: string, query: string): number {
    const needle = query.trim().toLowerCase();
    if (needle.length === 0) return 1;
    const haystack = text.toLowerCase();
    if (haystack === needle) return 1000;
    if (haystack.startsWith(needle)) return 800;
    if (splitWords(text).some((word) => word.startsWith(needle))) return 600;
    if (haystack.includes(needle)) return 400;
    return 0;
}

/**
 * 把一段文字切成"词"。
 *
 * 两个来源：空白 / 标点（`粘贴到指针处` → 一个词），以及驼峰边界
 * （`removeOverlaps` → `remove` / `Overlaps`）。驼峰那一半是给命令名用的 ——
 * 用户输入 `overlaps` 时它应当命中 `removeOverlaps` 的**词首**而不是子串，
 * 否则同分项里它会排到一条只"包含"这几个字母的命令后面。
 */
function splitWords(text: string): string[] {
    return text
        .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
        .split(/[\s\-_/·.,:;()[\]]+/)
        .filter((word) => word.length > 0)
        .map((word) => word.toLowerCase());
}

/** 一条命令的匹配分数（标签与命令名取最大）。 */
function scoreOf(command: MidiEditCommand, label: string, query: string): number {
    return Math.max(midiPaletteScore(label, query), midiPaletteScore(command, query));
}

/** 造一行（禁用判据与右键菜单同源）。 */
function makeRow(args: {
    readonly command: MidiEditCommand;
    readonly state: MidiCommandState;
    readonly shortcuts: MidiMenuShortcuts;
    readonly t: Translate;
}): MidiPaletteRow {
    const { command, state, shortcuts, t } = args;
    const spec = midiCommandSpec(command);
    const where = midiCommandWhere(spec);
    /*
     * `visible === false` 在菜单里意味着"整项消失"（能力不可用）。命令带把它读成
     * **禁用**：能力不可用是"现在不行"，不是"不存在"—— 而命令带存在的意义之一
     * 正是让用户看见"原来还能这么干，只是现在没对象"。
     */
    const unavailable = spec.visible != null && !spec.visible(state);
    const disabled = unavailable || (spec.disabled?.(state, PALETTE_REFERENCE_SURFACE) ?? false);
    return {
        command,
        label: t(midiCommandLabelKey(command)),
        keys: shortcuts[command] || null,
        where,
        whereLabel: midiCommandWhereLabel(where, t),
        disabled,
        group: spec.group,
    };
}

/**
 * 全部行（**未过滤、未分组**），按注册表次序。
 *
 * 【为什么单独导出】"命令带覆盖了全部可执行命令"这条判据（I303）要的是行数 =
 * 命令数 − 载荷专用；用它写测试比从分节里 flatten 更直接。
 *
 * 【为什么排除载荷专用命令】它们的载荷是"项目里的某一条片段 / 某一个源"，
 * 命令带摆不下这个值域（见 `MidiCommandSpec.payloadOnly`）。列出来就是一个点了
 * 没反应的条目 —— 那比不列更糟。
 */
export function midiPaletteAllRows(args: {
    readonly state: MidiCommandState;
    readonly shortcuts: MidiMenuShortcuts;
    readonly t: Translate;
}): readonly MidiPaletteRow[] {
    return MIDI_EDIT_COMMANDS.filter((command) => midiCommandSpec(command).payloadOnly == null).map(
        (command) => makeRow({ ...args, command }),
    );
}

const GROUP_ORDER_INDEX = new Map<MidiCommandGroup, number>(
    MIDI_COMMAND_GROUP_ORDER.map((group, index) => [group, index]),
);

function compareRows(
    a: { row: MidiPaletteRow; score: number; index: number },
    b: typeof a,
): number {
    if (a.score !== b.score) return b.score - a.score;
    const groupA = GROUP_ORDER_INDEX.get(a.row.group) ?? 99;
    const groupB = GROUP_ORDER_INDEX.get(b.row.group) ?? 99;
    if (groupA !== groupB) return groupA - groupB;
    return a.index - b.index;
}

/**
 * 命令带的全部内容。
 *
 * - 空查询：**最近使用**（最多 8 条，已删除的命令自动消失）+ 全部（按组）；
 * - 非空查询：一节结果，按分数排序（"量化"打头的命令排第一，见测试）。
 */
export function midiPaletteRows(args: {
    readonly query: string;
    readonly state: MidiCommandState;
    readonly shortcuts: MidiMenuShortcuts;
    readonly recent: readonly string[];
    readonly t: Translate;
}): readonly MidiPaletteSection[] {
    const { query, recent, t } = args;
    const all = midiPaletteAllRows(args);
    const byCommand = new Map(all.map((row) => [row.command, row]));

    if (query.trim().length === 0) {
        const sections: MidiPaletteSection[] = [];
        /*
         * 最近使用：过滤掉**已经不存在的命令**（配置里可能留着上一版的名字）。
         * 这就是"设置里存字符串、读出时过滤"的落点 —— 删除一条命令不需要迁移。
         */
        const recentRows = recent
            .filter((command): command is MidiEditCommand => isMidiEditCommand(command))
            .map((command) => byCommand.get(command))
            .filter((row): row is MidiPaletteRow => row != null);
        if (recentRows.length > 0) {
            sections.push({
                id: MIDI_PALETTE_RECENT_SECTION,
                label: t("midi_palette_recent"),
                rows: recentRows,
            });
        }
        for (const group of MIDI_COMMAND_GROUP_ORDER) {
            const rows = all.filter((row) => row.group === group);
            if (rows.length === 0) continue;
            sections.push({ id: group, label: midiCommandGroupLabel(group, t), rows });
        }
        return sections;
    }

    const scored = all
        .map((row, index) => ({ row, score: scoreOf(row.command, row.label, query), index }))
        .filter((entry) => entry.score > 0)
        .sort(compareRows);
    if (scored.length === 0) return [];
    return [{ id: "results", label: "", rows: scored.map((entry) => entry.row) }];
}
