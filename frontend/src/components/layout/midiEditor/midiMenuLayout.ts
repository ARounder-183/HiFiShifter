/**
 * 菜单的**排版表**：每个表面摆哪些盒子、盒子之间怎么分段。
 *
 * # 为什么排版表要和"树的构建"分成两个文件
 *
 * 排版是一张**数据**（谁先谁后），构建是**算法**（怎么把注册表 + 排版变成一棵树）。
 * 混在一起时，改一条顺序要翻过三百行构建代码，而读构建代码的人又要不断跳过
 * 十张表。分开之后，两者各自可读，而且 `G-COMMAND-HOME` 的判据更清楚：
 * 声明了表面就必须在这张表里出现。
 *
 * # 判据（I19 的四条排版规则）
 *
 * 1. **顶层是一条带，不是一个上限**：每个表面有一个 `[min, max]`（`MIDI_MENU_SHAPE`）。
 * 2. **盒子要有门槛**：成员 < `MIDI_SUBMENU_MIN_MEMBERS` 的族一律平铺到父级。
 * 3. **值域不算族**：16 个通道 / 128 个 CC 是一个枚举，不平铺。
 * 4. **排版表里不出现任何命令名**：成员由注册表决定，位置只由这里决定。
 */
import type { MessageKey } from "../../../i18n/messages";
import { MIDI_CONTROLLER_VALUE_PRESETS } from "../../../features/midiEditor/velocity";
import { MIDI_CHANNEL_INDICES } from "../../../features/midiEditor/channels";
import type { MidiCommandGroup, MidiEditCommand, MidiSubmenuKind } from "./midiCommandSpecs";
import type { MidiMenuSurface } from "./midiMenuModel";

/**
 * 树的表面。
 *
 * 七处：卷帘两处 + 琴键一处 + 控制器行四处。**同一棵树、同一条带**（I16 / I19）。
 */
export type MidiMenuTreeSurface =
    | MidiMenuSurface
    /**
     * 琴键列（第九个表面）。
     *
     * 【为什么它必须进这棵树】琴键列此前 `createPortal` 了一个手写的三项菜单：
     * 自带文案、没有键位、不登记层。进树之后它的成员、顺序、文案、可用性全部由
     * 注册表决定 —— 与其余八个表面**同一条路径**。
     */
    | "keys"
    | "laneVelocityBar"
    | "laneVelocityEmpty"
    | "laneExprPoint"
    | "laneExprEmpty";

/**
 * 一个盒子值得被悬停的最低成员数。
 *
 * 【为什么是 4 而不是 2】2 项的箭头不是层级，是多一次点击（实测"结构 ▸ [2]"与
 * "音高参考 ▸ [2]"）。3 项仍然可以平铺；4 项开始平铺会挤掉更常用的邻居，那时
 * 盒子才是"分类"而不是"藏起来"。
 */
export const MIDI_SUBMENU_MIN_MEMBERS = 4;

/**
 * 每个表面的**顶层项数区间**（I19）。
 *
 * 【为什么是区间】上一轮只有上限（MIDI_MENU_TOP_LIMIT = 10 / 7 / 12），于是
 * "10 行里 8 行是箭头"也通过 —— 上限只回答"有没有太长"，不回答"有没有太空"。
 * 区间两端都由门禁断言：低于 min 说明该平铺的收了，高于 max 说明该收的没收。
 */
export const MIDI_MENU_SHAPE = {
    note: { min: 8, max: 9 },
    /*
     * 空白菜单：六项顶层。
     *
     * 【为什么下界从 5 抬到 6】「片段 ▸」回来了 —— 它此前被排版表丢掉，于是四条
     * 片段级命令（复制 / 导出 / 宿主编辑器 / 片段信息）只能从工具条「⋯」的手写
     * 清单里点到。注册表声明了 `emptyMenu`，排版表却没摆，而"有家"门禁只查
     * `surfaces.length > 0`，查不到排版表。
     */
    empty: { min: 6, max: 7 },
    /*
     * 控制器行的四处：短，但**不是空的**。
     *
     * 【为什么下界是 4 而不是 2】旧实现里"力度行空白"只有两项（全选 / 删除），
     * 用户右键一根柱子旁边的空白，得到的是一张几乎什么都不做的菜单。
     */
    /*
     * 琴键列：**恰好三项**。
     *
     * 【为什么上下界相同】它不是"多一项也行"的菜单：缩放 / 居中 / 复位是"看这一带"
     * 的三种落点，多一项就成了另一个表面的事。上下界相同也顺便钉住"没有把
     * `fitPitchRange` 之类语义相近的命令混进来"。
     */
    keys: { min: 3, max: 3 },
    laneVelocityBar: { min: 5, max: 9 },
    laneVelocityEmpty: { min: 4, max: 7 },
    laneExprPoint: { min: 4, max: 7 },
    /*
     * 控制器行空白处只有**控制器**动作：插入一个点 / 清空这条曲线。
     *
     * 【为什么从 4 降到 2】旧菜单里还有"全选音符 / 选择同通道音符"—— 两条音符命令
     * 出现在一条 CC 曲线的右键菜单里。它们不是"多两项"，是**答非所问**。
     */
    laneExprEmpty: { min: 2, max: 3 },
} as const satisfies Record<MidiMenuTreeSurface, { readonly min: number; readonly max: number }>;

/**
 * 值域子菜单：成员不是命令，而是某个值域里的取值。
 *
 * 【为什么是一张表而不是一个 Set】三条值域各有自己的命令与取值表（通道 / 力度档 /
 * 控制器值）。写成表之后，"这个盒子怎么展开"只有一处答案。
 */
export interface MidiValueDomain {
    readonly command: MidiEditCommand;
    readonly values: readonly number[];
    /** 值 → 标签的偏移（通道从 1 开始数，力度与控制器值从 0）。 */
    readonly labelOffset: number;
}

export const VALUE_SUBMENUS: Readonly<Record<string, MidiValueDomain>> = {
    channel: { command: "setChannel", values: MIDI_CHANNEL_INDICES, labelOffset: 1 },
    controllerValue: {
        command: "laneSetPointValue",
        values: MIDI_CONTROLLER_VALUE_PRESETS,
        labelOffset: 0,
    },
};

export function isValueSubmenu(kind: MidiSubmenuKind): boolean {
    return Object.prototype.hasOwnProperty.call(VALUE_SUBMENUS, kind);
}

export const SUBMENU_LABEL_KEYS: Readonly<Record<MidiSubmenuKind, MessageKey>> = {
    transform: "midi_menu_transform",
    velocity: "midi_menu_velocity",
    select: "midi_menu_select",
    /* 片段级动作的盒子（复制 / 导入 / 导出 / 宿主编辑器 / 片段信息）。 */
    file: "midi_menu_file",
    view: "midi_menu_view",
    /*
     * 盒子的名字是"音高来源"：成员全部围绕**一条派生规则**（开关 / 取哪个音 /
     * 用哪几路 / 填充 / 设置 / 烘焙）。它不是"角色"，因此没有"转换"。
     */
    pitchSource: "midi_pitch_source",
    /* 音符菜单里的收口盒子：菜单本身已经是 MIDI 的，名字再带一次 MIDI 只是噪音。 */
    more: "midi_more",
    channel: "midi_note_channel",
    controllerValue: "midi_lane_set_point_value",
};

/** 控制器行的四个落点。 */
export type MidiLaneMenuSurface =
    "laneVelocityBar" | "laneVelocityEmpty" | "laneExprPoint" | "laneExprEmpty";

/**
 * 一个盒子该不该存在（I19 的第二条规则）。
 *
 * 【为什么值域豁免】16 个通道 / 128 个 CC / 4 档力度不是"族"，是一个**枚举**：
 * 平铺会把顶层撑成 16 行，而它们本来就是同一个概念的取值。
 */
export function submenuAdmitted(kind: MidiSubmenuKind, members: number): boolean {
    return isValueSubmenu(kind) || members >= MIDI_SUBMENU_MIN_MEMBERS;
}

/** 一个子菜单容器（位置在这里，成员在注册表里）。 */
export interface MidiSubmenuSlot {
    readonly kind: "submenu";
    readonly submenu: MidiSubmenuKind;
    readonly separatorBefore?: boolean;
}

/**
 * 一组**顶层命令**：这个组里没有 submenu 的命令，按注册表声明顺序铺在这里。
 *
 * 【为什么是组名而不是命令名】"哪几条在顶层"必须由注册表决定（submenu 缺省），
 * 否则排版表就变成了第二份条目清单 —— 加一条命令要改两个地方。这里只回答
 * "这一组的顶层命令摆在哪一段"。
 */
export interface MidiCommandGroupSlot {
    readonly kind: "commands";
    readonly group: MidiCommandGroup;
    readonly separatorBefore?: boolean;
}

export type MidiMenuSlot = MidiSubmenuSlot | MidiCommandGroupSlot;

/**
 * 每个表面的**排版**：容器与顶层命令组的顺序。
 *
 * 【为什么命令的成员不写在这里】成员由 submenu 决定，写在这里就是第二份清单 ——
 * 加一条命令要改两个地方，漏一个不会有任何报错。这里只回答"先摆哪个盒子"。
 */
export const MENU_LAYOUT: Readonly<Record<MidiMenuTreeSurface, readonly MidiMenuSlot[]>> = {
    /*
     * 音符右键。
     *
     * 剪切 / 复制 / 粘贴 / 重复 / 删除（平铺）→ 量化 / 移调（平铺）+ 变换盒 →
     * 在播放头处分割 / 连接音符（平铺）→ 选择 / 音高来源 / 文件 → 静音 / 属性。
     *
     * 【为什么编辑族平铺】这五条是**唯一**一组"每个用户每十秒用一次"的动作。
     * 把它们收进"编辑 ▸"会让最高频的五次操作各多一次悬停 —— 这是上一轮最大的
     * 体感倒退（F-01）。
     */
    note: [
        { kind: "commands", group: "edit" },
        { kind: "commands", group: "transform", separatorBefore: true },
        { kind: "submenu", submenu: "transform" },
        { kind: "submenu", submenu: "velocity" },
        { kind: "submenu", submenu: "channel" },
        { kind: "commands", group: "structure", separatorBefore: true },
        /*
         * 【为什么音符右键里没有「文件」盒子】文件族（复制为 MIDI / 粘贴 SMF /
         * 导入 / 导出 / 宿主编辑器 / 片段信息）是**片段级**动作，与"对这几枚音符
         * 做什么"无关。它们此前被"成员不足 4 项就平铺"的规则推进「更多 ▸」，
         * 于是"导出"变成 更多 → 文件 → 导出 的三级路径 —— 一条最该一步到位的
         * 命令，藏在了两层箭头后面。
         *
         * 它们的家现在是：检查器「片段」页的按钮组 + 源菜单 + 命令带。
         *
         * 【为什么也没有「音高来源」盒子】同一族动作在工具条的来源按钮右键、空白
         * 菜单与命令带三处可达；音符右键里再摆一份，只会把「更多」撑长。
         */
        { kind: "submenu", submenu: "select", separatorBefore: true },
        { kind: "submenu", submenu: "view" },
        { kind: "commands", group: "property", separatorBefore: true },
    ],
    /*
     * 空白右键。
     *
     * 【为什么比音符菜单短】空白画布上"没有对象"，逐音符命令（剪切 / 移调 / 连奏）
     * 无处施加。这不是设计偷懒，是**可用命令本来就少**。
     *
     * 【为什么空白菜单比音符菜单短】画布空白处没有对象，逐音符命令无处施加；
     * file / info / clip 组已移出画布菜单（工具条「⋯」收容）。
     */
    empty: [
        { kind: "commands", group: "edit" },
        { kind: "submenu", submenu: "select", separatorBefore: true },
        { kind: "submenu", submenu: "view" },
        { kind: "submenu", submenu: "file", separatorBefore: true },
        { kind: "submenu", submenu: "pitchSource", separatorBefore: true },
    ],
    /*
     * 控制器行四处。四处共用**同一组声明**（`group: "lane"`）：每个落点只列出
     * 自己那几个表面，分隔线由每条命令的 `separatorBefore` 决定，因此四张菜单
     * 长度不同、结构同构。
     */
    /*
     * 琴键列：三条命令**平铺**（它们没有盒子可归：三条同族但都过不了 4 的门槛，
     * 而"缩放 ▸"这种一层盒子只会让右键多一次悬停）。
     */
    keys: [{ kind: "commands", group: "view" }],
    /*
     * 力度行：**通用动词复用音符命令**，控制器专属的只剩 `group: "lane"` 那几条
     * （而它们都只在表达式行出现，因此这里实际为空）。
     *
     * 【为什么不再有 `velocityValue` 子菜单】"设为力度"在力度行上曾是一个五档
     * 子菜单，点一下直接落值；同一个词在音符菜单里却是一个可以精确输入的对话框。
     * 现在两个作用域都走对话框（行上预填命中的那根柱），于是"能不能精确输入"
     * 不再取决于你在哪个菜单里点。
     */
    laneVelocityBar: [
        { kind: "commands", group: "value" },
        /*
         * 「选择」盒子在这里只有 `selectAll` 一个成员（其余选择命令只声明了画布
         * 表面），因此它会被平铺回顶层 —— 那是同一条规则的正确结果，不是特例。
         */
        { kind: "submenu", submenu: "select", separatorBefore: true },
        { kind: "commands", group: "property", separatorBefore: true },
        { kind: "commands", group: "edit", separatorBefore: true },
    ],
    laneVelocityEmpty: [
        /*
         * 【为什么这里直接摆 select 组的命令】"全选 / 反选"是**音符**命令，而力度行
         * 空白处正是"改整条通道"的起点。它们曾经以 `laneSelectAllNotes` /
         * `laneInvertNotes` 两条**逐字同义**的副本存在 —— 同一件事两条命令、两个
         * 撤销标签、两处要一起改。现在复用音符菜单那两条。
         */
        { kind: "commands", group: "select" },
        { kind: "commands", group: "edit", separatorBefore: true },
    ],
    laneExprPoint: [
        { kind: "submenu", submenu: "controllerValue" },
        { kind: "commands", group: "lane" },
    ],
    laneExprEmpty: [{ kind: "commands", group: "lane" }],
};
