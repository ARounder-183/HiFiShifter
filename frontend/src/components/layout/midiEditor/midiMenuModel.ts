/**
 * MIDI 编辑器的菜单：**一棵树**，由命令注册表生成（不变量 I16）。
 *
 * # 为什么是"模型 + 渲染"而不是"直接写 JSX"
 *
 * 与 clipMenuModel 同一结构：菜单的**可见性与禁用条件**是纯逻辑，它决定
 * "这一项该不该出现"，与"这一项长什么样"无关。把两者混在组件里，就没有任何办法
 * 在不渲染 DOM 的情况下验证"能力位关闭时写入项确实消失" —— 而那正是这类菜单
 * 最容易出错的地方（能力关了但按钮还在，点了没反应）。
 *
 * # 为什么是**一棵树**而不是三张表
 *
 * 音符右键、空白右键、菜单栏三段此前各有一份顺序表与一份子菜单归属，于是
 * "同一个命令在三个地方的层级不同"只能靠人眼发现。现在只有两件事：
 *
 * 1. MIDI_COMMANDS：每条命令声明它的 group（语义分组）与 submenu（容器）；
 * 2. MENU_LAYOUT：每个表面按什么顺序摆哪些**容器与顶层命令组**。
 *
 * 两者都不是"条目清单"：标签、快捷键、禁用、勾选全部来自注册表；层级只由
 * submenu 决定，位置只由 MENU_LAYOUT 决定。排版表里**不出现任何命令名**。
 *
 * # 四条排版规则（I19）
 *
 * 1. **顶层是一条带，不是一个上限**：每个表面有一个 `[min, max]`（MIDI_MENU_SHAPE）。
 *    低于 min 说明"该平铺的收了"，高于 max 说明"该收的没收"。两端都由门禁断言。
 * 2. **盒子要有门槛**：成员 < MIDI_SUBMENU_MIN_MEMBERS 的族一律平铺到父级；
 *    值域（通道 / 力度档 / 控制器值）豁免 —— 16 个通道不是"族"，是一个枚举。
 * 3. **分段用分隔线，层级用盒子**：用盒子做分组会得到"八个箭头连成一坨"。
 * 4. **顶层不出现重复**：同一命令只在一个表面出现一次（由注册表门禁保证）。
 *
 * 分隔线的收敛（段首 / 连续 / 段尾、空子菜单）由共享的 collapseMenuSeparators
 * 完成 —— 它已经会递归处理子菜单。
 *
 * # 三条可见性规则（与旧实现一致）
 *
 * 1. **能力不可用 → 整项隐藏**（visible）；
 * 2. **情境不满足 → 只禁用**（disabled）；
 * 3. **菜单项不解释原因**（与 ClipContextMenu 的明文约定一致）。
 */
import type { MessageKey } from "../../../i18n/messages";
import { MIDI_CHANNEL_INDICES } from "../../../features/midiEditor/channels";
import { pitchSourceMaskLabel } from "../../../features/midiEditor/pitchSource";
import type { MidiText } from "./midiTransformScope";
import {
    MIDI_CONTROLLER_VALUE_PRESETS,
    MIDI_VELOCITY_PRESETS,
} from "../../../features/midiEditor/velocity";
import type { AppMenuItemSpec } from "../../../ui/Menu";
import { collapseMenuSeparators } from "../../../ui/menuSpecs";
import {
    MIDI_EDIT_COMMANDS,
    midiCommandLabelKey,
    midiCommandSpec,
    type MidiCommandGroup,
    type MidiCommandState,
    type MidiCommandSurface,
    type MidiEditCommand,
    type MidiMenuShortcuts,
    type MidiSubmenuKind,
} from "./midiCommandSpecs";

export type { MidiEditCommand, MidiMenuShortcuts } from "./midiCommandSpecs";
export type { MidiSubmenuKind } from "./midiCommandSpecs";
export { MIDI_COMMAND_ACTION_IDS, MIDI_EDIT_COMMANDS, isMidiEditCommand } from "./midiCommandSpecs";

/** 卷帘右键菜单表面：点中音符 / 点空白。 */
export type MidiMenuSurface = "note" | "empty";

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

/** 能力位：决定"有没有这一项"。 */
export interface MidiMenuCaps {
    /** 能否写回 MIDI（take FX / ARA-only 形态恒 false）。 */
    readonly canWrite: boolean;
    /** 能否把 MIDI 写进系统剪贴板（需要标准 MIDI 文件编码器）。 */
    readonly canCopyMidi: boolean;
    /** 能否导出 .mid 文件。 */
    readonly canExportMidi: boolean;
    /** 能否在宿主 MIDI 编辑器里打开。 */
    readonly canOpenHostEditor: boolean;
    /** 能否改音高来源（它改的是派生规则，只读形态下不可）。 */
    readonly canChangePitchSource: boolean;
    /**
     * 能否把"其余音符"静音（`pitchSourceFromSelection` 的唯一副作用）。
     *
     * 【为什么单列一位】插件形态下音符的权威在宿主：静音要写回宿主 chunk，而那条
     * 路径没有接（`hifishifter-plugin` 传 `keep_indices: None`）。能力不可用 ⇒ 整项
     * 消失（I8），而不是让用户点下去只改来源、不改静音。
     */
    readonly canMuteOthers: boolean;
    /**
     * 能否查看片段信息。
     *
     * 【为什么单列一位】信息对话框读的是 take 元数据；草稿态（空编辑器 / 音频片段）
     * 还没有 take，打开它只会显示一排"没有"。I8 要求能力不可用 ⇒ 整项消失。
     */
    readonly canShowInfo: boolean;
    /**
     * 能否把音高来源烘焙成独立片段。
     *
     * 【为什么单列一位】烘焙要建新片段，草稿态（还没有 clip）无处可建；插件路径
     * 需要宿主事务，本轮未实现。两种情况都必须让整项消失（I8）。
     */
    readonly canBakePitchSource: boolean;
}

/** 菜单模型输入：命令状态 + 这一张菜单自己的两件事。 */
export interface MidiMenuInput extends MidiCommandState {
    readonly surface: MidiMenuTreeSurface;
    /** 指针处的源域时间与音高（空白菜单用来"在此新建"）。 */
    readonly pointer: { readonly sec: number; readonly pitch: number };
    readonly shortcuts: MidiMenuShortcuts;
    /** 选中一条命令时的派发入口（菜单关闭由调用方负责）。 */
    readonly onCommand: (command: MidiEditCommand, payload?: string | number) => void;
    /** 带插值的翻译（标题行"已选 {n} 枚音符"、力度预设的"当前：{v}"）。 */
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}

/** 表面 → 注册表里的表面名。 */
const SURFACE_ID: Readonly<Record<MidiMenuTreeSurface, MidiCommandSurface>> = {
    note: "noteMenu",
    empty: "emptyMenu",
    keys: "keysMenu",
    laneVelocityBar: "laneVelocityBar",
    laneVelocityEmpty: "laneVelocityEmpty",
    laneExprPoint: "laneExprPoint",
    laneExprEmpty: "laneExprEmpty",
};

/**
 * 值域子菜单：成员不是命令，而是某个值域里的取值。
 *
 * 【为什么是一张表而不是一个 Set】三条值域各有自己的命令与取值表（通道 / 力度档 /
 * 控制器值）。写成表之后，"这个盒子怎么展开"只有一处答案。
 */
interface MidiValueDomain {
    readonly command: MidiEditCommand;
    readonly values: readonly number[];
    /** 值 → 标签的偏移（通道从 1 开始数，力度与控制器值从 0）。 */
    readonly labelOffset: number;
}

const VALUE_SUBMENUS: Readonly<Record<string, MidiValueDomain>> = {
    channel: { command: "setChannel", values: MIDI_CHANNEL_INDICES, labelOffset: 1 },
    velocityValue: {
        command: "laneSetVelocity",
        values: MIDI_VELOCITY_PRESETS,
        labelOffset: 0,
    },
    controllerValue: {
        command: "laneSetPointValue",
        values: MIDI_CONTROLLER_VALUE_PRESETS,
        labelOffset: 0,
    },
};

function isValueSubmenu(kind: MidiSubmenuKind): boolean {
    return Object.prototype.hasOwnProperty.call(VALUE_SUBMENUS, kind);
}

const SUBMENU_LABEL_KEYS: Readonly<Record<MidiSubmenuKind, MessageKey>> = {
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
    velocityValue: "midi_lane_set_velocity",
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
interface MidiSubmenuSlot {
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
interface MidiCommandGroupSlot {
    readonly kind: "commands";
    readonly group: MidiCommandGroup;
    readonly separatorBefore?: boolean;
}

type MidiMenuSlot = MidiSubmenuSlot | MidiCommandGroupSlot;

/**
 * 每个表面的**排版**：容器与顶层命令组的顺序。
 *
 * 【为什么命令的成员不写在这里】成员由 submenu 决定，写在这里就是第二份清单 ——
 * 加一条命令要改两个地方，漏一个不会有任何报错。这里只回答"先摆哪个盒子"。
 */
const MENU_LAYOUT: Readonly<Record<MidiMenuTreeSurface, readonly MidiMenuSlot[]>> = {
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
         * 【为什么 note 也有一个 file 槽】`importMidiFile` / `exportSelectionMidi` 声明的是
         * `surfaces: ["noteMenu"]`，而排版表此前没有 `file` 槽 —— 于是它们"声明了表面、
         * 却永远摆不出来"。
         *
         * 现在音符菜单与空白菜单摆的是**同一个** `file` 盒子（8 条命令），成员由注册表
         * 决定；"选中范围"由分隔线表达，不再靠"两个盒子各住一棵树"。
         */
        { kind: "submenu", submenu: "file" },
        { kind: "submenu", submenu: "select", separatorBefore: true },
        { kind: "submenu", submenu: "pitchSource" },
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
    laneVelocityBar: [
        { kind: "submenu", submenu: "velocityValue" },
        { kind: "commands", group: "lane" },
    ],
    laneVelocityEmpty: [
        { kind: "submenu", submenu: "velocityValue" },
        /*
         * 【为什么这里直接摆 select 组的命令】"全选 / 反选"是**音符**命令，而力度行
         * 空白处正是"改整条通道"的起点。它们曾经以 `laneSelectAllNotes` /
         * `laneInvertNotes` 两条**逐字同义**的副本存在 —— 同一件事两条命令、两个
         * 撤销标签、两处要一起改。现在复用音符菜单那两条。
         */
        { kind: "commands", group: "select" },
        { kind: "commands", group: "lane" },
    ],
    laneExprPoint: [
        { kind: "submenu", submenu: "controllerValue" },
        { kind: "commands", group: "lane" },
    ],
    laneExprEmpty: [{ kind: "commands", group: "lane" }],
};

/** 树节点（渲染层只读它）。 */
export type MidiMenuNode = (
    | { readonly kind: "command"; readonly command: MidiEditCommand }
    | {
          readonly kind: "values";
          readonly command: MidiEditCommand;
          readonly values: readonly number[];
          readonly labelKey: MessageKey;
          /** 值 → 标签的偏移（通道从 1 开始数，力度与控制器值从 0）。 */
          readonly labelOffset: number;
          /** 当前值（radio 勾选）；null = 混合或没有命中。 */
          readonly checkedValue: number | null;
      }
    | {
          readonly kind: "submenu";
          readonly submenu: MidiSubmenuKind;
          readonly labelKey: MessageKey;
          readonly members: readonly MidiMenuNode[];
      }
    /**
     * 不可选中的小标题（"已选 3 枚音符"）。
     *
     * 【为什么是一个节点而不是一条命令】标题没有 run、没有键位、没有禁用态；
     * 把它做成命令会让注册表里多出几十条"什么都不做"的条目。
     */
    | {
          readonly kind: "heading";
          readonly labelKey: MessageKey;
          /**
           * 插值变量。
           *
           * 【为什么允许字符串】标题行有一类读的是**已经本地化**的片段（音高来源盒子
           * 的"当前：{mode} · {channels}"里，mode 是两条命令标签之一，channels 是
           * `pitchSourceMaskLabel` 的三种形态之一）。把它们的 key 塞进树里、再由每个
           * 渲染目标各拼一次，就会有两份"当前是什么"的拼法。
           */
          readonly vars: Record<string, string | number>;
      }
) & { readonly separatorBefore?: boolean };

/** 一条命令能不能出现在这个表面（能力位 + 表面声明）。 */
function commandVisible(
    command: MidiEditCommand,
    surface: MidiCommandSurface,
    state: MidiCommandState,
): boolean {
    const spec = midiCommandSpec(command);
    if (!spec.surfaces.includes(surface)) return false;
    if (spec.visible && !spec.visible(state)) return false;
    return true;
}

/**
 * 音高来源盒子的**标题行**："当前：最高音 · 通道 1、3"。
 *
 * 【为什么盒子需要标题行】九项里有八项在回答"改成什么"，没有一项说"现在是什么"。
 * 用户要逐项看勾（而且勾只在恰好匹配时才出现：`fillGaps` 关着就没有勾），
 * 于是"我现在到底是哪条规则"只能靠反推。标题行把这句话说在第一条之前。
 *
 * 【为什么可以带字符串】`mode` 与 `channels` 都已经是本地化好的片段（见
 * `MidiMenuNode` 的 `vars`）。树里只放结果，两个渲染目标各自 `tVars` 一次。
 */
function pitchSourceHeading(state: MidiCommandState, text: MidiText): MidiMenuNode | null {
    const options = state.pitchSourceOptions;
    if (!options) return null;
    return {
        kind: "heading",
        labelKey: "midi_pitch_source_state",
        vars: {
            mode: text.t(
                options.flatten === "lowest"
                    ? "midi_pitch_source_lowest"
                    : "midi_pitch_source_highest",
            ),
            channels: pitchSourceMaskLabel(options, text),
        },
    };
}

/** 一个容器在当前状态下的成员（已按注册表声明顺序排列）。 */
function membersOf(
    kind: MidiSubmenuKind,
    surface: MidiCommandSurface,
    state: MidiCommandState,
    text: MidiText,
): MidiMenuNode[] {
    if (isValueSubmenu(kind)) {
        const domain = VALUE_SUBMENUS[kind]!;
        if (!commandVisible(domain.command, surface, state)) return [];
        /*
         * 弯音行的"设为值"五档是 CC 的值域；在弯音行上它不是"设值"而是"破坏"
         * （见 `MidiCommandState.laneBend`）。盒子因此不出现。
         */
        if (kind === "controllerValue" && state.laneBend) return [];
        return [
            {
                kind: "values",
                command: domain.command,
                values: domain.values,
                labelKey: SUBMENU_LABEL_KEYS[kind],
                labelOffset: domain.labelOffset,
                checkedValue:
                    kind === "channel"
                        ? state.common?.channel != null && !state.selectionMixed.channel
                            ? state.common.channel
                            : null
                        : state.laneValue,
            },
        ];
    }
    const out: MidiMenuNode[] = [];
    for (const command of MIDI_EDIT_COMMANDS) {
        const spec = midiCommandSpec(command);
        if (spec.submenu !== kind) continue;
        if (!commandVisible(command, surface, state)) continue;
        // 盒子内部的分段来自注册表（`separatorBefore`），不是排版表 ——
        // "这一条换了主语"是命令自身的语义，不该随表面变化（§6.7）。
        out.push({ kind: "command", command, separatorBefore: spec.separatorBefore });
    }
    if (kind === "pitchSource" && out.length > 0) {
        const heading = pitchSourceHeading(state, text);
        if (heading) {
            /*
             * 标题行**接管**第一项的分段线：标题属于它下面那一组，中间再插一条
             * 分隔线，读起来像"标题自己是一组、下面又是一组"。
             */
            const first = out[0]!;
            const carried = first.kind === "command" && first.separatorBefore === true;
            if (carried) out[0] = { ...first, separatorBefore: undefined };
            out.unshift(carried ? { ...heading, separatorBefore: true } : heading);
        }
    }
    return out;
}

/**
 * 把盒子的成员**提升**到父级。
 *
 * 【为什么保留第一个成员的分隔线】被提升的一族仍然是"另一类事"，它需要与上面的
 * 邻居分开；而后续成员之间的分段已经由各自的 `separatorBefore` 表达。
 */
function promote(
    members: readonly MidiMenuNode[],
    separatorBefore: boolean | undefined,
): MidiMenuNode[] {
    if (members.length === 0) return [];
    const [first, ...rest] = members;
    return [{ ...first!, separatorBefore: separatorBefore === true }, ...rest];
}

/**
 * 构建一棵菜单树。
 *
 * 【为什么先建树、再渲染】每个表面（音符 / 空白 / 琴键 / 控制器行四处）与渲染目标
 * （AppMenuItemSpec）都需要同一份层级。先建树就把"层级"这件事
 * 收敛到一个函数里；两个渲染目标只负责"这一层怎么画"。
 *
 * 【为什么第二参数要带 `tVars`】音高来源盒子的标题行读的是**已经本地化**的两段
 * 文字（模式名 + 通道标签）。把它留给渲染目标去拼，就等于让两个渲染目标各写一次
 * "当前是什么"；而两个入口会漂移。树只放结果，谁渲染谁 `tVars` 一次。
 */
export function midiMenuTree(
    surface: MidiMenuTreeSurface,
    input: MidiCommandState & MidiText,
): MidiMenuNode[] {
    const state = input;
    const text: MidiText = input;
    const surfaceId = SURFACE_ID[surface];
    const out: MidiMenuNode[] = [];
    /*
     * 标题行：多选时先说"这一批是几枚"。
     *
     * 【为什么只在 >= 2 时出现】选中一枚时菜单里的"音符属性…"已经说明了它是哪一枚；
     * 而"已选 1 枚"是一句没有信息量的话，只会把第一条命令往下推一行。
     */
    if (surface === "note" && state.selectionCount >= 2) {
        out.push({
            kind: "heading",
            labelKey: "midi_selected_n",
            vars: { n: state.selectionCount },
        });
    }
    /*
     * 这个表面**摆出来的**盒子。
     *
     * 【为什么命令槽要问它】一条命令的 `submenu` 说"我属于哪个盒子"，但盒子不一定
     * 在**每个**表面都存在。命令槽只铺"这个组里没有 submenu 的顶层命令"，因此
     * 同一个组可以在不同表面摆出不同长度，零条重复声明。
     */
    const laidOut = new Set<MidiSubmenuKind>(
        MENU_LAYOUT[surface]
            .filter((slot): slot is MidiSubmenuSlot => slot.kind === "submenu")
            .map((slot) => slot.submenu),
    );
    for (const slot of MENU_LAYOUT[surface]) {
        if (slot.kind === "commands") {
            let first = true;
            for (const command of MIDI_EDIT_COMMANDS) {
                const spec = midiCommandSpec(command);
                if (spec.group !== slot.group) continue;
                if (spec.submenu != null && laidOut.has(spec.submenu)) continue;
                if (!commandVisible(command, surfaceId, state)) continue;
                out.push({
                    kind: "command",
                    command,
                    separatorBefore: first ? slot.separatorBefore : spec.separatorBefore,
                });
                first = false;
            }
            continue;
        }
        const members = membersOf(slot.submenu, surfaceId, state, text);
        if (members.length === 0) continue;
        /*
         * 值域不是"子菜单的成员"，它自己就是那个容器（Channel ▸ 1..16）：
         * 再包一层会得到"Channel ▸ MIDI 通道 ▸ 1..16"，两级箭头做同一件事。
         */
        if (isValueSubmenu(slot.submenu)) {
            out.push({ ...members[0]!, separatorBefore: slot.separatorBefore });
            continue;
        }
        /*
         * 盒子要有门槛（I19）：成员不足 MIDI_SUBMENU_MIN_MEMBERS 时平铺到父级 ——
         * 两三项的箭头不是层级，是多一次点击。
         *
         * 【为什么标题行不算成员】门槛数的是"这个盒子里有几件事可以做"。标题行不是
         * 一件事，它只描述其余成员此刻的取值。
         */
        const commandMembers = members.filter((node) => node.kind !== "heading").length;
        if (!submenuAdmitted(slot.submenu, commandMembers)) {
            out.push(...promote(members, slot.separatorBefore));
            continue;
        }
        out.push({
            kind: "submenu",
            submenu: slot.submenu,
            labelKey: SUBMENU_LABEL_KEYS[slot.submenu],
            members,
            separatorBefore: slot.separatorBefore,
        });
    }
    if (surface === "note") {
        /*
         * 顶层只留最高频的编辑命令（5）、量化/移调（2）、More（1）与静音（1）。
         * 其它所有容器与命令原样收进 More —— 功能不删，只少一次视觉扫描。
         */
        const edit = out.filter(
            (node) => node.kind === "command" && midiCommandSpec(node.command).group === "edit",
        );
        const transform = out.filter(
            (node) =>
                node.kind === "command" && midiCommandSpec(node.command).group === "transform",
        );
        const heading = out.filter((node) => node.kind === "heading");
        const topLevel = new Set([...edit, ...transform]);
        const more = out.filter((node) => !topLevel.has(node) && node.kind !== "heading");
        if (more.length > 0) {
            return [
                ...heading,
                ...edit,
                ...transform,
                {
                    kind: "submenu",
                    submenu: "more",
                    labelKey: "midi_more",
                    members: more,
                    separatorBefore: true,
                },
            ];
        }
    }
    return out;
}

/**
 * 只渲染**一个盒子**时需要的输入。
 *
 * 【为什么比 `MidiMenuInput` 窄】工具条按钮的右键菜单与「⋯」里的子菜单都只渲染
 * 一个盒子：它们不需要指针位置、单枚音符字段、命中值这些东西。把输入收窄之后，
 * 工具条不必伪造一份完整菜单状态（伪造出来的指针是假的，而假输入会变成假勾选）。
 */
export interface MidiSubmenuInput extends MidiCommandState, MidiText {
    readonly shortcuts: MidiMenuShortcuts;
    readonly onCommand: (command: MidiEditCommand, payload?: string | number) => void;
}

/** 树节点 → AppMenuItemSpec（右键菜单的渲染目标）。 */
function toSpecs(
    nodes: readonly MidiMenuNode[],
    input: MidiSubmenuInput,
    surface: MidiCommandSurface,
): AppMenuItemSpec[] {
    const out: AppMenuItemSpec[] = [];
    for (const node of nodes) {
        if (node.kind === "heading") {
            out.push({
                key: "heading:" + node.labelKey,
                label: input.tVars(node.labelKey, node.vars),
                heading: true,
                separatorBefore: node.separatorBefore,
            });
            continue;
        }
        if (node.kind === "command") {
            const spec = midiCommandSpec(node.command);
            out.push({
                key: node.command,
                label: input.t(midiCommandLabelKey(node.command, surface)),
                shortcut:
                    spec.shortcutSurfaces && !spec.shortcutSurfaces.includes(surface)
                        ? undefined
                        : input.shortcuts[node.command],
                danger: spec.danger,
                disabled: spec.disabled ? spec.disabled(input, surface) : false,
                /*
                 * 【必须是 `undefined` 而不是 `false`】共享菜单原语按
                 * `item.checked !== undefined` 判角色：写了 `false` 的普通命令会被
                 * 判成 `menuitemcheckbox`，读屏于是对"剪切 / 粘贴 / 量化"逐条播报
                 * "未选中复选框"。只有真的带勾选态的命令才写这个字段。
                 */
                checked: spec.checked ? spec.checked(input) : undefined,
                separatorBefore: node.separatorBefore,
                onSelect: () => input.onCommand(node.command),
            });
            continue;
        }
        if (node.kind === "values") {
            const spec = midiCommandSpec(node.command);
            const disabled = spec.disabled ? spec.disabled(input, surface) : false;
            out.push({
                key: node.command,
                label: input.t(node.labelKey),
                items: node.values.map((value) => ({
                    key: node.command + "-" + String(value),
                    label: String(value + node.labelOffset),
                    radio: true,
                    checked: node.checkedValue === value,
                    disabled,
                    onSelect: () => input.onCommand(node.command, value),
                })),
                separatorBefore: node.separatorBefore,
            });
            continue;
        }
        out.push({
            key: node.submenu,
            label: input.t(node.labelKey),
            items: toSpecs(node.members, input, surface),
            separatorBefore: node.separatorBefore,
        });
    }
    return out;
}

/**
 * 一个盒子的成员（供**工具条按钮的右键菜单**与「⋯」里的子菜单复用）。
 *
 * 【为什么它不是第二棵树】它只是 `membersOf` + `toSpecs` 的接线：成员、顺序、
 * 分段、禁用、勾选全部来自注册表。工具条因此可以有自己的入口，而不必自己再写一份
 * "音高来源有哪几项"——那份清单会在下一次改注册表时悄悄落后。
 *
 * 【为什么要显式给表面】工具条不是菜单：它既不在右键菜单的七个表面里，也不该被
 * 算作命令索引。表面决定"这条命令在这个入口可见吗"，所以必须由调用方说清楚。
 */
export function midiSubmenuEntries(
    submenu: MidiSubmenuKind,
    surface: MidiCommandSurface,
    input: MidiSubmenuInput,
): AppMenuItemSpec[] {
    return collapseMenuSeparators(
        toSpecs(membersOf(submenu, surface, input, input), input, surface),
    );
}

/** 构建音符菜单（右键点中音符）。 */
export function buildNoteMenu(input: MidiMenuInput): AppMenuItemSpec[] {
    return collapseMenuSeparators(
        toSpecs(midiMenuTree("note", input), input, SURFACE_ID[input.surface]),
    );
}

/**
 * 构建空白菜单（右键点空白）。
 *
 * 三个表面各司其职：音符菜单只与"这枚/这批音符"有关；空白菜单是新建 / 粘贴 /
 * 选择 + 视图 + 片段 + 信息；标尺菜单由 TimeRuler 自带（不重复实现）。
 *
 * 【为什么空白菜单里没有网格 / 控制器行 / 试听】它们是工具条上的**常驻开关**，
 * 再在菜单里放一份就是同一件事的两个入口（两处状态必然不同步）。
 */
export function buildEmptyMenu(input: MidiMenuInput): AppMenuItemSpec[] {
    return collapseMenuSeparators(
        toSpecs(midiMenuTree("empty", input), input, SURFACE_ID[input.surface]),
    );
}

/**
 * 按表面构建菜单（七个表面共用一条路径）。
 *
 * 【为什么不再有 `buildLaneMenu`】控制器行菜单曾经是**第二棵手写树**
 * （`midiLaneContextMenu.ts`，193 行）：键名、标签、顺序、分隔线、禁用条件全部
 * 在注册表之外。那是 I16 的字面违背 —— 上一轮把音符 / 空白 / 控制器行收敛成一棵树，
 * 漏掉了控制器行。现在它只是同一棵树的第七个表面。
 */
export function buildMidiMenu(input: MidiMenuInput): AppMenuItemSpec[] {
    if (input.surface === "note") return buildNoteMenu(input);
    if (input.surface === "empty") return buildEmptyMenu(input);
    return collapseMenuSeparators(
        toSpecs(midiMenuTree(input.surface, input), input, SURFACE_ID[input.surface]),
    );
}
