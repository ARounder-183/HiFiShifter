/**
 * MIDI 编辑器的菜单：**由命令注册表生成**，不再手写。
 *
 * # 为什么是"模型 + 渲染"而不是"直接写 JSX"
 *
 * 与 `clipMenuModel` 同一结构：菜单的**可见性与禁用条件**是纯逻辑，它决定
 * "这一项该不该出现"，与"这一项长什么样"无关。把两者混在组件里，就没有任何办法
 * 在不渲染 DOM 的情况下验证"能力位关闭时写入项确实消失" —— 而那正是这类菜单
 * 最容易出错的地方（能力关了但按钮还在，点了没反应）。
 *
 * # 为什么不再有"按组手写的条目列表"
 *
 * 旧实现有六个函数（`writeEntries` / `structureEntries` / …），每个函数里再抄一遍
 * 标签键、快捷键、禁用条件。于是"注册表里改了、菜单里没改"这种漂移只能靠人眼发现。
 * 现在每一条都来自 `MIDI_COMMANDS`：本文件只回答两件**排版**上的事 ——
 *
 * 1. 每个表面按什么顺序排哪些**组**（`MENU_GROUP_ORDER`）；
 * 2. 组与组之间插一条分隔线（组内不插）。
 *
 * 分隔线的收敛（段首 / 连续 / 段尾、空子菜单）仍由 `collapseMidiMenuEntries` 完成 ——
 * 那是 `clipMenuModel` 已经踩过的坑。
 *
 * # 三条规则
 *
 * 1. **能力不可用 → 整项隐藏**（`visible`：只读形态下所有写入项消失）；
 * 2. **情境不满足 → 只禁用**（`disabled`：播放头不在片段内时"在播放头处分割"）；
 * 3. **菜单项不解释原因**（与 `ClipContextMenu` 的明文约定一致）。
 */
import type { MessageKey } from "../../../i18n/messages";
import { MIDI_CHANNEL_INDICES } from "../../../features/midiEditor/channels";
import {
    MIDI_EDIT_COMMANDS,
    midiCommandSpec,
    type MidiCommandGroup,
    type MidiCommandState,
    type MidiCommandSurface,
    type MidiEditCommand,
    type MidiMenuShortcuts,
} from "./midiCommandSpecs";

export type { MidiEditCommand, MidiMenuShortcuts } from "./midiCommandSpecs";
export { MIDI_COMMAND_ACTION_IDS, MIDI_EDIT_COMMANDS, isMidiEditCommand } from "./midiCommandSpecs";

/** 菜单表面：右键点中音符 / 右键点空白。 */
export type MidiMenuSurface = "note" | "empty";

/** 菜单项（纯数据）。 */
export interface MidiMenuEntry {
    readonly key: string;
    readonly label: string;
    /** 触发的命令；子菜单触发项没有它。 */
    readonly command?: MidiEditCommand;
    /** 命令参数（网格值 / 通道号 / lane 类型）。 */
    readonly payload?: string | number;
    /** 展示用快捷键文本（不参与绑定）。 */
    readonly shortcut?: string;
    /*
     * 【这里没有 hint】菜单项**不解释**"为什么点不了"。
     *
     * 结构性不可用的项不渲染，情境性不可用的项只用 disabled 表示。原因要么可操作
     * （去选中 / 去复制），要么不可操作（换宿主），写出来只会把菜单撑成两倍高。
     */
    readonly danger?: boolean;
    readonly disabled?: boolean;
    readonly checked?: boolean;
    readonly radio?: boolean;
    readonly separatorBefore?: boolean;
    /** 子菜单项。给了它，这一项就变成"展开子菜单"的触发项。 */
    readonly items?: readonly MidiMenuEntry[];
}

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
    /** 能否切换角色（会改变音高语义，只读形态下不可）。 */
    readonly canChangeRole: boolean;
}

/** 菜单模型输入：命令状态 + 这一张菜单自己的两件事。 */
export interface MidiMenuInput extends MidiCommandState {
    readonly surface: MidiMenuSurface;
    /** 指针处的源域时间与音高（空白菜单用来"在此新建"）。 */
    readonly pointer: { readonly sec: number; readonly pitch: number };
    readonly shortcuts: MidiMenuShortcuts;
}

/**
 * 每个表面的**组序**。
 *
 * 【为什么组序是数据而不是代码】三个表面共用同一批命令，但顺序不同：音符菜单
 * 把"分割 / 合并"排在变换之前（它们改的是结构，不是参数），菜单栏则相反
 * （参数变换更高频）。写成数据之后，"为什么这个表面是这个顺序"一眼可读，
 * 也不会再出现两处各自手写一遍的问题。
 */
const MENU_GROUP_ORDER: Readonly<Record<MidiMenuSurface, readonly MidiCommandGroup[]>> = {
    note: ["edit", "structure", "transform", "value", "select", "property"],
    empty: ["edit", "select", "view", "clip", "info"],
};

/** 表面 → 注册表里的表面名。 */
const SURFACE_ID: Readonly<Record<MidiMenuSurface, MidiCommandSurface>> = {
    note: "noteMenu",
    empty: "emptyMenu",
};

/** 两个子菜单的标题键。 */
const SUBMENU_LABEL_KEYS = {
    channel: "midi_note_channel",
    role: "midi_role",
} as const satisfies Record<string, MessageKey>;

type MidiSubmenuKind = keyof typeof SUBMENU_LABEL_KEYS;

/**
 * 收敛分隔线并丢弃空子菜单。
 *
 * 规则：
 * 1. 递归处理子菜单；子菜单收敛后为空 ⇒ **整项丢弃**；
 * 2. 首项不带 `separatorBefore`；
 * 3. 连续两项都带 `separatorBefore` 时只保留第一个；
 * 4. 末项的 `separatorBefore` 保留（它分隔的是"最后一段"，不是段尾线）。
 */
export function collapseMidiMenuEntries(entries: readonly MidiMenuEntry[]): MidiMenuEntry[] {
    const out: MidiMenuEntry[] = [];
    for (const entry of entries) {
        if (entry.items) {
            const items = collapseMidiMenuEntries(entry.items);
            if (items.length === 0) continue;
            out.push({ ...entry, items, separatorBefore: entry.separatorBefore === true });
            continue;
        }
        out.push({ ...entry, separatorBefore: entry.separatorBefore === true });
    }
    if (out.length === 0) return out;
    // 段首不能有分隔线；连续分隔线只留一条（读取的是**已更新**的前一项）。
    out[0] = { ...out[0]!, separatorBefore: false };
    for (let index = 1; index < out.length; index += 1) {
        if (out[index]!.separatorBefore && out[index - 1]!.separatorBefore) {
            out[index] = { ...out[index]!, separatorBefore: false };
        }
    }
    return out;
}

/**
 * 通道子菜单的 16 项。
 *
 * 【为什么由构建器展开】通道号是**值域**，不是命令：16 项共用 `setChannel` 一条
 * 命令与同一个禁用判据。把它们写进注册表只会得到 16 条一模一样的声明。
 */
function channelEntries(input: MidiMenuInput, surface: MidiCommandSurface): MidiMenuEntry[] {
    const spec = midiCommandSpec("setChannel");
    const disabled = spec.disabled ? spec.disabled(input, surface) : false;
    return MIDI_CHANNEL_INDICES.map((channel) => ({
        key: "channel-" + String(channel),
        label: String(channel + 1),
        command: "setChannel" as const,
        payload: channel,
        radio: true,
        checked: !input.selectionMixed.channel && input.single?.channel === channel,
        disabled,
    }));
}

/** 一条命令 → 一个菜单项（不含子菜单归属）。 */
function entryFor(
    command: MidiEditCommand,
    input: MidiMenuInput,
    surface: MidiCommandSurface,
): MidiMenuEntry {
    const spec = midiCommandSpec(command);
    return {
        key: command,
        label: input.t(spec.labelKey),
        command,
        shortcut: input.shortcuts[command],
        danger: spec.danger,
        disabled: spec.disabled ? spec.disabled(input, surface) : false,
        checked: spec.checked ? spec.checked(input) : false,
    };
}

/**
 * 按表面生成条目。
 *
 * 【为什么两轮循环】外层是**组序**（排版），内层是注册表的声明顺序（同一组内的
 * 顺序）。这样"加一条命令"只需要在注册表里插一行，位置由它的 group 决定。
 */
function entriesFor(surface: MidiMenuSurface, input: MidiMenuInput): MidiMenuEntry[] {
    const surfaceId = SURFACE_ID[surface];
    const out: MidiMenuEntry[] = [];
    let emittedAnyGroup = false;

    for (const group of MENU_GROUP_ORDER[surface]) {
        /** 本组的顶层条目（子菜单成员不进这里）。 */
        const top: MidiMenuEntry[] = [];
        const submenus = new Map<MidiSubmenuKind, MidiMenuEntry[]>();

        for (const command of MIDI_EDIT_COMMANDS) {
            const spec = midiCommandSpec(command);
            if (spec.group !== group) continue;
            if (!spec.surfaces.includes(surfaceId)) continue;
            if (spec.visible && !spec.visible(input)) continue;
            const entry = entryFor(command, input, surfaceId);
            const kind = spec.submenu;
            if (kind == null) {
                top.push(entry);
                continue;
            }
            const bucket = submenus.get(kind) ?? [];
            bucket.push(entry);
            submenus.set(kind, bucket);
            // 子菜单容器在**第一个成员**的位置出现（顺序仍由组决定）。
            if (bucket.length === 1) {
                top.push({
                    key: kind,
                    label: input.t(SUBMENU_LABEL_KEYS[kind]),
                    items: [],
                });
            }
        }

        if (top.length === 0) continue;
        for (const entry of top) {
            const items = submenus.get(entry.key as MidiSubmenuKind);
            out.push(items ? { ...entry, items: items } : entry);
        }
        // 组与组之间一条分隔线（组内不插）。首组由 collapse 清掉段首线。
        if (emittedAnyGroup) {
            const start = out.length - top.length;
            out[start] = { ...out[start]!, separatorBefore: true };
        }
        emittedAnyGroup = true;
    }

    // 通道子菜单的成员由值域展开（见 `channelEntries`）。
    return out.map((entry) =>
        entry.key === "channel" ? { ...entry, items: channelEntries(input, surfaceId) } : entry,
    );
}

/** 构建音符菜单（右键点中音符）。 */
export function buildNoteMenu(input: MidiMenuInput): MidiMenuEntry[] {
    return collapseMidiMenuEntries(entriesFor("note", input));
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
export function buildEmptyMenu(input: MidiMenuInput): MidiMenuEntry[] {
    return collapseMidiMenuEntries(entriesFor("empty", input));
}

/** 按表面构建菜单。 */
export function buildMidiMenu(input: MidiMenuInput): MidiMenuEntry[] {
    return input.surface === "note" ? buildNoteMenu(input) : buildEmptyMenu(input);
}
