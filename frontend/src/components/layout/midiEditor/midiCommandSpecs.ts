/**
 * MIDI 编辑器的**命令注册表**：一条命令一行，六件事写在一起。
 *
 * 分组、标签键、键位、出现在哪些菜单、什么时候可用、执行什么。
 *
 * # 为什么是"一张表"，又是"八个文件"
 *
 * 旧实现有三份手写清单：`useMidiCommands` 里 1273 行的 `switch`、
 * `midiMenuModel` 里按组手写的菜单项、`midiMenuBarSection` 里再抄一遍的菜单栏段，
 * 外加一张 `MIDI_MENU_BAR_EXCLUDED` 豁免表。四份清单互相校验**靠人**，于是
 * "菜单里能做、快捷键不能""能力关了但按钮还在""新命令只进了右键菜单"这三类缺陷
 * 每加一条命令都会复发一次。
 *
 * 现在只有这一张表 —— 但一条 1600 行的表同样读不完，因此它按**主题**分成
 * `midiCommands/{edit,transform,file,velocity,select,view,pitchSource,lane}.ts`，
 * 本文件只留三件事：**类型**、**装配**、**按名字取值**。加一条命令仍然是加一行，
 * 只是那一行在它该在的文件里。
 *
 * # 门禁（`midiCommandSpecs.test.ts` 与 `midiEditorChrome.test.ts`）
 *
 * 1. **覆盖**：`Record<MidiEditCommand, …>` 与 `satisfies` 一起保证"联合的每个成员
 *    都在表里、表里没有联合之外的键"——两个方向都是编译期错误；每个主题文件各自
 *    `satisfies Partial<Record<…>>`，所以拼错命令名在**写下的那一刻**就红。
 * 2. **有家**：每条命令要么出现在某个表面，要么写 `excludedReason`；
 * 3. **有键位就有标签**：`actionId` 的类型是 `ActionId`，写错一个字母编译不过。
 * 4. **右键菜单不重复**：同一命令不得同时出现在 `noteMenu` 与 `emptyMenu`。
 * 5. **文案齐全**：`labelKey` 由 i18n 门禁保证五套词典都有。
 */
import { editCommands } from "./midiCommands/edit";
import { fileCommands } from "./midiCommands/file";
import { laneCommands } from "./midiCommands/lane";
import { pitchSourceCommands } from "./midiCommands/pitchSource";
import { selectCommands } from "./midiCommands/select";
import { transformCommands } from "./midiCommands/transform";
import { velocityCommands } from "./midiCommands/velocity";
import { viewCommands } from "./midiCommands/view";
import { widgetCommands } from "./midiCommands/widgets";

import type { MessageKey } from "../../../i18n/messages";
import type { ActionId } from "../../../features/keybindings/types";
import type { GridSize } from "../../../features/session/sessionTypes";
import type { MidiPitchSourceOptions } from "../../../features/midiEditor/pitchSource";
import type { MidiMenuCaps } from "./midiMenuModel";
import type { MidiCommandContext } from "./midiCommandActions";

/**
 * 一条命令进哪一个**子菜单**（不变量 I16：一棵菜单树）。
 *
 * `channel` 是**值域**（16 个通道共用 `setChannel` 一条命令），其余都是命令容器：
 * 成员由本文件里每条命令的 `submenu` 字段决定，位置由 `midiMenuModel` 的
 * `MENU_LAYOUT` 决定。两处都不是"条目清单" —— 标签 / 禁用 / 勾选仍只有注册表一份。
 */
export type MidiSubmenuKind =
    | "transform"
    | "velocity"
    | "select"
    /**
     * **片段级**动作：复制 / 粘贴 SMF、复制到系统剪贴板、导入 / 导出 .mid、
     * 在宿主编辑器里打开、片段信息。
     *
     * 【为什么它必须是一个盒子】八条命令都作用于"这条片段本身"，与画布上的音符
     * 无关。平铺到菜单顶层会把菜单撑到十几项 —— 而它们每十分钟才用一次。
     *
     * 【为什么只有一个】这里曾经还有一个 `clip` 盒子，与它只差"作用于哪一段"。
     * 同一族命令住在两棵树里，用户看不出哪个才是完整的；现在两个菜单摆的是
     * **同一个**盒子。
     */
    | "file"
    | "view"
    | "pitchSource"
    | "channel"
    /** 值域：控制器值（0 / 32 / 64 / 96 / 127）。 */
    | "controllerValue";

/**
 * 一条命令出现的**表面**。
 *
 * `toolbarOverflow` 不是"菜单"，但它同样是一处入口：工具条「⋯」里的每一项都是
 * 命令。把它算作表面之后，"溢出菜单里的这条命令到底是谁"就不再靠读工具条的 JSX。
 */
export type MidiCommandSurface =
    | "noteMenu"
    | "emptyMenu"
    /**
     * 琴键列右键菜单。
     *
     * 【为什么它必须是一个表面】它此前是**手写**的三项：自带 `midi_keys_*` 文案、
     * 各写一段内联回调、不登记层、没有键位、不进任何"命令覆盖"检查。于是它成了
     * 注册表之外的第九处入口，而"面板里到底有几张菜单"再也没有一个地方数得清。
     */
    | "keysMenu"
    | "laneVelocityBar"
    | "laneVelocityEmpty"
    | "laneExprPoint"
    | "laneExprEmpty"
    | "toolbarOverflow"
    /**
     * **控件菜单**：工具条上的源选择器 / 行栈按钮 / 通道按钮 / 设置按钮，以及
     * 控制器行的头部 —— 它们的菜单是手写的（不是 `midiMenuModel` 那一棵）。
     *
     * 【为什么它必须是一个表面】这些动作此前是内联的 `onSelect` 回调：不进注册表、
     * 没有键位、不进「有家」检查、对命令带的「位置」列**完全隐形**。用户查
     * 「添加控制器行」，命令带里根本没有这一条 —— 而它明明存在，只是住在别处。
     *
     * 【为什么与 `toolbarOverflow` 分开】两者都是「工具条上的菜单」，但一个是
     * 让位控件（`⋯`），一个是常驻控件的右键。合成一个值，「位置」列就只能说
     * 「工具条菜单」，而用户会去 `⋯` 里找一个不在那儿的条目。
     */
    | "handwrittenMenu";

/** 菜单分组（决定分隔线与顺序，见 `midiMenuModel` 的组序表）。 */
export type MidiCommandGroup =
    | "edit"
    | "structure"
    | "transform"
    | "value"
    | "property"
    | "select"
    | "view"
    /*
     * 【为什么只有一个 "file" 组】片段级动作（复制 / 导出 / 导入 / 宿主编辑器 /
     * 片段信息）曾经分成 `file` 与 `clip` 两组，只差"作用于哪一段" —— 于是同一族
     * 命令住在两棵树里，用户看不出哪个才是完整的。现在只有一族，两个菜单摆的是
     * **同一个盒子**（成员由注册表决定，"选中范围"由分隔线表达）。
     */
    | "file"
    | "pitchSource"
    | "lane"
    | "toolbar";

/**
 * 命令的**情境状态**：菜单可见性、勾选态与禁用态只读它。
 *
 * 【为什么是值而不是句柄】菜单必须在**不渲染面板**的情况下也能构建
 * （纯模型测试）；它们需要的是"现在选中了几枚""剪贴板里有几枚"，不是
 * "把选区再算一遍"。
 */
export interface MidiCommandState {
    readonly canWrite: boolean;
    readonly caps: MidiMenuCaps;
    readonly selectionCount: number;
    /**
     * 当前音符表长度。
     *
     * `null` = 调用方拿不到（例如只做汇总的入口）。此时"有没有对象"类判断
     * **不成立**（不禁用）—— 宁可让一条命令在点下之后静默不动，也不要
     * 因为读不到总数而永远灰着。
     */
    readonly noteCount: number | null;
    readonly clipboardCount: number;
    readonly playheadInClip: boolean;
    readonly selectionMixed: {
        readonly pitch: boolean;
        readonly channel: boolean;
        readonly velocity: boolean;
        readonly muted: boolean;
    };
    readonly single: {
        readonly pitch: number;
        readonly startSec: number;
        readonly lengthSec: number;
        readonly velocity: number;
        readonly channel: number;
        readonly muted: boolean;
    } | null;
    /**
     * 整份选区**共同**拥有的值；`null` = 混合或没有选中。
     *
     * 【为什么与 `single` 并存】两者回答不同的问题：`single` 是"唯一那一枚是什么"
     * （检查器、属性对话框）；`common` 是"这一批是不是都在通道 3"（勾选态）。
     * 只用 `single` 时，选中 3 枚同通道音符，通道子菜单一个勾都没有 ——
     * 用户读到的是"选中的是混合通道"，而事实相反（F-21）。
     */
    readonly common: {
        readonly channel: number | null;
        readonly muted: boolean | null;
    } | null;
    /** 这条 take 是不是音高来源（I20）。 */
    readonly pitchSource: boolean;
    /**
     * 片段自己的循环开关（I307：编辑器不持有第二份状态）。
     *
     * 【为什么这里没有 `loopAvailable`】循环是片段容器的**状态**，不是"有没有
     * 第二次"的推断。旧实现把一个伪条件折成布尔交进来，于是"片段不比内容长"时
     * 命令被禁用、按钮变灰、tooltip 还要解释一遍为什么。用户自己会判断。
     */
    readonly loopEnabled: boolean;
    /** 来源规则（菜单的勾选态与掩码标签读它）；`null` = 不是来源。 */
    readonly pitchSourceOptions: MidiPitchSourceOptions | null;
    /** 选区里出现的通道（"以选中通道为来源"读它）。 */
    readonly selectionChannels: readonly number[];
    readonly view: { readonly ghostNotes: boolean; readonly showMidiLayer: boolean };
    readonly midiSnapEnabled: boolean;
    readonly midiGrid: GridSize;
    /**
     * 控制器行右键**命中的那个值**（力度柱的力度 / 控制器点的值）。
     *
     * 【为什么在状态里而不是菜单参数里】值域子菜单的勾选态要读它，而勾选态是
     * 注册表的事（`checked`）。其他表面没有"命中的值"，一律 null。
     */
    readonly laneValue: number | null;
    /**
     * 命中的那一行是不是**弯音**。
     *
     * 【为什么需要】弯音的值域是 -8192..8191，而"设为值"的五档（0 / 32 / 64 /
     * 96 / 127）是 CC 的。在弯音行上给一个 CC 档位表，点了会把弯音压成几乎为 0
     * 的常量 —— 那不是"设值"，是"破坏"。因此弯音行**没有**这个盒子。
     */
    readonly laneBend: boolean;
    /**
     * 琴键列右键**命中的那个音高**。
     *
     * 【为什么在状态里而不是菜单参数里】三条琴键命令的可用性由它决定（没有音高就
     * 没有"缩放到这个音高"）。其他表面一律 `null`，此时三条命令**整项消失**
     * （I8：能力不可用 ⇒ 整项消失，而不是灰着）。
     */
    readonly pointerPitch: number | null;
    /**
     * 音符右键**命中的那枚音符**的通道（0..15）；空白 / 控制器 / 琴键菜单为 null。
     *
     * 【为什么是值而不是读选区】多选后右键某一枚音符时，选区可能是混合通道，
     * `single` 为 null；「以通道 N 为参考」必须回答的是**指针下那枚**的通道。
     */
    readonly pointerNoteChannel: number | null;
    readonly t: (key: MessageKey) => string;
}

/**
 * 命令的**分发入口**（手写菜单与命令带共用）。
 *
 * 【为什么单独成一个类型】六个手写菜单只需要「把这一条命令执行掉」，不需要知道
 * 命令层是谁。类型写成两个参数之后，菜单文件里出现的永远只有
 * 「runCommand(命令名, 载荷)」这一种形状 —— 这正是 I309 要的「菜单只摆命令」。
 */
export type MidiRunCommand = (command: MidiEditCommand, payload?: string | number) => void;

/**
 * 一条命令的标签键。
 *
 * 【为什么是纯 `MessageKey` 而不是"带覆盖的小对象"】这里曾经为了"粘贴"准备过一套
 * 按表面覆盖的形状 —— 而实际实现里**从来没有**任何一条命令覆盖过标签。那套形状
 * 只留下了"每次读标签都要问一次'哪个表面'"的成本，以及"两个渲染目标各写一遍覆盖
 * 逻辑"的机会。现在标签只有一个来源；真需要覆盖时，改的是这个类型，而不是猜。
 */
export type MidiCommandLabelKey = MessageKey;

/**
 * 同一条命令在菜单里的**多个形态**。
 *
 * 【为什么需要】琴键菜单的两项（缩放到音高 / 居中到音高）是同一个动作的两种
 * 落点，差别只在载荷。做成两条命令会让联合、键位表、命令带各多一条只差一个
 * 参数的记录；做成一条命令又只能摆一个标签。变体把"一个动作、多个菜单项"
 * 写进注册表，渲染端仍然只认命令名。
 */
export interface MidiCommandVariant {
    /** 稳定后缀（渲染 key 与测试定位用），不是命令名。 */
    readonly id: string;
    readonly labelKey: MidiCommandLabelKey;
    readonly payload?: string | number;
    readonly visible?: (state: MidiCommandState) => boolean;
    readonly disabled?: (state: MidiCommandState, surface: MidiCommandSurface) => boolean;
    readonly checked?: (state: MidiCommandState) => boolean;
    readonly separatorBefore?: boolean;
}

/**
 * 一条命令的**作用域**：它在回答"对谁做什么"。
 *
 * 【为什么需要它】此前"这条命令属于谁"由 `surfaces` 与 `group` 两个字段**间接**
 * 表达，于是"片段信息"（片段级）能出现在 `file` 盒子里与音符命令并列，而门禁
 * 只能检查"有没有表面"，检查不了"摆错了表面"。加上这一个字段之后，门禁可以断言
 * 「音符菜单里不得出现 `scope: "clip"` 的命令」—— 那是"这条命令答非所问"的
 * 唯一机械判据。
 *
 * | 取值 | 回答的问题 | 住在哪里 |
 * |---|---|---|
 * | `note` | 对**这几枚音符**做什么 | 音符右键 |
 * | `clip` | 对**这条 take / 片段**做什么 | 空白右键的盒子、标尺手柄、片段菜单 |
 * | `canvas` | **看见什么 / 选中什么 / 工具条怎么摆** | 空白右键、琴键列、控制器行 |
 */
export type MidiCommandScope = "note" | "clip" | "canvas";

/** 一条命令的全部声明。 */
export interface MidiCommandSpec {
    readonly group: MidiCommandGroup;
    /** 这条命令对谁施加（见 [`MidiCommandScope`]）。 */
    readonly scope: MidiCommandScope;
    readonly labelKey: MidiCommandLabelKey;
    /** 菜单标签的插值变量（如「以通道 {channel} 为参考」）；缺省 = 无变量。 */
    readonly labelVars?: (state: MidiCommandState) => Record<string, string | number>;
    /** 菜单项点击时由状态推出的载荷（与 `variants[].payload` 同一字段语义）。 */
    readonly payloadFor?: (state: MidiCommandState) => string | number | undefined;
    /** 键位表里的动作（有键位的命令必须写，见门禁 3）。 */
    readonly actionId?: ActionId;
    readonly surfaces: readonly MidiCommandSurface[];
    /** 这条命令进哪一个子菜单（见 `MidiSubmenuKind`）。缺省 = 顶层。 */
    readonly submenu?: MidiSubmenuKind;
    /**
     * 在盒子内部**开启新的一段**（§6.7）。
     *
     * 【为什么放在注册表而不是排版表】"这一条换了主语"是命令自身的语义；放进排版表
     * 就等于允许同一个盒子在两个表面里分段不同 —— 那是两份设计。
     */
    readonly separatorBefore?: boolean;
    /**
     * 快捷键列**只在这些表面**显示。
     *
     * 【为什么需要】"粘贴"是唯一一条入口决定锚点的命令（I22）：菜单里贴到指针，
     * 快捷键贴到播放头。在右键菜单里显示 `Ctrl+V` 会让用户以为"按 Ctrl+V 就是
     * 在这儿粘"——而实际位置差很远。快捷键才是播放头语义，因此菜单里不显示它。
     */
    readonly shortcutSurfaces?: readonly MidiCommandSurface[];
    readonly danger?: boolean;
    /** 能力不可用 ⇒ 整项消失（不是灰掉）。缺省 = 永远可见。 */
    readonly visible?: (state: MidiCommandState) => boolean;
    /** 情境不满足 ⇒ 只禁用。 */
    readonly disabled?: (state: MidiCommandState, surface: MidiCommandSurface) => boolean;
    readonly checked?: (state: MidiCommandState) => boolean;
    /** 一个菜单表面都没有时的理由（例如只由方向键触发的微移）。 */
    readonly excludedReason?: string;
    /**
     * 这条命令**必须有载荷**才能执行（值域在菜单里展开，命令带摆不下）。
     *
     * 【为什么要有这个字段】「绑定到片段」「加一条行」的载荷是"项目里的某一条
     * 片段 / 某一个源"——命令带没有值域可摆（片段清单有几十条，摆进去就是一张
     * 项目清单）。列进命令带而不给载荷，得到的是一个点了没反应的条目；把这句话
     * 写进注册表，命令带就能**安静地不列它**，而不是让它变成一个假入口。
     *
     * 值是一句给读源码的人看的理由（与 `excludedReason` 同一体裁），不进 UI。
     */
    readonly payloadOnly?: string;
    /** 菜单里的多个形态；有它时 labelKey 只作为命令带 / 无障碍的兜底。 */
    readonly variants?: readonly MidiCommandVariant[];
    readonly run: (ctx: MidiCommandContext, payload?: string | number) => void;
}

export type MidiEditCommand =
    | "cut"
    | "copy"
    | "paste"
    | "duplicate"
    | "delete"
    | "newNoteHere"
    | "split"
    | "join"
    | "quantize"
    | "transpose"
    | "legato"
    | "humanize"
    | "reverse"
    | "removeOverlaps"
    | "seekByGridLeft"
    | "seekByGridRight"
    | "timeStretch"
    | "chordStamp"
    | "copyAsMidi"
    | "pasteSmf"
    | "importMidiFile"
    | "velocityUp"
    | "velocityDown"
    | "velocity"
    | "setChannel"
    | "mute"
    | "noteProperties"
    | "selectAll"
    | "deselect"
    | "selectSamePitch"
    | "selectChannel"
    | "invertSelection"
    | "selectPreviousNote"
    | "selectNextNote"
    | "zoomIn"
    | "zoomOut"
    | "zoomToSelection"
    | "zoomToFit"
    | "fitPitchRange"
    | "zoomPitch"
    | "resetPitchView"
    | "takeLengthToContent"
    | "takeLengthFromSelection"
    | "takeLengthToPlayhead"
    | "takeLengthEdit"
    | "toggleGhosts"
    | "hideUnselectedChannels"
    | "showAllChannels"
    | "pitchSourceEnabled"
    | "pitchSourceFromSelection"
    | "pitchSourceFromNoteChannel"
    | "pitchSourceRules"
    | "bakePitchSource"
    | "pitchReferenceFromClip"
    | "exportMidi"
    | "openHostEditor"
    | "nudgeLeft"
    | "nudgeRight"
    | "nudgeUp"
    | "nudgeDown"
    | "nudgeOctaveUp"
    | "nudgeOctaveDown"
    | "setGrid"
    | "toggleMidiSnap"
    | "laneSetPointValue"
    | "laneInsertPoint"
    | "laneDeletePoint"
    | "laneSnapPoint"
    | "laneClearController"
    | "bindSource"
    | "bindTake"
    | "activateTake"
    | "toggleFollowSelection"
    | "laneAdd"
    | "laneRemove"
    | "laneSetSource"
    | "laneSetChannel"
    | "laneToggleVisible"
    | "setChannelState"
    | "openSettings"
    | "resetSettings"
    | "toggleLoop";

/**
 * 快捷键列（由调用方从键位系统实时取）。
 *
 * 【为什么定义在这里】它的键是命令词表，而词表由本文件拥有 —— 放在菜单模型里会
 * 让"命令 → 键位"这条关系跟着菜单排版一起被搬来搬去。
 */
export type MidiMenuShortcuts = Partial<Record<MidiEditCommand, string>>;

/**
 * 命令表：八份主题文件在这里**按子菜单**装配。
 *
 * # 为什么装配顺序还是承重的
 *
 * `MIDI_EDIT_COMMANDS` 的次序就是每个盒子内部的条目次序（`buildSubmenu` 遍历它）。
 * 只要**同一族**的条目住在同一个文件里且保持相对次序，装配顺序就不会改变任何一个
 * 菜单；跨文件的先后只影响"命令索引"这类平铺列表的排列。
 */
export const MIDI_COMMANDS = {
    ...editCommands,
    ...transformCommands,
    ...fileCommands,
    ...velocityCommands,
    ...selectCommands,
    ...viewCommands,
    ...pitchSourceCommands,
    ...laneCommands,
    ...widgetCommands,
} satisfies Record<MidiEditCommand, MidiCommandSpec>;

/**
 * 面板能执行的全部命令（词表）。
 *
 * 它由注册表**生成**：`hifi:midiEditOp` 的 `op` 字段与快捷键后缀都过这里，
 * 未知后缀被显式丢弃（不是 `as MidiEditCommand` 强转 —— 拼错一个字母会静默
 * 变成"按了没反应"）。
 */
/**
 * 取一条命令的声明。
 *
 * 【为什么需要它】表是用 `as const satisfies` 声明的：索引出来的类型是**每个成员
 * 各自的字面量类型**的联合，直接读 `.actionId` 会在没有这个字段的成员上编译失败。
 * 通过这个函数取值，类型统一成 `MidiCommandSpec`，可选项就是可选的。
 */
export function midiCommandSpec(command: MidiEditCommand): MidiCommandSpec {
    return MIDI_COMMANDS[command];
}

/**
 * 一条命令的**标签键**。
 *
 * 【为什么仍然是一个函数而不是直接读字段】菜单、快捷键参考与命令索引三个渲染目标
 * 都从这里取。签名里保留 `_surface` 是**刻意的**：将来真的出现"同一条命令在两个
 * 入口上语义不同"时，加覆盖只需要改这一个函数，三个调用点一行都不用动。
 * 当前没有任何一条命令按表面覆盖。
 */
export function midiCommandLabelKey(
    command: MidiEditCommand,
    _surface?: MidiCommandSurface,
): MessageKey {
    return midiCommandSpec(command).labelKey;
}

export const MIDI_EDIT_COMMANDS: readonly MidiEditCommand[] = Object.keys(
    MIDI_COMMANDS,
) as MidiEditCommand[];

const MIDI_EDIT_COMMAND_SET: ReadonlySet<string> = new Set<string>(MIDI_EDIT_COMMANDS);

/** 运行时的命令类型守卫（快捷键后缀、事件载荷都过它）。 */
export function isMidiEditCommand(value: string): value is MidiEditCommand {
    return MIDI_EDIT_COMMAND_SET.has(value);
}

/** 命令 → 键位动作（只列真的绑了键的那些；菜单的快捷键列读它）。 */
export const MIDI_COMMAND_ACTION_IDS: Partial<Record<MidiEditCommand, ActionId>> =
    Object.fromEntries(
        MIDI_EDIT_COMMANDS.filter((command) => midiCommandSpec(command).actionId != null).map(
            (command) => [command, midiCommandSpec(command).actionId],
        ),
    ) as Partial<Record<MidiEditCommand, ActionId>>;
