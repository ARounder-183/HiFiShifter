/**
 * MIDI 编辑器的**命令注册表**：一条命令一行，六件事写在一起。
 *
 * 分组、标签键、键位、出现在哪些菜单、什么时候可用、执行什么。
 *
 * # 为什么必须是"一张表"
 *
 * 旧实现有三份手写清单：`useMidiCommands` 里 1273 行的 `switch`、
 * `midiMenuModel` 里按组手写的菜单项、`midiMenuBarSection` 里再抄一遍的菜单栏段，
 * 外加一张 `MIDI_MENU_BAR_EXCLUDED` 豁免表。四份清单互相校验**靠人**，于是
 * "菜单里能做、快捷键不能""能力关了但按钮还在""新命令只进了右键菜单"这三类缺陷
 * 每加一条命令都会复发一次。
 *
 * 现在只有这一张表：菜单、菜单栏、控制器行菜单、工具条溢出、快捷键全部由它生成
 * 或由它校验。新增一条命令 = 在这里加一行，TypeScript 会强制把六个字段都写全。
 *
 * # 门禁（`midiCommandSpecs.test.ts` 与 `midiEditorChrome.test.ts`）
 *
 * 1. **覆盖**：`Record<MidiEditCommand, …>` 与 `satisfies` 一起保证"联合的每个成员
 *    都在表里、表里没有联合之外的键"——两个方向都是编译期错误。
 * 2. **有家**：每条命令要么出现在某个表面，要么写 `excludedReason`；
 * 3. **有键位就有标签**：`actionId` 的类型是 `ActionId`，写错一个字母编译不过。
 * 4. **右键菜单不重复**：同一命令不得同时出现在 `noteMenu` 与 `emptyMenu`。
 * 5. **文案齐全**：`labelKey` 由 i18n 门禁保证五套词典都有。
 */
import type { MessageKey } from "../../../i18n/messages";
import type { ActionId } from "../../../features/keybindings/types";
import type { GridSize } from "../../../features/session/sessionTypes";
import {
    invertScopedSelection,
    scopedSelection,
    selectableIndices,
} from "../../../features/midiEditor/selectionScope";
import {
    indicesByChannel,
    indicesByLength,
    indicesByPitch,
    indicesByVelocity,
    removeOverlaps,
    reverseNotes,
} from "./midiEditorState";
import { readNoteClipboardNotes } from "../../../features/midiEditor/noteClipboard";
import type { MidiNote } from "../../../features/midiEditor/types";
import { pasteNotesRelative } from "../../../features/midiEditor/midiEditorModel";
import type { MidiMenuCaps } from "./midiMenuModel";
import type { MidiPitchSourceOptions } from "../../../features/midiEditor/pitchSource";
import {
    MIDI_ARROW_SCROLL_PX,
    changeVelocity,
    commitNotes,
    copyMidiToClipboard,
    copySelected,
    copySelectionAsSmf,
    createNoteAt,
    cutSelected,
    deleteSelected,
    duplicateSelected,
    exportMidi,
    exportSelectionMidi,
    hideUnselectedChannels,
    importMidiFile,
    insertNotesAt,
    joinSelected,
    laneClearController,
    laneDeleteNotes,
    laneDeletePoint,
    laneInsertPoint,
    laneInvertNotes,
    laneMuteNotes,
    laneSelectAllNotes,
    laneSelectChannelNotes,
    laneSelectNotes,
    laneSetPointValue,
    laneMenuBarIndices,
    laneSetVelocity,
    laneSnapPoint,
    nudgeSelected,
    nudgeStepSec,
    openHostEditor,
    pasteAnchorSec,
    lengthToNext,
    seekByGridStep,
    pasteFromSmf,
    patchMidiSettings,
    selectAdjacentNote,
    splitAtPlayhead,
    toggleMuteSelected,
    setPitchSourceAllChannels,
    setPitchSourceFlatten,
    togglePitchSource,
    togglePitchSourceFillGaps,
    setPitchSourceFromChannels,
    setPitchSourceFromSelection,
    fitPitchRange,
    showAllChannels,
    takeLengthFromSelection,
    takeLengthToContent,
    takeLengthToPlayhead,
    zoomToFit,
    zoomToSelection,
    type MidiCommandContext,
} from "./midiCommandActions";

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
    | "file"
    /**
     * **片段级**动作：复制到系统剪贴板 / 导出 .mid / 在宿主编辑器里打开 / 片段信息。
     *
     * 【为什么它必须是一个盒子】四条命令都作用于"这条片段本身"，与画布上的音符
     * 无关。平铺到空白菜单顶层会把菜单撑到 9 项 —— 而那四项每十分钟才用一次。
     * 四条刚好过 `MIDI_SUBMENU_MIN_MEMBERS`（4）的门槛。
     */
    | "clip"
    | "view"
    | "pitchSource"
    | "more"
    | "channel"
    /** 值域：力度档（32 / 64 / 100 / 127）。 */
    | "velocityValue"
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
    | "toolbarOverflow";

/** 菜单分组（决定分隔线与顺序，见 `midiMenuModel` 的组序表）。 */
export type MidiCommandGroup =
    | "edit"
    | "structure"
    | "transform"
    | "value"
    | "property"
    | "select"
    | "view"
    | "file"
    /*
     * 【为什么没有 "info" 组】片段信息是**片段级**动作，与复制 / 导出 / 宿主编辑器
     * 同一族。一个只有一个成员的组永远不会被排版表摆出来（盒子门槛是 4），于是
     * `midiInfo` 声明了 `emptyMenu` 却从不出现在任何菜单里 —— 注册表在说谎。
     */
    | "clip"
    | "pitchSource"
    | "lane"
    | "toolbar";

/**
 * 命令的**情境状态**：菜单可见性、勾选态与禁用态只读它。
 *
 * 【为什么是值而不是句柄】菜单与菜单栏必须在**不渲染面板**的情况下也能构建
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
     * `null` = 调用方拿不到（菜单栏只有汇总状态）。此时"有没有对象"类判断
     * **不成立**（不禁用）—— 菜单栏宁可让一条命令在点下之后静默不动，也不要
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
    readonly t: (key: MessageKey) => string;
}

/**
 * 一条命令的标签键。
 *
 * 【为什么允许按表面覆盖】"粘贴"是唯一一条**入口决定语义**的命令（I22）：菜单栏
 * 锚定播放头、右键菜单锚定指针。同一条命令、两个入口、两个标签 —— 这是唯一需要
 * 覆盖的字段，所以它是一个带 `menuBar` 的小对象，而不是一套模板系统。
 */
export type MidiCommandLabelKey = MessageKey;

/** 一条命令的全部声明。 */
export interface MidiCommandSpec {
    readonly group: MidiCommandGroup;
    readonly labelKey: MidiCommandLabelKey;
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
     * 在这儿粘"——而实际位置差很远。菜单栏里它才是播放头语义，因此只有那里显示。
     */
    readonly shortcutSurfaces?: readonly MidiCommandSurface[];
    readonly danger?: boolean;
    /** 能力不可用 ⇒ 整项消失（不是灰掉）。缺省 = 永远可见。 */
    readonly visible?: (state: MidiCommandState) => boolean;
    /** 情境不满足 ⇒ 只禁用。 */
    readonly disabled?: (state: MidiCommandState, surface: MidiCommandSurface) => boolean;
    readonly checked?: (state: MidiCommandState) => boolean;
    /** 不进菜单栏段时的理由（与 `surfaces` 互斥：进了菜单栏就不该有理由）。 */
    /** 一个菜单表面都没有时的理由（例如只由方向键触发的微移）。 */
    readonly excludedReason?: string;
    readonly run: (ctx: MidiCommandContext, payload?: string | number) => void;
}

const noSelection = (state: MidiCommandState): boolean => state.selectionCount === 0;
/** 只读时整项消失的那一类（写入命令）。 */
const writeOnly = (state: MidiCommandState): boolean => state.caps.canWrite;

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
    | "alignPitchToScale"
    | "transpose"
    | "legato"
    | "humanize"
    | "reverse"
    | "removeOverlaps"
    | "seekByGridLeft"
    | "seekByGridRight"
    | "lengthToNext"
    | "timeStretch"
    | "chordStamp"
    | "copySmf"
    | "pasteSmf"
    | "importMidiFile"
    | "velocityUp"
    | "velocityDown"
    | "velocityFixed"
    | "velocityScale"
    | "velocityRamp"
    | "setChannel"
    | "mute"
    | "noteProperties"
    | "selectAll"
    | "deselect"
    | "selectSamePitch"
    | "selectChannel"
    | "selectSameVelocity"
    | "selectSameLength"
    | "invertSelection"
    | "selectPreviousNote"
    | "selectNextNote"
    | "zoomIn"
    | "zoomOut"
    | "zoomToSelection"
    | "zoomToFit"
    | "fitPitchRange"
    | "zoomPitchToPointer"
    | "centerPitchOnPointer"
    | "resetPitchView"
    | "takeLengthToContent"
    | "takeLengthFromSelection"
    | "takeLengthToPlayhead"
    | "toggleGhosts"
    | "hideUnselectedChannels"
    | "showAllChannels"
    | "eventList"
    | "shortcuts"
    | "pitchSourceEnabled"
    | "pitchSourceHighest"
    | "pitchSourceLowest"
    | "pitchSourceFromSelection"
    | "pitchSourceFromChannels"
    | "pitchSourceAllChannels"
    | "pitchSourceFillGaps"
    | "pitchSourceSettings"
    | "bakePitchSource"
    | "copyMidiToClipboard"
    | "exportMidi"
    | "exportSelectionMidi"
    | "openHostEditor"
    | "midiInfo"
    | "nudgeLeft"
    | "nudgeRight"
    | "nudgeUp"
    | "nudgeDown"
    | "nudgeOctaveUp"
    | "nudgeOctaveDown"
    | "setGrid"
    | "toggleMidiSnap"
    | "laneSetVelocity"
    | "laneSetPointValue"
    | "laneVelocityUp"
    | "laneVelocityDown"
    | "laneMuteNotes"
    | "laneSelectNotes"
    | "laneDeleteNotes"
    | "laneSelectAllNotes"
    | "laneInvertNotes"
    | "laneSelectChannelNotes"
    | "laneInsertPoint"
    | "laneDeletePoint"
    | "laneSnapPoint"
    | "laneClearController";

/**
 * 快捷键列（由调用方从键位系统实时取）。
 *
 * 【为什么定义在这里】它的键是命令词表，而词表由本文件拥有 —— 放在菜单模型里会
 * 让"命令 → 键位"这条关系跟着菜单排版一起被搬来搬去。
 */
export type MidiMenuShortcuts = Partial<Record<MidiEditCommand, string>>;

export const MIDI_COMMANDS = {
    // ── 编辑（剪贴板 / 结构 / 新建）──────────────────────────────
    cut: {
        group: "edit",
        labelKey: "midi_cut",
        actionId: "midiEditor.cut",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            void cutSelected(ctx);
        },
    },
    copy: {
        group: "edit",
        labelKey: "midi_copy",
        actionId: "midiEditor.copy",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            copySelected(ctx);
        },
    },
    /*
     * 粘贴：**一条命令，两个锚点**（I22）。
     *
     * 【为什么合并】旧实现是两条命令、两个锚点、同一个词：音符菜单的"粘贴"贴到
     * **播放头**，空白菜单的"粘贴到指针处"贴到**指针**。用户右键点在 6 秒处、
     * 播放头在 0 秒处，点"粘贴"——音符出现在 0 秒。他刚刚指着 6 秒。
     *
     * 现在锚点由**入口**决定：菜单里锚定指针，快捷键里锚定播放头。标签也跟着
     * 入口走（菜单栏写"粘贴到播放头"），因此不存在"同一个词、两个意思"。
     */
    paste: {
        group: "edit",
        labelKey: "midi_paste_here",
        actionId: "midiEditor.paste",
        surfaces: ["noteMenu", "emptyMenu"],
        /* 右键菜单锚定指针，而 Ctrl+V 锚定播放头；两处语义不同，不显示键位。 */
        shortcutSurfaces: [],
        visible: writeOnly,
        disabled: (state) => state.clipboardCount === 0,
        run: (ctx) => {
            void insertNotesAt(
                ctx,
                pasteNotesRelative(readNoteClipboardNotes(), pasteAnchorSec(ctx)),
            );
        },
    },
    duplicate: {
        group: "edit",
        labelKey: "midi_duplicate",
        actionId: "midiEditor.duplicate",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            void duplicateSelected(ctx);
        },
    },
    delete: {
        group: "edit",
        labelKey: "midi_delete",
        actionId: "midiEditor.delete",
        surfaces: ["noteMenu"],
        danger: true,
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            void deleteSelected(ctx);
        },
    },
    newNoteHere: {
        group: "edit",
        labelKey: "midi_new_note_here",
        surfaces: ["emptyMenu"],
        visible: writeOnly,
        run: (ctx) => {
            /*
             * 【为什么这里没有守卫】它曾经有一条"起点必须在编辑域内"的检查，而那个
             * 编辑域是**画布长度**（max(内容, 工程, 4 小节) + 1 小节）—— 用户从没设过
             * 它。右键点在一个"画布之外"的时刻，菜单给出的回答是「超出可编辑范围」，
             * 而那正是用户想去的地方（把内容接长）。
             */
            const { menuPointerRef } = ctx;
            const created = createNoteAt(
                ctx,
                menuPointerRef.current.sec,
                menuPointerRef.current.pitch,
            );
            void insertNotesAt(ctx, [created]);
        },
    },

    // ── 结构（分割 / 合并）──────────────────────────────────────
    split: {
        group: "structure",
        labelKey: "midi_split_at_playhead",
        actionId: "midiEditor.split",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: (state) => state.selectionCount === 0 || !state.playheadInClip,
        run: (ctx) => {
            void splitAtPlayhead(ctx);
        },
    },
    join: {
        group: "structure",
        labelKey: "midi_join_notes",
        actionId: "midiEditor.join",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        /*
         * 合并要求"至少两枚、且同音高"。菜单栏拿不到"是否混着不同音高"
         * （`MidiEditorUiState` 只有计数），因此它只判数量 —— 与旧实现一致。
         */
        disabled: (state) =>
            state.selectionCount < 2 || (state.noteCount !== null && state.selectionMixed.pitch),
        run: (ctx) => {
            void joinSelected(ctx);
        },
    },

    // ── 变换 ────────────────────────────────────────────────────
    quantize: {
        group: "transform",
        labelKey: "midi_quantize",
        actionId: "midiEditor.quantize",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("quantize"),
    },
    /*
     * 音高对齐到音阶（旧名"量化音高到音阶"）。
     *
     * 【为什么改名】"量化"在同一个菜单里已经指**时间**量化。两个不同的操作共用
     * 一个词，用户只能靠"音高"两个字猜（S-08）。
     */
    alignPitchToScale: {
        group: "transform",
        labelKey: "midi_align_pitch_to_scale",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("quantizeToScale"),
    },
    transpose: {
        group: "transform",
        labelKey: "midi_transpose",
        actionId: "midiEditor.transpose",
        surfaces: ["noteMenu"],
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("transpose"),
    },
    legato: {
        group: "transform",
        labelKey: "midi_legato",
        actionId: "midiEditor.legato",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("legato"),
    },
    humanize: {
        group: "transform",
        labelKey: "midi_humanize",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("humanize"),
    },
    reverse: {
        group: "transform",
        labelKey: "midi_reverse",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            const base = ctx.baseNotes();
            const indices = ctx.selectedIndices();
            if (indices.length === 0) return;
            const picked = indices
                .map((index) => base[index])
                .filter((note): note is MidiNote => note != null);
            if (picked.length === 0) return;
            const next = reverseNotes(base, indices, {
                startSec: Math.min(...picked.map((note) => note.startSec)),
                endSec: Math.max(...picked.map((note) => note.endSec)),
            });
            void commitNotes(ctx, next, indices);
        },
    },
    removeOverlaps: {
        group: "transform",
        labelKey: "midi_remove_overlaps",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            const base = ctx.baseNotes();
            const indices = ctx.selectedIndices();
            if (indices.length === 0) return;
            void commitNotes(ctx, removeOverlaps(base, indices), indices);
        },
    },
    timeStretch: {
        group: "transform",
        labelKey: "midi_time_stretch",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("timeStretch"),
    },
    /*
     * 和弦印章：对选中的音符叠出和弦音。
     *
     * 【它此前住在哪里】齿轮按钮的右键菜单里 —— 与"设置"无关，只是"没别处可去"。
     * 它是一次**音符变换**（读选区、写音符），因此归「变换」盒子。
     *
     * 【为什么没有选中时只禁用、不消失】"为什么点不了"比"这里什么都没有"更容易
     * 理解；而它确实是一个存在的动作，只是现在没有对象。
     */
    chordStamp: {
        group: "transform",
        labelKey: "midi_chord_stamp",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("chord"),
    },
    copySmf: {
        group: "file",
        labelKey: "midi_copy_smf",
        surfaces: ["noteMenu"],
        submenu: "file",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            void copySelectionAsSmf(ctx);
        },
    },
    pasteSmf: {
        group: "file",
        labelKey: "midi_paste_smf",
        surfaces: ["noteMenu"],
        submenu: "file",
        visible: writeOnly,
        run: (ctx) => {
            void pasteFromSmf(ctx);
        },
    },

    // ── 力度与通道 ──────────────────────────────────────────────
    velocityUp: {
        group: "value",
        labelKey: "midi_velocity_up",
        actionId: "midiEditor.velocityUp",
        surfaces: ["noteMenu"],
        submenu: "velocity",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            void changeVelocity(ctx, 10);
        },
    },
    velocityDown: {
        group: "value",
        labelKey: "midi_velocity_down",
        actionId: "midiEditor.velocityDown",
        surfaces: ["noteMenu"],
        submenu: "velocity",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            void changeVelocity(ctx, -10);
        },
    },
    velocityFixed: {
        group: "value",
        labelKey: "midi_velocity_fixed",
        surfaces: ["noteMenu"],
        submenu: "velocity",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("velocityFixed"),
    },
    /*
     * 力度缩放 / 渐变：整批操作。
     *
     * 【为什么值得有】`planVelocityRamp` 早就有渐变算术，但它只有**拖动**一个入口。
     * 用户想"把这一小节整体压到 80%"或"从 40 渐强到 110"，只能一根根拖。
     */
    /*
     * 长度工具（M-03）。
     *
     * 【为什么是两条命令而不是连奏对话框的一个模式】DAW 里这是**一键**动作：
     * "把这几枚的尾巴接到下一个"与"整段铺满"。连奏对话框仍然在（它一次能改整批
     * 并加重叠量），但最高频的两个动作不该藏在模态里。
     */
    /*
     * 播放头按网格步进（M-07 / D-44）。
     *
     * 【为什么没有菜单入口】它是**键位**动作：菜单里已经有"定位到片段头 / 尾"，
     * 再加两条"按格挪"只会把菜单撑长。注册表要求每条不进菜单的命令说明理由 ——
     * 这就是理由。
     */
    seekByGridLeft: {
        group: "view",
        labelKey: "midi_seek_by_grid",
        actionId: "midiEditor.seekByGridLeft",
        surfaces: [],
        excludedReason: "只有键位，没有菜单入口",
        run: (ctx) => seekByGridStep(ctx, -1),
    },
    seekByGridRight: {
        group: "view",
        labelKey: "midi_seek_by_grid",
        actionId: "midiEditor.seekByGridRight",
        surfaces: [],
        excludedReason: "只有键位，没有菜单入口",
        run: (ctx) => seekByGridStep(ctx, 1),
    },
    lengthToNext: {
        group: "transform",
        labelKey: "midi_length_to_next",
        surfaces: ["noteMenu"],
        submenu: "transform",
        visible: writeOnly,
        disabled: (state) => state.noteCount === 0,
        run: (ctx) => lengthToNext(ctx),
    },
    velocityScale: {
        group: "value",
        labelKey: "midi_velocity_scale",
        surfaces: ["noteMenu"],
        submenu: "velocity",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("velocityScale"),
    },
    velocityRamp: {
        group: "value",
        labelKey: "midi_velocity_ramp",
        surfaces: ["noteMenu"],
        submenu: "velocity",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => ctx.dialogs.open("velocityRamp"),
    },
    setChannel: {
        group: "value",
        labelKey: "midi_note_channel",
        surfaces: ["noteMenu"],
        submenu: "channel",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx, payload) => {
            const channel = typeof payload === "number" ? payload : Number(payload);
            if (!Number.isInteger(channel)) return;
            const indices = ctx.selectedIndices();
            if (indices.length === 0) return;
            const base = ctx.baseNotes();
            const next = base.map((note, index) =>
                indices.includes(index) ? { ...note, channel } : note,
            );
            void commitNotes(ctx, next, indices);
        },
    },

    // ── 音符属性 ────────────────────────────────────────────────
    mute: {
        group: "property",
        labelKey: "midi_mute_notes",
        actionId: "midiEditor.toggleMute",
        surfaces: ["noteMenu"],
        /*
         * 静音是**写入**（它改音符、进撤销栈）。旧实现只 `disabled`，于是只读 take
         * 上编辑族整族消失、静音项独自灰着 —— 用户读到的是"这个功能坏了"，
         * 而不是"这里不能写"（F-06 / I8）。
         */
        visible: writeOnly,
        disabled: noSelection,
        // 勾选问的是"整批都静音了吗"，不是"唯一那一枚静音了吗"（F-21）；
        // mixed 与 common 矛盾时以 mixed 为准（见 midiMenuModel 的通道勾选）。
        checked: (state) => state.common?.muted === true && !state.selectionMixed.muted,
        run: (ctx) => {
            void toggleMuteSelected(ctx);
        },
    },
    noteProperties: {
        group: "property",
        labelKey: "midi_note_properties",
        surfaces: ["noteMenu"],
        disabled: noSelection,
        run: (ctx) => ctx.openInspector(),
    },

    // ── 选择 ────────────────────────────────────────────────────
    selectAll: {
        group: "select",
        labelKey: "midi_select_all",
        actionId: "midiEditor.selectAll",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "select",
        run: (ctx) => {
            /*
             * 【为什么不算"用户显式选择"】全选是动作填充：抓住其中一个拖动
             * 应当只移动它（与 Clip 的 shouldCollapseStaleSelectionOnDrag 同判据）。
             */
            // 隐藏的通道不参与全选：判据只有一份，见 `selectableIndices`。
            ctx.applySelectionIndices(
                selectableIndices(ctx.baseNotes(), ctx.midiSettings.visibleChannels),
                false,
            );
        },
    },
    deselect: {
        group: "select",
        labelKey: "midi_deselect_all",
        actionId: "midiEditor.deselect",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "select",
        disabled: noSelection,
        run: (ctx) => ctx.applySelectionIndices([], false),
    },
    selectSamePitch: {
        group: "select",
        labelKey: "midi_select_same_pitch",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "select",
        disabled: noSelection,
        run: (ctx) => {
            const base = ctx.baseNotes();
            const indices = ctx.selectedIndices();
            if (indices.length === 0) return;
            const pitches = new Set(indices.map((index) => base[index]!.note));
            ctx.applySelectionIndices(
                scopedSelection(
                    base,
                    ctx.midiSettings.visibleChannels,
                    indicesByPitch(base, pitches),
                ),
                true,
            );
        },
    },
    selectChannel: {
        group: "select",
        labelKey: "midi_select_same_channel",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "select",
        disabled: noSelection,
        run: (ctx) => {
            const base = ctx.baseNotes();
            const indices = ctx.selectedIndices();
            if (indices.length === 0) return;
            const channels = new Set(indices.map((index) => base[index]!.channel));
            ctx.applySelectionIndices(
                scopedSelection(
                    base,
                    ctx.midiSettings.visibleChannels,
                    indicesByChannel(base, channels),
                ),
                true,
            );
        },
    },
    /*
     * 「选择相同力度 / 相同长度」是与 selectSamePitch / selectChannel 对称的两条。
     *
     * 【为什么值得有】用户最常做的一批操作是"把这一撮同样力度的高亮出来一起调"
     * 和"把同样时值的挑出来一起拉伸"。手点 20 枚音符不是选择，是体力活。
     */
    selectSameVelocity: {
        group: "select",
        labelKey: "midi_select_same_velocity",
        // 与 selectSamePitch / selectChannel 同一套表面：音符右键菜单 + 菜单栏。
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "select",
        disabled: noSelection,
        run: (ctx) => {
            const base = ctx.baseNotes();
            const indices = ctx.selectedIndices();
            if (indices.length === 0) return;
            const velocities = new Set(indices.map((index) => base[index]!.velocity));
            ctx.applySelectionIndices(
                scopedSelection(
                    base,
                    ctx.midiSettings.visibleChannels,
                    indicesByVelocity(base, velocities),
                ),
                true,
            );
        },
    },
    selectSameLength: {
        group: "select",
        labelKey: "midi_select_same_length",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "select",
        disabled: noSelection,
        run: (ctx) => {
            const base = ctx.baseNotes();
            const indices = ctx.selectedIndices();
            if (indices.length === 0) return;
            const lengths = new Set(
                indices.map((index) => {
                    const note = base[index]!;
                    return Math.max(0, note.endSec - note.startSec);
                }),
            );
            ctx.applySelectionIndices(
                scopedSelection(
                    base,
                    ctx.midiSettings.visibleChannels,
                    indicesByLength(base, lengths),
                ),
                true,
            );
        },
    },
    invertSelection: {
        group: "select",
        labelKey: "midi_invert_selection",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "select",
        disabled: (state) => state.noteCount === 0,
        run: (ctx) => {
            const base = ctx.baseNotes();
            ctx.applySelectionIndices(
                invertScopedSelection(
                    base,
                    ctx.midiSettings.visibleChannels,
                    ctx.selectedIndices(),
                ),
                true,
            );
        },
    },
    selectPreviousNote: {
        group: "select",
        labelKey: "midi_select_previous_note",
        actionId: "midiEditor.selectPreviousNote",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "select",
        disabled: (state) => state.noteCount === 0,
        run: (ctx) => selectAdjacentNote(ctx, -1),
    },
    selectNextNote: {
        group: "select",
        labelKey: "midi_select_next_note",
        actionId: "midiEditor.selectNextNote",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "select",
        disabled: (state) => state.noteCount === 0,
        run: (ctx) => selectAdjacentNote(ctx, 1),
    },

    // ── 视图 ────────────────────────────────────────────────────
    zoomIn: {
        group: "view",
        labelKey: "midi_zoom_in",
        actionId: "midiEditor.zoomIn",
        surfaces: ["emptyMenu"],
        submenu: "view",
        run: (ctx) => ctx.viewportRef.current.zoomBy(1.25),
    },
    zoomOut: {
        group: "view",
        labelKey: "midi_zoom_out",
        actionId: "midiEditor.zoomOut",
        surfaces: ["emptyMenu"],
        submenu: "view",
        run: (ctx) => ctx.viewportRef.current.zoomBy(1 / 1.25),
    },
    zoomToSelection: {
        group: "view",
        labelKey: "midi_zoom_to_selection",
        surfaces: ["emptyMenu"],
        submenu: "view",
        disabled: noSelection,
        run: (ctx) => zoomToSelection(ctx),
    },
    zoomToFit: {
        group: "view",
        labelKey: "midi_zoom_to_fit",
        actionId: "midiEditor.zoomToFit",
        surfaces: ["emptyMenu"],
        submenu: "view",
        run: (ctx) => zoomToFit(ctx),
    },
    /*
     * 适配音域：与「适配宽度」并列 —— 两者是同一组取景动作的两个轴。
     * 没有音符时停用（没有任何"音域"可以适配）。
     */
    fitPitchRange: {
        group: "view",
        labelKey: "midi_fit_pitch_range",
        actionId: "midiEditor.fitPitchRange",
        surfaces: ["emptyMenu"],
        submenu: "view",
        disabled: (state) => state.noteCount === 0,
        run: (ctx) => fitPitchRange(ctx),
    },
    /*
     * 琴键列的三条（第九个表面）。
     *
     * 【为什么它们不是 `fitPitchRange` 的别名】名字很像、语义不同：
     * `fitPitchRange` 是"把**音符表**的音域铺满视口"（它读音符）；这三条是
     * "把**指针下的那个音高**放到某个位置"（它读指针）。琴键列上没有音符表可读，
     * 用户右键一根琴键要的是"看这一带"。
     *
     * 【为什么载荷是音高】命令在派发时才知道用户指的是哪一根键（见
     * `MidiEditorKeys`）。把音高写进状态（`pointerPitch`）是为了**可见性**
     * —— 没有命中音高时三项整项消失。
     */
    zoomPitchToPointer: {
        group: "view",
        labelKey: "midi_keys_zoom_to_pitch",
        surfaces: ["keysMenu"],
        visible: (state) => state.pointerPitch != null,
        run: (ctx, payload) => {
            if (typeof payload !== "number") return;
            ctx.viewportRef.current.zoomToPitchRange(payload - 6, payload + 6);
        },
    },
    centerPitchOnPointer: {
        group: "view",
        labelKey: "midi_keys_center_pitch",
        surfaces: ["keysMenu"],
        visible: (state) => state.pointerPitch != null,
        run: (ctx, payload) => {
            if (typeof payload !== "number") return;
            ctx.viewportRef.current.centerOnPitch(payload);
        },
    },
    resetPitchView: {
        group: "view",
        labelKey: "midi_keys_reset_pitch_view",
        surfaces: ["keysMenu"],
        visible: (state) => state.pointerPitch != null,
        run: (ctx) => {
            /*
             * 复位 = 两个八度、以 C4 为中心。
             *
             * 【为什么先缩放再居中】顺序反了会得到"先居中到 C4、再缩放到两个八度"
             * —— 而缩放会改 rowHeightPx，居中就落在一个刚被改掉的视口上。
             */
            ctx.viewportRef.current.zoomToPitchRange(48, 72);
            ctx.viewportRef.current.centerOnPitch(60);
        },
    },
    /*
     * 内容长度（take 的内容长度 / 循环周期）。
     *
     * 【为什么放在「视图」而不是「变换」】它不是对音符的变换 —— 它改的是这份
     * take 自己的时间事实。放在视图组与"适配 / 取景"并列，用户在找"这段到底
     * 有多长"时会先看那里；真正的写入口是工具条字段与标尺手柄，这里只是两条
     * 常用的一键整理。
     */
    takeLengthToContent: {
        group: "view",
        labelKey: "midi_take_length_to_content",
        surfaces: ["emptyMenu"],
        submenu: "view",
        visible: writeOnly,
        disabled: (state) => state.noteCount === 0,
        run: (ctx) => takeLengthToContent(ctx),
    },
    takeLengthFromSelection: {
        group: "view",
        labelKey: "midi_take_length_from_selection",
        surfaces: ["emptyMenu"],
        submenu: "view",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => takeLengthFromSelection(ctx),
    },
    takeLengthToPlayhead: {
        group: "view",
        labelKey: "midi_take_length_to_playhead",
        surfaces: ["emptyMenu"],
        submenu: "view",
        visible: writeOnly,
        // 播放头不在片段里时没有"哪一秒"可言。
        disabled: (state) => !state.playheadInClip,
        run: (ctx) => takeLengthToPlayhead(ctx),
    },
    toggleGhosts: {
        group: "view",
        labelKey: "midi_ghost_notes",
        surfaces: ["emptyMenu"],
        submenu: "view",
        checked: (state) => state.view.ghostNotes,
        run: (ctx) => patchMidiSettings(ctx, { showGhosts: !ctx.showGhosts }),
    },
    /*
     * ── 通道可见性（M-05）─────────────────────────────────────────
     *
     * 【为什么是"隐藏其余"而不是一个 16 位矩阵】用户想说的永远是"我只想编这条
     * 贝斯"，而选区已经表达了"这条贝斯是哪几路"。矩阵是查表工具，不是动作。
     */
    hideUnselectedChannels: {
        group: "view",
        labelKey: "midi_hide_unselected_channels",
        surfaces: ["emptyMenu"],
        submenu: "view",
        disabled: (state) => state.selectionChannels.length === 0,
        run: (ctx) => hideUnselectedChannels(ctx),
    },
    showAllChannels: {
        group: "view",
        labelKey: "midi_show_all_channels",
        surfaces: ["emptyMenu"],
        submenu: "view",
        run: (ctx) => showAllChannels(ctx),
    },
    /*
     * 两个**查询类**面板工具。
     *
     * 【它们此前住在哪里】齿轮按钮的右键菜单里 —— 一个与"设置"毫无关系的位置。
     * 它们没有键位、没有命令身份，也不进任何覆盖检查。现在它们是「视图」盒子的
     * 成员：与"我要看什么"同族，而「视图」本来就住在空白右键。
     *
     * 【为什么不是工具条按钮】它们都是"偶尔看一眼"的东西（事件列表用来找画布上
     * 点不到的 3ms 音符；快捷键参考用来查一条命令）。常驻槽位会挤掉每十秒用一次
     * 的控件。
     */
    eventList: {
        group: "view",
        labelKey: "midi_event_list",
        surfaces: ["emptyMenu"],
        submenu: "view",
        run: (ctx) => ctx.dialogs.open("eventList"),
    },
    shortcuts: {
        group: "view",
        labelKey: "midi_shortcuts",
        surfaces: ["emptyMenu"],
        submenu: "view",
        separatorBefore: true,
        run: (ctx) => ctx.dialogs.open("shortcuts"),
    },
    // ── 音高来源（I20）──────────────────────────────────────────
    /*
     * 【为什么是"来源"而不是"角色"】来源是内容上的一个**可选派生**：一条 take
     * 可以既是可编辑的 MIDI，又是人声音高线的来源。因此这里的每一项都只改一条
     * 派生规则，**没有任何一项会改动音符** —— 唯一的例外是"仅以选中音符为来源"，
     * 它把其余音符静音（可见、可撤销、可编辑，见 `useSelectionAsPitchSource`）。
     */
    pitchSourceEnabled: {
        group: "pitchSource",
        labelKey: "midi_pitch_source_enabled",
        surfaces: ["noteMenu", "emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        visible: (state) => state.caps.canChangePitchSource,
        checked: (state) => state.pitchSource,
        run: (ctx) => {
            void togglePitchSource(ctx);
        },
    },
    /*
     * 【为什么压平方式是两项而不是一个下拉】它是二选一，而且用户改它的原因永远是
     * "这条线上现在挑错了音"。两项平铺 = 一次点击；下拉 = 两次。
     */
    pitchSourceHighest: {
        group: "pitchSource",
        labelKey: "midi_pitch_source_highest",
        surfaces: ["noteMenu", "emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        separatorBefore: true,
        visible: (state) => state.caps.canChangePitchSource,
        // 没有 disabled：来源关着时点它 = 以"取最高音"打开来源（一次点击、一个撤销步）。
        checked: (state) => state.pitchSourceOptions?.flatten === "highest",
        run: (ctx) => {
            void setPitchSourceFlatten(ctx, "highest");
        },
    },
    pitchSourceLowest: {
        group: "pitchSource",
        labelKey: "midi_pitch_source_lowest",
        surfaces: ["noteMenu", "emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        visible: (state) => state.caps.canChangePitchSource,
        // 同上：没有 disabled。
        checked: (state) => state.pitchSourceOptions?.flatten === "lowest",
        run: (ctx) => {
            void setPitchSourceFlatten(ctx, "lowest");
        },
    },
    /*
     * 【三条"以谁为来源"】它们各自回答一个不同的问题：整条 take、选中的通道、
     * 选中的音符。三条都**不建任何东西** —— 旧实现的"提取"会建片段 + 建轨道，
     * 于是改源音符不会更新参考线（两份数据）。
     */
    pitchSourceFromSelection: {
        group: "pitchSource",
        labelKey: "midi_pitch_source_from_selection",
        surfaces: ["noteMenu", "emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        separatorBefore: true,
        /*
         * 它**改动音符**（把其余音符静音），而插件形态下音符的权威在宿主 ——
         * 那条写入路径没有接。I8：能力不可用 ⇒ 整项消失，不再"点下去只写半套"。
         */
        visible: (state) => state.caps.canChangePitchSource && state.caps.canMuteOthers,
        disabled: noSelection,
        run: (ctx) => {
            void setPitchSourceFromSelection(ctx);
        },
    },
    pitchSourceFromChannels: {
        group: "pitchSource",
        labelKey: "midi_pitch_source_from_channels",
        surfaces: ["noteMenu", "emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        visible: (state) => state.caps.canChangePitchSource,
        disabled: (state) => state.selectionChannels.length === 0,
        run: (ctx) => {
            void setPitchSourceFromChannels(ctx);
        },
    },
    pitchSourceAllChannels: {
        group: "pitchSource",
        labelKey: "midi_pitch_source_all_channels",
        surfaces: ["noteMenu", "emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        visible: (state) => state.caps.canChangePitchSource,
        disabled: (state) => !state.pitchSource,
        run: (ctx) => {
            void setPitchSourceAllChannels(ctx);
        },
    },
    pitchSourceFillGaps: {
        group: "pitchSource",
        labelKey: "midi_pitch_source_fill_gaps",
        surfaces: ["noteMenu", "emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        separatorBefore: true,
        visible: (state) => state.caps.canChangePitchSource,
        disabled: (state) => !state.pitchSource,
        checked: (state) => state.pitchSourceOptions?.fillGaps === true,
        run: (ctx) => {
            void togglePitchSourceFillGaps(ctx);
        },
    },
    pitchSourceSettings: {
        group: "pitchSource",
        labelKey: "midi_pitch_source_settings",
        surfaces: ["noteMenu", "emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        separatorBefore: true,
        visible: (state) => state.caps.canChangePitchSource,
        /*
         * 规则只在"是来源"时有意义；不是来源时灰着，但**不隐藏** ——
         * 用户需要知道"打开来源之后就能设"。
         */
        disabled: (state) => !state.pitchSource,
        run: (ctx) => ctx.dialogs.open("pitchSource"),
    },
    bakePitchSource: {
        group: "pitchSource",
        labelKey: "midi_pitch_source_bake",
        surfaces: ["noteMenu", "emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        visible: (state) => state.caps.canBakePitchSource,
        disabled: (state) => !state.pitchSource,
        run: (ctx) => ctx.dialogs.open("pitchSourceBake"),
    },
    copyMidiToClipboard: {
        group: "clip",
        labelKey: "ctx_copy_midi",
        surfaces: ["emptyMenu"],
        submenu: "clip",
        visible: (state) => state.caps.canCopyMidi,
        run: (ctx) => {
            void copyMidiToClipboard(ctx);
        },
    },
    exportMidi: {
        group: "clip",
        labelKey: "midi_export",
        surfaces: ["emptyMenu"],
        submenu: "clip",
        visible: (state) => state.caps.canExportMidi,
        run: (ctx) => {
            void exportMidi(ctx);
        },
    },
    /*
     * 导入 MIDI 文件：**片段级**动作，与复制 / 导出 / 片段信息同一个盒子。
     *
     * 【为什么不在音符菜单里】它不是"对这几枚音符做什么"，而是"往这条片段里装一份
     * 内容"。放在音符菜单的 `file` 盒子里时，它最终只被"不足 4 项就平铺"的规则推进
     * 了「更多 ▸」—— 一条与选区无关的命令藏在一个关于选区的菜单里。
     *
     * 【它顺便让「片段」盒子**永远成立**】片段盒子有一个成员依赖能力位
     * （`openHostEditor` 只在插件形态下可用）。没有它时盒子只剩三项，门槛（4）会
     * 把整个盒子平铺掉 —— 空白菜单于是变成 8 项，与设计形状不一致。加上这一条之后
     * 盒子最少也是四项，**形状与能力位无关**。
     */
    importMidiFile: {
        group: "clip",
        labelKey: "midi_import_file",
        surfaces: ["emptyMenu"],
        submenu: "clip",
        visible: writeOnly,
        run: (ctx) => {
            void importMidiFile(ctx);
        },
    },
    exportSelectionMidi: {
        group: "file",
        labelKey: "midi_export_selection",
        surfaces: ["noteMenu"],
        submenu: "file",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            void exportSelectionMidi(ctx);
        },
    },
    openHostEditor: {
        group: "clip",
        labelKey: "midi_open_host_editor",
        actionId: "midiEditor.openHostEditor",
        surfaces: ["emptyMenu"],
        submenu: "clip",
        visible: (state) => state.caps.canOpenHostEditor,
        run: (ctx) => {
            void openHostEditor(ctx);
        },
    },

    /*
     * 片段信息：**片段级**动作，与复制 / 导出 / 宿主编辑器同族（见 `MidiCommandGroup`）。
     *
     * 【它此前为什么从不出现在菜单里】它的组是 `"info"`、没有 `submenu`，而
     * `MENU_LAYOUT.empty` 既没有 `info` 组的命令槽、也没有同名盒子 —— 于是这条
     * 命令"声明了表面、却永远摆不出来"。归到 `clip` 盒子里之后它与其他三条
     * 一起出现，也一起消失（能力位关掉时）。
     */
    midiInfo: {
        group: "clip",
        labelKey: "midi_info",
        surfaces: ["emptyMenu"],
        submenu: "clip",
        visible: (state) => state.caps.canShowInfo,
        run: (ctx) => ctx.dialogs.open("info"),
    },

    // ── 微移（只有键位，没有菜单）───────────────────────────────
    nudgeLeft: {
        group: "value",
        labelKey: "kb_midi_editor_nudge_left",
        actionId: "midiEditor.nudgeLeft",
        surfaces: [],
        excludedReason: "方向键专用：菜单里六条微移会把右键菜单撑长两倍",
        run: (ctx) => {
            /*
             * 方向键：**有选区 = 微移音符，无选区 = 滚动视图**。
             *
             * 全局 window keydown 捕获先命中 midiEditor.nudge* 并 stopPropagation，
             * 滚动容器的 onKeyDown 永远收不到方向键 —— "无选区时滚动"必须由命令自己完成。
             */
            if (ctx.selectionRef.current.size === 0) {
                ctx.viewportRef.current.scrollBy(-MIDI_ARROW_SCROLL_PX, 0);
                return;
            }
            void nudgeSelected(ctx, -nudgeStepSec(ctx), 0);
        },
    },
    nudgeRight: {
        group: "value",
        labelKey: "kb_midi_editor_nudge_right",
        actionId: "midiEditor.nudgeRight",
        surfaces: [],
        excludedReason: "同上",
        run: (ctx) => {
            if (ctx.selectionRef.current.size === 0) {
                ctx.viewportRef.current.scrollBy(MIDI_ARROW_SCROLL_PX, 0);
                return;
            }
            void nudgeSelected(ctx, nudgeStepSec(ctx), 0);
        },
    },
    nudgeUp: {
        group: "value",
        labelKey: "kb_midi_editor_nudge_up",
        actionId: "midiEditor.nudgeUp",
        surfaces: [],
        excludedReason: "同上",
        run: (ctx) => {
            if (ctx.selectionRef.current.size === 0) {
                ctx.viewportRef.current.scrollBy(0, -MIDI_ARROW_SCROLL_PX);
                return;
            }
            void nudgeSelected(ctx, 0, 1);
        },
    },
    nudgeDown: {
        group: "value",
        labelKey: "kb_midi_editor_nudge_down",
        actionId: "midiEditor.nudgeDown",
        surfaces: [],
        excludedReason: "同上",
        run: (ctx) => {
            if (ctx.selectionRef.current.size === 0) {
                ctx.viewportRef.current.scrollBy(0, MIDI_ARROW_SCROLL_PX);
                return;
            }
            void nudgeSelected(ctx, 0, -1);
        },
    },
    nudgeOctaveUp: {
        group: "value",
        labelKey: "kb_midi_editor_nudge_octave_up",
        actionId: "midiEditor.nudgeOctaveUp",
        surfaces: [],
        excludedReason: "同上（八度是 ±12，不受音阶影响）",
        run: (ctx) => {
            if (ctx.selectionRef.current.size === 0) return;
            void nudgeSelected(ctx, 0, 12);
        },
    },
    nudgeOctaveDown: {
        group: "value",
        labelKey: "kb_midi_editor_nudge_octave_down",
        actionId: "midiEditor.nudgeOctaveDown",
        surfaces: [],
        excludedReason: "同上",
        run: (ctx) => {
            if (ctx.selectionRef.current.size === 0) return;
            void nudgeSelected(ctx, 0, -12);
        },
    },

    // ── 工具条（常驻控件，不进任何菜单）─────────────────────────
    setGrid: {
        group: "toolbar",
        labelKey: "midi_toolbar_grid",
        surfaces: ["toolbarOverflow"],
        run: (ctx, payload) => {
            // 【写本地设置，不写全局 session.grid】改 MIDI 网格不该改时间轴网格。
            if (typeof payload === "string") {
                patchMidiSettings(ctx, { grid: payload as GridSize });
            }
        },
    },
    toggleMidiSnap: {
        group: "toolbar",
        labelKey: "midi_snap",
        surfaces: ["toolbarOverflow"],
        checked: (state) => state.midiSnapEnabled,
        run: (ctx) => patchMidiSettings(ctx, { snapEnabled: !ctx.snapEnabled }),
    },
    /*
     * 【这里为什么没有试听开关 / 试听设置】它们曾经各是一条命令，声明
     * `surfaces: ["toolbarOverflow"]` —— 但工具条从来只调 `patchPreview`
     * 与 `openDialog("preview")`。注册表里那两条的 `run` 是 **IPC 往返**
     * （`paramsApi.setMidiPreview(...).then(refreshTake)`），与工具条的乐观写
     * 语义不同：一个是"先改屏幕再发请求"，一个是"发完请求再重读"。
     *
     * 同一个开关两份实现，其中一份永远不跑。删掉的是**注册表里那份**，因为工具条
     * 那一份才是用户看得见的行为（乐观写 = 按下去立刻变色）。
     */

    // ── 控制器行（右键菜单）────────────────────────────────────
    /*
     * 控制器行的**四个表面**（F-03）。
     *
     * 【为什么不再是 `laneMenu` 一个表面】四个落点（力度柱 / 力度行空白 /
     * 控制器点 / 控制器行空白）能做的事本来就不同：力度行没有"插入点"这个概念
     * （力度属于音符，不能凭空存在），而控制器行空白没有"删除这个点"。
     * 拆成四个表面之后，条目仍然只有注册表一份，但每个落点只列出它真的能做的事。
     *
     * 【为什么顺序就是语义】组内按本文件声明顺序铺开；`separatorBefore` 决定分段，
     * 因此同一份声明在四个表面上得到四段不同长度、但**同构**的菜单。
     */
    laneSetVelocity: {
        group: "lane",
        labelKey: "midi_lane_set_velocity",
        surfaces: ["laneVelocityBar", "laneVelocityEmpty"],
        submenu: "velocityValue",
        /*
         * 力度柱命中时改这几根柱；空白处右键时改**选中**的音符 —— 否则"设为力度"
         * 在空白处是一条点了没反应的空命令。
         */
        disabled: (state) => state.selectionCount === 0 && state.laneValue == null,
        excludedReason: "需要命中的力度柱：输入是指针位置，菜单栏没有",
        run: (ctx, payload) => laneSetVelocity(ctx, payload),
    },
    laneVelocityUp: {
        group: "lane",
        labelKey: "midi_lane_velocity_up",
        surfaces: ["laneVelocityBar"],
        excludedReason: "同上",
        run: (ctx) => {
            void changeVelocity(ctx, 10, laneMenuBarIndices(ctx));
        },
    },
    laneVelocityDown: {
        group: "lane",
        labelKey: "midi_lane_velocity_down",
        surfaces: ["laneVelocityBar"],
        excludedReason: "同上",
        run: (ctx) => {
            void changeVelocity(ctx, -10, laneMenuBarIndices(ctx));
        },
    },
    laneMuteNotes: {
        group: "lane",
        labelKey: "midi_lane_mute",
        surfaces: ["laneVelocityBar"],
        separatorBefore: true,
        disabled: (state) => state.laneValue == null,
        excludedReason: "同上",
        run: (ctx) => laneMuteNotes(ctx),
    },
    laneSelectNotes: {
        group: "lane",
        labelKey: "midi_lane_select_notes",
        surfaces: ["laneVelocityBar"],
        separatorBefore: true,
        excludedReason: "同上",
        run: (ctx) => laneSelectNotes(ctx),
    },
    laneDeleteNotes: {
        group: "lane",
        labelKey: "midi_lane_delete_notes",
        surfaces: ["laneVelocityBar", "laneVelocityEmpty"],
        danger: true,
        disabled: (state) => state.selectionCount === 0 && state.laneValue == null,
        excludedReason: "同上",
        run: (ctx) => laneDeleteNotes(ctx),
    },
    laneSelectAllNotes: {
        group: "lane",
        labelKey: "midi_lane_select_all",
        /*
         * 【只在力度行】"选择音符"是**音符**命令。控制器行的空白处右键，用户要的是
         * "在这里插一个点 / 清空这条曲线"，而不是"把画布上所有音符都选上" ——
         * 那条命令与控制器毫无关系，它出现在这里纯粹是复制粘贴的后果。
         */
        surfaces: ["laneVelocityEmpty"],
        separatorBefore: true,
        excludedReason: "控制器行的批量选择，入口在控制器行右键菜单",
        run: (ctx) => laneSelectAllNotes(ctx),
    },
    laneInvertNotes: {
        group: "lane",
        labelKey: "midi_lane_invert",
        surfaces: ["laneVelocityEmpty"],
        excludedReason: "同上",
        run: (ctx) => laneInvertNotes(ctx),
    },
    laneSelectChannelNotes: {
        group: "lane",
        labelKey: "midi_lane_select_channel",
        // 同样是**音符**命令：它选的是"这条行过滤的那个通道上的音符"，
        // 因此属于有通道过滤的力度行，不属于控制器行。
        surfaces: ["laneVelocityEmpty"],
        excludedReason: "同上",
        run: (ctx) => laneSelectChannelNotes(ctx),
    },
    laneInsertPoint: {
        group: "lane",
        labelKey: "midi_lane_insert_point",
        surfaces: ["laneExprEmpty"],
        excludedReason: "需要指针时间与值（控制器行空白右键）",
        run: (ctx) => laneInsertPoint(ctx),
    },
    laneSetPointValue: {
        group: "lane",
        labelKey: "midi_lane_set_point_value",
        surfaces: ["laneExprPoint"],
        submenu: "controllerValue",
        excludedReason: "需要命中的控制器点（控制器行右键菜单）",
        run: (ctx, payload) => laneSetPointValue(ctx, payload),
    },
    laneDeletePoint: {
        group: "lane",
        labelKey: "midi_lane_delete_point",
        surfaces: ["laneExprPoint"],
        danger: true,
        excludedReason: "同上",
        run: (ctx) => laneDeletePoint(ctx),
    },
    laneSnapPoint: {
        group: "lane",
        labelKey: "midi_lane_snap_point",
        surfaces: ["laneExprPoint"],
        separatorBefore: true,
        /*
         * 【关闭吸附时这条命令不可用】它调的是 `snapExpressionTime`，而那个函数
         * 在 `snapEnabled === false` 时**原样返回**。菜单项看起来可用、点下去
         * 什么都不发生 —— 一个"存在但永远是空操作"的入口比没有更糟。
         */
        disabled: (state) => !state.midiSnapEnabled,
        excludedReason: "同上",
        run: (ctx) => laneSnapPoint(ctx),
    },
    laneClearController: {
        group: "lane",
        labelKey: "midi_lane_clear_controller",
        surfaces: ["laneExprPoint", "laneExprEmpty"],
        danger: true,
        separatorBefore: true,
        excludedReason: "作用于当前 lane 的整条曲线，入口在控制器行右键菜单",
        run: (ctx) => laneClearController(ctx),
    },
} as const satisfies Record<MidiEditCommand, MidiCommandSpec>;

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
 * 一条命令在某个表面上的**标签键**（按表面覆盖的那一条只有 `paste`）。
 *
 * 【为什么是一个函数而不是三处各写一遍】"取默认值还是取覆盖值"是一个判据；
 * 三个渲染目标各写一次，就会出现"菜单栏说粘贴到播放头、快捷键帮助说粘贴到指针"。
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
