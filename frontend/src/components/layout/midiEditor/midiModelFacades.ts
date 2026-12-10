/**
 * 面板模型的**六个有类型的子门面**。
 *
 * # 为什么要有这一层
 *
 * `useMidiEditorModel` 返回过一百多个字段的**单一对象**：工具条、卷帘、琴键、
 * 控制器行、检查器右轨全部拿同一份。后果不是"类型不好看"，而是**边界不存在** ——
 * 任何一个组件都能顺手读一个不属于它的字段，于是"这个值为什么是旧的"永远查不出来。
 *
 * 现在每个组件只拿自己那一扇窗：
 *
 * | 门面 | 谁读 | 装什么 |
 * |---|---|---|
 * | shell | 面板根节点 / 状态片 / 菜单 | 外壳状态、菜单、命令入口、对话框装配 |
 * | toolbar | `MidiEditorToolbar` / `MidiSettingsMenu` | 工具条控件 |
 * | roll | `MidiEditorArea` / `MidiEditorNotesCanvas` / `MidiNoteInspectorRail` | 卷帘、命中、读数、检查器 |
 * | lanes | `MidiLaneStack`（行栈） | 力度柱与控制器点 |
 * | dialogs | `MidiDialogHost` | 对话框联合 |
 * | readout | 读数气泡 | 共享读数原语 |
 *
 * # 为什么是"同一个对象的受限视图"而不是六个新对象
 *
 * 门面**不复制字段**：`shell === toolbar === roll === lanes`（同一个活对象），
 * 只是静态类型不同。复制会立刻制造第二个真值源 —— 而"两个真值源不同步"正是本轮
 * 要消灭的那类缺陷。类型上的窄窗口才是纪律，运行期的身份不重要。
 *
 * # 为什么没有 keys 门面
 *
 * `MidiEditorKeys` 从来不吃模型：它拿的是十三个**显式 props**（视口、订阅、试听、
 * 读数、文案）。给它加一个门面只是把 props 换成另一个袋子，不增加任何边界。
 * 方案里列的 keys 门面在实现时因此不成立 —— 这一条写在这里，而不是留一个空壳。
 *
 * # 字段只能属于门面
 *
 * `MIDI_FACADE_FIELDS` 是**唯一**的字段归属表：模型返回的每一个字段都必须在
 * 某一张表里出现（`AssertNoOrphanField` 在编译期强制）。新增字段忘了登记会编译
 * 失败，而不是悄悄变成"谁都读得到的全局变量"。
 */
import type { MidiEditorModelFlat } from "./useMidiEditorModel";
import type { MidiDialogsApi } from "./midiDialogs";
import type { MidiReadoutApi } from "./useMidiReadout";

/**
 * 每个门面的字段名。
 *
 * 顺序即"这块组件真正需要的顺序"，方便对照组件里的解构。
 */
export const MIDI_FACADE_FIELDS = {
    /** 面板根节点：外壳状态 + 菜单 + 命令入口 + 对话框装配。 */
    shell: [
        "clip",
        "itemTarget",
        "takeId",
        "snapshot",
        "isMidiTarget",
        "phase",
        "loading",
        "busy",
        "showError",
        "canWrite",
        "takeReadonly",
        "releaseVelocityRoundTrip",
        "caps",
        "isActive",
        "playheadInClip",
        "readPlayheadInClip",
        "readPlayheadSourceSec",
        "readPlayheadPlacement",
        "noteCount",
        "selectedCount",
        "selectedNotes",
        "notes",
        "midiSettings",
        "patchMidiSettings",
        "noteClipboard",
        "menu",
        "setMenu",
        "menuEntries",
        // 命令带与右键菜单共用同一份情境状态（I303）。
        "commandState",
        "laneMenu",
        "setLaneMenu",
        "laneMenuEntries",
        "closeLaneMenu",
        "runCommand",
        // 手写菜单（源 / 行栈 / 通道 / 设置）只摆命令：它们走同一个入口（I309）。
        "runMenuCommand",
        "openDialog",
        "dialogs",
        "readout",
        "commitNotes",
        "commitOps",
        "insertNotesAt",
        "pasteAnchorSec",
        "applyPreview",
        "setPitchSourceOptions",
        "setVelocityFixed",
        "stretchSelection",
        "copyMidiToClipboard",
        "copySelectionAsSmf",
        "pasteFromSmf",
        "zoomToFit",
        "zoomToSelection",
        "quantizeNotesLocal",
        "transposeNotesLocal",
        "legatoNotesLocal",
        "scaleHighlightMode",
        "toggleScaleHighlight",
        "primaryTimeUnit",
        "timeContext",
        "gridSize",
        "stepSecFor",
        "musicalGrid",
        "consumption",
        "shortcutLabels",
        "selectNoteIndex",
        "readoutPosition",
        "readoutDuration",
        "scaleSegments",
        "scaleBands",
        "pitchBake",
        "selectionChannels",
        "preview",
        "isDark",
        "isPlaying",
        "locateClipStart",
        "t",
        "tVars",
    ],
    /** 工具条 + 右簇读数 + 设置菜单。 */
    toolbar: [
        "grid",
        // 音高来源按钮的右键菜单（同一个盒子，见 `midiSubmenuEntries`）。
        "pitchSourceMenuEntries",
        // 设置菜单要读"Swing 现在开着吗"（就地开关的勾选态）。
        "midiSettings",
        "followArrangeGrid",
        "snapEnabled",
        "snapModifierKeybinding",
        "preview",
        "patchPreview",
        "laneSpecs",
        "laneVisible",
        "setLaneVisible",
        "addLane",
        "removeLane",
        "setLaneSource",
        "setLaneChannel",
        "setLaneHeight",
        "expressionRoundTrip",
        "laneReadonlyFor",
        "laneReadonlyReasonFor",
        "toggleChannelFilter",
        "canImportMidiAsClip",
        "isPlaying",
        "locateClipStart",
        "runCommand",
        // 工具条上四个常驻控件的菜单（源 / 行栈 / 通道 / 设置）都是手写菜单。
        "runMenuCommand",
        "openDialog",
        "readoutPosition",
        "readoutDuration",
        // 内容长度字段的读数（带单位，见 takeLengthField）。
        "readoutTakeLength",
        // 字段用秒输入；工程主单位不是秒时再给一行"主单位读数"（见 MidiTakeLengthControl）。
        "primaryTimeUnit",
        "noteClipboard",
        "takeDiff",
        "selectedNotes",
        "patchMidiSettings",
        // 内容长度：工具条字段要读它、要写它（唯一写路径见 commitTakeLength）。
        "takeLengthSec",
        "commitTakeLength",
        // 内容长度编辑器：字段与「⋯」的「编辑…」打开的是**同一个**对话框（openWith）。
        "selectedCount",
        "noteCount",
        // 内容末端要含控制器事件（见 takeLength.contentEndSec）。
        "expressionEvents",
        "t",
        "tVars",
    ],
    /** 卷帘 + 琴键数据 + 检查器右轨。 */
    roll: [
        "viewportApi",
        "readViewport",
        "subscribePaint",
        "readDisplayNotes",
        "readSelected",
        "readHoverIndex",
        "readSelectionPreview",
        "canvasLengthSec",
        // 标尺上的内容长度手柄：读内容长度、写内容长度（同一个唯一写路径）。
        "takeLengthSec",
        "commitTakeLength",
        // 标尺手柄画的线读它（三层显示值的唯一来源，见 takeLengthDisplay）。
        "takeLengthDisplayRef",
        // 标尺手柄的右键菜单只摆命令（内容长度的三条落点，I309）。
        "runMenuCommand",
        // 「片段」页的时长格式化读它（与工具条、标尺同一套单位）。
        "primaryTimeUnit",
        "marqueeRef",
        "snapGuideRef",
        "readout",
        "readoutPosition",
        "readoutDuration",
        "colors",
        "isDark",
        "fontFamily",
        "grid",
        "gridSize",
        "stepSecFor",
        "musicalGrid",
        "scaleSegments",
        "scaleBands",
        "snapEnabled",
        "midiSettings",
        "timeContext",
        "editorTempoMap",
        "ghostNotes",
        "pitchSourceNotes",
        "readPitchSource",
        "readPlayheadSourceSec",
        "readPlayheadPlacement",
        // 内容长度手柄的"收口到内容"要含控制器事件。
        "expressionEvents",
        "onCanvasPointerDown",
        "onCanvasPointerMove",
        "onCanvasPointerLeave",
        "onCanvasDoubleClick",
        "onCanvasContextMenu",
        "onRulerPointerDown",
        "seekClipEdge",
        "itemTarget",
        "consumption",
        "quantizePreview",
        "takeDiff",
        "scalePitchClassesAt",
        "selectedNotes",
        "selection",
        "notes",
        "selectedCount",
        "commitOps",
        "commitNotes",
        "isNoSnapEvent",
        "isTransportSeekEvent",
        "isFineAdjustEvent",
        "loading",
        "preview",
        "audition",
        "inspectorOpen",
        "setInspectorOpen",
        // 右轨的四个页签（「片段」页要有片段长度与快照，「来源」页要能改规则）。
        "inspectorTab",
        "setInspectorTab",
        // 「来源」页与来源对话框共用同一份规则与同一个写入口。
        "setPitchSourceOptions",
        "pitchSourceNotes",
        "runMenuCommand",
        // 通道矩阵要画通道色（与卷帘同一份主题）。
        "isDark",
        "snapshot",
        "clip",
        // 事件列表点一行：选中它 + 把视口滚过去（I304 才有的价值）。
        "selectNoteIndex",
        "centerOnNote",
        "releaseVelocityRoundTrip",
        // 琴键列右键菜单（第九个表面，成员来自注册表）。
        "midiKeysMenu",
        "t",
        "tVars",
    ],
    /** 控制器行栈：力度柱与控制器点。 */
    lanes: [
        "laneSpecs",
        "laneVisible",
        "laneReadonlyFor",
        "laneReadonlyReasonFor",
        "expressionEditChannelFor",
        "expressionRoundTrip",
        "expressionEvents",
        "readExpressionEvents",
        // 点选 / 悬停：画布读它们画环，键盘读选中项做编辑。
        "readSelectedPointIndex",
        "readHoverPointIndex",
        "readDisplayNotes",
        "readSelected",
        "readViewport",
        "subscribePaint",
        "colors",
        // 值轴刻度画在轴列画布里，字体必须与卷帘同一份（见 laneAxis）。
        "fontFamily",
        "isDark",
        "viewportApi",
        "onLanePointerDown",
        "onLanePointerMove",
        "onLanePointerLeave",
        "onLaneDoubleClick",
        "onLaneContextMenu",
        // 控制器行的键盘路径（Delete / 方向键 / Home / End / Enter / Esc）。
        "onLaneKeyDown",
        // 行头部的菜单只摆命令（改源 / 改通道 / 删除都走注册表，I309）。
        "runMenuCommand",
        "setLaneSource",
        "setLaneChannel",
        "setLaneHeight",
        "addLane",
        "removeLane",
        "setLaneVisible",
        "t",
        "tVars",
    ],
} as const satisfies Record<string, readonly (keyof MidiEditorModelFlat)[]>;

export type MidiShellModel = Pick<MidiEditorModelFlat, (typeof MIDI_FACADE_FIELDS.shell)[number]>;
export type MidiToolbarModel = Pick<
    MidiEditorModelFlat,
    (typeof MIDI_FACADE_FIELDS.toolbar)[number]
>;
export type MidiRollModel = Pick<MidiEditorModelFlat, (typeof MIDI_FACADE_FIELDS.roll)[number]>;
export type MidiLanesModel = Pick<MidiEditorModelFlat, (typeof MIDI_FACADE_FIELDS.lanes)[number]>;

/** 面板模型暴露给组件的全部窗口。 */
export interface MidiEditorFacades {
    readonly shell: MidiShellModel;
    readonly toolbar: MidiToolbarModel;
    readonly roll: MidiRollModel;
    readonly lanes: MidiLanesModel;
    readonly dialogs: MidiDialogsApi;
    readonly readout: MidiReadoutApi;
}

/**
 * 编译期断言：模型返回的字段**不得**落在所有门面之外。
 *
 * 【为什么用类型而不是运行时测试】"有没有登记"是一个静态事实。写成类型之后，
 * 删掉一个门面字段会立刻让这个别名变成 `never` 以外的值 —— 编译失败，
 * 而不是等到某个门禁测试跑起来才发现。
 */
type ClaimedField = (typeof MIDI_FACADE_FIELDS)[keyof typeof MIDI_FACADE_FIELDS][number];
type OrphanField = Exclude<keyof MidiEditorModelFlat, ClaimedField>;
export type AssertNoOrphanField = OrphanField extends never ? true : OrphanField;
const _noOrphanField: AssertNoOrphanField = true;
void _noOrphanField;
