/**
 * 面板的**对话框联合**：同一时刻至多一个，且每一层都能被 Esc 单独关掉。
 *
 * # 它取代了什么
 *
 * 旧实现是 11 个布尔（`MidiEditorDialogs`）+ 14 个 `useState`（每张草稿一个）。
 * 头注里写着"一次只开一个"，但没有任何代码执行这条规则 —— `setDialogs` 是裸
 * setState，11 个 `AppDialog` 全部常挂，于是"打开设置再打开试听"会叠两层。
 * 而且每个新对话框都要改三处（布尔表、草稿 state、面板里的挂载点）。
 *
 * # 为什么草稿住在联合里
 *
 * "取消不丢参数"是既有语义：用户调了三次量化参数、取消、再打开，看到的是上次的值。
 * 把草稿放进联合的载荷，再配一张按 kind 记忆的表（`useMidiDialogs` 里的
 * `memoryRef`），这条语义不需要 14 个 state 也能成立 —— 而"两个对话框同时存在"
 * 从类型上就不可能。
 *
 * # 为什么不是 `ReactNode` 载荷
 *
 * 联合必须是**纯数据**：它能被单测断言、能被日志打印、不会因为持有旧闭包而让
 * 组件树无法回收。渲染映射在 `MidiDialogHost` 里，一个 `switch` 到底。
 */

import type { GridSize } from "../../../features/session/sessionTypes";
import type { MidiVelocityCurve } from "./midiVelocityRamp";
import type { ChordPresetId } from "../../../features/midiEditor/chordStamp";
import {
    DEFAULT_MIDI_PITCH_SOURCE,
    type MidiPitchSourceOptions,
} from "../../../features/midiEditor/pitchSource";

/**
 * 「音符属性」的七枚字段。
 *
 * 【为什么是一份草稿而不是七个 useState】七枚字段必须在**同一次提交**里落盘：
 * 一次提交 = 一次写入 = 一个撤销步（D3）。逐字段即时提交是检查器那条路的语义，
 * 它把"改一个和弦的音高与力度"拆成两步撤销，用户按一次 Ctrl+Z 只退一半。
 */
export interface MidiNotePropertiesDraft {
    readonly note: number;
    readonly startSec: number;
    readonly endSec: number;
    readonly velocity: number;
    readonly releaseVelocity: number;
    readonly channel: number;
    readonly muted: boolean;
}

/** 量化**动哪一条边**（只对网格量化有意义）。 */
export type MidiQuantizeEdge = "start" | "end" | "both";

/**
 * 量化**量化的是什么**。
 *
 * 【为什么是一个字段而不是两个 kind】网格量化改**位置**、音阶量化改**音高**，两者
 * 共享"强度"这一个参数、共享同一条撤销步、共享同一份记忆。分成两个 kind 时，
 * 用户在两者之间切一次就要重调一遍强度 —— 而它们问的是同一件事："改多少"。
 */
export type MidiQuantizeKind = "grid" | "scale";

/**
 * 力度编辑的三种方式。
 *
 * 【为什么合成一支】赋值 / 缩放 / 渐变是同一个量（力度）的三种写法，参数表也互相
 * 包含（单值 / 百分比 / 起止值）。三个对话框意味着三份校验、三份记忆、三次
 * "为什么这里没有曲率"。合成之后**切换方式不丢参数**：调好的起止值还在。
 */
export type MidiVelocityMode = "set" | "scale" | "ramp";

/**
 * 设置对话框的**节**。
 *
 * 【为什么是一个可寻址的枚举而不是"一个对话框"}用户从工具条的扬声器右键进来时，
 * 他要的是"试听"那一节，而不是"从头往下滚"。节名是**跳转目标**，所以它必须
 * 是数据（进联合载荷），而不是组件内部的一个 useState。
 */
export type MidiSettingsSection = "notes" | "grid" | "display" | "channels" | "sound";

/** 连奏的三种收尾方式。 */
export type MidiLegatoMode = "next" | "overlap" | "fixed";

/** 时间伸缩的锚点（与 `midiTimeStretch` 同一份联合）。 */
export type MidiTimeStretchAnchorKind = "start" | "end" | "center";

export type MidiDialog =
    | { readonly kind: "none" }
    | { readonly kind: "newClip" }
    | { readonly kind: "settings"; readonly section?: MidiSettingsSection }
    /**
     * 「恢复默认设置」的确认。
     *
     * 【为什么它必须进联合】它此前内联在齿轮右键菜单里（~B~AppConfirmDialog~B~），
     * 绕过了唯一挂载点 —— Esc 关不掉它、却会清空选区。
     */
    | { readonly kind: "resetSettings" }
    | {
          readonly kind: "quantize";
          /** 量化到什么：`grid` 改位置，`scale` 改音高。 */
          readonly target: MidiQuantizeKind;
          /** `grid` 时量哪一条边（`scale` 时无意义，但仍然保留 —— 切回去不丢值）。 */
          readonly edge: MidiQuantizeEdge;
          readonly strength: number;
          /** `scale` 时 true = 总是吸到音阶；false = 只在 ±1 半音内才动。 */
          readonly always: boolean;
      }
    | { readonly kind: "transpose"; readonly semitones: number }
    | {
          readonly kind: "legato";
          readonly mode: MidiLegatoMode;
          /** 重叠量：**物理秒**（I32：物理参数用秒，毫秒只作为辅助读数）。 */
          readonly overlapSec: number;
          /** 固定长度：**音乐时值**（不是秒，见 `features/midiEditor/unitSpec`）。 */
          readonly fixedSize: GridSize;
      }
    | {
          readonly kind: "humanize";
          readonly velocityRange: number;
          /** 时间抖动半径：**网格步长的百分比**（不是毫秒）。 */
          readonly timingPercent: number;
      }
    /**
     * 力度编辑：赋值 / 缩放 / 渐变。
     *
     * 载荷里**保留三种方式的全部字段**（`value` / `percent` / `from` / `to` / `curve`），
     * 于是切换方式不丢参数 —— 而"只存当前方式的字段"要靠在切换时做一次形状迁移，
     * 那正是记忆表最容易出错的地方。
     */
    | {
          readonly kind: "velocity";
          readonly mode: MidiVelocityMode;
          /** `set`：目标力度（0–127）。 */
          readonly value: number;
          /** `scale`：缩放百分比（10–200）。 */
          readonly percent: number;
          /** `ramp`：起始 / 结束力度与曲线。 */
          readonly from: number;
          readonly to: number;
          readonly curve: MidiVelocityCurve;
      }
    /**
     * 命令带（`Ctrl+K`）。
     *
     * 【为什么它进这个联合】联合的语义是"同一时刻至多一个**弹出面**"，而不是
     * "至多一个模态对话框"。命令带不是模态（点外面就关、选中就关），但它确实
     * 占据那一层 —— 于是它必须在这里，否则"命令带开着又打开设置"就会叠两层。
     */
    | { readonly kind: "commandPalette" }
    /** 和弦印章（F-03）：只记预设，根音由选中的音符决定。 */
    | { readonly kind: "chord"; readonly preset: ChordPresetId }
    | { readonly kind: "pitchSourceBake" }
    | {
          readonly kind: "timeStretch";
          readonly percent: number;
          readonly anchor: MidiTimeStretchAnchorKind;
      }
    /**
     * 「音符属性」：七枚字段一次提交（D3）。
     *
     * 【它接住了检查器「音符」页的全部能力】那个页签是常驻右轨，用户要"看着画布改
     * 一个数"；而改音高与起止本来就是一次精确输入，不是一次拖拽。改成对话框之后，
     * 面板里少了一整列常驻字段，而"改一个和弦的音高"仍然是一次提交。
     */
    | { readonly kind: "noteProperties"; readonly draft: MidiNotePropertiesDraft }
    /**
     * 「内容长度」：一个数值 + 三个预设。
     *
     * 【为什么它必须存在】手柄能拖，但拖不到"正好 8 小节"。一个数、一个直接操作
     * （手柄）、一个对话框 —— 三条入口对同一个值，而没有一条是常驻字段（D4）。
     */
    | { readonly kind: "takeLength"; readonly seconds: number }
    /**
     * 「音高参考规则」：通道掩码 / 压平策略 / 填充空隙，一次提交。
     *
     * 【开关不在这里】"这条 take 是不是参考"由画布顶部的横幅回答（见 I706）——
     * 把开关放进对话框等于让"关掉参考"必须先开一个对话框。
     */
    | { readonly kind: "pitchSourceRules"; readonly options: MidiPitchSourceOptions };

/*
 * 【为什么 `tempoMapImport` 不在这里】它看起来"住在 MIDI 目录里"，但它是**工程级**
 * 命令：入口在「文件 → 从 MIDI 导入速度映射」，对话框由 `App.tsx` 挂载。
 *
 * 把它搬进这个联合会让它**只在 MIDI 面板打开时可达** —— 而"导入速度映射"与
 * "这条 take 是什么"没有关系（用户可能只是想把一个 MIDI 文件的速度搬进工程）。
 * 唯一挂载点的判据因此按**面板**算：本面板的每一支都在这张联合里，而这一支不属于
 * 本面板。
 */

/** 除 `none` 之外的每一种（= 可被打开的那些）。 */
export type MidiDialogKind = Exclude<MidiDialog["kind"], "none">;

export const NO_DIALOG: MidiDialog = { kind: "none" };

/**
 * 每种对话框的默认草稿。
 *
 * 【为什么是函数而不是常量对象】`quantize` 这类载荷是可变的（`patch` 换掉整个对象），
 * 共享同一个常量会让两次打开之间互相污染 —— 而这正是"取消不丢参数"的**反面**：
 * 用户想保留的是自己刚调过的值，不是别人调过的值。
 */
export function defaultMidiDialog(kind: MidiDialogKind): MidiDialog {
    switch (kind) {
        case "quantize":
            return { kind: "quantize", target: "grid", edge: "both", strength: 100, always: true };
        case "commandPalette":
            return { kind: "commandPalette" };
        case "chord":
            return { kind: "chord", preset: "major" };
        case "transpose":
            return { kind: "transpose", semitones: 1 };
        case "legato":
            return { kind: "legato", mode: "next", overlapSec: 0.01, fixedSize: "1/8" };
        case "humanize":
            return { kind: "humanize", velocityRange: 12, timingPercent: 15 };
        case "velocity":
            return {
                kind: "velocity",
                mode: "set",
                value: 100,
                percent: 100,
                from: 40,
                to: 110,
                curve: "linear",
            };
        case "timeStretch":
            return { kind: "timeStretch", percent: 100, anchor: "start" };
        case "resetSettings":
            return { kind: "resetSettings" };
        case "newClip":
            return { kind: "newClip" };
        case "settings":
            return { kind: "settings" };
        case "pitchSourceBake":
            return { kind: "pitchSourceBake" };
        /*
         * 【这三支的默认值只是"形状"】三条命令都用 `openWith` 打开它们（载荷来自
         * 此刻的选区 / 内容长度 / 规则），因此下面这些数永远不会被用户看到；
         * 它们存在的理由只有一个：`defaultMidiDialog` 必须对每一种 kind 都返回
         * 一个合法对象（类型上的穷尽性检查）。
         */
        case "noteProperties":
            return {
                kind: "noteProperties",
                draft: {
                    note: 60,
                    startSec: 0,
                    endSec: 0.25,
                    velocity: 100,
                    releaseVelocity: 0,
                    channel: 0,
                    muted: false,
                },
            };
        case "takeLength":
            return { kind: "takeLength", seconds: 0 };
        case "pitchSourceRules":
            return { kind: "pitchSourceRules", options: DEFAULT_MIDI_PITCH_SOURCE };
    }
}

export interface MidiDialogsApi {
    /** 当前打开的那一个（`none` = 全关）。 */
    readonly current: MidiDialog;
    /**
     * 打开一个对话框；**覆盖**当前那一个。再次打开同一个 kind 会带回上次的草稿。
     *
     * `preset` 只覆盖**这一次**要预设的字段（例如"从缩放力度这条命令进来"要把
     * `mode` 设成 `scale`），其余字段仍然来自记忆 —— 于是"上次调好的百分比"与
     * "这次该用哪种方式"两件事各归各的，谁也不清掉谁。
     */
    readonly open: <T extends MidiDialogKind>(
        kind: T,
        preset?: Partial<Extract<MidiDialog, { kind: T }>>,
    ) => void;
    /**
     * 带着**这一次的**载荷打开（不读记忆）。
     *
     * 【为什么需要它】音高参考提取的入口决定作用域（选中音符 / 按通道）；用
     * `open(kind)` 会把上一次的作用域带过来，用户从"按通道"入口打开却看到
     * "选中音符"的界面。
     */
    readonly openWith: (next: MidiDialog) => void;
    /** 只改草稿（同时写回记忆）。 */
    readonly patch: (next: MidiDialog) => void;
    /** 关闭当前对话框（没有打开的就什么都不做）。 */
    readonly close: () => void;
}
