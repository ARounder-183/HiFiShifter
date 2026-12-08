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
import { MIDI_TAKE_LENGTH } from "../../../features/midiEditor/takeLength";
import type { MidiVelocityCurve } from "./midiVelocityRamp";
import type { ChordPresetId } from "../../../features/midiEditor/chordStamp";

/** 量化的作用点。 */
export type MidiQuantizeTarget = "start" | "end" | "both";

/** 连奏的三种收尾方式。 */
export type MidiLegatoMode = "next" | "overlap" | "fixed";

/** 时间伸缩的锚点（与 `midiTimeStretch` 同一份联合）。 */
export type MidiTimeStretchAnchorKind = "start" | "end" | "center";

export type MidiDialog =
    | { readonly kind: "none" }
    | { readonly kind: "newClip" }
    | { readonly kind: "settings" }
    /**
     * 内容长度编辑器。
     *
     * 【为什么载荷里同时有"草稿"与"内容末端"】前者是用户要改的那个数，后者是
     * 「收口到内容」的落点。两者都必须在**打开那一刻**定下来：对话框是模态的，
     * 它开着的时候画布不可能变，因此"实时的内容末端"与"打开那一刻的内容末端"
     * 是同一个数 —— 而把它写进载荷之后，对话框不需要再认识模型里的任何东西。
     */
    | {
          readonly kind: "takeLength";
          readonly draftSec: number;
          readonly contentEndSec: number;
      }
    /**
     * 「恢复默认设置」的确认。
     *
     * 【为什么它必须进联合】它此前内联在齿轮右键菜单里（~B~AppConfirmDialog~B~），
     * 绕过了唯一挂载点 —— Esc 关不掉它、却会清空选区。
     */
    | { readonly kind: "resetSettings" }
    | { readonly kind: "preview" }
    | { readonly kind: "pitchSource" }
    | { readonly kind: "info" }
    | {
          readonly kind: "quantize";
          readonly target: MidiQuantizeTarget;
          readonly strength: number;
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
    | { readonly kind: "velocityFixed"; readonly value: number }
    /** 按百分比缩放力度（10–200%）。 */
    | { readonly kind: "velocityScale"; readonly percent: number }
    /** 按时间顺序线性渐变（起始 / 结束力度）。 */
    | {
          readonly kind: "velocityRamp";
          readonly from: number;
          readonly to: number;
          /** 曲线类型（M-04：线性 / 缓入缓出 / 随机）。 */
          readonly curve: MidiVelocityCurve;
      }
    | {
          readonly kind: "quantizeToScale";
          readonly strength: number;
          /** true = 总是吸到音阶；false = 只在 ±1 半音内才动。 */
          readonly always: boolean;
      }
    /** 快捷键参考（F-09）：只读，没有草稿参数。 */
    | { readonly kind: "commandIndex" }
    /** 事件列表（F-04）：只读，没有草稿参数。 */
    | { readonly kind: "eventList" }
    /** 和弦印章（F-03）：只记预设，根音由选中的音符决定。 */
    | { readonly kind: "chord"; readonly preset: ChordPresetId }
    | { readonly kind: "pitchSourceBake" }
    | {
          readonly kind: "timeStretch";
          readonly percent: number;
          readonly anchor: MidiTimeStretchAnchorKind;
      };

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
            return { kind: "quantize", target: "both", strength: 100 };
        case "commandIndex":
            return { kind: "commandIndex" };
        case "eventList":
            return { kind: "eventList" };
        case "chord":
            return { kind: "chord", preset: "major" };
        case "transpose":
            return { kind: "transpose", semitones: 1 };
        case "legato":
            return { kind: "legato", mode: "next", overlapSec: 0.01, fixedSize: "1/8" };
        case "humanize":
            return { kind: "humanize", velocityRange: 12, timingPercent: 15 };
        case "velocityFixed":
            return { kind: "velocityFixed", value: 100 };
        case "velocityScale":
            return { kind: "velocityScale", percent: 100 };
        case "velocityRamp":
            return { kind: "velocityRamp", from: 40, to: 110, curve: "linear" };
        case "timeStretch":
            return { kind: "timeStretch", percent: 100, anchor: "start" };
        case "takeLength":
            /*
             * 【只有 openWith 会带真值】编辑器每次打开都必须预填**屏幕上那个数**，
             * 因此唯一正确的入口是 `openTakeLengthDialog(sec, contentEndSec)`
             * （它走 openWith，不读记忆）。这个默认值只满足穷尽性。
             */
            return { kind: "takeLength", draftSec: MIDI_TAKE_LENGTH.min, contentEndSec: 0 };
        case "resetSettings":
            return { kind: "resetSettings" };
        case "newClip":
            return { kind: "newClip" };
        case "settings":
            return { kind: "settings" };
        case "preview":
            return { kind: "preview" };
        case "pitchSource":
            return { kind: "pitchSource" };
        case "pitchSourceBake":
            return { kind: "pitchSourceBake" };
        case "info":
            return { kind: "info" };
        case "quantizeToScale":
            return { kind: "quantizeToScale", strength: 100, always: true };
    }
}

export interface MidiDialogsApi {
    /** 当前打开的那一个（`none` = 全关）。 */
    readonly current: MidiDialog;
    /** 打开一个对话框；**覆盖**当前那一个。再次打开同一个 kind 会带回上次的草稿。 */
    readonly open: (kind: MidiDialogKind) => void;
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
