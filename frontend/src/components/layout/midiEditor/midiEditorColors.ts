/**
 * MIDI 音符编辑器的**编辑器 chrome 配色**（双主题）。
 *
 * # 这里不存放"通道颜色"
 *
 * 通道身份色（16 个通道、两套主题、含文字与描边）只有一份，在
 * `features/midiEditor/channelIdentity.ts`。此前这里还有一套 16 色 hex 板，
 * 参数编辑器的只读 MIDI 层消费它 —— 于是同一枚音符在卷帘与 overlay 里是两种颜色。
 * 那份调色板已删除；本文件只保留与**通道无关**的编辑器 chrome：
 * 黑键带、静音、越界、播放头、lane、框选、吸附提示。
 *
 * # 取值约定
 *
 * 除 `playheadLine`（必须是 CSS 变量，见 `PLAYHEAD_COLOR_TOKEN`）之外，
 * 全部是可直接喂给 Canvas2D 的 `rgba()` 字面量。**不要**改成 hex：
 * Canvas2D 的 `strokeStyle` 不解析 `var(...)`，而 hex 会丢掉 alpha 通道的
 * 可调性（本表大量依赖 alpha 做分层）。
 */

import { PLAYHEAD_COLOR_TOKEN } from "../pianoRoll/colors";

/** MIDI 编辑器画布配色。 */
export interface MidiEditorColors {
    /** 黑键行背景带（复刻钢琴黑白交替；方向恒为压暗）。 */
    readonly blackKeyRowBand: string;
    /** 音符底色（默认通道）。 */
    readonly noteFill: string;
    /** 音符底色（选中）。 */
    readonly noteSelectedFill: string;
    /** 音符底色（静音）：灰，另叠加斜线。 */
    readonly noteMutedFill: string;
    /** 音符描边。 */
    readonly noteBorder: string;
    /** 音符描边（选中）。 */
    readonly noteSelectedBorder: string;
    /**
     * 音符内文字颜色（未选中 / 选中）。
     *
     * 【为什么按填充色亮度取黑或白】浅色主题的未选中填充是深蓝（#1d4ed8），深色主题
     * 是亮蓝（#60a5fa）—— 同一个白色文字在其中一个主题上必然不可读。这里显式给两档，
     * 由主题决定，而不是让画布去猜"现在是什么底色"。
     */
    readonly noteTextOnFill: string;
    readonly noteTextOnSelected: string;
    /** 通道不可听时的整体 alpha 乘数（0–1）。 */
    readonly noteInaudibleAlpha: number;
    /** 鬼影音符 alpha 乘数（0–1）。 */
    readonly ghostAlpha: number;
    /** 消费窗口之外压暗的遮罩。 */
    readonly consumeMask: string;
    /** 框选区域的填充。 */
    readonly selectionBand: string;
    /** 框选区域的边框。 */
    readonly selectionBorder: string;
    /** 吸附落点提示线（实时 / 终点）。 */
    readonly snapGuide: string;
    /** 吸附起点提示线（锁定，比 `snapGuide` 暗）。 */
    readonly snapGuideLocked: string;
    /** 音阶行高亮带（叠在黑键带之上、音符之下）。 */
    readonly scaleRowBand: string;
    /** 播放头竖线（必须是 CSS 变量，与标尺同源）。 */
    readonly playheadLine: string;
    /** 力度柱（默认）。 */
    readonly velocityBar: string;
    /** 力度柱（选中）。 */
    readonly velocityBarSelected: string;
    /** 表情折线。 */
    readonly expressionLine: string;
    /** 表情折线拐点。 */
    readonly expressionPoint: string;
    /** lane 底色（比卷帘略深/略浅，区分带区）。 */
    readonly laneBackground: string;
    /** lane 内的横向参考线。 */
    readonly laneGrid: string;
    /** 片段末端竖线（比网格强线更亮，是"这里就是片段"的那条线）。 */
    readonly itemBoundary: string;
    /** 片段之外的暗区（尾部余量的底噪）。 */
    readonly beyondItemMask: string;
    /** 越界音符的斜线（与静音同一套 hatch，密度更稀）。 */
    readonly beyondItemHatch: string;
}

/** 深色主题配色。 */
const DARK: MidiEditorColors = {
    // 深色底接近黑（31），压暗余量小，故 alpha 明显大于浅色主题才能同样看得见
    blackKeyRowBand: "rgba(0,0,0,0.25)",
    // 音符底色取强调色系（蓝）的亮档：压在 #1f1f1f 上对比度 6.5:1
    noteFill: "rgba(96,165,250,0.92)",
    noteSelectedFill: "rgba(147,197,253,1)",
    noteMutedFill: "rgba(148,163,184,0.50)",
    noteBorder: "rgba(0,0,0,0.35)",
    noteSelectedBorder: "rgba(255,255,255,0.92)",
    // 深色主题：两种填充都是亮蓝 ⇒ 深色文字。
    noteTextOnFill: "rgba(15,23,42,0.92)",
    noteTextOnSelected: "rgba(15,23,42,0.95)",
    noteInaudibleAlpha: 0.35,
    ghostAlpha: 0.18,
    consumeMask: "rgba(0,0,0,0.28)",
    selectionBand: "rgba(100,200,255,0.10)",
    selectionBorder: "rgba(100,200,255,0.45)",
    snapGuide: "rgba(255,200,80,0.85)",
    snapGuideLocked: "rgba(255,200,80,0.40)",
    scaleRowBand: "rgba(255,200,80,0.10)",
    playheadLine: PLAYHEAD_COLOR_TOKEN,
    velocityBar: "rgba(96,165,250,0.85)",
    velocityBarSelected: "rgba(147,197,253,1)",
    expressionLine: "rgba(120,200,255,0.90)",
    expressionPoint: "rgba(190,225,255,1)",
    laneBackground: "rgba(0,0,0,0.18)",
    laneGrid: "rgba(255,255,255,0.08)",
    itemBoundary: "rgba(148,163,184,0.95)",
    beyondItemMask: "rgba(0,0,0,0.18)",
    beyondItemHatch: "rgba(226,232,240,0.30)",
};

/** 浅色主题配色。 */
const LIGHT: MidiEditorColors = {
    blackKeyRowBand: "rgba(0,0,0,0.06)",
    // 浅色底是白，必须用深一档的蓝：实测 37,99,235 只有 3.9:1（不达标），
    // 压到 29,78,216 得 6.7:1；选中再深一档到 30,64,175（8.7:1），
    // 在白底上"更深 = 更突出"，与深色主题"更亮 = 更突出"方向相反但语义一致。
    noteFill: "rgba(29,78,216,1)",
    noteSelectedFill: "rgba(30,64,175,1)",
    noteMutedFill: "rgba(120,130,145,0.55)",
    noteBorder: "rgba(255,255,255,0.55)",
    noteSelectedBorder: "rgba(15,23,42,0.85)",
    // 浅色主题：两种填充都是深蓝 ⇒ 浅色文字。
    noteTextOnFill: "rgba(255,255,255,0.95)",
    noteTextOnSelected: "rgba(255,255,255,1)",
    noteInaudibleAlpha: 0.35,
    ghostAlpha: 0.18,
    consumeMask: "rgba(255,255,255,0.45)",
    selectionBand: "rgba(0,116,200,0.10)",
    selectionBorder: "rgba(0,116,200,0.45)",
    snapGuide: "rgba(200,120,20,0.90)",
    snapGuideLocked: "rgba(200,120,20,0.42)",
    scaleRowBand: "rgba(200,120,20,0.12)",
    playheadLine: PLAYHEAD_COLOR_TOKEN,
    velocityBar: "rgba(37,99,235,0.85)",
    velocityBarSelected: "rgba(29,78,216,1)",
    expressionLine: "rgba(0,116,200,0.90)",
    expressionPoint: "rgba(12,74,140,1)",
    laneBackground: "rgba(0,0,0,0.04)",
    laneGrid: "rgba(0,0,0,0.08)",
    itemBoundary: "rgba(51,65,85,0.95)",
    beyondItemMask: "rgba(255,255,255,0.35)",
    beyondItemHatch: "rgba(15,23,42,0.22)",
};

/**
 * 取当前主题的配色表。
 *
 * @param isDark 是否深色主题。
 * @returns 配色表；两套主题返回**同一对象引用**（只读，勿改）。
 */
export function resolveMidiEditorColors(isDark: boolean): MidiEditorColors {
    return isDark ? DARK : LIGHT;
}
