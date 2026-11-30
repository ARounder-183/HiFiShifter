/**
 * 卷帘的**光标语义**（纯函数）。
 *
 * # 为什么光标也要有唯一真值
 *
 * 光标的含义是"这一下按下去会发生什么"：移动、拉伸、画、删、框选、平移。
 * 它与命中测试共用同一份几何（midiHitTest），因此不能在组件里各写一套三元式 ——
 * 那正是"看起来是拉伸光标、拖出来却是移动"的来源。
 *
 * # 为什么只读恒为 default
 *
 * 只读形态下拖动不会改变任何东西；给出 move / ew-resize 光标等于承诺一个做不到的
 * 动作。DAW 里只读轨道的光标恒为箭头，这条照抄。
 */

import type { MidiEditorTool } from "./midiEditorState";

/** 卷帘上可能出现的光标。 */
export type MidiCursor =
    "default" | "move" | "ew-resize" | "crosshair" | "pointer" | "grabbing" | "ns-resize";

/** 光标判定的输入。 */
export interface MidiCursorInput {
    readonly tool: MidiEditorTool;
    /** 命中的音符；null = 空白。只关心它是否落在左右边缘带上。 */
    readonly hit: { readonly edge: "left" | "right" | null } | null;
    /** 是否有手势正在进行（拖动中一律 grabbing）。 */
    readonly dragging: boolean;
    /** 指针是否悬停在力度柱上（力度行的可拖区）。 */
    readonly overVelocityBar: boolean;
    /** 能否写入；false 时恒为 default。 */
    readonly canWrite: boolean;
}

/**
 * 判定光标。
 *
 * 顺序即优先级：
 *
 * 1. 只读 → default（不承诺任何动作）
 * 2. 拖动中 → grabbing
 * 3. 力度柱 → ns-resize（上下拖动改力度）
 * 4. 绘制工具 → crosshair（在音符上也是：绘制工具下拖动音符仍是移动，但按下即绘制
 *    的语义更强，DAW 一律给十字）
 * 5. 擦除工具 → 命中音符 pointer，空白 default
 * 6. 选择工具 → 命中边缘 ew-resize，命中主体 move，空白 default
 */
export function midiCursorFor(input: MidiCursorInput): MidiCursor {
    if (!input.canWrite) return "default";
    if (input.dragging) return "grabbing";
    if (input.overVelocityBar) return "ns-resize";
    if (input.tool === "draw") return "crosshair";
    if (input.tool === "erase") return input.hit ? "pointer" : "default";
    if (!input.hit) return "default";
    return input.hit.edge ? "ew-resize" : "move";
}
