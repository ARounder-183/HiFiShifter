/**
 * 卷帘手势的**判定纯函数**：按下之后到底发生了什么。
 *
 * # 为什么需要一层判定
 *
 * 旧实现把"单击"与"拖拽"当成两个不同的动作，在 pointerdown 里就把音符建好：
 * 于是**一次单击也会创建一枚音符**。用户明确纠正过：单击只移动播放光标，
 * 只有真的拖出来才允许创建。
 *
 * 正确的模型只有一句话：**按下时什么都不做；越过阈值才决定做什么。**
 * 这条判定同时被 pointermove（要不要升级）与 pointerup（要不要提交）消费，
 * 写成纯函数之后，"3px / 5px / 只读 / 片段外"这些边界都能在 node 里断言。
 */

/** 点击 vs 拖拽的分界（CSS px）。与 Clip 的 4px 同一口径。 */
export const MIDI_GESTURE_DRAG_THRESHOLD_PX = 4;

/** 空手势越过阈值时的结局。 */
export type MidiEmptyUpgrade = "draw" | "ignored-readonly" | "ignored-beyond-item";

/**
 * 空手势要不要在这一帧升级成绘制。
 *
 * @param args.canWrite 当前 take 是否可写。只读不是"不能移动播放头"，
 *   但确实不能创建音符 —— 手势本身继续存在，只是永远不升级。
 * @param args.anchorSec 按下处的**源域**秒。
 * @param args.itemEndSec 片段末端（源域秒）；起点在它之后时不创建。
 */
export function planEmptyGestureUpgrade(args: {
    readonly canWrite: boolean;
    readonly anchorSec: number;
    readonly itemEndSec: number;
}): MidiEmptyUpgrade {
    if (!args.canWrite) return "ignored-readonly";
    if (Number.isFinite(args.anchorSec) && args.anchorSec >= args.itemEndSec) {
        return "ignored-beyond-item";
    }
    return "draw";
}

/** 松手时的结局。 */
export type MidiGestureRelease = "seek" | "commit-draw" | "commit-edit" | "discard";

/**
 * 松手该做什么。
 *
 * - 空手势且未越过阈值 ⇒ `seek`（只移动播放光标）；
 * - 绘制且真的有一枚草稿 ⇒ `commit-draw`；
 * - 其他越过了阈值的手势 ⇒ `commit-edit`（移动 / 拉伸 / 擦除各自收尾）；
 * - 空手势却越过了阈值（只读 / 片段外）⇒ `discard`：既不 seek 也不创建。
 */
export function planMidiGestureRelease(args: {
    readonly kind: "empty" | "draw" | "other";
    readonly dragging: boolean;
    readonly hasDraftNote: boolean;
}): MidiGestureRelease {
    if (args.kind === "empty") {
        if (args.dragging) return "discard";
        return "seek";
    }
    if (args.kind === "draw") {
        return args.dragging && args.hasDraftNote ? "commit-draw" : "discard";
    }
    return args.dragging ? "commit-edit" : "discard";
}
