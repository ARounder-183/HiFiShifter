/**
 * MIDI 播放头的**唯一落点判据**（I27）。
 *
 * # 为什么"在不在"也需要一个函数
 *
 * 源域播放头是 `projectToSource(clip, playheadSec)` —— 它可以是 `null`：播放头在片段
 * 之外时，这条片段里根本没有"播放头的位置"这个东西。而 DOM 与 Canvas 只有坐标，
 * 没有"不存在"：把线挪到 0 是"播放头在片段开头"，夹到边缘是"在片段结尾"——
 * 两者都是谎话，而且是用户会立刻发现的那种谎话。
 *
 * # 旧实现为什么会留下残影
 *
 * 四个消费者（标尺竖线、标尺箭头、控制器行竖线、卷帘叠加层）各写各的判据：
 *
 * - `MidiPlayheadDriver` 在 `sourceSec == null` 的分支里只藏了 lane 线就 `return`，
 *   标尺线与箭头**保留上一次的像素**。滚动 / 缩放之后它们不跟视口动 —— 用户看到的
 *   是一条"贴着屏幕不走的红线"。
 * - `TimeRuler` 在 `positionFromProps === false` 时连 `left` 都不写（静态位置 0），
 *   于是**冷启动第一帧**就在标尺最左缘留半条线（箭头被裁掉一半）。
 * - `MidiPlayheadOverlay` 自己有一段边缘判据，但它用的是 **canvas 宽度**，
 *   而驱动用的是 **viewportWidthPx** —— 两个数在 1px 边框下差一格，
 *   于是"标尺还看得见、画布已经没了"。
 *
 * # 契约
 *
 * 1. `visible === false` ⇒ 调用方**只能**写 `display: none`，不得写任何坐标；
 * 2. `visible === true` ⇒ 先 `display: ""` 再写 `left`（顺序是承重的：先清 display
 *    再定位，元素不会在旧坐标上闪一帧）；
 * 3. 视口外的播放头不画 —— 但这是**裁剪**，不是"没有位置"。两者在这里恰好
 *    得到同一个 DOM 结果，所以判据只需要回答一次。
 *
 * @see midiPlayheadDriver —— 唯一的写入者。
 */
import { playheadLineLeftViewportPx } from "../renderKernel/timelineAxis";

/**
 * 视口边缘的容差（CSS px）。
 *
 * 1 物理像素的线在 dpr = 2 时是 0.5 CSS px 宽，左缘可能落在 -0.5；判据若取 0，
 * 刚滚出边缘的线会先"消失"再"出现"，闪一帧。取 2 与旧实现的
 * `left < -2 || left > viewportWidthPx + 2` 逐字一致。
 */
const EDGE_SLACK_PX = 2;

/** 播放头这一帧在哪儿 / 在不在。 */
export interface MidiPlayheadPlacement {
    /** false ⇒ 调用方**必须**写 `display:none`（不是写 left）。 */
    readonly visible: boolean;
    /** 设备像素对齐后的左缘（CSS px）。`visible === false` 时恒为 0，无意义。 */
    readonly leftPx: number;
}

/**
 * 规划播放头这一帧的落点。
 *
 * 判据顺序即语义：
 *
 * 1. 源域没有值（`null` / NaN / Infinity）⇒ 不可见；
 * 2. 左缘与时间轴、参数编辑器走**同一个** `playheadLineLeftViewportPx`
 *    （设备像素对齐、奇数物理宽度补半像素都由它负责，不许在这里重算）；
 * 3. 左缘落在视口外 ⇒ 不可见；
 * 4. 其余 ⇒ 可见。
 *
 * @param args.sourceSec 源域播放头秒；`null` 表示这条片段里没有播放头。
 * @param args.pxPerSec 横向缩放（CSS px / 秒）。
 * @param args.scrollLeftPx 绘制坐标下的水平滚动量。
 * @param args.viewportWidthPx 视口宽度（CSS px）。
 * @param args.dpr 设备像素比。
 */
export function planMidiPlayhead(args: {
    readonly sourceSec: number | null;
    readonly pxPerSec: number;
    readonly scrollLeftPx: number;
    readonly viewportWidthPx: number;
    readonly dpr: number;
}): MidiPlayheadPlacement {
    const { sourceSec, pxPerSec, scrollLeftPx, viewportWidthPx, dpr } = args;
    if (sourceSec == null || !Number.isFinite(sourceSec)) {
        return { visible: false, leftPx: 0 };
    }
    const leftPx = playheadLineLeftViewportPx({ sec: sourceSec, pxPerSec, scrollLeftPx, dpr });
    if (!Number.isFinite(leftPx)) return { visible: false, leftPx: 0 };
    const width = Number.isFinite(viewportWidthPx) ? Math.max(0, viewportWidthPx) : 0;
    if (leftPx < -EDGE_SLACK_PX || leftPx > width + EDGE_SLACK_PX) {
        return { visible: false, leftPx: 0 };
    }
    return { visible: true, leftPx };
}

/**
 * 把一个落点写进 DOM。
 *
 * 【为什么必须是这一个函数】三个 DOM 元素（标尺线、标尺箭头、lane 线）都由驱动
 * 逐帧写；只要有一处漏写 `display`，那一处就会保留上一次的像素 ——
 * 残影不是"忘了擦"，是"两条写入路径只有一条在擦"。
 */
export function applyPlayheadDom(el: HTMLElement | null, place: MidiPlayheadPlacement): void {
    if (!el) return;
    if (!place.visible) {
        el.style.display = "none";
        return;
    }
    el.style.display = "";
    el.style.left = place.leftPx + "px";
}
