/**
 * MIDI 播放头的**唯一落点判据**（I27）。
 *
 * # 为什么"在不在"也需要一个函数
 *
 * 源域播放头是 `projectToSourceInClip(consumption, playheadSec)` —— 它在片段之外返回
 * `null`：那时这条片段里根本没有"播放头的位置"这个东西。而 DOM 与 Canvas 只有坐标，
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

/** 播放头这一帧在哪儿 / 在不在 / 多粗。 */
export interface MidiPlayheadPlacement {
    /** false ⇒ 调用方**必须**写 `display:none`（不是写 left）。 */
    readonly visible: boolean;
    /** 设备像素对齐后的左缘（CSS px）。`visible === false` 时恒为 0，无意义。 */
    readonly leftPx: number;
    /**
     * 1 物理像素对应的 CSS 宽度（= 1 / dpr）。`visible === false` 时无意义。
     *
     * 【为什么宽度也是落点的一部分】这条线的三个 DOM 片段（标尺线、标尺箭头、
     * 行栈线）必须**同一个粗细**，而"1 物理像素"是随 dpr 变的。旧实现里行栈那条
     * 在**渲染时**裸读了一次 `window.devicePixelRatio`：把窗口拖到另一块屏
     * （dpr 1 → 1.5）之后它的线宽永远停在旧值，而卷帘里的播放头（画布）已经是
     * 1 物理像素 —— 同一根线两种粗细。宽度与左缘同一次写入、同一帧、同一个 dpr，
     * 这个问题就不存在了。
     */
    readonly widthPx: number;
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
    /*
     * 线宽 = **1 物理像素**（dpr 无效时退回 1 CSS px）。
     *
     * 【为什么不是 wholeDevicePxLength(1, dpr)】那个函数回答的是"1 **CSS** 像素
     * 对应几个整物理像素"，dpr = 1.5 时它给出 2 个物理像素；而左缘
     * （playheadLineLeftViewportPx）是按"1 个物理像素宽"吸附的。宽度与落点用两个
     * 口径，线就会向右多压半列 —— 这正是"卷帘（画布）里的播放头比标尺上的细"
     * 那一类不一致。
     */
    const ratio = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
    const widthPx = 1 / ratio;
    if (sourceSec == null || !Number.isFinite(sourceSec)) {
        return { visible: false, leftPx: 0, widthPx };
    }
    const leftPx = playheadLineLeftViewportPx({ sec: sourceSec, pxPerSec, scrollLeftPx, dpr });
    if (!Number.isFinite(leftPx)) return { visible: false, leftPx: 0, widthPx };
    const width = Number.isFinite(viewportWidthPx) ? Math.max(0, viewportWidthPx) : 0;
    if (leftPx < -EDGE_SLACK_PX || leftPx > width + EDGE_SLACK_PX) {
        return { visible: false, leftPx: 0, widthPx };
    }
    return { visible: true, leftPx, widthPx };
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
    // 三个片段同一个粗细（见 `MidiPlayheadPlacement.widthPx`）。
    el.style.width = place.widthPx + "px";
}

/**
 * 把**圈号徽标**写进 DOM（Loop 片段的"第 n / N 圈"）。
 *
 * 【为什么与播放头线共用同一个落点】徽标是播放头的一行注记，不是第二个光标：
 * 它必须跟着同一条线、同一帧、同一个 `visible` 判据出现和消失。分两次算，
 * 就会出现"线没了、徽标还在左缘"。
 *
 * 【为什么非 Loop 恒隐藏】`1/1` 不是信息，是噪音：绝大多数片段只播一遍，
 * 而"每一枚播放头旁边都写着 1/1"会让"这里有一条循环片段"这件事失去对比。
 */
export function applyLapBadgeDom(
    el: HTMLElement | null,
    place: MidiPlayheadPlacement,
    lap: number | null,
    laps: number,
): void {
    if (!el) return;
    const total = Number.isFinite(laps) ? Math.max(1, Math.ceil(laps)) : 1;
    if (!place.visible || lap == null || total <= 1) {
        el.style.display = "none";
        return;
    }
    const current = Math.min(Math.max(0, Math.floor(lap)), total - 1) + 1;
    el.style.display = "";
    // 让开线本身（8px ≈ 两个字号的下缘），避免文字压住 1 物理像素的线。
    el.style.left = place.leftPx + 8 + "px";
    el.textContent = current + "/" + total;
}
