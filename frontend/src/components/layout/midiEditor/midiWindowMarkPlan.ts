/**
 * 标尺上的**窗口记号**：这条片段从 take 的哪儿开始播、在哪儿绕回去。
 *
 * # 为什么需要它们
 *
 * 画布画的是 **take**，而 take 比"这条片段播的那一段"更宽。删掉"整块压暗"之后
 * （那是在用放置语义否定内容），用户仍然需要知道两件事：
 *
 * 1. 播放**从哪儿开始**（裁剪 / Slip 之后 passStart ≠ 0）；
 * 2. 在**哪儿绕回去**（宿主 SECTION 与 take 的内容长度不同时，循环点不在内容末端）。
 *
 * # 为什么最多只有两条
 *
 * 内容长度手柄那条竖线**已经就是**循环点（当 `cycle = 内容长度` 时两者重合，
 * 这是最常见的情形）。只有当"播放从哪儿开始"或"在哪儿绕回去"与那条线不同时，
 * 才需要额外一条线解释光标的行为。
 *
 * 记号只画在标尺里（6px 竖刻），**不压暗画布**：压暗是用放置语义否定内容，
 * 而 take 里那一段内容真实存在、也真的可以编辑。
 */
import type { ClipConsumption } from "../../../features/timeline/clipConsumption";

/** 一条记号的种类。 */
export type MidiWindowMarkKind = "passStart" | "wrap";

/** 一条记号：种类 + 它在**源域**的位置。 */
export interface MidiWindowMark {
    readonly kind: MidiWindowMarkKind;
    readonly sec: number;
}

/** 浮点容差（秒）：与内核 `1e-9` 同一把尺子。 */
const EPS = 1e-9;

/**
 * 这条片段需要几条窗口记号、分别在哪。
 *
 * @param consumption 片段的消费描述（唯一换算器的输出）。
 */
export function midiWindowMarks(consumption: ClipConsumption): MidiWindowMark[] {
    const marks: MidiWindowMark[] = [];
    /*
     * 播放起点：只在**正放**时标。倒放片段的"起点"在 passEnd，而那个位置通常就是
     * 内容末端 —— 标它等于标一个用户已经能看见的端点。
     */
    if (!consumption.reversed && consumption.passStartSec > EPS) {
        marks.push({ kind: "passStart", sec: consumption.passStartSec });
    }
    /*
     * 循环点：只有当周期与内容长度**不同**时才存在。相同时那条线就是内容长度手柄，
     * 再画一条重合的刻只是噪音。
     */
    if (
        consumption.loop &&
        consumption.contentLengthSec > EPS &&
        Math.abs(consumption.cycleSec - consumption.contentLengthSec) > EPS
    ) {
        marks.push({
            kind: "wrap",
            sec: consumption.reversed
                ? consumption.reverseAnchorSec - consumption.cycleSec
                : consumption.forwardAnchorSec + consumption.cycleSec,
        });
    }
    return marks;
}
