/**
 * MIDI 卷帘的**视口总线**：内核是唯一时钟，本总线是它对 sticky 图层的广播。
 *
 * # 为什么 MIDI 必须有自己的一条总线
 *
 * 时间轴与参数编辑器早就把"视口变了"收敛成一次帧提交（timelineFrameCommitter）：
 * 网格、clip 体、波形、播放头都注册在同一个提交器上，任何一次滚动都按固定顺序
 * 重画全部图层。MIDI 面板当时只接了一半 —— 它把一个空壳传给了 BackgroundGrid：
 *
 *     register: () => () => {}   // 永远不会有图层被提交
 *
 * 于是网格只剩"React 因量化锚点（256px）重渲染时顺带重画一次"这一条路径：
 * 标尺平滑滚动，网格每 256px 瞬移一次；缩放时网格干脆停在旧偏移上。
 *
 * # 契约
 *
 * 1. **同步派发**：内核的 notify() 发生在原生 scroll 事件内（浏览器 paint 之前），
 *    总线必须在同一个任务里 commit(axis)，晚一帧就是可见错位。
 * 2. **投影只有一处来源**：axisOfFrame(kernel.read())。任何图层都不许自己拿
 *    React 的量化锚点当绘制偏移。
 * 3. **只服务视口**：内容变化（选区 / 草稿 / 主题）不走这里 —— 那是 repaint() 的
 *    职责。两套通知**不得重叠**，否则每帧会画两遍。
 */

import { frontendLog } from "../../../services/frontendLog";
import { createTimelineAxis, type TimelineAxis } from "../renderKernel/timelineAxis";
import { createViewportBus, type ViewportBus } from "../timeline/runtime/viewportBus";
import type { MidiFrame, MidiViewportKernel } from "./midiViewportKernel";

/** MIDI 视口总线（在通用总线之上多一个显式释放）。 */
export interface MidiViewportBus extends ViewportBus {
    /** 摘掉内核订阅。重复调用无副作用。 */
    dispose(): void;
}

/**
 * 把一帧内核快照投影成时间轴 axis。
 *
 * 【为什么就是直接搬字段】MIDI 的时间域与时间轴同为"源域秒 → px"，没有任何
 * 偏移或缩放补偿；抄一遍字段比让消费方各自拼一个对象更不容易分叉。
 *
 * @param frame 内核的 live 帧。
 */
export function axisOfFrame(frame: MidiFrame): TimelineAxis {
    return createTimelineAxis({
        pxPerSec: frame.pxPerSec,
        scrollLeftPx: frame.scrollLeftPx,
        scrollTopPx: frame.scrollTopPx,
        viewportWidthPx: frame.viewportWidthPx,
        dpr: frame.dpr,
    });
}

/**
 * 创建 MIDI 视口总线。
 *
 * @param kernel 视口内核（唯一时钟）。
 * @returns 总线实例；内核每帧通知一次，总线同步提交一次投影。
 */
export function createMidiViewportBus(kernel: MidiViewportKernel): MidiViewportBus {
    const bus = createViewportBus(axisOfFrame(kernel.read()));
    let disposed = false;
    const unsubscribe = kernel.subscribe(() => {
        if (disposed) return;
        try {
            bus.commit(axisOfFrame(kernel.read()));
        } catch (error) {
            // 一个图层的绘制异常不该让整帧停摆（与 timelineFrameCommitter 同一纪律）。
            frontendLog("error", "[midiViewportBus] commit failed", error);
        }
    });
    return {
        ...bus,
        dispose() {
            if (disposed) return;
            disposed = true;
            unsubscribe();
        },
    };
}
