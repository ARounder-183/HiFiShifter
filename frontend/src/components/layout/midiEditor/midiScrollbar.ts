/**
 * MIDI 卷帘的自绘滚动条几何（**纯函数**）。
 *
 * # 为什么单独成模块
 *
 * 同一份几何在三个地方被用到：写入（每帧同步）、thumb 拖拽（换算位移）、轨道点击
 * （翻页）。`renderKernel/scrollbars.ts` 的头注已经写过后果：
 *
 * > 多轴共用一个上限时务必走 `scrollbarContentSizePx` —— 几何写入、thumb 拖拽换算、
 * > 点轨道翻页三处若有一处传回裸内容尺寸，就会出现"滚动条消失 / 拖拽失效"。
 *
 * 旧实现三处各写一遍 `contentSizePx: frame.contentWidthPx`：内容宽既是"内容尺寸"
 * 又是"滚动上限"，两者相等时看起来没问题，一旦内容比视口窄，滚动条就整体消失
 * —— 而滚轮仍然能滚（上限 = 内容宽 > 0）。用户看到的是"滚轮能滚，但看不见滚动条"。
 *
 * # 口径
 *
 * | 轴 | 内容尺寸 | 滚动上限 |
 * |---|---|---|
 * | x | `scrollbarContentSizePx(文档宽, 视口宽)` | 文档宽（= 片段内容长 × 缩放） |
 * | y | 128 行 × 行高 | 内容高 − 视口高 |
 *
 * x 轴的内容尺寸**不是**裸内容宽：`scrollbarContentSizePx` 的口径是"上限 + 视口"，
 * 与原生 `scrollWidth` 一致。这一条与轨道时间轴、参数编辑器逐字相同。
 *
 * # x 轴读的是**文档宽**，不是可滚上限
 *
 * 手势期间内核会把可滚上限（`contentWidthPx`）临时推远，好让边缘自动滚屏真的能
 * 继续走。滚动条若读那个数，thumb 长度就会随每一次拖动变化 —— 用户看到的正是
 * "拖一下，底部总长度就变了"。**文档是文档，手势是手势**：thumb 只画文档。
 *
 * 越界时 `computeScrollbar` 会把 `scrollPx` 夹到上限，thumb 自然贴住轨道末端，
 * 不需要在这里再夹一次。
 */
import {
    computeScrollbar,
    scrollbarContentSizePx,
    type ScrollbarGeometry,
} from "../renderKernel/scrollbars";
import { contentHeightPx, maxScrollTopPx, type MidiViewport } from "./midiViewport";

/** 某一轴的滚动条几何。 */
export function midiScrollbarGeometry(view: MidiViewport, axis: "x" | "y"): ScrollbarGeometry {
    if (axis === "x") {
        const max = Math.max(0, view.documentWidthPx);
        return computeScrollbar({
            contentSizePx: scrollbarContentSizePx(max, view.viewportWidthPx),
            viewportSizePx: view.viewportWidthPx,
            scrollPx: view.scrollLeftPx,
            maxScrollPx: max,
        });
    }
    const content = contentHeightPx(view);
    return computeScrollbar({
        contentSizePx: content,
        viewportSizePx: view.viewportHeightPx,
        scrollPx: view.scrollTopPx,
        maxScrollPx: maxScrollTopPx(view),
    });
}
