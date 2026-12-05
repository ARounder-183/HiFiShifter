/**
 * 标尺上的**取用窗口带**：这条片段在 take 里取用哪一段（只读）。
 *
 * # 它取代了什么
 *
 * 旧实现是标尺上的**循环括号**：左端可拖改周期、右端写着 `×K` 可拖改圈数。
 * 那三件东西（周期 / 圈数 / 循环）都是**放置**语义 —— 它们只在这份 take 被放进
 * 片段之后才存在，而且真正的作者是时间轴。把它们搬进 MIDI 编辑器之后，用户看到
 * 的是一个可以拖的「循环」，而画布画的却是 take —— 两者对不上，于是「这块我能
 * 编辑吗」变成了一个必须猜的问题。
 *
 * 现在这里只剩**一条带**：
 *
 * ```text
 * 标尺 48px
 *   1   2   3   4  ...
 * +---------------------------------------------------+
 * |                    |==========|                   |  <- 3px 取用窗口带（只读）
 * +-------------------------------------------------+-+  <- 6px 末端命中带
 * ```
 *
 * # 为什么它是只读的
 *
 * 它回答的是「这一圈会播到 take 的哪里」。改变它 = 改片段长度或循环周期，
 * 两件事都属于时间轴。编辑器的把手只保留一个：末端命中带（改长度），而它在
 * Loop 片段上是禁用的（见 `resolveItemEndResizeBlock` 的 `loop` 分支）。
 *
 * # 为什么必须逐帧跟随视口
 *
 * 它在**内容坐标**里（`sec × pxPerSec − scrollLeft`）。只靠 React 重渲染会让它
 * 像旧网格那样每 256px 跳一次 —— 滚动时那条带会与边界线脱开。因此它注册在
 * **视口总线**上（与网格、标尺、边界线同一份投影）。内容变化（改长度、拖动草稿）
 * 不走总线 —— 那是 `subscribePaint` 的职责，两条通知互不重叠。
 */
import React from "react";

import { resolvePlayedWindow } from "../../../features/midiEditor/playedWindow";
import type { MidiItemWindow } from "../../../features/midiEditor/itemWindow";
import { MIDI_ITEM_END_HIT_PX } from "./MidiItemEndBand";
import { LAYER_ORDER } from "../timeline/runtime/timelineFrameCommitter";
import type { MidiViewportBus } from "./midiViewportBus";
import { secToX, type MidiViewport } from "./midiViewport";

/** 带高（CSS px）。
 *
 * 【为什么是 3】它必须比末端命中带（6px）窄 —— 两者都在标尺底部，宽度相同会让
 * 用户以为整条带都能拖。3px 在 100% 缩放下是一条清晰的线，在 150% 下仍可见。
 */
export const MIDI_PLAYED_WINDOW_BAND_PX = 3;

export function MidiPlayedWindowBand({
    readViewport,
    readItemWindow,
    viewportBus,
    subscribePaint,
    color,
}: {
    readViewport: () => MidiViewport;
    /** 片段窗口（源域）。拖动末端手柄时返回的是**草稿**窗口。 */
    readItemWindow: () => MidiItemWindow;
    /** 视口总线：滚动/缩放时逐帧平移（与边界线同一个图层顺序）。 */
    viewportBus: MidiViewportBus | null;
    /** 内容重绘总线：窗口本身变了（提交、草稿、撤销）时重放一次。 */
    subscribePaint: (listener: () => void) => () => void;
    /** 带的颜色（与边界线同色 —— 它们说的是同一件事）。 */
    color: string;
}) {
    const ref = React.useRef<HTMLDivElement | null>(null);

    const place = React.useCallback(() => {
        const el = ref.current;
        if (!el) return;
        const view = readViewport();
        const played = resolvePlayedWindow(readItemWindow());
        const left = secToX(view, played.startSec);
        const right = secToX(view, played.endSec);
        const width = Number.isFinite(view.viewportWidthPx) ? view.viewportWidthPx : 0;
        const clampedLeft = Math.max(0, left);
        const clampedRight = Math.min(width, right);
        const visible = clampedRight - clampedLeft;
        if (!(visible > 0)) {
            /*
             * 不可见时**只写 display**，不写坐标（与播放头同一条契约，见
             * `midiPlayheadPlacement`）：写一个旧坐标会让下一帧先闪一下再消失。
             */
            el.style.display = "none";
            return;
        }
        el.style.display = "";
        el.style.left = clampedLeft + "px";
        el.style.width = visible + "px";
    }, [readItemWindow, readViewport]);

    React.useLayoutEffect(() => {
        place();
        return subscribePaint(place);
    }, [place, subscribePaint]);

    /*
     * 视口总线：这条带在**内容坐标**里，滚动时必须逐帧平移。注册的是稳定的
     * `place`（它自己从内核读当前视口），不是每次提交都新建的闭包。
     */
    React.useLayoutEffect(() => {
        if (!viewportBus) return undefined;
        return viewportBus.register(
            { name: "midi-played-window-band", paint: place },
            LAYER_ORDER.gridOverlay,
        );
    }, [place, viewportBus]);

    return (
        <div
            ref={ref}
            data-hs-midi-played-window
            aria-hidden
            className="pointer-events-none absolute left-0 z-10 rounded-sm"
            style={{
                bottom: MIDI_ITEM_END_HIT_PX,
                height: MIDI_PLAYED_WINDOW_BAND_PX,
                background: color,
                opacity: 0.45,
            }}
        />
    );
}
