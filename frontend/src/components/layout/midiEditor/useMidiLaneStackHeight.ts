/**
 * 控制器行栈的**高度预算**：面板物理高度减去 chrome，再按预算分配每一行。
 *
 * # 为什么没有"卷帘最小高"
 *
 * 旧实现扣 160px 留给卷帘，于是 220px 的面板只剩约 60px 给整栈控制器行：用户想把
 * 力度行拖高，手柄却在中途停住，而屏幕上明明还有空间。那条 160px 是产品限制，
 * 不是布局事实。现在唯一的限制是面板的物理高度 —— 超过它左右两列就会错位。
 *
 * # 为什么拖动时直接写 DOM
 *
 * 一条行带是**一个** DOM 节点（标签、值轴、绘图区都在它里面）。旧实现里同一条行
 * 有两个兄弟子树，因此"布局事实"要靠"记得写两遍"来成立。现在一次写入就够，
 * 代价是 React 不参与 —— 因此要显式请求一帧（见 `onLiveLaneHeight`）。
 */
import React from "react";

import {
    MIDI_LANE_HEIGHT,
    fitMidiLaneHeights,
    midiLaneHeightBudget,
    updateMidiLane,
    type MidiLaneSpec,
} from "../../../features/midiEditor/lanes";
import type { MidiEditorViewportApi } from "./useMidiViewportState";

export interface MidiLaneStackHeight {
    /** 行栈可用的最大高度（CSS px）。 */
    readonly maxStackPx: number;
    /** 拖动中把每一行的高度直接写进 DOM。 */
    readonly writeLaneHeights: (next: readonly MidiLaneSpec[]) => void;
    /** 拖高：被拖的那一行保持，其它行按预算压缩（不拒绝这一次拖动）。 */
    readonly onLiveLaneHeight: (id: string, heightPx: number) => void;
}

export function useMidiLaneStackHeight(args: {
    readonly areaRef: React.RefObject<HTMLDivElement | null>;
    readonly laneSpecs: readonly MidiLaneSpec[];
    /** 标尺 + 底部滚动条占掉的高度。 */
    readonly chromePx: number;
    readonly viewportApi: MidiEditorViewportApi;
}): MidiLaneStackHeight {
    const { areaRef, chromePx, laneSpecs, viewportApi } = args;
    const [maxStackPx, setMaxStackPx] = React.useState<number>(MIDI_LANE_HEIGHT.max);
    React.useEffect(() => {
        const element = areaRef.current;
        if (!element || typeof ResizeObserver !== "function") return;
        const measure = () => setMaxStackPx(midiLaneHeightBudget(element.clientHeight, chromePx));
        measure();
        const observer = new ResizeObserver(measure);
        observer.observe(element);
        return () => observer.disconnect();
    }, [areaRef, chromePx]);

    const writeLaneHeights = React.useCallback(
        (next: readonly MidiLaneSpec[]) => {
            const root = areaRef.current;
            if (!root) return;
            for (const lane of next) {
                const row = root.querySelector<HTMLElement>(`[data-hs-midi-lane-row="${lane.id}"]`);
                if (row) row.style.height = lane.heightPx + "px";
            }
        },
        [areaRef],
    );

    const onLiveLaneHeight = React.useCallback(
        (id: string, heightPx: number) => {
            const draft = updateMidiLane(laneSpecs, id, { heightPx });
            writeLaneHeights(fitMidiLaneHeights(draft, maxStackPx, id));
            /*
             * 【为什么要请求一帧】行高只写进了 DOM —— React 不参与，因此**没有
             * 任何重渲染**。而值轴刻度也是一块画布，它的重绘只有一个触发点：
             * 这个内核帧。少了这一行，拖动时柱子会跟着 DOM 变形（它是 CSS 高度的
             * 画布），刻度却停在旧位置 —— 那正是用户报的"拖的时候刻度不动，
             * 松手才跳过去"。
             */
            viewportApi.kernel.requestFrame();
        },
        [laneSpecs, maxStackPx, viewportApi, writeLaneHeights],
    );

    return { maxStackPx, writeLaneHeights, onLiveLaneHeight };
}
