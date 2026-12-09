/**
 * 控制器行栈的**高度预算**：面板物理高度减去 chrome，再解一次固定点，得到
 * "行栈最多占卷帘的 `MIDI_LANE_MAX_SHARE`"（I301）。
 *
 * # 为什么不再只减 chrome
 *
 * 旧实现扣 160px 留给卷帘，于是 220px 的面板只剩约 60px 给整栈控制器行：用户想把
 * 力度行拖高，手柄却在中途停住。改成"只减 chrome"之后那个限制确实没了，但换来了
 * 另一个极端：**行栈可以吃掉整个面板**，卷帘被压成 0 —— 用户看到一条空行比他的
 * 音符还大，而且没有任何东西阻止他拖到那一步。
 *
 * 现在上限由 `laneStackBudget` 给：行栈 ≤ 卷帘 × 0.4。它既不是"产品限制"（那个
 * 160px 是拍出来的），也不是"什么都不管"（那会让卷帘消失），而是从
 * "卷帘是主体、行栈是附属"这条关系里解出来的。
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
    midiLaneStackHeightPx,
    updateMidiLane,
    type MidiLaneSpec,
} from "../../../features/midiEditor/lanes";
import { laneStackBudget, laneStackFitsRoll } from "./midiEditorGeometry";
import type { MidiEditorViewportApi } from "./useMidiViewportState";

export interface MidiLaneStackHeight {
    /** 行栈可用的最大高度（CSS px）。 */
    readonly maxStackPx: number;
    /**
     * 面板减 chrome 之后的可分配高度（卷帘 + 行栈）。
     *
     * 【为什么要暴露它】I301 的判据两侧都在这条式子里；把它藏起来，判据就只能
     * 在别处用面板高度重算一遍 —— 那会变成第二份 `panel − chrome`。
     */
    readonly availablePx: number;
    /**
     * 当前行栈是否仍满足 `stack ≤ roll × 0.4`（I301）。
     *
     * 面板矮到 `laneCount × tight` 都放不下时它是 `false` —— 那不是缺陷，
     * 是"这个面板装不下四条行"的事实；浏览器验收据此区分两种情况。
     */
    readonly laneBudgetOk: boolean;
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
    const [availablePx, setAvailablePx] = React.useState<number>(0);
    React.useEffect(() => {
        const element = areaRef.current;
        if (!element || typeof ResizeObserver !== "function") return;
        const measure = () => {
            const panelHeightPx = element.clientHeight;
            setAvailablePx(midiLaneHeightBudget(panelHeightPx, chromePx));
            setMaxStackPx(laneStackBudget({ panelHeightPx, chromePx }));
        };
        measure();
        const observer = new ResizeObserver(measure);
        observer.observe(element);
        return () => observer.disconnect();
    }, [areaRef, chromePx]);

    /*
     * I301 的**唯一**判据在这里算一次。
     *
     * 【为什么在 hook 里而不是渲染侧】渲染侧拿到的每一行高度已经是被压过的结果，
     * 那时再判断"压得对不对"要重新累加一遍；而这里刚好同时握着 available 与
     * 预算 —— 一次算术，一个结论。
     *
     * 未量到（`availablePx === 0`）时回答 `true`：首帧不该报"超了"。
     */
    const laneBudgetOk =
        availablePx <= 0 ||
        laneStackFitsRoll(
            availablePx,
            midiLaneStackHeightPx(fitMidiLaneHeights(laneSpecs, maxStackPx)),
        );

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

    return { maxStackPx, availablePx, laneBudgetOk, writeLaneHeights, onLiveLaneHeight };
}
