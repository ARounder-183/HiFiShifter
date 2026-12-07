/**
 * 行栈：**遍历行带** + 一条横跨整栈的播放头竖线。
 *
 * # 为什么播放头只画一条
 *
 * 行栈里所有行共享**同一个时间轴**（同一份 `scrollLeftPx`、同一份刻度），因此也
 * 共享同一条播放头竖线：它横跨整个行栈，而不是每行各画一条（那样会得到 N 条略微
 * 错开的线 —— N 个 DOM 每帧各写一次 `left`，弱一点的机器上它们会差一帧）。
 *
 * # 为什么竖线外面还有一层裁剪盒
 *
 * 竖线的坐标是**视口坐标**（0 = 时间 0 = 绘图区左缘），而行栈现在从面板左缘开始
 * （左边 56px 是值轴）。因此它被放进一个 `left: AXIS_W` 的盒子：盒子负责偏移，
 * 也负责裁掉"播放头滚出绘图区左侧"的那一截 —— 否则线会压在刻度数字上。
 *
 * # 为什么行高在渲染时再算一次
 *
 * 设置里存的是**每一行的意图**（用户拖到多高）。面板可能比那时矮得多（浮动窗口），
 * 因此渲染前要按预算压一次（`fitMidiLaneHeights`）。拖动期间则由抓手直接写 DOM
 * —— React 不参与，松手才提交。
 */

import React from "react";

import { AXIS_W } from "../pianoRoll/constants";
import { fitMidiLaneHeights } from "../../../features/midiEditor/lanes";
import { useNonPassiveWheel } from "../../../utils/useNonPassiveWheel";
import type { MidiLanesModel } from "./midiModelFacades";
import { MidiLaneRow } from "./MidiLaneRow";

export function MidiLaneStack({
    lanes,
    maxStackPx,
    onLiveHeight,
    playheadLineRef,
}: {
    readonly lanes: MidiLanesModel;
    /** 行栈能占的最大高度（预算，见 `midiLaneHeightBudget`）。 */
    readonly maxStackPx: number;
    /** 拖动中：把每一行的新高度写进 DOM（不提交）。 */
    readonly onLiveHeight: (laneId: string, heightPx: number) => void;
    /** 播放头竖线（由 `MidiPlayheadDriver` 逐帧写入，见该组件头注）。 */
    readonly playheadLineRef?: React.RefObject<HTMLDivElement | null>;
}) {
    const rows = fitMidiLaneHeights(lanes.laneSpecs, maxStackPx);
    /*
     * 【行栈必须自己挂滚轮】它整块都在滚动容器**之外**（下半部分横贯面板），
     * 所以 wheel 事件永远不会冒泡到卷帘的监听器。矩阵里 `controllerLane` 那一组
     * 规则因此曾经是**死代码**：用户在控制器行上滚动，要么滚动整个页面，要么
     * 什么都不发生。
     *
     * 挂载点选行栈根节点：行头、值轴、绘图区、抓手全在它里面，一处覆盖整块。
     * 只读行照常滚轮 / 缩放 —— 滚轮不是写入。
     */
    const attachWheel = useNonPassiveWheel<HTMLDivElement>((event) => {
        lanes.viewportApi.handleSurfaceWheel("controllerLane", event);
    });

    return (
        <div ref={attachWheel} data-hs-midi-lane-stack className="relative w-full select-none">
            {rows.map((spec) => (
                <MidiLaneRow
                    key={spec.id}
                    lanes={lanes}
                    spec={spec}
                    maxStackPx={maxStackPx}
                    onLiveHeight={(heightPx) => onLiveHeight(spec.id, heightPx)}
                />
            ))}
            {/*
             * 与卷帘同一条播放头：同一函数算左缘、同一颜色、同一帧更新。
             * 放在行带**之后**：z-10 的绝对定位层因此压在每一条行带之上。
             */}
            <div
                aria-hidden
                className="pointer-events-none absolute inset-y-0 z-10 overflow-hidden"
                style={{ left: AXIS_W, right: 0 }}
            >
                <div
                    ref={playheadLineRef}
                    data-hs-midi-lane-playhead
                    className="pointer-events-none absolute top-0 bottom-0"
                    style={{ background: "var(--qt-playhead)", display: "none" }}
                />
            </div>
        </div>
    );
}
