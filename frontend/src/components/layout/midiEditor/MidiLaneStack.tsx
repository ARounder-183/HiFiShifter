/**
 * 行栈**右列**：每一行一条 lane 画布，行高与左列逐像素相同。
 *
 * # 为什么播放头只画一条
 *
 * 行栈里所有行共享**同一个时间轴**（同一份 `scrollLeftPx`、同一份刻度），因此也
 * 共享同一条播放头竖线：它横跨整个行栈，而不是每行各画一条（那样会得到 N 条略微
 * 错开的线）。
 *
 * # 为什么行高在渲染时再算一次
 *
 * 设置里存的是**每一行的意图**（用户拖到多高）。面板可能比那时矮得多（浮动窗口），
 * 因此渲染前要按预算压一次（`fitMidiLaneHeights`）。拖动期间则由左列的手柄直接
 * 写 DOM —— React 不参与，松手才提交。
 */

import React from "react";

import { fitMidiLaneHeights } from "../../../features/midiEditor/lanes";
import type { MidiLanesModel } from "./midiModelFacades";
import { MidiVelocityLane } from "./MidiVelocityLane";
import { MidiExpressionLane } from "./MidiExpressionLane";

export function MidiLaneStack({
    lanes,
    maxStackPx,
    playheadLineRef,
}: {
    readonly lanes: MidiLanesModel;
    /** 行栈能占的最大高度（预算，见 `midiLaneHeightBudget`）。 */
    readonly maxStackPx: number;
    /** 播放头竖线（由 `MidiPlayheadDriver` 逐帧写入，见该组件头注）。 */
    readonly playheadLineRef?: React.RefObject<HTMLDivElement | null>;
}) {
    const ticks = lanes.viewportApi.timelineTicks;
    const rows = fitMidiLaneHeights(lanes.laneSpecs, maxStackPx);
    return (
        <div data-hs-midi-lane-stack className="relative h-full w-full overflow-hidden">
            {/* 与卷帘同一条播放头：同一函数算左缘、同一颜色、同一帧更新。 */}
            <div
                ref={playheadLineRef}
                data-hs-midi-lane-playhead
                aria-hidden
                className="pointer-events-none absolute top-0 bottom-0 z-10"
                style={{
                    width: 1 / (window.devicePixelRatio || 1),
                    background: "var(--qt-playhead)",
                    display: "none",
                }}
            />
            {rows.map((spec) => (
                <div
                    key={spec.id}
                    data-hs-midi-lane-row={spec.id}
                    data-hs-midi-lane-surface="right"
                    /* 每条行都有上边线（含第一条）：它是行与行、卷帘与行栈之间的同一条线，
                       左列与右列用**同一个** class，因此两边逐像素对齐。 */
                    className="relative w-full overflow-hidden border-t border-qt-border"
                    style={{ height: spec.heightPx }}
                >
                    {/*
                     * 32px 的折叠行仍画数据（1px 值线/极简柱），只由标签层隐藏文字。
                     * 旧实现整行不画，用户会以为数据为空。
                     */}
                    {spec.heightPx <= 0 ? null : spec.source.kind === "velocity" ? (
                        <MidiVelocityLane
                            ticks={ticks}
                            readNotes={lanes.readDisplayNotes}
                            readSelected={lanes.readSelected}
                            colors={lanes.colors}
                            fontFamily={lanes.fontFamily}
                            readViewport={lanes.readViewport}
                            subscribePaint={lanes.subscribePaint}
                            onPointerDown={(event) => lanes.onLanePointerDown(spec, event)}
                            onPointerMove={(event) => lanes.onLanePointerMove(spec, event)}
                            onPointerLeave={() => lanes.onLanePointerLeave(spec)}
                            onDoubleClick={(event) => lanes.onLaneDoubleClick(spec, event)}
                            onContextMenu={(event) => lanes.onLaneContextMenu(spec, event)}
                        />
                    ) : (
                        <MidiExpressionLane
                            ticks={ticks}
                            readEvents={() => lanes.readExpressionEvents(spec)}
                            readNotes={lanes.readDisplayNotes}
                            readSelected={lanes.readSelected}
                            source={spec.source}
                            channel={spec.channel}
                            colors={lanes.colors}
                            fontFamily={lanes.fontFamily}
                            readViewport={lanes.readViewport}
                            subscribePaint={lanes.subscribePaint}
                            readOnly={lanes.laneReadonlyFor(spec)}
                            onPointerDown={(event) => lanes.onLanePointerDown(spec, event)}
                            onPointerMove={(event) => lanes.onLanePointerMove(spec, event)}
                            onPointerLeave={() => lanes.onLanePointerLeave(spec)}
                            onDoubleClick={(event) => lanes.onLaneDoubleClick(spec, event)}
                            onContextMenu={(event) => lanes.onLaneContextMenu(spec, event)}
                        />
                    )}
                </div>
            ))}
        </div>
    );
}
