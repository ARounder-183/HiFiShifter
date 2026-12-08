/**
 * 一条控制器行 = **一条行带**（lane band）。
 *
 * # 结构（三段，横贯整宽）
 *
 * ```text
 * ┌───────────────────────────────────────────────────────────────┐
 * │ 力度 ⌄                                                        │ ← 头部（MIDI_LANE_HEADER_PX，与工具条按钮同高）
 * ├───────┬───────────────────────────────────────────────────────┤
 * │ 127 ──┼───────────────────────────────────────────────────────│ ← 值轴 56px + 绘图区
 * │  64 ──┼───────────────────────────────────────────────────────│
 * │   0 ──┼───────────────────────────────────────────────────────│
 * └───────────────────────────────────────────────────────────────┘
 *    ↑ 抓手：顶边一条整宽 6px 的带（上下各 3px 跨在这条线上）
 * ```
 *
 * # 为什么一条行必须是一个 DOM 节点
 *
 * 旧实现把同一条行拆成**两个**兄弟子树：左列一排标签、右列一排画布，靠"两边写
 * 同一个 `heightPx` + 同一条 `border-t`"逐像素对齐。于是一个布局事实要靠"记得
 * 写两遍"来成立（拖动时 `writeLaneHeights` 要遍历两个 surface），而只要一边多出
 * 1px，第 N 行的刻度就与第 N 行的柱子错开。
 *
 * 现在只有**一棵**子树：对齐不再是需要维护的事实，而是不可能不成立。
 *
 * # 为什么抓手是行带的直接子元素
 *
 * `absolute left-0 right-0` 的宽度由**包含块**决定。它以前挂在 56px 的左列行里，
 * 于是抓手只有 56px 长（用户报的"左上角一个很短的抓手"）。行带整宽 ⇒ 抓手整宽。
 *
 * 【为什么行带不能 `overflow-hidden`】抓手是 6px 的带、上下各 3px 越出行带边界；
 * 行带一旦裁剪，第一条行的抓手就只剩一半。裁剪的责任交给**绘图区自己**。
 */
import React from "react";

import { AXIS_W } from "../pianoRoll/constants";
import {
    fittedLaneHeight,
    updateMidiLane,
    type MidiLaneSpec,
} from "../../../features/midiEditor/lanes";
import type { MidiLanesModel } from "./midiModelFacades";
import { MidiLaneAxisCanvas } from "./MidiLaneAxisCanvas";
import { LaneGrip, MidiLaneHeader } from "./MidiLaneLabel";
import { MidiVelocityLane } from "./MidiVelocityLane";
import { MidiExpressionLane } from "./MidiExpressionLane";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";

/** 通道色条的宽度（CSS px）：整行高、贴左缘。 */
const LANE_CHANNEL_STRIPE_PX = 2;

export function MidiLaneRow({
    lanes,
    spec,
    maxStackPx,
    onLiveHeight,
}: {
    readonly lanes: MidiLanesModel;
    readonly spec: MidiLaneSpec;
    /** 行栈当前的高度预算：提交前把高度夹到它，**屏幕上的值 = 存进去的值**。 */
    readonly maxStackPx: number;
    /** 拖动中：把每一行的新高度写进 DOM（不提交）。 */
    readonly onLiveHeight: (heightPx: number) => void;
}) {
    const ticks = lanes.viewportApi.timelineTicks;

    /**
     * 提交一次行高：**先夹到当前预算，再存**（`fittedLaneHeight` 是唯一算法）。
     *
     * 【为什么不能直接存 320】拖动时手柄只受单行物理上限约束（那是刻意的：面板
     * 矮时也不该拒绝这一次拖动）。但存进去的如果是 320，渲染时又会被
     * `fitMidiLaneHeights` 压回预算 —— 用户松手看到行高**回弹**，而设置里留下
     * 一个屏幕从未显示过的数。
     */
    const commitHeight = React.useCallback(
        (heightPx: number) => {
            const fitted = fittedLaneHeight(
                updateMidiLane(lanes.laneSpecs, spec.id, { heightPx }),
                maxStackPx,
                spec.id,
            );
            lanes.setLaneHeight(spec.id, fitted ?? heightPx);
        },
        [lanes, maxStackPx, spec.id],
    );

    return (
        <div
            data-hs-midi-lane-row={spec.id}
            /* 每条行都有上边线（含第一条）：它是行与行、卷帘与行栈之间的同一条线。 */
            className="relative flex flex-col border-t border-qt-border"
            style={{ height: spec.heightPx }}
        >
            {/*
             * 通道色条：整行高、贴左缘 2px。
             *
             * 【为什么不是头部按钮里的色点】色点占掉了标签的横向空间，而且它只能说
             * "按钮上有一个颜色"，说不出"这一整行都是这个通道"。整行高的色条两个
             * 问题一起解决 —— 它也终于不再和名字抢那 56px。
             *
             * 【为什么 channel 为 null 时不画】null = 全部通道。画一个"通道 1"的
             * 颜色是在说谎。
             */}
            {spec.channel != null ? (
                <span
                    aria-hidden
                    data-hs-midi-lane-channel
                    className="pointer-events-none absolute inset-y-0 left-0 z-10"
                    style={{
                        width: LANE_CHANNEL_STRIPE_PX,
                        background: midiChannelPaint(spec.channel, lanes.isDark ? "dark" : "light")
                            .chip,
                    }}
                />
            ) : null}

            <MidiLaneHeader lanes={lanes} spec={spec} />

            {/* 主体：值轴 56px + 绘图区 flex-1。两者逐像素等高（同一个 flex 行）。 */}
            <div className="flex min-h-0 flex-1">
                <div
                    data-hs-midi-lane-axis
                    className="relative shrink-0 bg-qt-window"
                    style={{ width: AXIS_W }}
                >
                    <MidiLaneAxisCanvas
                        source={spec.source}
                        colors={lanes.colors}
                        fontFamily={lanes.fontFamily}
                        subscribePaint={lanes.subscribePaint}
                    />
                </div>
                {/*
                 * 绘图区自己裁剪：柱子 / 曲线不得画到值轴上，而**行带**必须留着
                 * overflow 给抓手越界（见头注）。
                 */}
                <div data-hs-midi-lane-plot className="relative min-w-0 flex-1 overflow-hidden">
                    {spec.source.kind === "velocity" ? (
                        <MidiVelocityLane
                            ticks={ticks}
                            readNotes={lanes.readDisplayNotes}
                            readSelected={lanes.readSelected}
                            colors={lanes.colors}
                            readViewport={lanes.readViewport}
                            subscribePaint={lanes.subscribePaint}
                            readOnly={lanes.laneReadonlyFor(spec)}
                            onPointerDown={(event) => lanes.onLanePointerDown(spec, event)}
                            onPointerMove={(event) => lanes.onLanePointerMove(spec, event)}
                            onPointerLeave={() => lanes.onLanePointerLeave(spec)}
                            onDoubleClick={(event) => lanes.onLaneDoubleClick(spec, event)}
                            onContextMenu={(event) => lanes.onLaneContextMenu(spec, event)}
                            /*
                             * 键盘路径：与控制器行**同一份契约**（I126）。
                             * 两条行栈的 a11y 属性必须成对出现 —— 只有一条可 Tab
                             * 的行栈，等于"这个面板有一半能用键盘"。
                             */
                            onKeyDown={(event) => lanes.onLaneKeyDown(spec, event)}
                            ariaLabel={lanes.t("midi_lane_editor")}
                        />
                    ) : (
                        <MidiExpressionLane
                            ticks={ticks}
                            readEvents={() => lanes.readExpressionEvents(spec)}
                            source={spec.source}
                            channel={spec.channel}
                            colors={lanes.colors}
                            readViewport={lanes.readViewport}
                            subscribePaint={lanes.subscribePaint}
                            readOnly={lanes.laneReadonlyFor(spec)}
                            readSelectedPointIndex={() => lanes.readSelectedPointIndex(spec)}
                            readHoverPointIndex={() => lanes.readHoverPointIndex(spec)}
                            onPointerDown={(event) => lanes.onLanePointerDown(spec, event)}
                            onPointerMove={(event) => lanes.onLanePointerMove(spec, event)}
                            onPointerLeave={() => lanes.onLanePointerLeave(spec)}
                            onDoubleClick={(event) => lanes.onLaneDoubleClick(spec, event)}
                            onContextMenu={(event) => lanes.onLaneContextMenu(spec, event)}
                            onKeyDown={(event) => lanes.onLaneKeyDown(spec, event)}
                            ariaLabel={lanes.t("midi_lane_editor")}
                            emptyHint={lanes.t("midi_lane_edit_hint")}
                            fontFamily={lanes.fontFamily}
                        />
                    )}
                </div>
            </div>

            <LaneGrip
                spec={spec}
                onLive={onLiveHeight}
                onCommit={commitHeight}
                label={lanes.t("midi_lane_resize")}
            />
        </div>
    );
}
