/**
 * 控制器**行栈**：行带、头部、抓手、值轴画布与播放头竖线。
 *
 * 一条行是一棵子树：头部横贯整宽，下面是「值轴 56px + 绘图区」。对齐不是需要维护
 * 的事实，而是结构上不可能不成立。
 */
import React from "react";
import { ChevronDownIcon } from "@radix-ui/react-icons";

import { AXIS_W } from "../pianoRoll/constants";
import {
    fitMidiLaneHeights,
    fittedLaneHeight,
    updateMidiLane,
    MIDI_LANE_HEADER_PX,
    MIDI_LANE_HEIGHT,
    type MidiLaneSource,
    type MidiLaneSpec,
} from "../../../features/midiEditor/lanes";
import { useNonPassiveWheel } from "../../../utils/useNonPassiveWheel";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";
import { midiLaneLabel } from "../../../features/midiEditor/labels";
import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { PanelToolbarTextButton } from "../shared/PanelToolbar";
import { DockGutter } from "../../dock/DockGutter";
import { useCanvasLayer, type CanvasFrame } from "../shared/canvasLayer";
import type { MidiEditorColors } from "./midiEditorColors";
import type { MidiLanesModel } from "./midiModelTypes";
import { MidiVelocityLane } from "./MidiVelocityLane";
import { MidiExpressionLane } from "./MidiExpressionLane";
import { buildMidiLaneStackMenu } from "./midiLaneMenu";
import { MIDI_LANE_GRIP_PX } from "./midiLaneGeometry";
import { drawLaneAxis, laneAxisSurface } from "./laneAxis";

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

/**
 * 拖高手柄：居中在这一行**顶边**上的 6px 带（上下各 3px）。
 *
 * 【为什么它比行带高出去】分隔线是两行共有的：用户抓的是那条线，不是"上面那行的
 * 最下面 3px"。把命中区只放在一侧，就会出现"从上往下抓能拖、从下往上抓不能"。
 *
 * 【为什么它的包含块必须是行带】`left-0 right-0` 的宽度来自包含块。挂在一个
 * 56px 的窄列里，它就是"左上角一个很短的抓手"（用户报的原始现象）。
 */
export function LaneGrip({
    spec,
    onLive,
    onCommit,
    label,
}: {
    readonly spec: MidiLaneSpec;
    readonly onLive: (heightPx: number) => void;
    readonly onCommit: (heightPx: number) => void;
    readonly label: string;
}) {
    return (
        <div
            data-hs-midi-lane-grip={spec.id}
            className="absolute left-0 right-0 z-30"
            style={{ top: -MIDI_LANE_GRIP_PX / 2, height: MIDI_LANE_GRIP_PX }}
        >
            <DockGutter
                dir="row"
                sign={-1}
                value={spec.heightPx}
                min={MIDI_LANE_HEIGHT.min}
                /*
                 * 上限是**单行**的物理上限，不是行栈预算。
                 *
                 * 【为什么不是预算】预算随面板高度变化：面板矮时它可能只有 60px，
                 * 于是用户把力度行往上拖，手柄在 60px 处停住 —— 而屏幕下方明明还有
                 * 空间。超出预算的部分由提交时的 `fitMidiLaneHeights` 压到当前预算
                 * （见 `MidiLaneRow.commitHeight`），拖动本身永远不该被拒绝。
                 */
                max={MIDI_LANE_HEIGHT.max}
                label={label}
                onLive={onLive}
                onCommit={onCommit}
                onReset={() => onCommit(MIDI_LANE_HEIGHT.default)}
            />
        </div>
    );
}

/**
 * 一条行带的头部：名字 + chevron，横贯整宽。
 *
 * 左键与右键都打开**这一行**的菜单：它本身就是下拉（带 chevron），没有"那件事"可做。
 */
export function MidiLaneHeader({
    lanes,
    spec,
}: {
    readonly lanes: MidiLanesModel;
    readonly spec: MidiLaneSpec;
}) {
    const anchorRef = React.useRef<HTMLButtonElement | null>(null);
    const menuRef = React.useRef<HTMLDivElement | null>(null);
    const [open, setOpen] = React.useState(false);
    const { t, tVars } = lanes;

    const readonly = lanes.laneReadonlyFor(spec);
    const label = midiLaneLabel(t, tVars, spec.source, spec.channel);
    /*
     * 【tooltip 只写"这是什么"与"为什么不能改"】它曾经是「行菜单」—— 一个把"左边
     * 那个按钮叫什么"再说一遍的空话（可见的 chevron 已经在说"这里能展开"）。
     *
     * 手势语法**不写在这里**（G-NO-PROSE-TOOLTIP）：一句 20 字的手势说明是一条
     * 说明书，而用户读它的时机恰好是他已经在操作的时候。空行里的那行提示（见
     * `MidiExpressionLane` 的 emptyHint）在他真正需要的时候才出现，且不占 chrome。
     */
    const tooltip = readonly
        ? (lanes.laneReadonlyReasonFor(spec) ?? t("midi_expression_readonly"))
        : undefined;

    const items: AppMenuItemSpec[] = buildMidiLaneStackMenu({
        lanes: lanes.laneSpecs,
        laneVisible: lanes.laneVisible,
        expressionRoundTrip: lanes.expressionRoundTrip,
        targetLaneId: spec.id,
        t,
        tVars,
        runCommand: lanes.runMenuCommand,
    });

    return (
        <div
            data-hs-midi-lane-head={spec.id}
            className="flex shrink-0 items-center bg-qt-window pl-1"
            style={{ height: MIDI_LANE_HEADER_PX }}
        >
            <span
                data-hs-context-menu
                onContextMenu={(event) => {
                    event.preventDefault();
                    setOpen(true);
                }}
            >
                <PanelToolbarTextButton
                    buttonRef={anchorRef}
                    label={label}
                    tooltip={tooltip}
                    active={open}
                    size="micro"
                    /*
                     * 【为什么没有锁图标】只读这件事由 tooltip（含原因）与菜单里的
                     * 禁用项表达 —— 它们说的是同一件事，而且不占宽度。头部虽然已经
                     * 横贯整宽，也没有理由为一条重复的信息付出一枚图标的位置。
                     */
                    /* 12px 是图标档的下限：10px 的 chevron 在 24px 行里读成一个点。 */
                    trailing={<ChevronDownIcon width={12} height={12} aria-hidden />}
                    className="max-w-full justify-start gap-1 px-1"
                    onClick={() => setOpen((value) => !value)}
                />
            </span>
            <AppAnchoredMenu
                open={open}
                anchorRef={anchorRef}
                menuRef={menuRef}
                items={items}
                onClose={() => setOpen(false)}
                ariaLabel={t("midi_lane_menu")}
            />
        </div>
    );
}

export function MidiLaneAxisCanvas({
    source,
    colors,
    fontFamily,
    subscribePaint,
}: {
    readonly source: MidiLaneSource;
    readonly colors: MidiEditorColors;
    /** 用户选择的字体族（与卷帘、参数编辑器同一份）。 */
    readonly fontFamily: string;
    readonly subscribePaint: (listener: () => void) => () => void;
}) {
    const lineColor = colors.laneGrid;
    const textColor = colors.laneScaleText;
    const paint = React.useCallback(
        (frame: CanvasFrame) => {
            drawLaneAxis(frame.ctx, laneAxisSurface({ heightPx: frame.height, source }), {
                color: textColor,
                lineColor,
                fontFamily,
                dpr: frame.dpr,
            });
        },
        [fontFamily, lineColor, source, textColor],
    );
    const { canvasRef } = useCanvasLayer({ data: null, paint, subscribe: subscribePaint });
    return (
        <canvas
            ref={canvasRef}
            data-hs-midi-lane-axis-canvas
            className="absolute inset-0 h-full w-full"
            aria-hidden
        />
    );
}
