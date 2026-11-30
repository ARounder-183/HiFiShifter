/**
 * 卷帘的 DOM 结构：角框 + 琴键列 + 标尺 + 原生 scroller（sticky 视口）+ lane + 自绘滚动条。
 *
 * # 结构与参数编辑器**逐像素同构**
 *
 * 同一套骨架（左列 56px、标尺 48px、底部 8px 自绘滚动条、sticky 视口 + spacer），
 * 因此两个面板并排时标尺基线、网格竖线、播放头、滚动条都对齐。
 *
 * # 为什么 sticky 视口里不再套第二层滚动
 *
 * 内容层（`BackgroundGrid` / 音符画布）画在 sticky 层里、按**视口坐标**绘制，
 * 滚动只改投影不移动 DOM。这是参数编辑器的做法，也是"滚动时文字不重栅格化"的前提。
 * spacer 只负责提供滚动范围（宽 = 内容宽、高 = 128 行）。
 */

import React from "react";
import { Flex, Box } from "@radix-ui/themes";

import { BackgroundGrid, TimeRuler } from "../timeline";
import { timeRulerHeightPx } from "../timeline/rulerHeight";
import { AXIS_W, PARAM_EDITOR_BOTTOM_BAR_PX } from "../pianoRoll/constants";
import { useNonPassiveWheel } from "../../../utils/useNonPassiveWheel";
import { useAppSelector } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import { MidiEditorKeys } from "./MidiEditorKeys";
import { MidiEditorNotesCanvas, type MidiNotesCanvasData } from "./MidiEditorNotesCanvas";
import { MIDI_LANE_HEIGHT_PX, MidiEditorLane, MidiLaneLabel } from "./MidiEditorLane";
import type { MidiEditorModel } from "./useMidiEditorModel";
import { resolveMidiChannelColor } from "./midiEditorColors";
import { contentHeightPx } from "./midiViewport";

export function MidiEditorArea({ model }: { model: MidiEditorModel }) {
    const {
        colors,
        isDark,
        grid,
        timeContext,
        editorTempoMap,
        viewportApi,
        readViewport,
        subscribePaint,
        draftRef,
        marqueeRef,
        snapGuideRef,
        readoutRef,
        selection,
        ghostNotes,
        showGhosts,
        consumeWindow,
        playheadSourceSec,
        waveform,
        snapshot,
        notes,
        lane,
        onCanvasPointerDown,
        onCanvasPointerMove,
        onCanvasPointerLeave,
        onCanvasDoubleClick,
        onCanvasContextMenu,
        onRulerSeek,
        seekClipEdge,
    } = model;

    const { tf } = useI18n();
    const tempoMap = editorTempoMap;
    const tempoMapVisible = useAppSelector((state) => state.session.tempoMapVisible);
    const snapEnabled = useAppSelector((state) => state.session.snapEnabled);
    const timelineSnap = useAppSelector((state) => state.session.timelineSnap);
    const primaryUnit = useAppSelector((state) => state.session.primaryTimeUnit);
    const secondaryUnit = useAppSelector((state) => state.session.secondaryTimeUnit);
    const project = useAppSelector((state) => state.session.project);

    const showTempoRow = Boolean(tempoMap && tempoMap.points.length > 0 && tempoMapVisible);
    const rulerHeight = timeRulerHeightPx(showTempoRow);
    const laneVisible = lane !== "none";

    const canvasData: MidiNotesCanvasData = React.useMemo(
        () => ({
            readNotes: () => draftRef.current ?? notes,
            selectedIds: selection,
            ghostNotes,
            audibleChannels: snapshot?.data.preview.channels ?? 0xffff,
            colors,
            showGhosts,
            consumeWindow,
            playheadSourceSec,
            waveform,
            readMarquee: () => marqueeRef.current,
            readSnapGuide: () => snapGuideRef.current,
            // 通道身份色与参数编辑器的 MIDI 音符层同源（同一份 16 色调色板）。
            channelColor: (channel: number) => resolveMidiChannelColor(channel, isDark),
        }),
        [
            colors,
            consumeWindow,
            draftRef,
            ghostNotes,
            isDark,
            marqueeRef,
            notes,
            playheadSourceSec,
            selection,
            showGhosts,
            snapshot?.data.preview.channels,
            snapGuideRef,
            waveform,
        ],
    );

    /*
     * 滚动容器内的按键：**只有翻页与首尾**。
     *
     * 【为什么方向键不在这里】全局的 window keydown 捕获先命中 midiEditor.nudge*
     * 并 stopPropagation，这里的 ArrowLeft/Right 分支永远不会执行（旧实现里它是
     * 死代码）。"无选区时滚动视图"因此必须由 nudge 命令自己完成 —— 见
     * useMidiEditorModel 的 nudgeLeft/nudgeRight/nudgeUp/nudgeDown。
     *
     * 【为什么 Home/End 在这里】它们不参与全局快捷键，且语义就是"这个滚动容器
     * 的两端"；交给 scroller 可以顺带拿到"焦点在卷帘里"这一前提。
     */
    const onScrollerKeyDown = React.useCallback(
        (event: React.KeyboardEvent<HTMLDivElement>) => {
            const view = readViewport();
            switch (event.key) {
                case "PageUp":
                    viewportApi.scrollBy(0, -view.viewportHeightPx * 0.9);
                    break;
                case "PageDown":
                    viewportApi.scrollBy(0, view.viewportHeightPx * 0.9);
                    break;
                case "Home":
                    seekClipEdge("start");
                    break;
                case "End":
                    seekClipEdge("end");
                    break;
                default:
                    return;
            }
            event.preventDefault();
            event.stopPropagation();
        },
        [readViewport, seekClipEdge, viewportApi],
    );

    /*
     * 滚轮：**必须用非被动监听**。
     *
     * React 在 root 上把 wheel 注册为 passive，合成事件里的 preventDefault() 是空操作，
     * 于是"Ctrl+滚轮缩放"会同时缩放并滚动页面。这里挂原生非被动监听，分类逻辑
     * 在 useMidiEditorViewport.handleRollWheel 里（与标尺共用一份判据）。
     */
    const attachWheel = useNonPassiveWheel<HTMLDivElement>((event) => {
        viewportApi.handleRollWheel(event);
    });
    const setScroller = React.useCallback(
        (element: HTMLDivElement | null) => {
            viewportApi.scrollerRef.current = element;
            attachWheel(element);
        },
        [attachWheel, viewportApi.scrollerRef],
    );

    return (
        <Flex className="relative min-h-0 flex-1 overflow-hidden">
            {/* 左列：角框 + 琴键 + lane 标签。
                底部预留自绘横向滚动条那一行 —— 不预留的话琴键列会比卷帘高 8px，
                它下面的 lane 标签也跟着低 8px，"两个面板同构"当场破功。 */}
            <Flex
                direction="column"
                className="shrink-0"
                style={{ paddingBottom: PARAM_EDITOR_BOTTOM_BAR_PX }}
            >
                <Box
                    className="bg-qt-window border-b border-r border-qt-border"
                    style={{ width: AXIS_W, height: rulerHeight }}
                />
                <div
                    className="relative min-h-0 flex-1 border-r border-qt-border bg-qt-window"
                    style={{ width: AXIS_W }}
                >
                    <MidiEditorKeys
                        isDark={isDark}
                        readViewport={readViewport}
                        subscribePaint={subscribePaint}
                        onCenterPitch={viewportApi.centerOnPitch}
                    />
                </div>
                {laneVisible ? (
                    <div
                        className="relative shrink-0 border-t border-r border-qt-border bg-qt-window"
                        style={{ width: AXIS_W, height: MIDI_LANE_HEIGHT_PX }}
                    >
                        <MidiLaneLabel model={model} />
                    </div>
                ) : null}
            </Flex>

            {/* 右列：标尺 + 卷帘 + lane（滚动条是**外层**的绝对定位浮层，见下） */}
            <Flex
                direction="column"
                className="min-w-0 flex-1 select-none"
                style={{ paddingBottom: PARAM_EDITOR_BOTTOM_BAR_PX }}
            >
                <div className="relative shrink-0">
                    <TimeRuler
                        scrollLeft={viewportApi.viewport.scrollLeftPx}
                        scrollLeftLive={viewportApi.readScrollLeft}
                        tickWindowAnchorPx={viewportApi.viewport.scrollLeftPx}
                        ticks={viewportApi.timelineTicks}
                        pxPerSec={viewportApi.pxPerSec}
                        viewportWidth={viewportApi.canvasWidthPx}
                        playheadSec={
                            playheadSourceSec == null ? Number.NEGATIVE_INFINITY : playheadSourceSec
                        }
                        positionPlayheadFromProps={false}
                        contentRef={viewportApi.rulerContentRef}
                        timeContext={timeContext}
                        primaryUnit={primaryUnit}
                        secondaryUnit={secondaryUnit}
                        onMouseDown={() => {
                            /* 定位由 onMouseDownAtSec 处理（它拿到的是精确秒）。 */
                        }}
                        onMouseDownAtSec={(sec) => onRulerSeek(sec)}
                        onRulerWheel={viewportApi.handleRulerWheel}
                        t={tf}
                        tempoMap={tempoMap}
                        tempoMapVisible={tempoMapVisible}
                        grid={grid}
                        snapEnabled={snapEnabled}
                        timelineSnap={timelineSnap}
                        fallbackDenominator={project.timeSignatureDenominator}
                    />
                </div>

                <div className="relative min-h-0 flex-1">
                    <div
                        ref={setScroller}
                        className="absolute inset-0 hide-scrollbar overflow-scroll bg-qt-graph-bg outline-hidden focus:outline-hidden"
                        data-hs-midi-scroller
                        /* 调试出口：浏览器门禁读它断言"画布尺寸 === 绘制尺寸"。 */
                        data-midi-px-per-sec={viewportApi.pxPerSec}
                        data-midi-row-height={viewportApi.rowHeightPx}
                        tabIndex={0}
                        onScroll={viewportApi.onScroll}
                        onKeyDown={onScrollerKeyDown}
                    >
                        {/*
                         * sticky 视口层：**尺寸由 CSS 决定，不由 React state 决定**。
                         *
                         * 【为什么不能写 style={{width, height}}】那两个值来自"量测结果"，
                         * 而量测又来自这一层的父节点 —— 循环定义。初值 0 ⇒ 层塌成 1×1 ⇒
                         * 网格、音符、框选全部画在 1×1 里，用户看到的正是"卷帘一片空白，
                         * 只有力度柱还在"（力度 lane 在 sticky 层之外，用 CSS 高度）。
                         * 改成 h-full w-full 之后，"量测失败"最多让刻度窗口算错，
                         * 不可能再把内容画进一个 1px 的盒子里。
                         *
                         * 镜像（canvasWidthPx/HeightPx）此后只服务三件事：刻度窗口、
                         * 滚动条拇指、spacer 的高度补偿。
                         */}
                        <div
                            className="sticky left-0 top-0 h-full w-full overflow-hidden"
                            data-hs-midi-viewport
                        >
                            <div className="relative h-full w-full">
                                <BackgroundGrid
                                    contentWidth={viewportApi.viewport.contentWidthPx}
                                    contentHeight={Math.max(1, viewportApi.canvasHeightPx)}
                                    viewportWidth={Math.max(1, viewportApi.canvasWidthPx)}
                                    scrollLeft={viewportApi.viewport.scrollLeftPx}
                                    pxPerBeat={Math.max(
                                        1e-9,
                                        (60 / Math.max(1, timeContext.bpm)) * viewportApi.pxPerSec,
                                    )}
                                    grid={grid}
                                    beatsPerBar={timeContext.beatsPerBar}
                                    visible={timelineSnap.gridVisible}
                                    minSpacingPx={timelineSnap.gridMinSpacingPx}
                                    swingPercent={
                                        timelineSnap.swingEnabled ? timelineSnap.swingPercent : 0
                                    }
                                    ticks={viewportApi.timelineTicks}
                                    sticky
                                />
                                <MidiEditorNotesCanvas
                                    data={canvasData}
                                    readViewport={readViewport}
                                    subscribePaint={subscribePaint}
                                    onPointerDown={onCanvasPointerDown}
                                    onPointerMove={onCanvasPointerMove}
                                    onPointerLeave={onCanvasPointerLeave}
                                    onDoubleClick={onCanvasDoubleClick}
                                    onContextMenu={onCanvasContextMenu}
                                />
                                {model.loading ? (
                                    <div className="absolute inset-0 z-10 grid place-items-center bg-black/25 text-qt-sm text-qt-text">
                                        {model.t("midi_loading")}
                                    </div>
                                ) : null}
                                {/* 拖动读数气泡：位置由手势层命令式写入（合成层
                                    transform），因此逐帧更新不会让文字重栅格化。 */}
                                <div
                                    ref={readoutRef}
                                    className="pointer-events-none absolute left-0 top-0 z-20 rounded px-2 py-1 text-qt-xs leading-none tabular-nums"
                                    style={{
                                        display: "none",
                                        whiteSpace: "nowrap",
                                        background: colors.readoutBackground,
                                        color: colors.readoutText,
                                        willChange: "transform",
                                    }}
                                    aria-hidden
                                />
                            </div>
                        </div>

                        {/*
                         * spacer：只提供滚动范围，实际绘制固定在 sticky 视口层。
                         *
                         * 【为什么高度要减去视口高】`position: sticky` 的元素**仍占布局位置**
                         * （不像 fixed）。内容高度 = sticky 层高（= 视口高）+ spacer 高，
                         * 若 spacer 仍写整份内容高，原生滚动范围就多出整整一屏 ——
                         * 用户能滚到音高 0 以下的空白区，自绘拇指也会算到 148% 的进度。
                         * 减去视口高之后，原生 `max(scrollTop)` 恰好等于
                         * `contentHeightPx - viewportHeightPx`，与 `clampScrollTopPx` 同值。
                         */}
                        <div
                            className="relative"
                            style={{
                                width: viewportApi.viewport.contentWidthPx,
                                height: Math.max(
                                    0,
                                    contentHeightPx(viewportApi.viewport) -
                                        viewportApi.canvasHeightPx,
                                ),
                                pointerEvents: "none",
                            }}
                            aria-hidden
                        />
                    </div>

                    {/* 竖直滚动条（右缘，覆盖在卷帘上） */}
                    <div
                        ref={viewportApi.vScrollbarTrackRef}
                        data-hs-scrollbar="1"
                        className="absolute right-0 top-0 z-20 w-2 cursor-default"
                        style={{ bottom: PARAM_EDITOR_BOTTOM_BAR_PX }}
                    >
                        <div
                            ref={viewportApi.vScrollbarThumbRef}
                            data-hs-scrollbar="1"
                            className="absolute left-0 w-full cursor-grab rounded-full bg-(--qt-scrollbar-thumb)"
                        />
                    </div>
                </div>

                {laneVisible ? (
                    <div
                        className="relative shrink-0 border-t border-qt-border bg-qt-window"
                        style={{ height: MIDI_LANE_HEIGHT_PX }}
                    >
                        <MidiEditorLane model={model} />
                    </div>
                ) : null}
            </Flex>

            {/*
             * 水平滚动条：**整块区域的绝对定位浮层**，横跨琴键列与卷帘列。
             *
             * 【为什么不是右列里的一个 flex 子项】那样只有右列让出 8px，左列（角框 +
             * 琴键 + lane 标签）仍占满高度 —— 实测琴键列比卷帘高 8px，lane 标签比
             * 卷帘的 lane 低 8px。参数编辑器的做法正是"两列都 padding-bottom，条浮在
             * 上面"，这里照抄，两个面板的底部契约因此一致。
             */}
            <div
                ref={viewportApi.hScrollbarTrackRef}
                data-hs-scrollbar="1"
                className="absolute bottom-0 left-0 right-0 z-20 cursor-default"
                style={{ height: PARAM_EDITOR_BOTTOM_BAR_PX }}
            >
                <div
                    ref={viewportApi.hScrollbarThumbRef}
                    data-hs-scrollbar="1"
                    className="absolute top-0 h-full cursor-grab rounded-full bg-(--qt-scrollbar-thumb)"
                />
            </div>
        </Flex>
    );
}
