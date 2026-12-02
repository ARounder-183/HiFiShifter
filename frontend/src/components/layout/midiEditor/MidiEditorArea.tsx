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
 * 滚动只改投影不移动 DOM。spacer 只负责提供滚动范围（宽 = 内容宽、高 = 128 行）。
 *
 * # 网格为什么必须接入帧提交
 *
 * 网格线在**内容坐标**里，滚动时必须逐帧平移。React 只持有量化到 256px 的滚动锚点，
 * 靠它重绘会让网格每 256px 才跳一次（用户报告过“水平滚动后网格不跟着动”）。
 * 因此网格注册在 `viewportApi.bus` 上：内核每帧 `notify` 一次，总线同步提交投影，
 * 网格与标尺在同一帧、按同一份偏移重画 —— 与参数编辑器同一条命令式路径。
 *
 * # 播放头为什么是独立的一层
 *
 * 见 MidiPlayheadOverlay 的头注：时间驱动的重绘不应带着整块音符画布一起跑。
 */

import React from "react";
import { Flex, Box } from "@radix-ui/themes";

import { BackgroundGrid, TimeRuler } from "../timeline";
import { timeRulerHeightPx } from "../timeline/rulerHeight";
import { AXIS_W, PARAM_EDITOR_BOTTOM_BAR_PX } from "../pianoRoll/constants";
import { computeScrollbar } from "../renderKernel/scrollbars";
import { attachDomScrollbar, syncDomScrollbar } from "../shared/domScrollbar";
import { useNonPassiveWheel } from "../../../utils/useNonPassiveWheel";
import { useAppSelector } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import { MidiEditorKeys } from "./MidiEditorKeys";
import { MidiEditorNotesCanvas, type MidiNotesCanvasData } from "./MidiEditorNotesCanvas";
import { MidiEditorLane, MidiLaneLabel } from "./MidiEditorLane";
import { MidiNoteInspectorRail } from "./MidiNoteInspectorRail";
import { MidiItemBoundary } from "./MidiItemBoundary";
import { MidiItemEndHandle } from "./MidiItemEndHandle";
import { MidiLaneGrip } from "./MidiLaneGrip";
import { MIDI_LANE_HEIGHT } from "../../../features/midiEditor/settings";
import { MidiPlayheadOverlay, type MidiPlayheadCanvasHandle } from "./MidiPlayheadOverlay";
import { MidiPlayheadDriver } from "./MidiPlayheadDriver";
import type { MidiLanesModel, MidiRollModel } from "./midiModelFacades";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";

export function MidiEditorArea({
    roll,
    lanes,
}: {
    /** 卷帘窗口（画布、命中、读数、检查器）。 */
    roll: MidiRollModel;
    /** 控制器行窗口（行栈高度与标签）。 */
    lanes: MidiLanesModel;
}) {
    const {
        colors,
        isDark,
        fontFamily,
        grid,
        snapEnabled,
        midiSettings,
        timeContext,
        editorTempoMap,
        viewportApi,
        readViewport,
        subscribePaint,
        marqueeRef,
        snapGuideRef,
        readout,
        ghostNotes,
        consumeWindow,
        readPlayheadSourceSec,
        readDisplayNotes,
        readSelectionPreview,
        onCanvasPointerDown,
        onCanvasPointerMove,
        onCanvasPointerLeave,
        onCanvasDoubleClick,
        onCanvasContextMenu,
        onRulerPointerDown,
        seekClipEdge,
    } = roll;

    const { t, tf } = useI18n();
    const tempoMap = editorTempoMap;
    const tempoMapVisible = useAppSelector((state) => state.session.tempoMapVisible);
    const timelineSnap = useAppSelector((state) => state.session.timelineSnap);
    const primaryUnit = useAppSelector((state) => state.session.primaryTimeUnit);
    const secondaryUnit = useAppSelector((state) => state.session.secondaryTimeUnit);
    const project = useAppSelector((state) => state.session.project);

    const showTempoRow = Boolean(tempoMap && tempoMap.points.length > 0 && tempoMapVisible);
    const rulerHeight = timeRulerHeightPx(showTempoRow);
    // 【显隐与类型正交】`laneVisible` 是工具条按钮左键控制的开关，`lane` 是右键菜单
    // 选的类型。两者都在设置片里（见 features/midiEditor/settings.ts）。
    const laneVisible = lanes.laneVisible;
    const laneHeightPx = lanes.laneHeightPx;
    const areaRef = React.useRef<HTMLDivElement | null>(null);
    const leftLaneRef = React.useRef<HTMLDivElement | null>(null);
    const rightLaneRef = React.useRef<HTMLDivElement | null>(null);

    /*
     * 卷帘永远至少留 160px：拖到再高也不该把音符区压成一条缝。
     * 面板高度是布局事实，只有 ResizeObserver 能可靠地告诉 React。
     */
    const [maxLaneHeight, setMaxLaneHeight] = React.useState<number>(MIDI_LANE_HEIGHT.max);
    React.useEffect(() => {
        const element = areaRef.current;
        if (!element || typeof ResizeObserver !== "function") return;
        const measure = () =>
            setMaxLaneHeight(
                Math.max(
                    MIDI_LANE_HEIGHT.min,
                    Math.min(
                        MIDI_LANE_HEIGHT.max,
                        element.clientHeight - MIDI_LANE_HEIGHT.minRollPx,
                    ),
                ),
            );
        measure();
        const observer = new ResizeObserver(measure);
        observer.observe(element);
        return () => observer.disconnect();
    }, []);

    const writeLaneHeight = React.useCallback((px: number) => {
        const value = Math.max(0, Math.round(px));
        if (leftLaneRef.current) leftLaneRef.current.style.height = value + "px";
        if (rightLaneRef.current) rightLaneRef.current.style.height = value + "px";
    }, []);

    const gridLayerRef = React.useRef<HTMLDivElement | null>(null);
    const rulerLineRef = React.useRef<HTMLDivElement | null>(null);
    const rulerHeadRef = React.useRef<HTMLDivElement | null>(null);
    const playheadOverlayRef = React.useRef<MidiPlayheadCanvasHandle | null>(null);
    /** 控制器行里的播放头竖线（与卷帘同一条，见 MidiEditorLane）。 */
    const lanePlayheadRef = React.useRef<HTMLDivElement | null>(null);
    const visualPlayheadSecRef = React.useRef(0);
    /**
     * 片段末端的**拖动草稿**（`null` = 没有在拖）。
     *
     * 【为什么是 ref 而不是 state】拖动期间每帧都要改：边界线、越界暗区、末端手柄
     * 三处都得跟着动。走 React 等于每个 pointermove 一次全树重渲染 —— 与"手势期间
     * 不碰 React"这条硬约束直接冲突。
     */
    const itemEndDraftRef = React.useRef<number | null>(null);
    /**
     * 已提交、等回读的片段长度（**乐观层**）。
     *
     * 【为什么需要】拖动末端手柄松手后，提交要等一次 IPC + 回读才更新 `snapshot`。
     * 若这期间只读 `roll.lengthSec`，边界线会先弹回旧位置、再跳到新位置 —— 一次
     * 可见的闪动。这里把提交值记住，直到回读的长度追上它为止。
     */
    const committedItemEndRef = React.useRef<number | null>(null);
    React.useEffect(() => {
        const pending = committedItemEndRef.current;
        if (pending != null && Math.abs(roll.lengthSec - pending) < 1e-6) {
            committedItemEndRef.current = null;
        }
    }, [roll.lengthSec]);
    const readItemEndSec = React.useCallback(
        () => itemEndDraftRef.current ?? committedItemEndRef.current ?? Math.max(0, roll.lengthSec),
        [roll.lengthSec],
    );
    const setItemEndDraft = React.useCallback(
        (lengthSec: number | null) => {
            itemEndDraftRef.current = lengthSec;
            viewportApi.kernel.requestFrame();
        },
        [viewportApi.kernel],
    );
    const commitItemEnd = React.useCallback(
        (lengthSec: number) => {
            // 一次拖动 = 一条 set_length = 一个撤销单元（向上取整到 1ms，去掉浮点尾巴）。
            const rounded = Math.max(0.05, Math.round(lengthSec * 1000) / 1000);
            committedItemEndRef.current = rounded;
            void roll.commitOps([{ type: "set_length", lengthSec: rounded }]);
        },
        [roll],
    );

    /*
     * 选区数量的 dev 出口：验收脚本要在不读 React 内部状态的情况下确认
     * [ / ] 真的改变了选择。只写 dataset，不参与绘制。
     */
    React.useEffect(() => {
        const scroller = viewportApi.scrollerRef.current;
        if (scroller) scroller.dataset.midiSelectionCount = String(roll.selectedCount);
    }, [roll.selectedCount, viewportApi.scrollerRef]);

    const subscribeViewport = viewportApi.subscribe;
    const kernel = viewportApi.kernel;

    /*
     * 自绘滚动条：几何来自 `renderKernel/scrollbars`，行为来自 `shared/domScrollbar`。
     *
     * 【为什么每帧同步】滚动期间 thumb 必须跟着 live 走；用 React state 会让整块
     * 面板每帧重渲染（工具条、菜单、对话框全在树上）。
     */
    React.useEffect(() => {
        const sync = () => {
            const frame = kernel.read();
            const scroller = viewportApi.scrollerRef.current;
            if (scroller) {
                // 调试出口：**内核时钟**（不是 React 的镜像值）。
                scroller.dataset.midiPxPerSec = String(frame.pxPerSec);
                scroller.dataset.midiRowHeight = String(frame.rowHeightPx);
                scroller.dataset.midiScrollLeft = String(frame.scrollLeftPx);
                scroller.dataset.midiScrollTop = String(frame.scrollTopPx);
                scroller.dataset.midiTopPitch = String(frame.topPitch);
            }
            const hTrack = viewportApi.hScrollbarTrackRef.current;
            const vTrack = viewportApi.vScrollbarTrackRef.current;
            const hThumb = viewportApi.hScrollbarThumbRef.current;
            const vThumb = viewportApi.vScrollbarThumbRef.current;
            const hMax = Math.max(0, frame.contentWidthPx - frame.viewportWidthPx);
            const vMax = Math.max(0, 128 * frame.rowHeightPx - frame.viewportHeightPx);
            if (hThumb) {
                syncDomScrollbar({
                    axis: "x",
                    track: hTrack,
                    thumb: hThumb,
                    insetPx: AXIS_W,
                    geometry: computeScrollbar({
                        contentSizePx: frame.contentWidthPx,
                        viewportSizePx: frame.viewportWidthPx,
                        scrollPx: frame.scrollLeftPx,
                        maxScrollPx: hMax,
                    }),
                });
            }
            if (vThumb) {
                syncDomScrollbar({
                    axis: "y",
                    track: vTrack,
                    thumb: vThumb,
                    geometry: computeScrollbar({
                        contentSizePx: 128 * frame.rowHeightPx,
                        viewportSizePx: frame.viewportHeightPx,
                        scrollPx: frame.scrollTopPx,
                        maxScrollPx: vMax,
                    }),
                });
            }
        };
        sync();
        return kernel.subscribe(sync);
    }, [
        kernel,
        viewportApi.hScrollbarThumbRef,
        viewportApi.hScrollbarTrackRef,
        viewportApi.scrollerRef,
        viewportApi.vScrollbarThumbRef,
        viewportApi.vScrollbarTrackRef,
    ]);

    /*
     * 滚动条交互：thumb 拖拽 + 轨道翻页。
     *
     * 旧实现只写 thumb 的 width/height/transform，从未注册 `pointerdown` ——
     * 这就是用户报告的"滚动条拖不动"。
     */
    React.useEffect(() => {
        const disposers: Array<() => void> = [];
        const hTrack = viewportApi.hScrollbarTrackRef.current;
        const hThumb = viewportApi.hScrollbarThumbRef.current;
        if (hTrack && hThumb) {
            disposers.push(
                attachDomScrollbar({
                    axis: "x",
                    track: hTrack,
                    thumb: hThumb,
                    insetPx: AXIS_W,
                    getGeometry: () => {
                        const frame = kernel.read();
                        return computeScrollbar({
                            contentSizePx: frame.contentWidthPx,
                            viewportSizePx: frame.viewportWidthPx,
                            scrollPx: frame.scrollLeftPx,
                            maxScrollPx: Math.max(0, frame.contentWidthPx - frame.viewportWidthPx),
                        });
                    },
                    getScroll: () => kernel.read().scrollLeftPx,
                    getViewportSize: () => kernel.read().viewportWidthPx,
                    getMaxScroll: () =>
                        Math.max(0, kernel.read().contentWidthPx - kernel.read().viewportWidthPx),
                    setScroll: (next) =>
                        kernel.commit({
                            scrollLeftPx: next,
                            scrollTopPx: kernel.read().scrollTopPx,
                            reason: "scroll",
                        }),
                }),
            );
        }
        const vTrack = viewportApi.vScrollbarTrackRef.current;
        const vThumb = viewportApi.vScrollbarThumbRef.current;
        if (vTrack && vThumb) {
            disposers.push(
                attachDomScrollbar({
                    axis: "y",
                    track: vTrack,
                    thumb: vThumb,
                    getGeometry: () => {
                        const frame = kernel.read();
                        return computeScrollbar({
                            contentSizePx: 128 * frame.rowHeightPx,
                            viewportSizePx: frame.viewportHeightPx,
                            scrollPx: frame.scrollTopPx,
                            maxScrollPx: Math.max(
                                0,
                                128 * frame.rowHeightPx - frame.viewportHeightPx,
                            ),
                        });
                    },
                    getScroll: () => kernel.read().scrollTopPx,
                    getViewportSize: () => kernel.read().viewportHeightPx,
                    getMaxScroll: () =>
                        Math.max(
                            0,
                            128 * kernel.read().rowHeightPx - kernel.read().viewportHeightPx,
                        ),
                    setScroll: (next) =>
                        kernel.commit({
                            scrollLeftPx: kernel.read().scrollLeftPx,
                            scrollTopPx: next,
                            reason: "scroll",
                        }),
                }),
            );
        }
        return () => {
            for (const dispose of disposers) dispose();
        };
    }, [
        kernel,
        viewportApi.hScrollbarThumbRef,
        viewportApi.hScrollbarTrackRef,
        viewportApi.vScrollbarThumbRef,
        viewportApi.vScrollbarTrackRef,
    ]);

    const canvasData: MidiNotesCanvasData = React.useMemo(
        () => ({
            // 【唯一入口】draft ?? pending.after ?? confirmed —— 见 readDisplayNotes。
            readNotes: readDisplayNotes,
            readSelectionPreview,
            readSelected: roll.readSelected,
            fontFamily,
            ghostNotes,
            // 【草稿优先】连点两个通道时，第二次点击必须在**同一次提交**里看到效果，
            // 不能等一次 IPC 回读（否则第二次点击像是没反应）。
            audibleChannels: roll.preview?.channels ?? 0xffff,
            colors,
            showGhosts: midiSettings.showGhosts,
            consumeWindow,
            readMarquee: () => marqueeRef.current,
            readSnapGuide: () => snapGuideRef.current,
            channelPaint: (channel: number) => midiChannelPaint(channel, isDark ? "dark" : "light"),
            showChannelBadge: midiSettings.showChannelBadge,
            readItemEndSec,
            readHoverIndex: roll.readHoverIndex,
            scaleNotes: roll.scaleNotes,
        }),
        [
            colors,
            fontFamily,
            consumeWindow,
            ghostNotes,
            isDark,
            marqueeRef,
            midiSettings.showChannelBadge,
            midiSettings.showGhosts,
            readDisplayNotes,
            readItemEndSec,
            readSelectionPreview,
            roll.readHoverIndex,
            roll.readSelected,
            roll.scaleNotes,
            snapGuideRef,
            roll.preview?.channels,
        ],
    );

    /*
     * 滚动容器内的按键：**只有翻页与首尾**。
     *
     * 方向键不在这里：全局 window keydown 捕获先命中 midiEditor.nudge* 并
     * stopPropagation，这里的分支永远不会执行（旧实现里它是死代码）。
     *
     * 【Home/End 是"滚到内容首/尾"，不是"移动播放头"】在一个滚动容器里，Home/End
     * 的通用语义就是滚动；移动播放头是传输动作，有专门的快捷键（`Ctrl+Home` /
     * `Ctrl+End`）。把两者绑在一起等于取消其中一条：用户想看看片段开头，播放头跑了。
     */
    const onScrollerKeyDown = React.useCallback(
        (event: React.KeyboardEvent<HTMLDivElement>) => {
            const view = readViewport();
            const maxLeft = Math.max(0, view.contentWidthPx - view.viewportWidthPx);
            /*
             * 按住「移动播放头」修饰键（`modifier.transportSeek`，默认 Ctrl / ⌘）。
             *
             * 【为什么不再写 `event.ctrlKey || event.metaKey`】那条判定在键位设置里
             * 没有任何对应项 —— 用户既改不了，也发现不了（I8）。
             */
            const transportModifier = roll.isTransportSeekEvent(event.nativeEvent);
            switch (event.key) {
                case "PageUp":
                    viewportApi.scrollBy(0, -view.viewportHeightPx * 0.9);
                    break;
                case "PageDown":
                    viewportApi.scrollBy(0, view.viewportHeightPx * 0.9);
                    break;
                case "Home":
                    if (transportModifier) seekClipEdge("start");
                    else viewportApi.scrollToPx(0, view.scrollTopPx);
                    break;
                case "End":
                    if (transportModifier) seekClipEdge("end");
                    else viewportApi.scrollToPx(maxLeft, view.scrollTopPx);
                    break;
                default:
                    return;
            }
            event.preventDefault();
            event.stopPropagation();
        },
        [roll, readViewport, seekClipEdge, viewportApi],
    );

    /*
     * 滚轮：**必须用非被动监听**。
     *
     * React 在 root 上把 wheel 注册为 passive，合成事件里的 preventDefault() 是空操作，
     * 于是“Ctrl+滚轮缩放”会同时缩放并滚动页面。这里挂原生非被动监听，语义由
     * useMidiEditorViewport 的六表面矩阵决定（与标尺、琴键、滚动条共用一份判据）。
     */
    const attachWheel = useNonPassiveWheel<HTMLDivElement>((event) => {
        viewportApi.handleSurfaceWheel("roll", event);
    });
    const setScrollerElement = viewportApi.setScroller;
    const setScroller = React.useCallback(
        (element: HTMLDivElement | null) => {
            setScrollerElement(element);
            attachWheel(element);
        },
        [attachWheel, setScrollerElement],
    );

    const attachHorizontalScrollbarWheel = useNonPassiveWheel<HTMLDivElement>((event) => {
        viewportApi.handleScrollbarWheel("horizontal", event);
    });
    const attachVerticalScrollbarWheel = useNonPassiveWheel<HTMLDivElement>((event) => {
        viewportApi.handleScrollbarWheel("vertical", event);
    });

    return (
        <Flex ref={areaRef} className="relative min-h-0 flex-1 overflow-hidden">
            {/* 左列：角框 + 琴键 + lane 标签。
                底部预留自绘横向滚动条那一行 —— 不预留的话琴键列会比卷帘高 8px。 */}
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
                        fontFamily={fontFamily}
                        readViewport={readViewport}
                        subscribePaint={subscribePaint}
                        onCenterPitch={viewportApi.centerOnPitch}
                        onZoomPitchRange={viewportApi.zoomToPitchRange}
                        onResetPitchView={() => {
                            viewportApi.zoomToPitchRange(48, 72);
                            viewportApi.centerOnPitch(60);
                        }}
                        onWheel={(event) => viewportApi.handleSurfaceWheel("keys", event)}
                        readout={readout}
                        audition={roll.audition}
                        label={t("midi_keys_label")}
                        scaleNotes={roll.scaleNotes}
                        t={t}
                    />
                </div>
                {laneVisible ? (
                    <div
                        ref={leftLaneRef}
                        className="relative shrink-0 border-t border-r border-qt-border bg-qt-window"
                        style={{ width: AXIS_W, height: laneHeightPx }}
                    >
                        <MidiLaneLabel lanes={lanes} />
                    </div>
                ) : null}
            </Flex>

            {/* 右列：标尺 + 卷帘 + lane（滚动条是**外层**的绝对定位浮层，见下） */}
            <Flex
                direction="column"
                className="min-w-0 flex-1 select-none"
                style={{ paddingBottom: PARAM_EDITOR_BOTTOM_BAR_PX }}
            >
                <div className="relative shrink-0" data-hs-midi-ruler>
                    <TimeRuler
                        scrollLeft={viewportApi.viewport.scrollLeftPx}
                        scrollLeftLive={viewportApi.readScrollLeft}
                        tickWindowAnchorPx={viewportApi.viewport.scrollLeftPx}
                        ticks={viewportApi.timelineTicks}
                        pxPerSec={viewportApi.pxPerSec}
                        viewportWidth={viewportApi.canvasWidthPx}
                        /*
                         * 【不传 playheadSec】标尺的播放头只由 `MidiPlayheadDriver` 逐帧写 ref
                         * （`positionPlayheadFromProps={false}`）。此前的 `playheadSourceSec`
                         * 是一个依赖 `[clip]` 却读 `playheadSecRef.current` 的 memo —— 它只在
                         * 换片段时重算，值却按播放头变，等于一个永远说谎的 prop。
                         */
                        playheadSec={Number.NEGATIVE_INFINITY}
                        positionPlayheadFromProps={false}
                        playheadLineRef={rulerLineRef}
                        playheadHeadRef={rulerHeadRef}
                        contentRef={viewportApi.rulerContentRef}
                        timeContext={timeContext}
                        primaryUnit={primaryUnit}
                        secondaryUnit={secondaryUnit}
                        onMouseDown={() => {
                            /* 定位由 onMouseDownAtSec 处理（它拿到的是精确秒）。 */
                        }}
                        /*
                         * 只在这里启动手势：后续 move / up 由 window 监听负责
                         * （见 midiRulerSeek）。`onMouseDown` 保持 no-op，避免双 seek。
                         */
                        onMouseDownAtSec={(sec, event) => onRulerPointerDown(sec, event)}
                        onRulerWheel={viewportApi.handleRulerWheel}
                        t={tf}
                        tempoMap={tempoMap}
                        tempoMapVisible={tempoMapVisible}
                        grid={grid}
                        snapEnabled={snapEnabled}
                        timelineSnap={timelineSnap}
                        fallbackDenominator={project.timeSignatureDenominator}
                    />
                    {/* 片段末端手柄：贴在标尺底部，拖它改长度（见组件头注）。 */}
                    <MidiItemEndHandle
                        readViewport={readViewport}
                        readItemEndSec={readItemEndSec}
                        onDraft={setItemEndDraft}
                        onCommit={commitItemEnd}
                        onReset={() => {
                            void roll.fitLengthToContent();
                        }}
                        subscribePaint={subscribePaint}
                        gridSec={roll.gridSec}
                        snapEnabled={roll.snapEnabled}
                        label={t("midi_item_end")}
                        tooltip={t("midi_item_end_tooltip")}
                        isNoSnap={roll.isNoSnapEvent}
                        formatLength={roll.readoutDuration}
                    />
                </div>

                <div className="relative min-h-0 flex-1">
                    <div
                        ref={setScroller}
                        /*
                         * `no-scroll-anchor`：**必须**。卷帘的所有绘制都在 sticky 层里按
                         * 视口坐标完成，DOM 内容只有"提供滚动范围"的 spacer。面板改高时
                         * 内容盒总高会短暂变化，Chromium 为"保持锚点元素视觉稳定"会自行
                         * 改写 `scrollTop`（实测 90→130px 时 720→760），随后的 scroll 事件
                         * 又被回声判据当成用户滚动采纳 —— 用户看到的就是"改高度画面上下漂"。
                         * 内核是唯一写入者（见 `midiViewportKernel`），浏览器的这次改写必须
                         * 从源头关掉，而不是在 scroll 事件里抢回来（那会与真实滚动打架）。
                         */
                        /*
                         * 【不写 outline-none】卷帘是 Tab 可达的表面（方向键滚屏、
                         * PageUp/Down、Home/End）。焦点环由 `[data-hs-midi-scroller]:focus-visible`
                         * 那条显式规则画（见 index.css），与琴键列同一条 ——
                         * 在类名里写 `outline-hidden` 会把那条规则整体改写掉。
                         */
                        className="absolute inset-0 hide-scrollbar no-scroll-anchor overflow-scroll bg-qt-graph-bg"
                        data-hs-midi-scroller
                        /*
                         * 调试出口（`data-midi-px-per-sec` / `data-midi-row-height`）由
                         * 下面的内核订阅**每帧命令式写入**。
                         *
                         * 【为什么不是 React 属性】它们此前写的是 `viewportApi.pxPerSec`，
                         * 也就是**React 时钟**的值 —— 而门禁要断言的是"绘制用的是哪个缩放"。
                         * 两个时钟并存时，这个出口会替混合帧背书（读到新值、画的是旧值）。
                         * 现在它读内核，量到的就是绘制真正用的那个数。
                         */
                        tabIndex={0}
                        onScroll={viewportApi.onScroll}
                        onKeyDown={onScrollerKeyDown}
                    >
                        {/*
                         * sticky 视口层：**尺寸由 CSS 决定，不由 React state 决定**。
                         *
                         * 那两个镜像值来自量测结果，而量测又来自这一层的父节点 —— 循环定义。
                         * 初值 0 ⇒ 层塌成 1×1 ⇒ 网格、音符、框选全部画在 1×1 里。
                         */}
                        <div
                            className="sticky left-0 top-0 h-full w-full overflow-hidden"
                            /* 防御性：sticky 层本身也可能被浏览器选作锚点。 */
                            style={{ overflowAnchor: "none" }}
                            data-hs-midi-viewport
                        >
                            <div className="relative h-full w-full">
                                <BackgroundGrid
                                    layerRef={gridLayerRef}
                                    contentWidth={viewportApi.viewport.contentWidthPx}
                                    contentHeight={Math.max(1, viewportApi.canvasHeightPx)}
                                    viewportWidth={Math.max(1, viewportApi.canvasWidthPx)}
                                    /*
                                     * 绘制偏移只来自 `viewportBus`（内核 live 帧）。
                                     * `scrollLeft` 不再传：那是量化锚点，只服务刻度窗口化。
                                     *
                                     * 【为什么这里必须是**真**总线】此前传进来的是一个
                                     * `register: () => () => {}` 的空壳：网格因此从未
                                     * 接到帧提交，只在 React 因量化锚点重渲染时才顺带
                                     * 画一次 —— 标尺平滑滚动、网格每 256px 瞬移。
                                     */
                                    viewportBus={viewportApi.bus}
                                    layerOrder={10}
                                    onPainted={(axis) => kernel.recordGridOffset(axis.scrollLeftPx)}
                                    pxPerBeat={Math.max(
                                        1e-9,
                                        (60 / Math.max(1, timeContext.bpm)) * viewportApi.pxPerSec,
                                    )}
                                    grid={grid}
                                    beatsPerBar={timeContext.beatsPerBar}
                                    visible={timelineSnap.gridVisible}
                                    minSpacingPx={timelineSnap.gridMinSpacingPx}
                                    swingPercent={
                                        midiSettings.swingEnabled ? midiSettings.swingPercent : 0
                                    }
                                    ticks={viewportApi.timelineTicks}
                                    sticky
                                />
                                {/* 片段边界：越界暗区 + 1 物理像素竖线。挂在网格之上、音符之下。 */}
                                <MidiItemBoundary
                                    readViewport={readViewport}
                                    readItemEndSec={readItemEndSec}
                                    colors={colors}
                                    viewportBus={viewportApi.bus}
                                    subscribePaint={subscribePaint}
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
                                <MidiPlayheadOverlay
                                    readViewport={readViewport}
                                    subscribePaint={subscribePaint}
                                    colors={colors}
                                    handleRef={playheadOverlayRef}
                                />
                                {/* 读数气泡挂在**面板根节点**（见 MidiEditorPanel 的
                                    `MidiReadout`）：lane 在滚动容器之外，只有面板坐标系
                                    能同时服务卷帘、琴键与 lane。 */}
                            </div>
                        </div>

                        {/*
                         * spacer：只提供滚动范围，实际绘制固定在 sticky 视口层。
                         *
                         * 【为什么高度要减去视口高】position: sticky 的元素**仍占布局位置**
                         * （不像 fixed）。内容高度 = sticky 层高（= 视口高）+ spacer 高，
                         * 若 spacer 仍写整份内容高，原生滚动范围就多出整整一屏 ——
                         * 用户能滚到音高 0 以下的空白区，自绘拇指也会算到 148% 的进度。
                         */}
                        <div
                            ref={viewportApi.setSpacer}
                            className="relative"
                            /* spacer 是唯一参与布局的内容盒 —— 它才是锚定的默认候选。 */
                            style={{ pointerEvents: "none", overflowAnchor: "none" }}
                            aria-hidden
                        />
                    </div>

                    {/*
                     * 音符检查器：**卷帘盒子内**的右轨（`absolute inset-y-0 right-0`）。
                     * 它绑定的是这个盒子而不是视口 —— 面板只有 220px 高时也永不溢出。
                     */}
                    <MidiNoteInspectorRail roll={roll} />

                    {/*
                     * 载入中：画布中央的一行小字。
                     *
                     * 【为什么不是工具条状态片】载入是过程，不是结论。右上角那格只留给
                     * "现在必须知道"的状态（错误 / 只读 / 角色），过程放那里会让每一次
                     * 打开、每一次提交都闪一下。
                     */}
                    {roll.loading ? (
                        <div
                            className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center"
                            data-hs-midi-loading
                        >
                            <span className="text-qt-sm text-qt-text-muted">
                                {t("midi_loading")}
                            </span>
                        </div>
                    ) : null}

                    {/* 竖直滚动条（右缘，覆盖在卷帘上） */}
                    <div
                        ref={(element) => {
                            viewportApi.vScrollbarTrackRef.current = element;
                            attachVerticalScrollbarWheel(element);
                        }}
                        data-hs-scrollbar="1"
                        className="absolute right-0 top-0 z-20 w-2 cursor-default"
                        style={{ bottom: PARAM_EDITOR_BOTTOM_BAR_PX }}
                    >
                        <div
                            ref={viewportApi.vScrollbarThumbRef}
                            data-hs-scrollbar-thumb="vertical"
                            className="absolute left-0 w-full cursor-grab rounded-full bg-(--qt-scrollbar-thumb)"
                        />
                    </div>
                </div>

                {laneVisible ? (
                    <div
                        ref={rightLaneRef}
                        className="relative shrink-0 border-t border-qt-border bg-qt-window"
                        style={{ height: laneHeightPx }}
                    >
                        {/* 手柄是 lane 的**第一个子元素**：顶边内侧 6px，永不越出 lane。 */}
                        <MidiLaneGrip
                            laneHeightPx={laneHeightPx}
                            maxHeightPx={maxLaneHeight}
                            onLive={writeLaneHeight}
                            onCommit={lanes.commitLaneHeight}
                            onReset={lanes.resetLaneHeight}
                            label={t("midi_lane_resize")}
                        />
                        <MidiEditorLane lanes={lanes} playheadLineRef={lanePlayheadRef} />
                    </div>
                ) : null}
            </Flex>

            {/*
             * 水平滚动条：**整块区域的绝对定位浮层**，横跨琴键列与卷帘列。
             *
             * 【为什么不是右列里的一个 flex 子项】那样只有右列让出 8px，左列
             * （角框 + 琴键 + lane 标签）仍占满高度 —— 实测琴键列比卷帘高 8px。
             */}
            <div
                ref={(element) => {
                    viewportApi.hScrollbarTrackRef.current = element;
                    attachHorizontalScrollbarWheel(element);
                }}
                data-hs-scrollbar="1"
                className="absolute bottom-0 left-0 right-0 z-20 cursor-default"
                style={{ height: PARAM_EDITOR_BOTTOM_BAR_PX }}
            >
                <div
                    ref={viewportApi.hScrollbarThumbRef}
                    data-hs-scrollbar-thumb="horizontal"
                    className="absolute top-0 h-full cursor-grab rounded-full bg-(--qt-scrollbar-thumb)"
                />
            </div>

            <MidiPlayheadDriver
                visualPlayheadSecRef={visualPlayheadSecRef}
                readPlayheadSourceSec={readPlayheadSourceSec}
                readViewport={readViewport}
                subscribeViewport={subscribeViewport}
                autoScrollTo={viewportApi.autoScrollTo}
                overlayRef={playheadOverlayRef}
                rulerLineRef={rulerLineRef}
                rulerHeadRef={rulerHeadRef}
                laneLineRef={lanePlayheadRef}
            />
        </Flex>
    );
}
