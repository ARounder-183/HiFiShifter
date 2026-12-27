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
import { useNonPassiveWheel } from "../../../utils/useNonPassiveWheel";
import { useAppSelector } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import { MidiEditorKeys } from "./MidiEditorKeys";
import { MidiEditorNotesCanvas } from "./MidiEditorNotesCanvas";
import { useMidiNotesCanvasData } from "./useMidiNotesCanvasData";
import { MidiMarqueeOverlay } from "./MidiMarqueeOverlay";
import { MidiLaneStack } from "./MidiLaneStack";
import { MidiReferenceBanner, MIDI_REFERENCE_BANNER_PX } from "./MidiReferenceBanner";
import { resolveMidiReferenceScope } from "./midiReferenceScope";
import { resolveMidiClipPitchReferenceSourceName } from "../../../features/midiEditor/pitchSourceTarget";
import { maxScrollLeftPx } from "./midiViewport";
import { useMidiAreaScrollbars } from "./useMidiAreaScrollbars";
import { useMidiLaneStackHeight } from "./useMidiLaneStackHeight";
import { MidiPlayheadOverlay, type MidiPlayheadCanvasHandle } from "./MidiPlayheadOverlay";
import { MidiTakeLengthHandle } from "./MidiTakeLengthHandle";
import { MidiPlayWindowBand } from "./MidiPlayWindowBand";
import { MidiPlayheadDriver } from "./MidiPlayheadDriver";
import type { MidiLanesModel, MidiRollModel } from "./midiModelTypes";
import { MidiA11yLayer } from "./a11y/MidiA11yLayer";
export function MidiEditorArea({
    roll,
    lanes,
}: {
    /** 卷帘窗口（画布、命中、读数、参考横幅）。 */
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
        readPlayheadPlacement,
        scalePitchClassesAt,
        onCanvasPointerDown,
        onCanvasPointerMove,
        onCanvasPointerLeave,
        onCanvasDoubleClick,
        onCanvasContextMenu,
        onRulerPointerDown,
        seekClipEdge,
        itemTarget,
        snapshot,
        notes,
        pitchSourceNotes,
        runMenuCommand,
        clip,
    } = roll;

    /*
     * 音高参考横幅要的四个数（见 `midiReferenceScope`）。
     *
     * 【为什么在这里算一次】横幅、卷帘让位与竖直滚动条三处都读同一个 `enabled` ——
     * 各算一遍就会在某一处用旧值，表现为"横幅出现了但画布没让位"。
     */
    const reference = React.useMemo(
        () => resolveMidiReferenceScope(snapshot?.pitchSource, notes, pitchSourceNotes.length),
        [snapshot?.pitchSource, notes, pitchSourceNotes.length],
    );
    // 「取自 X」的显示名从**绑定的 Take** 读（见 resolveMidiClipPitchReferenceSourceName）。
    const referenceSourceName = React.useMemo(
        () => resolveMidiClipPitchReferenceSourceName(clip, roll.takeId || snapshot?.takeId),
        [clip, roll.takeId, snapshot?.takeId],
    );

    const { t, tf } = useI18n();
    const tempoMap = editorTempoMap;
    const tempoMapVisible = useAppSelector((state) => state.session.tempoMapVisible);
    const timelineSnap = useAppSelector((state) => state.session.timelineSnap);
    /*
     * 标尺单位是**卷帘自己的**（`midiSettings.rulerUnit`，默认"小节.拍"）。
     *
     * 卷帘的网格是音乐时值；标尺若跟着工程的单位走（默认秒），同一根尺子上
     * "格子是小节、刻度是秒"就是两个坐标系 —— 用户在这一格里画的是音符，不是秒数。
     */
    const primaryUnit = midiSettings.rulerUnit;
    const secondaryUnit = useAppSelector((state) => state.session.secondaryTimeUnit);
    const project = useAppSelector((state) => state.session.project);

    const showTempoRow = Boolean(tempoMap && tempoMap.points.length > 0 && tempoMapVisible);
    const rulerHeight = timeRulerHeightPx(showTempoRow);
    // 【显隐与内容正交】`laneVisible` 是工具条按钮左键控制的开关；行栈本身是
    // `midiSettings.lanes`（0..4 条）。隐藏不丢配置。
    const laneVisible = lanes.laneVisible;
    const laneSpecs = lanes.laneSpecs;
    const areaRef = React.useRef<HTMLDivElement | null>(null);

    const { maxStackPx, laneBudgetOk, onLiveLaneHeight } = useMidiLaneStackHeight({
        areaRef,
        laneSpecs,
        chromePx: rulerHeight + PARAM_EDITOR_BOTTOM_BAR_PX,
        viewportApi,
    });
    useMidiAreaScrollbars(viewportApi);

    /*
     * 琴键列的音阶带取**视口中心**那一秒的音阶。
     *
     * 【为什么不是 0 秒】音阶按秒分段（调号 / Tempo Map 音阶覆盖）；0 秒那一段
     * 只对片段开头成立 —— 用户滚到 8 秒时看到的是另一套调，琴键列却还停在
     * 第一段（F-12）。
     *
     * 【为什么不是播放头】琴键列是 128 行的一张静态画布，重绘一次要重画全部键与
     * 音名；跟着播放头走等于给面板加一条逐帧重绘通路（见 MidiEditorKeys 的
     * "重绘由它自己依赖的那几个值决定"）。视口中心只随滚动锚点（256px 量化）
     * 变化，重绘次数与"用户真的换了视野"同频。
     */
    const viewportCenterSec = React.useMemo(() => {
        const width = Math.max(1, viewportApi.canvasWidthPx);
        const pxPerSec = Math.max(1e-9, viewportApi.pxPerSec);
        return (viewportApi.viewport.scrollLeftPx + width / 2) / pxPerSec;
    }, [viewportApi.canvasWidthPx, viewportApi.pxPerSec, viewportApi.viewport.scrollLeftPx]);
    /*
     * 琴键列的音阶带：**只在"音阶高亮"打开时**才有。
     *
     * 【为什么这里要显式判模式】音阶分段表（`scaleSegments`）现在是**常驻**的
     * （「对齐到音阶」在高亮关掉时也要能用，见 `useMidiEditorDerived`）。于是
     * "画不画"必须由显示开关单独回答 —— 否则关掉高亮，琴键列照样亮着。
     */
    const scaleHighlightMode = useAppSelector((state) => state.session.scaleHighlightMode);
    const keysScaleNotes = React.useMemo(
        () => (scaleHighlightMode === "always" ? scalePitchClassesAt(viewportCenterSec) : []),
        [scaleHighlightMode, scalePitchClassesAt, viewportCenterSec],
    );

    const gridLayerRef = React.useRef<HTMLDivElement | null>(null);
    const rulerLineRef = React.useRef<HTMLDivElement | null>(null);
    const rulerHeadRef = React.useRef<HTMLDivElement | null>(null);
    /** 圈号徽标（"第 3 / 4 圈"）：与播放头线同帧、同判据（见 `MidiPlayheadDriver`）。 */
    const playheadLapRef = React.useRef<HTMLSpanElement | null>(null);
    const playheadOverlayRef = React.useRef<MidiPlayheadCanvasHandle | null>(null);
    /** 控制器行里的播放头竖线（与卷帘同一条，见 MidiLaneStack）。 */
    const lanePlayheadRef = React.useRef<HTMLDivElement | null>(null);
    const visualPlayheadSecRef = React.useRef(0);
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

    const { canvasData } = useMidiNotesCanvasData({
        roll,
        colors,
        fontFamily,
        isDark,
        midiSettings,
        snapGuideRef,
        timeContext,
    });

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
            const maxLeft = maxScrollLeftPx(
                view.pxPerSec,
                roll.canvasLengthSec,
                view.viewportWidthPx,
            );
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
        <Flex
            ref={areaRef}
            direction="column"
            className="relative min-h-0 flex-1 overflow-hidden"
            /*
             * I301 的**外部可读出口**：行栈有没有把卷帘吃掉。
             *
             * 浏览器验收据此断言"四条行没有压过卷帘"，而不需要在脚本里把
             * `stack ≤ roll × 0.4` 再实现一遍 —— 判据只有一份（见
             * `midiEditorGeometry.laneStackFitsRoll`）。
             */
            data-hs-midi-lane-budget={laneBudgetOk ? "ok" : "over"}
        >
            <MidiA11yLayer roll={roll} />
            {/*
             * 上半：两列。
             *
             * 【为什么行栈**不在**任何一列里】右列的宽度从 `AXIS_W` 开始，它的子元素
             * 不可能向左越过自己的左缘去覆盖琴键列下方的那 56px。只要行栈还在右列里，
             * 值轴就只能"画在画布左缘"（数据下面），永远不可能成为一条真正的轴列。
             * 因此行栈是下面那条**横贯整宽**的带，左侧自带 56px 值轴。
             */}
            <Flex className="min-h-0 flex-1">
                {/* 左列：角框 + 琴键。 */}
                <Flex direction="column" className="shrink-0" style={{ width: AXIS_W }}>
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
                            /*
                             * 右键菜单的成员来自**命令注册表**（第九个表面）。
                             *
                             * 【为什么不再传三个回调】那三个回调曾经与菜单项一一对应地
                             * 内联在这里 —— 于是琴键菜单既没有键位、也不进快捷键参考、
                             * 也不登记层（Esc 关不掉它，被清空的却是选区）。
                             */
                            keysMenu={roll.midiKeysMenu}
                            onWheel={(event) => viewportApi.handleSurfaceWheel("keys", event)}
                            readout={readout}
                            audition={roll.audition}
                            label={t("midi_keys_label")}
                            scaleNotes={keysScaleNotes}
                            t={t}
                        />
                    </div>
                </Flex>

                {/* 右列：标尺 + 卷帘（滚动条是**外层**的绝对定位浮层，见下） */}
                <Flex direction="column" className="relative min-w-0 flex-1 select-none">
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
                        {/*
                         * 播放范围带：这条片段播 take 的哪一段、播几遍。
                         *
                         * 【为什么挂在标尺里】范围带的横轴就是标尺的 `secToX`；
                         * 挂在卷帘里就要再算一次源域偏移，那是第二个坐标系。
                         */}
                        <MidiPlayWindowBand roll={roll} />

                        {/*
                         * 圈号徽标：Loop 片段播到第 3 圈时写着 `3/4`。
                         *
                         * 【为什么挂在标尺容器里】它与标尺线共用同一个 `secToX` 坐标系
                         * 与同一个 `visible` 判据；挂到别处就会出现"线没了、徽标还在"。
                         * `pointer-events: none` —— 它是注记，不是控件。
                         */}
                        <span
                            ref={playheadLapRef}
                            data-hs-midi-playhead-lap
                            className="hs-type-caption pointer-events-none absolute top-0 whitespace-nowrap rounded-sm bg-qt-window/80 px-[3px] text-qt-text-muted"
                            style={{ display: "none" }}
                        />
                    </div>

                    <div className="relative min-h-0 flex-1">
                        <div
                            ref={setScroller}
                            /*
                             * 参考横幅占走画布顶部 24px。
                             *
                             * 【为什么是"让位"而不是"覆盖"】横幅是一条**状态**：它说的
                             * 是"这条 take 现在在驱动别的东西"。盖住画布最上面那几行
                             * 音符等于让用户改不了自己刚设为参考的那一段。让位之后
                             * 视口自己变矮 24px，内核照常重算 —— 与标尺同一手法。
                             */
                            style={{ top: reference.enabled ? MIDI_REFERENCE_BANNER_PX : 0 }}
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
                            // 鬼影数量：浏览器门禁据此确认"同轨道其它片段确实被画了"。
                            data-midi-ghost-count={roll.ghostNotes.length}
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
                                        contentWidth={viewportApi.viewport.documentWidthPx}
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
                                        onPainted={(axis) =>
                                            kernel.recordGridOffset(axis.scrollLeftPx)
                                        }
                                        pxPerBeat={Math.max(
                                            1e-9,
                                            (60 / Math.max(1, timeContext.bpm)) *
                                                viewportApi.pxPerSec,
                                        )}
                                        grid={grid}
                                        beatsPerBar={timeContext.beatsPerBar}
                                        visible={timelineSnap.gridVisible}
                                        minSpacingPx={timelineSnap.gridMinSpacingPx}
                                        swingPercent={
                                            midiSettings.swingEnabled
                                                ? midiSettings.swingPercent
                                                : 0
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
                                    <MidiMarqueeOverlay
                                        marqueeRef={marqueeRef}
                                        readViewport={readViewport}
                                        subscribePaint={subscribePaint}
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
                         * 音高参考横幅：画布顶部那一行（见 `MidiReferenceBanner`）。
                         *
                         * 【为什么它在这里而不是工具条】它回答"谁在驱动谁" —— 那是关于
                         * **这条 take** 的事实，与"现在怎么编辑"（工具条）不是同一类。
                         * 它只在参考开着时存在，因此默认零占用（I706）。
                         */}
                        {reference.enabled ? (
                            <div
                                className="absolute inset-x-0 top-0 z-30"
                                style={{ height: MIDI_REFERENCE_BANNER_PX }}
                            >
                                <MidiReferenceBanner
                                    scope={reference}
                                    sourceName={referenceSourceName}
                                    onOpenRules={() => runMenuCommand("pitchSourceRules")}
                                    onDisable={() => runMenuCommand("pitchSourceEnabled")}
                                    t={roll.t}
                                    tVars={roll.tVars}
                                />
                            </div>
                        ) : null}

                        {/*
                         * 载入中：画布中央的一行小字。
                         *
                         * 【为什么不是工具条状态片】载入是过程，不是结论。右上角那格只留给
                         * "现在必须知道"的状态（错误 / 只读 / 角色），过程放那里会让每一次
                         * 打开、每一次提交都闪一下。
                         */}
                        {/*
                         * 空画布**什么都不写**。
                         *
                         * 这里曾经有一句「双击添加音符 · 拖动框选」：它既多余（工具条与菜单里
                         * 都有新建入口），当时也是**错的** —— 空白双击只做两次 seek，从不创建
                         * 音符。那句提示删掉之后，行为本身也补齐了：现在空白双击真的会在指针处
                         * 新建一枚（见 `useMidiEditorCanvasHandlers` 的双击分支）。
                         *
                         * 屏幕中央仍然不写说明：一条"该怎么操作"的常驻提示，在用户已经会用
                         * 之后只是噪音；而它一旦说错，比没有更糟。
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
                            /* `right-0` 承重：右轨删除时这条轨道的 `right` 一起被删，
                               绝对定位元素没有它就会退回静态位置（画到左缘）。 */
                            className="absolute top-0 right-0 z-20 w-2 cursor-default"
                            style={{
                                /*
                                 * 让开底部那条自绘横向滚动条：两者叠在同一个角上时，
                                 * 竖直 thumb 会盖住横向轨道的右端，而那块区域属于
                                 * 另一个控件（点下去滚错轴）。
                                 */
                                bottom: PARAM_EDITOR_BOTTOM_BAR_PX,
                                // 让开参考横幅：它与画布顶部占用同一条 24px 带。
                                top: reference.enabled ? MIDI_REFERENCE_BANNER_PX : 0,
                            }}
                        >
                            <div
                                ref={viewportApi.vScrollbarThumbRef}
                                data-hs-scrollbar-thumb="vertical"
                                className="absolute left-0 w-full cursor-grab rounded-full bg-(--qt-scrollbar-thumb)"
                            />
                        </div>
                    </div>
                </Flex>
            </Flex>

            {/*
             * 行栈：**横贯整宽**的一条带（左侧自带 56px 值轴，与上面的琴键列同宽）。
             *
             * 高度由各行自己决定（拖动中直接改 DOM），因此容器不写死高度。
             *
             * 【为什么这里只判 `laneSpecs.length`】预算只该算**一次**，而它的唯一
             * 消费者是 `MidiLaneStack`（它要拿到每一行的最终高度）。此前这里还额外
             * 算了一整份 `fitMidiLaneHeights` —— 只为了问"有没有行"，等于每次渲染
             * 都白跑一遍压缩算法。
             */}
            {laneVisible && laneSpecs.length > 0 ? (
                <div className="relative shrink-0 bg-qt-window">
                    <MidiLaneStack
                        lanes={lanes}
                        maxStackPx={maxStackPx}
                        onLiveHeight={onLiveLaneHeight}
                        playheadLineRef={lanePlayheadRef}
                    />
                </div>
            ) : null}

            {/*
             * 底部：给自绘横向滚动条让出的那一行。
             *
             * 【为什么是一块占位而不是两列的 `paddingBottom`】那两份内边距是两条
             * 约定（"记得给每一列都留 8px"），漏一条就是琴键列比卷帘高 8px。变成一个
             * 真实的 flex 子项之后，"底部留 8px"是一个事实。
             */}
            <div className="shrink-0" style={{ height: PARAM_EDITOR_BOTTOM_BAR_PX }} />

            {/*
             * 内容长度手柄：整条时间轴区域（标尺顶 → 行栈底）的一条可拖竖线。
             *
             * 【为什么挂在面板根节点而不是某一列里】它要同时跨过标尺、卷帘与行栈；
             * 挂在标尺里只能画到标尺底边。外层盒子的左缘 = `AXIS_W` = 时间轴的 0px，
             * 因此 `secToX` 的坐标系与卷帘逐像素一致（手柄自己是 0 基坐标）。
             */}
            <div
                className="pointer-events-none absolute inset-y-0 z-20"
                style={{ left: AXIS_W, right: 0 }}
            >
                <MidiTakeLengthHandle roll={roll} rulerHeightPx={rulerHeight} />
            </div>

            {/*
             * 水平滚动条：**整块区域的绝对定位浮层**，横跨琴键列与卷帘列。
             *
             * 【为什么不是某一列里的一个 flex 子项】那样只有那一列让出 8px，另一列
             * 仍占满高度 —— 实测琴键列比卷帘高 8px。占位由上面那个真实的 flex 子项
             * 提供，因此浮层只需贴住底边。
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
                readPlayheadPlacement={readPlayheadPlacement}
                readViewport={readViewport}
                subscribeViewport={subscribeViewport}
                autoScrollTo={viewportApi.autoScrollTo}
                overlayRef={playheadOverlayRef}
                rulerLineRef={rulerLineRef}
                rulerHeadRef={rulerHeadRef}
                laneLineRef={lanePlayheadRef}
                lapBadgeRef={playheadLapRef}
                consumption={itemTarget.consumption}
            />
        </Flex>
    );
}
