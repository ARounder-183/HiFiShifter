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
import {
    AXIS_W,
    MIDI_TIME_RANGE_BAND_PX,
    PARAM_EDITOR_BOTTOM_BAR_PX,
} from "../pianoRoll/constants";
import { attachDomScrollbar, syncDomScrollbar } from "../shared/domScrollbar";
import { useNonPassiveWheel } from "../../../utils/useNonPassiveWheel";
import { useAppSelector } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import { MidiEditorKeys } from "./MidiEditorKeys";
import { MidiEditorNotesCanvas, type MidiNotesCanvasData } from "./MidiEditorNotesCanvas";
import { MidiLaneLabel } from "./MidiLaneLabel";
import { MidiLaneStack } from "./MidiLaneStack";
import { MidiNoteInspectorRail } from "./MidiNoteInspectorRail";
import { MidiItemBoundary } from "./MidiItemBoundary";
import { MidiItemEndBand } from "./MidiItemEndBand";
import { MidiLoopBracket, type MidiLoopBracketHandles } from "./MidiLoopBracket";
import { withWindowLength, withWindowSourceEnd } from "../../../features/midiEditor/itemWindow";
import { resolveLoopRegion } from "../../../features/midiEditor/loopRegion";
import { resolveLoopCycleState } from "../../../features/midiEditor/loopCycle";
import { resolveItemEndResizeBlock } from "./midiItemTarget";
import { midiScrollbarGeometry } from "./midiScrollbar";
import { maxScrollLeftPx, maxScrollTopPx } from "./midiViewport";
import {
    MIDI_LANE_HEIGHT,
    fitMidiLaneHeights,
    midiLaneHeightBudget,
    updateMidiLane,
    type MidiLaneSpec,
} from "../../../features/midiEditor/lanes";
import { MidiPlayheadOverlay, type MidiPlayheadCanvasHandle } from "./MidiPlayheadOverlay";
import { MidiPlayheadDriver } from "./MidiPlayheadDriver";
import type { MidiLanesModel, MidiRollModel } from "./midiModelFacades";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";
import { noteColorFor, noteLengthLabel } from "../../../features/midiEditor/noteColor";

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
        readPlayheadSourceSec,
        readDisplayNotes,
        scalePitchClassesAt,
        readSelectionPreview,
        onCanvasPointerDown,
        onCanvasPointerMove,
        onCanvasPointerLeave,
        onCanvasDoubleClick,
        onCanvasContextMenu,
        onRulerPointerDown,
        onTimeRangePointerDown,
        seekClipEdge,
    } = roll;

    const { t, tf, tVars } = useI18n();
    const tempoMap = editorTempoMap;
    const tempoMapVisible = useAppSelector((state) => state.session.tempoMapVisible);
    const timelineSnap = useAppSelector((state) => state.session.timelineSnap);
    const primaryUnit = useAppSelector((state) => state.session.primaryTimeUnit);
    const secondaryUnit = useAppSelector((state) => state.session.secondaryTimeUnit);
    const project = useAppSelector((state) => state.session.project);

    const showTempoRow = Boolean(tempoMap && tempoMap.points.length > 0 && tempoMapVisible);
    const rulerHeight = timeRulerHeightPx(showTempoRow);
    // 【显隐与内容正交】`laneVisible` 是工具条按钮左键控制的开关；行栈本身是
    // `midiSettings.lanes`（0..4 条）。隐藏不丢配置。
    const laneVisible = lanes.laneVisible;
    const laneSpecs = lanes.laneSpecs;
    const areaRef = React.useRef<HTMLDivElement | null>(null);

    /*
     * 行栈的高度预算：面板高度减去 chrome，再减卷帘的最小高（见
     * `midiLaneHeightBudget`）。卷帘永远至少留 160px —— 拖到再高也不该把音符区
     * 压成一条缝。面板高度是布局事实，只有 ResizeObserver 能可靠地告诉 React。
     */
    const [maxStackPx, setMaxStackPx] = React.useState<number>(MIDI_LANE_HEIGHT.max);
    const chromePx = rulerHeight + PARAM_EDITOR_BOTTOM_BAR_PX;
    React.useEffect(() => {
        const element = areaRef.current;
        if (!element || typeof ResizeObserver !== "function") return;
        const measure = () => setMaxStackPx(midiLaneHeightBudget(element.clientHeight, chromePx));
        measure();
        const observer = new ResizeObserver(measure);
        observer.observe(element);
        return () => observer.disconnect();
    }, [chromePx]);

    /**
     * 拖动中：把预算内重新分配后的每一行高度**直接写进 DOM**。
     *
     * 【为什么两列都要写】左列是标签、右列是画布，两列各自是一棵子树；只写一边会
     * 让第 N 行的刻度与柱子错开。行元素用 `data-hs-midi-lane-row` 标记（两列各一个）。
     */
    const writeLaneHeights = React.useCallback((next: readonly MidiLaneSpec[]) => {
        const root = areaRef.current;
        if (!root) return;
        for (const lane of next) {
            const rows = root.querySelectorAll<HTMLElement>(`[data-hs-midi-lane-row="${lane.id}"]`);
            for (const row of rows) row.style.height = lane.heightPx + "px";
        }
    }, []);

    /** 拖高：被拖的那一行保持，其它行按预算压缩（不拒绝这一次拖动）。 */
    const onLiveLaneHeight = React.useCallback(
        (id: string, heightPx: number) => {
            const draft = updateMidiLane(laneSpecs, id, { heightPx });
            writeLaneHeights(fitMidiLaneHeights(draft, maxStackPx, id));
        },
        [laneSpecs, maxStackPx, writeLaneHeights],
    );

    /** 渲染用的行高：设置里存的是"意图"，屏幕上的高度还要过一遍预算。 */
    const laneRows = React.useMemo(
        () => fitMidiLaneHeights(laneSpecs, maxStackPx),
        [laneSpecs, maxStackPx],
    );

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
    const keysScaleNotes = React.useMemo(
        () => scalePitchClassesAt(viewportCenterSec),
        [scalePitchClassesAt, viewportCenterSec],
    );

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
     * 循环周期的**拖动草稿**（源域右缘；`null` = 没有在拖）。
     *
     * 【为什么与长度草稿分开】两个把手改两个数：长度是工程域（播多久），周期是
     * 源域（一份内容多长）。共用一个 ref 会让"拖圈数"顺手把"拖周期"的草稿覆盖掉，
     * 而两者在 Loop 片段上互不投影。
     */
    const itemCycleDraftRef = React.useRef<number | null>(null);
    /*
     * 边界读数：草稿优先，否则就是 **clip 的长度**。
     *
     * 【为什么不再有"等回读"的乐观层】`set_clip_state` 的 `pending` reducer 会
     * 立刻把 `clip.lengthSec` 写成提交值（`applyOptimisticClipState`），因此
     * `roll.lengthSec` 在下一个渲染就已经是新值。旧实现另存一份"已提交值"，
     * 它的清空条件是"回读追上提交值" —— 一旦提交失败，那个值就永久挡住真实长度。
     */
    const readItemWindow = React.useCallback(() => {
        const base = roll.itemWindow;
        const withLength =
            itemEndDraftRef.current == null
                ? base
                : withWindowLength(base, itemEndDraftRef.current);
        return itemCycleDraftRef.current == null
            ? withLength
            : withWindowSourceEnd(withLength, itemCycleDraftRef.current);
    }, [roll.itemWindow]);
    /*
     * 可编辑区的**读取器**（不是值）。
     *
     * 【为什么读 `readItemWindow` 而不是读模型里的那个常量】拖末端手柄时草稿只写
     * ref + requestFrame（手势期间不碰 React）。作为值传给画布，遮罩会停在松手前
     * 的那一刻，而边界线（读同一个 ref）已经在动 —— 两层不一致。
     */
    const readRegion = React.useCallback(() => {
        const region = resolveLoopRegion(readItemWindow());
        return { startSec: region.startSec, endSec: region.endSec };
    }, [readItemWindow]);
    const setItemEndDraft = React.useCallback(
        (lengthSec: number | null) => {
            itemEndDraftRef.current = lengthSec;
            viewportApi.kernel.requestFrame();
        },
        [viewportApi.kernel],
    );
    const setItemCycleDraft = React.useCallback(
        (sourceEndSec: number | null) => {
            itemCycleDraftRef.current = sourceEndSec;
            viewportApi.kernel.requestFrame();
        },
        [viewportApi.kernel],
    );
    /** 一次拖动 / 一次按键 = 一条 `set_clip_state` = 一个撤销单元。 */
    const commitItemEnd = React.useCallback(
        (lengthSec: number) => roll.setItemLength(lengthSec),
        [roll],
    );
    /** 草稿态（还没有实体片段）：边界线画虚线。 */
    const readIsDraftItem = React.useCallback(
        () => roll.itemTarget.kind === "draft",
        [roll.itemTarget],
    );
    /*
     * 末端手柄的可用性与**原因**。
     *
     * 【为什么原因在这里算】"能不能拖"和"为什么不能拖"必须同源：把它们分给两个
     * 判断（一个看 writable、一个看 reversed），迟早出现"能拖但提示说不能"。
     *
     * 【为什么只剩一种原因】倒放与 Loop 的"请在时间轴调整长度"已经删除：它们能拖，
     * 而且拖了有意义（长度是裁剪窗，不是内容长度 —— 见 `resolveItemEndResizeBlock`）。
     */
    const itemEndBlock = React.useMemo(
        () => resolveItemEndResizeBlock(roll.itemTarget),
        [roll.itemTarget],
    );
    const itemEndDisabledTooltip = t("midi_item_end_disabled");
    /*
     * 末端手柄的提示随模式变（S-12）。
     *
     * 同一个把手在 Loop 片段上改的是**圈数**（长度 = 圈数 × 周期），在非 Loop 片段上
     * 改的是**内容长度**。提示若两处都写"改变片段长度"，用户永远学不会"拖它 = 多播
     * 几遍" —— 而那正是这个把手在 Loop 上唯一的语义。
     */
    const itemEndTooltip = React.useMemo(
        () =>
            resolveLoopRegion(roll.itemWindow).looped
                ? t("midi_item_end_tooltip_loop")
                : t("midi_item_end_tooltip"),
        [roll.itemWindow, t],
    );

    /*
     * 循环括号的两个把手：文案 + 可拖性。
     *
     * 【为什么可拖性在这里算，而不是让组件自己判断】"能不能拖"和"为什么不能拖"
     * 必须同源（与末端手柄同一条纪律）。周期有三种"不能"（非 Loop / 只读 /
     * 宿主决定），圈数只有两种 —— 把它们各自算成一句提示，用户才不会看到
     * "拖了没反应"。
     */
    const loopHandles = React.useMemo<MidiLoopBracketHandles>(() => {
        const state = resolveLoopCycleState(roll.itemWindow, {
            readonly: roll.itemTarget.kind !== "item" || !roll.itemTarget.writable,
        });
        const readonlyBlocked = t("midi_loop_blocked_readonly");
        const hostBlocked = t("midi_loop_blocked_host");
        return {
            cycle: {
                label: t("midi_loop_cycle"),
                tooltip: t("midi_loop_cycle_tooltip"),
                blockedTooltip: state.block === "host-period" ? hostBlocked : readonlyBlocked,
                editable: state.editable,
            },
            repeats: {
                label: t("midi_loop_repeats"),
                tooltip: t("midi_loop_repeats_tooltip"),
                blockedTooltip: readonlyBlocked,
                editable: state.looped && state.block !== "readonly",
            },
        };
    }, [roll.itemWindow, roll.itemTarget, t]);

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
            if (hThumb) {
                syncDomScrollbar({
                    axis: "x",
                    track: hTrack,
                    thumb: hThumb,
                    insetPx: AXIS_W,
                    geometry: midiScrollbarGeometry(frame, "x"),
                });
            }
            if (vThumb) {
                syncDomScrollbar({
                    axis: "y",
                    track: vTrack,
                    thumb: vThumb,
                    geometry: midiScrollbarGeometry(frame, "y"),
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
                    getGeometry: () => midiScrollbarGeometry(kernel.read(), "x"),
                    getScroll: () => kernel.read().scrollLeftPx,
                    getViewportSize: () => kernel.read().viewportWidthPx,
                    // 水平滚动上限**就是**内容宽（共享口径，见 midiScrollRange）。
                    getMaxScroll: () => kernel.read().contentWidthPx,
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
                    getGeometry: () => midiScrollbarGeometry(kernel.read(), "y"),
                    getScroll: () => kernel.read().scrollTopPx,
                    getViewportSize: () => kernel.read().viewportHeightPx,
                    getMaxScroll: () => maxScrollTopPx(kernel.read()),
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

    /** 通道身份色（主题相关）：画布与着色模式共用**同一个**函数。 */
    const channelPaint = React.useCallback(
        (channel: number) => midiChannelPaint(channel, isDark ? "dark" : "light"),
        [isDark],
    );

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
            readRegion,
            readMarquee: () => marqueeRef.current,
            readSnapGuide: () => snapGuideRef.current,
            channelPaint,
            /*
             * 着色模式（F-06）：三种模式各自回答一个问题，判定在 `noteColorFor`。
             * 画布只问"这一枚是什么颜色"，因此切模式不需要画布知道有几种模式。
             */
            noteColor: (note) =>
                noteColorFor({
                    mode: midiSettings.noteColorMode,
                    note,
                    channelPaint,
                    theme: isDark ? "dark" : "light",
                }),
            /*
             * 时值标签（F-05）：关掉时返回空串 —— 画布据此**不写**，而不是写一个
             * 空标签占位。BPM 用编辑器自己的（take 的速度），否则时值会在导入的
             * MIDI 上整体错一档。
             */
            formatNoteLength: midiSettings.showNoteLength
                ? (lengthSec: number) => noteLengthLabel(lengthSec, timeContext.bpm)
                : () => "",
            quantizePreview: roll.quantizePreview,
            takeDiff: roll.takeDiff,
            showChannelBadge: midiSettings.showChannelBadge,
            readHoverIndex: roll.readHoverIndex,
            scaleSegments: roll.scaleSegments,
            readPitchSource: roll.readPitchSource,
            visibleChannels: midiSettings.visibleChannels,
        }),
        [
            colors,
            channelPaint,
            fontFamily,
            midiSettings.noteColorMode,
            midiSettings.showNoteLength,
            timeContext.bpm,
            readRegion,
            ghostNotes,
            isDark,
            marqueeRef,
            midiSettings.showChannelBadge,
            midiSettings.showGhosts,
            roll.quantizePreview,
            roll.takeDiff,
            readDisplayNotes,
            readSelectionPreview,
            roll.readHoverIndex,
            roll.readSelected,
            roll.readPitchSource,
            midiSettings.visibleChannels,
            roll.scaleSegments,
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
            const maxLeft = maxScrollLeftPx(view.pxPerSec, roll.lengthSec, view.viewportWidthPx);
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
                        scaleNotes={keysScaleNotes}
                        t={t}
                    />
                </div>
                {laneVisible && laneRows.length > 0 ? (
                    <div
                        className="shrink-0 border-r border-qt-border bg-qt-window"
                        style={{ width: AXIS_W }}
                    >
                        {laneRows.map((spec) => (
                            <div
                                key={spec.id}
                                data-hs-midi-lane-row={spec.id}
                                data-hs-midi-lane-surface="left"
                                /* 与右列**同一个** class（含第一条的上边线）。 */
                                className="relative border-t border-qt-border"
                                style={{ height: spec.heightPx }}
                            >
                                <MidiLaneLabel
                                    lanes={lanes}
                                    spec={spec}
                                    maxStackPx={maxStackPx}
                                    onLiveHeight={(heightPx) => onLiveLaneHeight(spec.id, heightPx)}
                                />
                            </div>
                        ))}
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
                    {/*
                     * 时间范围拖动带（M-02）：标尺顶部 6px。
                     *
                     * 【为什么必须压在标尺上】标尺其余部分已经是"按住拖 = 播放头
                     * 跟随"，范围拖动只能占一条专用带；而这条带同时就是范围自身的
                     * 视觉（顶部 6px band），看到哪就能拖哪。
                     */}
                    <div
                        data-hs-midi-time-range-band
                        /*
                         * 【为什么是 `separator` 而不是 `aria-hidden`】它是一条**可拖动的
                         * 分隔**（把编辑范围切成一段），不是装饰。`aria-hidden` 让读屏
                         * 完全不知道这里有一条能改变命令作用域的手势带 —— 而那正是它
                         * 此前"没人发现"的另一半原因（看不见 + 念不到）。
                         */
                        role="separator"
                        aria-label={t("midi_time_range_band")}
                        data-tooltip={t("midi_time_range_band_hint")}
                        className="absolute inset-x-0 top-0 z-20 cursor-crosshair"
                        /* 高度由 CSS 拥有（悬停要长高 2px，行内样式会压住它）。 */
                        style={{
                            ["--hs-midi-range-band-h" as string]: `${MIDI_TIME_RANGE_BAND_PX}px`,
                        }}
                        onPointerDown={(event) => onTimeRangePointerDown(event)}
                    />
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
                     * 循环括号（I49 / S-11）：画出**可编辑区**并在右端写 ×K。
                     *
                     * 【为什么它在标尺而不是画布里】它回答"我编辑的是哪一段"，
                     * 与"这一段时间是多少"同一个表面。画进音符画布会让它跟着音符
                     * 一起被重绘，而它其实只随视口与窗口变化。
                     */}
                    <MidiLoopBracket
                        readViewport={readViewport}
                        readItemWindow={readItemWindow}
                        subscribePaint={subscribePaint}
                        handles={loopHandles}
                        snapCycle={
                            roll.snapEnabled
                                ? (sourceSec) => roll.musicalGrid.snapSec(sourceSec)
                                : null
                        }
                        isNoSnap={roll.isNoSnapEvent}
                        stepSecAt={(sourceSec) => roll.musicalGrid.stepSecAt(sourceSec)}
                        barSecAt={(sourceSec) => roll.musicalGrid.barSecAt(sourceSec)}
                        onDraft={setItemCycleDraft}
                        onCommitCycle={roll.setItemCycle}
                        onCommitRepeats={roll.setItemRepeats}
                        onResetCycle={roll.fitCycleToContent}
                        onReadout={(anchor, value) =>
                            roll.readout.showPointer(anchor, [
                                value.kind === "cycle"
                                    ? tVars("midi_readout_length_value", {
                                          label: t("midi_loop_cycle"),
                                          value: roll.readoutDuration(value.sec),
                                      })
                                    : tVars("midi_loop_repeat", { cycles: value.cycles }),
                            ])
                        }
                        onReadoutEnd={() => roll.readout.hidePointer()}
                        formatRepeat={(cycles) => tVars("midi_loop_repeat", { cycles })}
                        formatLength={roll.readoutDuration}
                        color={colors.itemBoundary}
                    />
                    {/* 片段末端命中带：标尺底整宽 6px，拖它改片段长度（见组件头注）。 */}
                    <MidiItemEndBand
                        readViewport={readViewport}
                        readItemWindow={readItemWindow}
                        onDraft={setItemEndDraft}
                        onCommit={commitItemEnd}
                        onReset={() => {
                            void roll.fitLengthToContent();
                        }}
                        onReadout={(anchor, lengthSec) => {
                            roll.readout.showPointer(anchor, [
                                tVars("midi_readout_length_value", {
                                    label: t("midi_readout_length"),
                                    value: roll.readoutDuration(lengthSec),
                                }),
                            ]);
                        }}
                        onReadoutEnd={() => roll.readout.hidePointer()}
                        subscribePaint={subscribePaint}
                        projectGrid={roll.projectGrid}
                        snapEnabled={roll.snapEnabled}
                        label={t("midi_item_end")}
                        tooltip={itemEndTooltip}
                        disabledTooltip={itemEndDisabledTooltip}
                        canResize={itemEndBlock === null}
                        isNoSnap={roll.isNoSnapEvent}
                        formatLength={roll.readoutDuration}
                    />
                </div>

                {/*
                 * 卷帘盒子的宽度变量：检查器与竖直滚动条**共用**同一个值。
                 *
                 * 【为什么必须共用】检查器 z-30、滚动条 z-20，两者都在右缘；
                 * 检查器一开就把滚动条整个盖住 —— 用户只能靠滚轮，而且看不出来
                 * 还能滚（F-08）。把"检查器占多宽"写成一个变量，滚动条就贴在它左边，
                 * 始终可见可点；检查器仍然是覆盖而不是挤压（否则 480px 的面板会被
                 * 压到 180px）。
                 */}
                <div
                    className="relative min-h-0 flex-1"
                    style={
                        {
                            ["--midi-inspector-w" as string]: roll.inspectorOpen
                                ? "min(300px, 70%)"
                                : "0px",
                        } as React.CSSProperties
                    }
                >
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
                        // 鬼影数量：浏览器门禁据此确认"同轨道其它片段确实被画了"。
                        data-midi-ghost-count={ghostNotes.length}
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
                                    readItemWindow={readItemWindow}
                                    readIsDraft={readIsDraftItem}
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
                    {/*
                     * 空态：**动作 + 结果**，不是陈述（S-05）。
                     *
                     * "没有音符"回答的是"现在是什么"，而用户此刻要知道的是"怎么开始"。
                     * 只在可写时出现：只读 take 上提示"双击添加"就是一句谎话。
                     */}
                    {!roll.loading && roll.notes.length === 0 && roll.itemTarget.writable ? (
                        <div
                            className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center"
                            data-hs-midi-empty-hint
                        >
                            <span className="text-qt-sm text-qt-text-muted">
                                {t("midi_canvas_empty_hint")}
                            </span>
                        </div>
                    ) : null}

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
                        className="absolute top-0 z-20 w-2 cursor-default"
                        style={{
                            bottom: PARAM_EDITOR_BOTTOM_BAR_PX,
                            // 让开检查器：两者共用同一个宽度变量（见卷帘容器的注释）。
                            right: "var(--midi-inspector-w, 0px)",
                        }}
                    >
                        <div
                            ref={viewportApi.vScrollbarThumbRef}
                            data-hs-scrollbar-thumb="vertical"
                            className="absolute left-0 w-full cursor-grab rounded-full bg-(--qt-scrollbar-thumb)"
                        />
                    </div>
                </div>

                {laneVisible && laneRows.length > 0 ? (
                    /*
                     * 行栈：高度由各行自己决定（拖动中直接改 DOM），因此容器不写死高度。
                     * 手柄只在左列 —— 绘图区顶边不再被"拖高"吃掉（F-11）。
                     */
                    <div className="relative shrink-0 bg-qt-window">
                        <MidiLaneStack
                            lanes={lanes}
                            maxStackPx={maxStackPx}
                            playheadLineRef={lanePlayheadRef}
                        />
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
