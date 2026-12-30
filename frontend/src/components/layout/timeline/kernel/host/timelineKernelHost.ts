/**
 * 时间轴渲染内核 · 命令式宿主
 *
 * 【主要内容】
 * 把内核各模块装配成一个可运行的宿主：创建 WebGL2 上下文、滚动内核与渲染循环；
 * 绑定 wheel / 中键平移 / 滚动条拖拽 / 键盘输入；在 rAF 内按层序绘制
 * 「网格 → 轨道行分界线 → clip 块面」（一次 draw call）并同步细节层、
 * 播放头、标尺与轨道头；在内容 / 缩放 / 行高变化时重建几何。
 * 波形层经 `viewportLayers` 插槽绘制（`TimelineWaveformSurface` 注册），
 * 命中测试由 `hitAt()` 调用 `kernel/interaction/*` 完成。
 *
 * 【作用】
 * 这是「自绘滚动 + 单 WebGL2」的运行时载体：
 * - 没有任何随原生滚动移动的 DOM **内容**层 → 不需要同帧同步提交，渲染完全由 rAF 调度；
 * - 块面几何以内容坐标常驻 GPU → 滚动帧只更新 `u_viewOrigin`（`repaint`，零重建）；
 * - clip 细节（旋钮 / 徽标 / 标签 / 淡变曲线 / 吸附三角）由 Canvas2D 覆盖层承担，
 *   同样采用「内容坐标 + 窗口平移」策略，滚动在窗口余量内只移动画布、不重绘。
 *
 * 【与其他模块的关系】
 * - 上游：React 外壳（`TimelineKernelView`）提供 DOM 节点与数据镜像；播放头位置
 *   另经 `args.playheadSec` getter 直连面板的视觉插值 ref（镜像滞后一次提交，
 *   见 `readPlayheadSec`）。
 * - 复用：`runtime/timelineAxis`（坐标投影）、`runtime/buildTimelineTicks`（刻度）、
 *   `runtime/timelineCanvasModel`（clip 几何）、`runtime/timelineCanvasStyle`（样式 / 字体）、
 *   `runtime/timelineCanvasRenderer`（细节层绘制）、`runtime/timelineScrollRange`（缩放解析）。
 * - 独立性：纯 TS（无 React）；GL 资源、事件监听与细节画布在 `dispose` 中全部释放。
 *
 * 【两条标脏通道（勿混用）】
 * - `invalidateScene()`：内容 / 缩放 / 主题变化 → 下一帧重建**全部** GPU 几何；
 * - `invalidatePlayhead()`：播放头逐帧移动（60fps）→ **仅重绘**，不碰几何。
 *   播放头若误用前者，等于每帧重传顶点缓冲，会抵消内核存在的意义。
 *
 * 【坐标系约定（评审检查项）】
 * - 块面实例与细节层绘制**都用内容坐标**；前者靠 `u_viewOrigin` uniform 平移，
 *   后者靠画布元素的 `left/top` 平移，两者共用同一个窗口原点，滚动时不会分离。
 * - 标尺播放头位于标尺内容层内（用内容坐标 `left`）；轨道区播放头位于内核视口
 *   容器内（用视口坐标 `translateX`）。混用会导致双重计滚动或粘屏。
 *
 * 【边界：标尺与轨道头保留 DOM】
 * 标尺（含 Tempo Map 行）与左侧轨道头是重交互、低频变化的 DOM 子树，**有意**不搬进
 * canvas（搬进去等于重写 Tempo 旗帜拖拽、内联编辑、右键菜单与电平表）；本宿主只在
 * rAF 内同步它们跟随视口的部分（见 `syncDom`）。轨道区（网格 / clip 波形 / 交互命中）
 * 才由内核自绘。
 */

import { PANEL_REATTACHED_EVENT } from "../../../../dock/useDockSlot";
import { clipItemGain } from "../../clipGain";
import { createElementValueWriter, shouldWrite } from "./timelineDomWriteGuards";
import { withStage } from "../../../../../services/mainThreadBeacon";
import type { ClipInfo, TrackInfo } from "../../../../../features/session/sessionTypes";
import {
    isModifierActive,
    isNoneBinding,
} from "../../../../../features/keybindings/keybindingsSlice";
import { resolveClipSelectionModifiers } from "../../../../../features/keybindings/clipSelectionModifiers";
import { modifierView } from "../../../../../features/keybindings/modifierState";
import type { Keybinding } from "../../../../../features/keybindings/types";
import { isPrimaryModifierDown } from "../../../../../utils/platform";
import { WHEEL_LINE_HEIGHT_PX } from "../../../../../utils/pinchGesture";
import { armRightDragContextMenuGuard } from "../../../../../utils/rightDragContextMenuGuard";
import { resolveClipContentKind } from "../../../../../utils/clipContentKind";

import { getTimelineWheelAction, type ScrollbarZone } from "../../../wheelGesture";
import { buildTimelineTicks, type TimelineTick } from "../../runtime/buildTimelineTicks";
import { createTickAxis } from "../../runtime/tickAxis";
import { TICK_WINDOW_LAG_PX } from "../../runtime/tickWindow";
import { shouldCommitViewport } from "../../runtime/viewportCommit";
import {
    createTimelineAxis,
    playheadLineLeftPx,
    type TimelineAxis,
    rulerLayerTranslatePx,
} from "../../../renderKernel/timelineAxis";
import { createPlayheadElementWriter } from "../../../renderKernel/playheadElements";
import { buildSparseClipRenderModel } from "../../runtime/timelineCanvasModel";
import { drawTimelineCanvas } from "../../runtime/timelineCanvasRenderer";
import { drawTimelineClipHeaderLayer } from "../../runtime/timelineClipHeaderRenderer";
import { clearCanvasPhysical, rasterize } from "../../../renderKernel/canvasRaster";
import { parseRgbaColor, type GlClipBodySink } from "../../runtime/timelineClipGlRenderer";
import {
    buildTimelineClipVisualStyle,
    resolveFontFamily,
    resolveThemeColor,
} from "../../runtime/timelineCanvasStyle";
import { hitClipHeaderControl, type ClipHeaderControl } from "../interaction/clipHeaderControls";
import { resolveClipParamSelectionMode } from "../interaction/clipParamSelectionMode";
import { isFadeShapeCycleModifierHeld } from "../../fadeShapeCycle";
import { noteFadeLinePointerDown } from "../../hooks/fadeLineClickGesture";
import { effectiveFadeSec, hitClipFadeTarget } from "../interaction/fadeTargets";
import type { FadeContextSide } from "../../FadeContextMenu";
import { hitOverlapControl } from "../interaction/overlapControls";
import { resolveOverlapPressTarget } from "../interaction/overlapPress";
import {
    resolveClipHeaderLayout,
    resolveClipHeaderViewportGeometry,
    CLIP_HEADER_RATE_BADGE_ANCHOR_WIDTH_PX,
} from "../interaction/clipHeaderLayout";
import { hitInactiveTakeLane } from "../../takeLanes";
import { isPluginMode } from "../../../../../services/hostCapabilities";
import { resolveHorizontalWheelZoom } from "../../runtime/timelineScrollRange";
import { shouldNotifySharedViewport } from "../../runtime/sharedViewportNotify";
import { subscribeDevicePixelRatio } from "../../../../../hooks/useDevicePixelRatio";
import {
    CLIP_BODY_PADDING_Y,
    CLIP_HEADER_HEIGHT,
    DEFAULT_PX_PER_SEC,
    DEFAULT_ROW_HEIGHT,
    MAX_ROW_HEIGHT,
    MIN_ROW_HEIGHT,
    NEW_TRACK_SENTINEL,
    TRACK_ADD_ROW_HEIGHT,
    WHEEL_ZOOM_IN_FACTOR,
    WHEEL_ZOOM_OUT_FACTOR,
} from "../../constants";
import { hitTest, type ClipHitRegion, type HitTestClip } from "../interaction/hitTest";
import { resolveMidiPreviewIdentity } from "../../../../../features/midiEditor/previewIdentity";
import type { SeekGesturePhase } from "../interaction/seekGesture";
import {
    resolveDragDelta,
    resolveFadeDrag,
    resolveTrimEdge,
    type FadeSide,
    type TrimEdge,
} from "../interaction/dragGeometry";
import { clipIntersectsBox, resolveBoxBounds, type BoxBounds } from "../interaction/boxSelection";
import {
    rowBandIntersects,
    timeBandIntersects,
} from "../../../../../features/selection/marqueeHit";
import {
    MARQUEE_MODE_ORDER,
    marqueeModeGlyph,
    type MarqueeMode,
} from "../../../../../features/selection/marqueeMode";
import { installConstraintCycler } from "../../../../../features/selection/constraintCycler";
import { beginMiddlePan } from "../../../shared/middlePan";
// （拖拽起手的选区收敛判定在面板侧，见 `interaction/primeSelection`：它需要
// "选区来源"这一 Redux 事实，宿主不持有。）
// 逐帧手势分派表：穷尽性由 `moveDispatch.test.ts` 守住（漏分支曾是
// 「吸附偏移手柄拖一下就冻结」的根因，手写 if 链没有任何编译期保障）。
import { resolveMoveDispatch } from "../interaction/moveDispatch";
import { createGlCanvas } from "../../../renderKernel/gl/glContext";
import { CLIP_INSTANCE_FLOATS, writeFlatInstance } from "../../../renderKernel/gl/instanceLayout";
import { createSdfBoxProgram } from "../../../renderKernel/gl/sdfBoxProgram";
import {
    computeScrollbar,
    scrollDeltaFromThumbDrag,
    scrollTargetFromTrackClick,
    scrollbarContentSizePx,
} from "../../../renderKernel/scrollbars";
import { normalizeWheelDelta } from "../input/normalizeWheel";
// 场景重建判定：**行高判据必须与几何构建所用行高同源**（都用内核值，不用 React
// 镜像）。用镜像会让"内核已换行高、几何还是旧行高"的那一帧逃过重建 —— 画布按旧
// 行高绘制一帧，即用户报告的"竖直缩放后竖直方向抽动"。见该模块文件头与回归测试。
import { shouldRebuildScene } from "../input/sceneRebuildPolicy";
import {
    resolveVerticalZoomScrollTop,
    resolveVerticalZoomStep,
    type VerticalZoomRequest,
} from "../input/verticalZoomRequest";
import {
    createVerticalZoomFlight,
    shouldSettleVerticalZoom,
    type VerticalZoomFlight,
} from "../input/verticalZoomSettle";
// 拖拽边缘自动滚屏：内核自绘滚动没有浏览器兜底，缺了它 clip 拖到视口边缘就再也
// 无法继续右移（设计文档早已承诺、此前未实现）。
import { dragAutoScrollAxesForGesture, resolveDragEdgeScroll2D } from "../input/dragAutoScroll";
// 缩放方向判定：**不能只看 deltaY 的符号**（`deltaY = 0` 会被判成缩小、变号噪声会
// 逐事件翻转方向 → Windows 上表现为剧烈抖动）。见该模块文件头与回归测试。
import {
    createWheelZoomAccumulator,
    resolveWheelZoomStep,
    type WheelZoomAccumulator,
} from "../input/wheelZoomIntent";
import {
    anchoredDeltaSec,
    deltaSecToContentPx,
    dragDeltaSec,
    pointerSecAt,
} from "../../runtime/dragAnchor.js";
import { createRenderLoop } from "../../../renderKernel/renderLoop";
import { createClipInstanceBuilder } from "../scene/clipInstances";
import { resolvePlayheadSec, shouldRepaintForPlayhead } from "../scene/playheadInvalidation";
import { buildGridInstances } from "../scene/gridInstances";
import type { FlatInstance, Rgba } from "../../../renderKernel/instanceTypes";
import { createScrollKernel, type TimelineViewportState } from "../../../renderKernel/scrollKernel";
// 竖向键盘翻页与参数编辑器内核**共用**同一份解析（见 onKeyDown 说明）。
import { resolveKeyboardScrollTarget } from "../../../renderKernel/keyboardScroll";
import { snapToDevicePx, verticalHairlineGeometry } from "../../../../../utils/devicePixelLine";
import { syncCaptureBandElements } from "../../../../../features/capture/captureBandDom";
import {
    createCaptureBandFrontierGate,
    gateCaptureBands,
    type CaptureBands,
} from "../../../../../features/capture/captureRange";
import { isStylusLike } from "../../../../../utils/penInput";

/** `buildTimelineTicks` 的入参类型（用于让数据镜像的字段类型自动对齐）。 */
type BuildTicksArgs = Parameters<typeof buildTimelineTicks>[0];

/** 宿主渲染所需的数据镜像（由 React 外壳提供，每次 render 更新）。 */
export interface TimelineKernelData {
    readonly tracks: readonly TrackInfo[];
    readonly clips: readonly ClipInfo[];
    /** 工程总时长（秒）。 */
    readonly projectSec: number;
    readonly darkMode: boolean;
    readonly bpm: number;
    readonly beatsPerBar: number;
    readonly grid: BuildTicksArgs["grid"];
    readonly primaryTimeUnit: BuildTicksArgs["primaryUnit"];
    readonly secondaryTimeUnit: BuildTicksArgs["secondaryUnit"];
    readonly minLabelSpacingPx: number;
    /**
     * 用户配置的最小弱网格线像素间距。
     *
     * 必须与 DOM 标尺同源：它参与 `resolveGridLineSpacing` 的预算，内核漏传时
     * GL 网格会按默认值 8 取步长，与标尺的档位分叉（网格线与标尺刻度错位）。
     */
    readonly minGridSpacingPx: number;
    /**
     * Swing 强度（0-100），作用于弱网格线的奇数格。
     *
     * 同上：内核漏传时 GL 网格不 swing，而标尺刻度按 swing 后的位置排布 ——
     * 两者在 swing > 0 时整体错开最多半步。
     */
    readonly swingPercent: number;
    readonly tempoMap: BuildTicksArgs["tempoMap"];
    /**
     * 单条轨道高度（CSS px）。
     *
     * 必须与左侧轨道头同源（`constants.ts` 的 rowHeight 状态）：内核独立取值会让
     * 左右两列的行错位——轨道头第 N 行与轨道区第 N 行不在同一水平线上。
     */
    readonly rowHeight: number;
    /** 播放头位置（工程秒），由内核在 rAF 内读取。 */
    readonly playheadSec: number;
    /**
     * 滚轮手势相关的键位绑定（与旧实现同一套 keybinding 体系）。
     *
     * 滚轮语义完全由绑定决定，不能写死修饰键：时间轴默认「无修饰键滚轮 =
     * 水平缩放」（`modifier.horizontalZoom` 是 none-binding，在无修饰键时命中）、
     * Shift = 水平滚动、Alt = 垂直滚动；悬停自绘滚动条时滚轮只作用于该轴，
     * 按住 `modifier.scrollbarZoom`（默认 Alt）改为该轴缩放。用户可在
     * 键位设置里改绑（触摸板 / REAPER / Vegas 预设各不相同），写死会让
     * 「滚轮缩放 / 滚动」在非默认预设下全部失效。
     */
    readonly keybindings: {
        readonly horizontalZoom: Keybinding | null;
        readonly verticalZoom: Keybinding | null;
        readonly scrollHorizontal: Keybinding | null;
        readonly scrollVertical: Keybinding | null;
        readonly scrollbarZoom: Keybinding | null;
        /**
         * 淡变形状循环（`modifier.fadeShapeCycleClick`）。
         *
         * 修饰键 + 单击包络线 = 循环切换形状并重置曲率；拖动超过阈值仍是改长度。
         */
        readonly fadeShapeCycle: Keybinding | null;
        /**
         * 多选切换（`modifier.clipMultiSelectToggle`，默认 Ctrl / macOS ⌘）。
         *
         * 与旧实现 `TrackLane` / `ClipItem` 同一套绑定：写死 Ctrl/⌘ 会让用户改绑后
         * 内核与旧实现行为分叉（键盘上按什么，时间轴上就得是什么）。
         */
        readonly clipMultiSelectToggle: Keybinding | null;
        /**
         * 范围选择（`modifier.clipRangeSelect`，默认 Shift）。
         *
         * 修饰键 + 单击 = 从锚点 clip 到目标 clip 的范围选择（旧实现
         * `selectClipRangeByRect`）。
         */
        readonly clipRangeSelect: Keybinding | null;
        /**
         * 音频块范围 → 参数编辑器选区（`modifier.clipRangeToParamSelection`，
         * 默认 Alt）。
         *
         * 修饰键 + **右键单击** clip = 把该块范围并入参数编辑器选区；若该块范围已被
         * 完整覆盖则挖掉（同一个块再右键一次回到原状）。实际改选动作由
         * `PianoRollPanel` 执行，本内核只负责判定修饰键，并把
         * `mode: "toggle"` 随 `onClipParamSelectionGesture` 的第二个参数传出去。
         *
         * 【为什么是右键单击】左键双击 clip 主体已被移除：它极易与「选中 clip」的
         * 多次点击误触混淆，且会顺带把复制/剪切的焦点切到参数编辑器侧，干扰 clip 的
         * 复制/剪切。Ctrl 在时间轴上属于多选切换、Shift 属于范围选择，而 Alt 在
         * **点击**层面是空的（它的绑定都是拖拽：slip / stretch / 淡变曲率），因此
         * 不与任何既有手势冲突。
         */
        readonly clipRangeToParamSelection: Keybinding | null;
        /** 框选模式循环（`selection.cycleMarqueeMode`）。 */
        readonly cycleMarqueeMode: Keybinding | null;
        /**
         * 拉伸（`modifier.clipStretch`，默认 Alt）。
         *
         * **只为悬停光标**服务：按住它悬停在边缘 = 拉伸，光标应变 `col-resize`
         * （旧实现 `ClipEdgeHandles` 的 `cursor: altPressed ? "col-resize" : "ew-resize"`）。
         * 手势本身的模式判定在面板侧（按下时定死），内核不重复实现。
         */
        readonly clipStretch: Keybinding | null;
        /**
         * 淡变曲率拖拽（`modifier.fadeCurvatureDrag`，默认 Alt）。
         *
         * 同样只为悬停光标：按住它悬停在包络线上 = 调曲率，光标应为 `move`。
         */
        readonly fadeCurvatureDrag: Keybinding | null;
    };
    /** 水平缩放是否以播放头为锚点（`playheadZoomEnabled`）。 */
    readonly playheadZoomEnabled: boolean;
    /** 初始水平缩放（CSS px/秒）：仅用于首次创建滚动内核。 */
    readonly initialPxPerSec: number;
    /**
     * **被选中的全部 Clip**（唯一真值，来自 `session.clipSelection.ids`）。
     *
     * 【为什么不再用 "selectedClipId || multiSelectedClipIds"】那是两个真值加一个
     * "或"：Ctrl 框选把 multi 清空之后，最后点击的那条 clip 仍然靠 `selectedClipId`
     * 留着描边 —— 用户看到的是"框选全取消了，还剩一个"。
     */
    readonly selectedClipIds: readonly string[];
    /** 焦点 / 主目标（只决定焦点环与参数编辑器目标，不决定描边）。 */
    readonly primaryClipId: string | null;
    /** @deprecated 投影：= `selectedClipIds`。仅为尚未迁移的消费者保留。 */
    readonly multiSelectedClipIds: readonly string[];
    /** @deprecated 投影：= `primaryClipId`。 */
    readonly selectedClipId: string | null;
    /**
     * 静音检测预览区段（`session.silencePreviewSegments`）。
     *
     * 键 = clip id，值 = **工程秒**的 `[起, 止]` 区间数组。细节层按半透明红色
     * 覆盖绘制（与旧实现 `ClipItem` 的红色层同源）；缺省 = 无预览。
     */
    readonly silenceSegmentsByClipId?: Readonly<
        Record<string, ReadonlyArray<readonly [number, number]>>
    >;
    /**
     * 是否平铺显示全部 Take（`session.showAllTakes`）。
     *
     * 多 Take 的 lane 布局（分界线 + 点击切换）与波形面共用同一套 `takeLanes`
     * 数学；关闭时每个 clip 只显示活跃 Take（与旧实现一致）。
     */
    readonly showAllTakes: boolean;
    /**
     * 激活 / 禁用的分组 id。
     *
     * 供 header 控件级命中构造 `buildTimelineClipVisualStyle`：分组的激活 / 禁用
     * 状态会改变链徽标的可见性与配色，而**可见性决定偏移量**（静音徽标的 x 依赖
     * 链徽标是否显示）——不传会让命中区与绘制区错位。
     */
    readonly activeGroupIds: readonly string[];
    readonly disabledGroupIds: readonly string[];
}

/**
 * 与内核视口联动的外部 DOM（全部在 rAF 内命令式更新，**不经 React**）。
 *
 * 【为什么是 DOM 而不是自绘】
 * 标尺（含 Tempo Map 行）与左侧轨道头是重交互、低频变化的 DOM 子树：把它们搬进
 * canvas 等于重写 Tempo 旗帜拖拽、内联编辑、右键菜单与电平表，收益极低。这里只把
 * 它们**跟随内核视口**的部分收敛为「每帧一次 transform / scrollTop 写入」——一次
 * 样式写入的成本与图层数量无关，不构成滚动瓶颈，同时天然与旧实现视觉一致。
 */
/**
 * 宿主需要跟随视口的 DOM。
 *
 * 【为什么全部是 getter 而不是元素本身】这些元素可能在**宿主创建之后**才挂载或
 * 被重建（面板停靠重排会搬动 DOM、标尺随视图出现）。按值捕获会让宿主永久持有
 * `null` 或已脱离文档的节点，对应的写入从此**静默失效** —— 表现为"播放头线跟着走、
 * 三角却停在原地"这类只差一半的症状。与 `PianoRollKernelDomSync` 同一约定：
 * 运行时可能变化的东西一律经 getter 现读。
 */
export interface TimelineKernelDomSync {
    /** 标尺内容层：写 `translateX(-scrollLeft)` 跟随水平滚动。 */
    readonly rulerContent?: () => HTMLElement | null;
    /** 轨道头滚动容器：写 `scrollTop` 跟随纵向滚动。 */
    readonly trackListScroller?: () => HTMLElement | null;
    /** 轨道区播放头竖线：写 `translateX` 跟随视口与播放位置。 */
    readonly playheadLine?: () => HTMLElement | null;
    /** 标尺播放头竖线（与轨道区播放头同步）。 */
    readonly rulerPlayheadLine?: () => HTMLElement | null;
    /**
     * 标尺播放头**倒三角**（线与三角必须同一帧、同一视口坐标）。
     *
     * 【为什么必须由内核写】三角此前只在面板的挂载 layout effect 里定位过一次 ——
     * 宿主接管后它再也不更新，于是"停在工程起始处不动"（挂载时的静态位置）。
     * 竖线另有写者所以看起来正常，只有三角失联。
     */
    readonly rulerPlayheadHead?: () => HTMLElement | null;
    /**
     * 吸附高亮内容层（`SnapHighlightLayer` 的容器）：整层写
     * `translate(-scrollLeft, -scrollTop)`。
     *
     * 【为什么是"内容层 + 整层平移"】吸附竖线在组件内部用**内容坐标**布局
     * （`marker.sec × pxPerSec`，与旧实现一致——旧实现把它放在原生滚动的内容层里
     * 靠滚动平移）。内核自绘滚动后没有内容层，这里补一个：层内布局不变，滚动只写
     * 一次 transform，因此拖拽期间每帧重渲染的高亮层不会因滚动而重排。
     */
    readonly snapHighlightContent?: () => HTMLElement | null;
    /**
     * Capture 实时录制带的内容层：与 `snapHighlightContent` 同一机制
     * （内容坐标 + 整层平移）。
     *
     * 【为什么要单独一层】录制中那条带子由工程帧换算成内容坐标（`sec × pxPerSec`），
     * 而它每 200 ms 才更新一次 —— 让它自己跟随滚动就等于把 60 Hz 的滚动也绑在 5 Hz 的
     * 数据上。整层平移把这个矛盾解掉：层内不重排，滚动只写一次 transform。
     */
    readonly captureRangeContent?: () => HTMLElement | null;
    /** 捕获带的**前沿线**元素（`data-capture-range-head`）：内核逐帧写左缘 / 宽 / 高。 */
    readonly captureRangeHead?: () => HTMLElement | null;
    /**
     * 本帧的捕获带（已按呈现前沿裁过；`null` = 当前没有捕获）。
     *
     * 【为什么走 getter】它与播放头一样每帧变（录制推进时 60 Hz），不能放进 React
     * state —— 那会让整个时间轴每帧重渲染。派生见 `captureBandsAt`：5 Hz 快照 +
     * 视觉播放头，与光标线同源。
     */
    readonly captureBands?: () => CaptureBands | null;
    /** 捕获带层的内容宽（CSS px）：内容坐标的裁剪视口 = 时间轴的内容宽。 */
    readonly captureContentWidth?: () => number;
    /**
     * copy 拖拽 ghost 的内容层：整层写 `translate(-scrollLeft, -scrollTop)`。
     *
     * 与 `snapHighlightContent` 同一机制（内容坐标 + 整层平移）——ghost 的位置由
     * 面板按内容坐标算好，滚动时只平移容器，**层内不重排**。copy 模式下原 clip
     * 不动，没有"乐观位置"可依赖，因此必须有这一层。
     */
    readonly ghostContent?: () => HTMLElement | null;
    /**
     * 素材拖入预览的内容层：与 `ghostContent` 同一机制（内容坐标 + 整层平移）。
     *
     * 旧实现把它渲染在 `TrackLane` 内（内核模式下不挂载），几何用内容坐标
     * （`startSec × pxPerSec`），因此迁过来后同样需要这一层。
     */
    readonly dropPreviewContent?: () => HTMLElement | null;
    /**
     * 新建轨道幽灵行的内容层：与 `ghostContent` 同一机制。
     *
     * 拖到全部轨道之下时，旧实现把幽灵行画在最后一行正下方；内核同样把它放在
     * 内容坐标系的 `tracks.length × rowHeight` 处，靠这一层整层平移跟随视口。
     */
    readonly newTrackDropContent?: () => HTMLElement | null;
}

/** 把 `TimelineKernelDomSync` 的 getter 解析成本帧要用的元素（一次性）。 */
function resolveDomSync(sync: TimelineKernelDomSync): {
    rulerContent: HTMLElement | null;
    trackListScroller: HTMLElement | null;
    playheadLine: HTMLElement | null;
    rulerPlayheadLine: HTMLElement | null;
    rulerPlayheadHead: HTMLElement | null;
    snapHighlightContent: HTMLElement | null;
    captureRangeContent: HTMLElement | null;
    captureRangeHead: HTMLElement | null;
    captureBands: CaptureBands | null;
    ghostContent: HTMLElement | null;
    dropPreviewContent: HTMLElement | null;
    newTrackDropContent: HTMLElement | null;
} {
    return {
        rulerContent: sync.rulerContent?.() ?? null,
        trackListScroller: sync.trackListScroller?.() ?? null,
        playheadLine: sync.playheadLine?.() ?? null,
        rulerPlayheadLine: sync.rulerPlayheadLine?.() ?? null,
        rulerPlayheadHead: sync.rulerPlayheadHead?.() ?? null,
        snapHighlightContent: sync.snapHighlightContent?.() ?? null,
        captureRangeContent: sync.captureRangeContent?.() ?? null,
        captureRangeHead: sync.captureRangeHead?.() ?? null,
        captureBands: sync.captureBands?.() ?? null,
        ghostContent: sync.ghostContent?.() ?? null,
        dropPreviewContent: sync.dropPreviewContent?.() ?? null,
        newTrackDropContent: sync.newTrackDropContent?.() ?? null,
    };
}

/** 宿主构造参数。 */
export interface TimelineKernelHostArgs {
    /** 宿主容器（尺寸来源，`ResizeObserver` 目标）。 */
    readonly container: HTMLElement;
    /** 绘制画布（WebGL2）。 */
    readonly canvas: HTMLCanvasElement;
    /** 水平滚动条 thumb 元素。 */
    readonly hScrollbarThumb: HTMLElement;
    /** 竖直滚动条 thumb 元素。 */
    readonly vScrollbarThumb: HTMLElement;
    /**
     * 滚动条**轨道**容器（thumb 的父元素）。
     *
     * 【为什么要单独的引用】拖 thumb 只覆盖「抓取式」定位；旧实现用原生滚动条时，
     * 点击轨道空白由浏览器翻页。自绘后必须自己补上，因此需要轨道元素承接该点击。
     *
     * 特殊说明：thumb 的按下处理器会 `stopPropagation`，因此**到达轨道**的按下必然
     * 不是按在 thumb 上——无需再做一次命中判定来区分两者。
     */
    readonly hScrollbarTrack?: HTMLElement;
    readonly vScrollbarTrack?: HTMLElement;
    /** 数据镜像读取函数（每帧调用，避免 React 与 runtime 相互持有）。 */
    readonly data: () => TimelineKernelData;
    /** 需要跟随视口的外部 DOM（标尺 / 轨道头 / 播放头）。 */
    readonly sync?: TimelineKernelDomSync;
    /**
     * 播放头位置读取（工程秒）。
     *
     * 用函数注入而不是值：播放头在播放中逐帧变化，值注入会迫使 React 每帧重渲染；
     * 内核在 rAF 内直接读视觉位置（既有实现同样用视觉插值 ref 驱动）。
     */
    readonly playheadSec?: () => number;
    /**
     * 竖直缩放请求：内核算出新行高后回调，由 React 写入行高状态。
     *
     * 行高的真值源在 React（左侧轨道头与内核必须同源），内核只负责手势解析与
     * 锚点换算，不能自行改行高——否则两侧会各持一个行高并立刻错位。
     *
     * 【必须配对使用 `applyPendingVerticalZoom`】本回调只交付**行高**；位置由 React
     * 落地的那次提交里调 `applyPendingVerticalZoom(rowHeight)` 原子应用。两者缺一不可：
     * 只写行高不落地位置，锚点就丢了（视口跳到别处）。
     *
     * 缺省（未提供）时**退回内核立即生效**：老调用方不会因为缺这个回调而失去缩放
     * （见 `onWheel` 的兜底分支与 `verticalZoomInFlight`）。
     */
    readonly onRowHeightChange?: (rowHeightPx: number) => void;
    /**
     * 水平缩放变化：内核为**真值源**，回调用于驱动 React 侧的派生量
     * （标尺刻度 / 内容宽度）。缩放是低频手势（每个滚轮事件一次），
     * 回调频率不会构成渲染压力。
     */
    readonly onZoomChange?: (pxPerSec: number) => void;
    /**
     * 滚轮 / 修饰键请求变更缩放（**由 React 落地**，见 `pendingZoom` 的说明）。
     *
     * 与 `onZoomChange`（"内核对已生效的缩放做通知"）方向相反：这是内核**请求**
     * React 改变缩放，React 必须在同一次提交的 layout effect 里把
     * `{pxPerSec, scrollLeft}` 应用到内核（`setViewport`）。标尺是 DOM、用 React 的
     * `pxPerSec` 布局，只有这样才能保证它与轨道区在同一帧切换缩放。
     *
     * 缺省（未提供）时**退回内核立即生效**：老调用方不会因为缺这个回调而失去缩放。
     *
     * @param next 目标缩放与对应的横向滚动位置（已按锚点算好）。
     */
    readonly onZoomRequest?: (next: {
        readonly pxPerSec: number;
        readonly scrollLeft: number;
    }) => void;
    /**
     * 可见轨道行窗口变化（低频：每滚过一行触发一次）。
     *
     * 供需要按「可见行」构建数据的 React 侧图层使用（例如波形面的 scene rows：
     * 每行都要投影一次并触发 peaks 预加载，全量构建代价与轨道数成正比）。
     * 竖直滚动在同一行窗口内不会触发。
     */
    readonly onVisibleRowsChange?: (firstRow: number, rowCount: number) => void;
    /**
     * 水平滚动位置的**量化**提交（每跨过 `SCROLL_COMMIT_STEP_PX` 一次）。
     *
     * 为什么需要它：标尺的刻度由 React 按当前视口范围计算（`timelineTicks` 依赖
     * `scrollLeft` / `pxPerSec`），内核只写标尺内容层的 transform 是不够的——
     * 不更新 state 时标尺的**刻度范围**始终停留在初始视口，滚动后刻度消失。
     * 量化提交（而不是每帧）保证 React 不进滚动热路径，与旧实现的约定一致。
     *
     * 特殊说明：**它只负责 React 侧的对齐，不能承载"推给参数编辑器"这类逐帧
     * 同步**——256px 的死区会让对方滞后一跳一跳（见 `onScrollLeftFrame`）。
     *
     * 【为什么把 `pxPerSec` 一起给出】标尺的刻度窗口是 React 侧
     * `(pxPerSec, scrollLeft)` 的函数，而屏幕位置由内核视口决定。若只提交位置，
     * 任何"内核已换缩放、React 还不知道"的路径都会让窗口按**新缩放**换算**旧像素
     * 位置**——锚点对应的时间错位，标尺某段既没有刻度线也没有文本。把缩放纳入同一
     * 提交后，"内核换了缩放 ⇒ React 在同一帧收到成对视口"成为结构性保证。
     */
    readonly onScrollLeftCommit?: (scrollLeftPx: number, pxPerSec: number) => void;
    /**
     * 水平滚动位置的**逐帧**通知（每个绘制帧一次，无死区）。
     *
     * 【为什么必须与 `onScrollLeftCommit` 分开】两者服务的目的完全不同：
     * - `onScrollLeftCommit` 是 **React 对齐**（标尺刻度范围），量化 256px 是
     *   刻意的性能取舍——标尺刻度晚 256px 更新肉眼无感；
     * - 本回调是**跨面板同步**（把水平位置推给参数编辑器）。参数编辑器是独立的
     *   滚动视图，晚 256px 意味着它先不动、然后**突然跳 256px**，拖起来就是
     *   "阶梯感 / 被吸附感"。
     *
     * 曾经的错误做法是把同步推送挂在 `onScrollLeftCommit` 上（它的实现调用了
     * `syncScrollLeft`，而后者顺带广播共享视口）。那是**职责混用**：一个为省
     * React 重渲染而设的量化步长，意外成了跨面板同步的精度上限。实测拖时间轴
     * 480px：内核 49 步平滑，参数编辑器只有 2 步、单次跳 260px。
     *
     * 本回调每帧调用；实现只做 ref 写入 + 广播，不进 React，因此不违反
     * "滚动帧不进 React"的约定。
     */
    readonly onScrollLeftFrame?: (scrollLeftPx: number) => void;
    /**
     * 视口宽度变化（尺寸变化时一次）。
     *
     * 与 `onScrollLeftCommit` 同因：标尺的刻度范围由 React 按
     * `[scrollLeft, scrollLeft + viewportWidth]` 计算。旧实现的宽度来自滚动容器的
     * ResizeObserver，内核模式下那个容器不存在——不回写时窗口宽度停在初始值
     * （表现为标尺只显示得出前面一段刻度）。
     */
    readonly onViewportWidthChange?: (widthPx: number) => void;
    /**
     * 视口尺寸变化（宽或高，尺寸变化时一次）。
     *
     * 【为什么必须由内核统一发布，而不是各层各自量】内核 GL 画布、波形层、吸附
     * 高亮层挂在同一个容器上。若各自用 `clientWidth` / `contentRect` /
     * `getBoundingClientRect` 各量一次，同一个容器会得出不同的数（整数 vs 分数），
     * 各层据此算出的物理尺寸可能相差一个设备像素，叠加后互相错位。此处量测一次并
     * 广播，作为**唯一**来源。
     *
     * 与 `onViewportWidthChange` 并存：后者是标尺刻度窗口的既有契约（只关心宽度），
     * 本回调面向需要完整尺寸的图层。
     */
    readonly onViewportSizeChange?: (widthPx: number, heightPx: number) => void;
    /**
     * 交互回调：内核只做**命中与手势**，编辑语义（Redux action / 后端 thunk）
     * 一律交回 React 侧，避免 runtime 直接依赖 store。
     */
    readonly interactions?: TimelineKernelInteractions;
}

/** 内核交互回调集合。 */
/**
 * 拖拽期间的修饰键快照。
 *
 * 形状与 `isModifierActive` 的 `event` 参数一致，因此调用方可以把它直接喂给
 * `isModifierActive(kb, modifiers)`，无需伪造 DOM 事件。
 */
export interface KernelDragModifiers {
    readonly ctrlKey: boolean;
    readonly shiftKey: boolean;
    readonly altKey: boolean;
    readonly metaKey: boolean;
}

export interface TimelineKernelInteractions {
    /** 插件由宿主拥有几何，内核仍显示原clip并允许选择和参数手势。 */
    readonly geometryReadOnly?: boolean;
    /** 按片段来源判定几何只读；优先于全局布尔。 */
    readonly isClipGeometryReadOnly?: (clipId: string) => boolean;
    /** 按片段来源判定淡变曲率只读；优先于全局布尔。 */
    readonly isClipFadeCurvatureReadOnly?: (clipId: string) => boolean;
    /**
     * 形状/曲率不可写（宿主轴版本读不出来，或片段几何只读）。
     *
     * 【为什么与曲率分成两个】形状与曲率同门槛（都要宿主版本分得清轴语义），
     * 但语义上仍分开表达：长度永远可写（`D_FADE*LEN` 与轴版本无关），形状/曲率
     * 不可写时长度拖拽照常。
     */
    readonly fadeShapeReadOnly?: boolean;
    /**
     * 曲率不可写。双击重置曲率、Alt 拖拽曲率都以它为准。
     *
     * 【为什么不复用 `fadeShapeReadOnly`】两者当前同门槛，但分开命名让"哪件事被关掉"
     * 在调用点一目了然，也避免将来放开其中一个时漏改。
     */
    readonly fadeCurvatureReadOnly?: boolean;
    /**
     * 请求跳转播放头（点击或拖拽空白 / 标尺）。
     *
     * @param sec 目标时间（秒，已钳制到 >= 0）。
     * @param phase 手势阶段：`"press"` 按下 / `"move"` 拖拽中间帧 /
     *   `"release"` 松手收尾。**必须显式区分按下与松手**：播放状态下空白
     *   按下与拖拽都不得写播放头（否则与 30Hz 播放轮询争夺 `playheadSec`，
     *   表现为光标闪回），只有松手才提交落点并延续播放。调用方按阶段裁决
     *   （`planSeekGesture`，见 `interaction/seekGesture`）。
     * @param trackId 点击空白时指针所在轨道（拖拽预览帧与标尺来源不带）。
     *   供面板实现「空白点击」的完整语义：清空 clip 选中 + 按
     *   `允许时间轴点击切换轨道` 切换当前轨道（旧实现 `TimelinePanel` 的
     *   pointerdown 捕获分支）。**不参与 seek 本身**。
     */
    readonly onSeek?: (sec: number, phase: SeekGesturePhase, trackId?: string | null) => void;
    /**
     * **纯**播放头落点（只移动播放头）。
     *
     * 与 `onSeek` 的区别是**没有**"清空选中 / 切换当前轨道"的空白点击语义：
     * 旧实现的 clip / 边缘 / 淡变单击 seek（`seekFromClientX`）只移动播放头，
     * 走 `onSeek` 会把刚被点中的 clip 又取消选中。
     *
     * @param sec 目标秒（面板侧仍会做光标吸附）。
     */
    readonly onSeekTo?: (sec: number) => void;
    /**
     * 选中 clip。
     *
     * @param clipId 目标 clip；null 表示清空选择（点击空白走 `onSeek` 的
     *   `trackId` 参数，不经这里）。
     * @param additive true = 按住**多选切换**修饰键（`modifier.clipMultiSelectToggle`，
     *   默认 Ctrl / ⌘），应切换而非替换选择。
     * @param rangeSelect true = 按住**范围选择**修饰键（`modifier.clipRangeSelect`，
     *   默认 Shift），应从锚点 clip 到本 clip 做范围选择。与 `additive` 互斥
     *   （由 `resolveClipSelectionModifiers` 保证）。
     * @param clientX 按下时的指针视口坐标 x（范围选择按点击位置而非整个 clip 取
     *   时间范围，与旧实现 `selectClipRangeByRect` 的 `targetClientX` 同源）。
     */
    readonly onSelectClip?: (
        clipId: string,
        additive: boolean,
        rangeSelect?: boolean,
        clientX?: number,
    ) => void;
    /**
     * clip 左键按下拦截（在**任何**内核手势判定之前回调）。
     *
     * 【用途】把「修饰键 + 竖直拖 = 调音高」这类**由面板自持状态机**的手势整体
     * 交回面板——它复用旧实现的 `useClipPitchDrag`（自带 window 监听、参数帧预览、
     * undo group 与收尾），内核只负责识别「按在了 clip 上」并提供几何。
     *
     * 特殊说明：返回 true 表示已接管，内核**不得**再启动选中 / 拖拽 / 控件分派。
     *
     * @param args 命中 clip、指针几何、修饰键快照与内核容器（供接管方做 pointer
     *   capture 或坐标换算）。
     * @returns true = 面板已接管本次按下。
     */
    /** 双击 clip 主体：面板可接管（例如 MIDI Clip 打开音符编辑器）。 */
    readonly onClipDoubleClick?: (args: { readonly clipId: string }) => boolean;
    /**
     * MIDI 身份 chip 被左键激活：打开 MIDI 编辑器。
     *
     * 【为什么单列一条】chip 是「这条片段是什么」的控件化表达，与"双击主体"
     * 是两条独立入口：前者永远打开编辑器（不读 `doubleClickMidiClipOpensEditor`
     * 设置），后者是可选的手势。
     */
    readonly onMidiChipActivate?: (clipId: string) => void;
    readonly onClipPointerDownIntercept?: (args: {
        readonly clipId: string;
        readonly clientX: number;
        readonly clientY: number;
        readonly pointerId: number;
        readonly modifiers: KernelDragModifiers;
        readonly container: HTMLElement;
    }) => boolean;
    /**
     * 右键手势：把音频块范围写入参数编辑器选区（按住 `modifier.clipRangeToParamSelection`，
     * 默认 Alt，右键单击该块触发）。
     *
     * 左键双击 clip 主体**不再**走这条回调——双击极易与「选中 clip」的多次点击
     * 误触混淆，且会顺带把复制/剪切的焦点切到参数编辑器侧，干扰 clip 的
     * 复制/剪切。因此「在参数编辑器内为 Clip 创建选区」统一收敛为右键手势。
     * 内核只负责识别手势与修饰键，事件派发与焦点切换由面板完成。
     *
     * @param clipId 目标 clip。
     * @param mode 选区写入方式：`"replace"`（替换为本次范围）或 `"toggle"`
     *   （该块范围已被完整覆盖则挖掉，否则并入；按住修饰键右键单击时由
     *   `resolveClipParamSelectionMode` 解析得出）。
     */
    readonly onClipParamSelectionGesture?: (clipId: string, mode?: "replace" | "toggle") => void;
    /**
     * 切换 clip 静音（单击 header 的静音徽标）。
     *
     * @param clipId 目标 clip。
     * @param nextMuted 目标状态（取反后的值，与旧实现一致：旧实现传 `!clip.muted`）。
     */
    readonly onToggleClipMute?: (clipId: string, nextMuted: boolean) => void;
    /**
     * 打开共振峰工具窗口（单击 header 的 F 徽标）。
     *
     * @param clipId 目标 clip。
     * @param screenX 浮窗锚点的视口坐标 x（旧实现取按钮右缘 + 12）。
     * @param screenY 浮窗锚点的视口坐标 y（旧实现取按钮上缘）。
     */
    readonly onOpenClipFormant?: (clipId: string, screenX: number, screenY: number) => void;
    /**
     * 临时禁用 / 启用编组的联动编辑（单击 header 的锁链徽标）。
     *
     * 特殊说明：作用于**整个编组**（不是单个 clip）——面板复用既有的
     * `toggleGroupDisabled`，与旧实现同一份语义。
     *
     * @param groupId 目标编组。
     */
    readonly onToggleGroupDisabled?: (groupId: string) => void;
    /**
     * 开始行内编辑 clip 的增益 / 速率（单击对应标签或增益旋钮）。
     *
     * @param clipId 目标 clip。
     * @param field 编辑字段。
     * @param screenX 输入框锚点的视口坐标。
     * @param screenY 输入框锚点的视口坐标。
     */
    readonly onBadgeEditStart?: (
        clipId: string,
        field: "gain" | "rate",
        screenX: number,
        screenY: number,
    ) => void;
    /**
     * 音量旋钮拖拽预览（按住旋钮上下拖动时每帧回调，已按值去重）。
     *
     * 【为什么只给位移】dB 换算（`CLIP_GAIN_DRAG_DB_PER_PX`）、精细调整修饰键、
     * ±12dB 钳制与批量应用都在面板侧——与 `onDragPreview` 同一架构约定。
     *
     * @param args `deltaYPx` 是相对按下点的竖直位移（向下为正，未乘任何系数）。
     */
    readonly onGainDragPreview?: (args: {
        readonly clipId: string;
        readonly deltaYPx: number;
        readonly modifiers: KernelDragModifiers;
    }) => void;
    /**
     * 音量旋钮拖拽结束。
     *
     * @param args `changed = false` 表示未越起手阈值的单击——调用方**不应**写后端；
     *   `cancelled = true`（Esc / pointercancel）时应回滚到按下时的增益。
     */
    readonly onGainDragCommit?: (args: {
        readonly clipId: string;
        readonly changed: boolean;
        readonly cancelled: boolean;
    }) => void;
    /**
     * 双击音量旋钮 = 恢复 0 dB（手册：「双击恢复为 0 dB」）。
     *
     * @param clipId 目标 clip。
     */
    readonly onGainReset?: (clipId: string) => void;
    /**
     * 打开速率高级编辑（**右键**速率标签）。
     *
     * @param clipId 目标 clip。
     * @param screenX 菜单锚点的视口坐标。
     * @param screenY 菜单锚点的视口坐标。
     */
    readonly onRateBadgeMenu?: (clipId: string, screenX: number, screenY: number) => void;
    /**
     * 请求进入 clip 重命名（**双击名称区**）。
     *
     * 与 `onClipParamSelectionGesture`（右键单击其他区域 → 参数编辑器选区）互斥：
     * 名称区优先。旧实现里名称区的处理器会 `stopPropagation`，两者天然不会同时触发。
     *
     * @param clipId 目标 clip。
     * @param screenX 输入框锚点的视口坐标。
     * @param screenY 输入框锚点的视口坐标。
     */
    readonly onRenameClipStart?: (clipId: string, screenX: number, screenY: number) => void;
    /**
     * 交叉点抓手拖拽预览（拖拽期间每帧，**不经 React 渲染**）。
     *
     * 语义：同时把前一个 clip 的右缘与后一个 clip 的左缘按同一位移移动，重叠长度
     * 不变（旧实现 `crossfade_edges`）。调用方据此写入两个 clip 的乐观几何。
     *
     * @param args 两侧 clip、本次位移（秒）与修饰键快照。
     */
    readonly onCrossfadeGripPreview?: (args: {
        readonly earlierClipId: string;
        readonly laterClipId: string;
        readonly deltaSec: number;
        readonly modifiers: KernelDragModifiers;
        /**
         * 曲率拖拽（`modifier.fadeCurvatureDrag` 按住）所需的指针 / 行几何。
         *
         * 交叉点上的曲率要**同时**解两侧包络线（前块淡出 / 后块淡入），两个求解
         * 共用同一个指针点与同一行 body 几何——与单侧淡变（`onFadePreview` 的
         * `curveEnv`）取值方式相同。
         */
        readonly curveEnv: {
            /** 指针视口 y（CSS px）。 */
            readonly clientY: number;
            /** 该行 body 顶边的视口 y（已含 header 高度）。 */
            readonly envTopClientY: number;
            /** body 高度（CSS px）。 */
            readonly bodyHeightPx: number;
            /** 指针所在的工程时间（秒）。 */
            readonly pointerSec: number;
        };
    }) => void;
    /**
     * 交叉点抓手收尾。
     *
     * @param args 两侧 clip、最终位移与是否取消（Esc / pointercancel）。
     */
    readonly onCrossfadeGripCommit?: (args: {
        readonly earlierClipId: string;
        readonly laterClipId: string;
        readonly deltaSec: number;
        readonly cancelled: boolean;
    }) => void;
    /**
     * clip 上的悬停（**淡变控件除外**，那些走 `onFadeHover` 的富内容通道）。
     *
     * 旧实现把「名称 / 静音 / 锁链 / 速率 / 增益 / 共振峰 / SnapOffset 手柄」各自挂在
     * DOM 元素的 `data-tooltip` 上；内核把整个轨道区自绘之后这些元素不存在，必须由
     * 宿主把命中结果透出、面板拼装文案（与淡变浮标同一分工）。
     *
     * 特殊说明：**只在命中身份变化时回调**（与淡变通道同一去重口径）。指针沿 clip
     * 边缘移动会逐帧改变局部坐标，但身份不变——逐帧回调会让浮标内容重建、位置抖动。
     *
     * @param args 命中信息；指针不在任何 clip 上时为 null（浮标收起）。
     */
    readonly onClipHover?: (
        args: {
            readonly clipId: string;
            readonly region: ClipHitRegion;
            /** 命中的 header 控件（非 header 分区时为 null）。 */
            readonly headerControl: ClipHeaderControl | null;
        } | null,
    ) => void;
    /**
     * 淡变形状循环（循环修饰键 + 单击包络线，未拖动）。
     *
     * @param clipId 目标 clip。
     * @param side 淡入还是淡出。
     */
    readonly onFadeShapeCycle?: (clipId: string, side: "in" | "out") => void;
    /**
     * 交叉点抓手上的循环点击：同时切换两侧的形状。
     *
     * @param sides 两侧（前一个 clip 的淡出 + 后一个 clip 的淡入）。
     */
    readonly onCrossfadeCycle?: (sides: Array<{ clipId: string; isOut: boolean }>) => void;
    /**
     * 重置淡变曲率（双击包络线本体 / 交叉点抓手）。
     *
     * @param sides 需要重置的侧。
     */
    readonly onResetFadeCurvature?: (sides: Array<{ clipId: string; isOut: boolean }>) => void;
    /**
     * 拖拽预览（拖拽期间每帧回调，**不经 React 渲染**）。
     *
     * 语义：调用方据此写入**乐观位置**（Redux）。移动语义下内核不做独立的 ghost
     * 图层——乐观更新会改变 `clips` 引用，内核在下一帧重建几何时把 clip 画在新位置，
     * 视觉上即"跟着指针走"。这样只有一份位置真值，不会出现 ghost 与实体分叉。
     *
     * **copy 模式例外**：原 clip 不动，因此没有"乐观位置"可依赖，必须由调用方给出
     * ghost（见 `TimelineKernelView` 的 `ghost` prop）。判定归调用方（键位绑定在
     * 面板侧），内核只透传 `modifiers` 快照。
     *
     * @param args 目标位置（已含边界钳制）；`targetTrackId` 为落点轨道。
     */
    readonly onDragPreview?: (args: {
        readonly clipId: string;
        readonly deltaSec: number;
        /**
         * **未钳制**的指针位移（秒，右为正）。
         *
         * 【为什么与 `deltaSec` 并存】`deltaSec` 是**位置**位移（下界 0：clip 不能
         * 从负时间开始），移动手势用它。而 Slip 改的是 clip 内部的源窗口偏移，
         * 其合法域是**任意符号、任意大小**（向左滑出媒体起点 = 前导静音）。用被钳的
         * `deltaSec` 会让 Slip 单向卡死（`startSec = 0` 的 clip 完全无法向左滑）。
         * 两个值都由内核一次算出，选哪个由面板按手势语义决定 —— 内核不解释修饰键。
         */
        readonly rawDeltaSec: number;
        readonly targetTrackId: string;
        /**
         * 修饰键快照。
         *
         * 【为什么由内核给、而不是面板自己读事件】拖拽期间没有 DOM 事件穿过面板，
         * 面板拿不到当前修饰键。内核只做**快照透传**——「哪个键是复制」由键位绑定
         * 决定（`resolveClipDragCopyMode`），那是面板侧的配置，内核不解释。
         */
        readonly modifiers: KernelDragModifiers;
    }) => void;
    /**
     * 拖拽结束。
     *
     * @param args 最终位置；`cancelled = true`（Esc / pointercancel / 卸载）
     *   表示调用方应回滚到按下时的位置，而不是提交。
     */
    readonly onDragCommit?: (args: {
        readonly clipId: string;
        readonly deltaSec: number;
        readonly targetTrackId: string;
        readonly cancelled: boolean;
        /** 收尾时的修饰键快照（见 `onDragPreview`）。 */
        readonly modifiers: KernelDragModifiers;
    }) => void;
    /**
     * trim 预览（拖拽左右边缘时每帧回调，已按值去重）。
     *
     * @param args 新的起始时间与长度（已钳制）；`deltaSec` 是实际生效的变化量
     *   （左边缘 = `startSec` 的变化、右边缘 = `lengthSec` 的变化）；
     *   `modifiers` 是当帧修饰键快照（供面板做「免吸附」这类按键语义——内核
     *   不解释按键含义，见 `onDragPreview` 的同款约定）。
     */
    readonly onTrimPreview?: (args: {
        readonly clipId: string;
        readonly edge: TrimEdge;
        readonly startSec: number;
        readonly lengthSec: number;
        readonly deltaSec: number;
        readonly modifiers: KernelDragModifiers;
    }) => void;
    /**
     * trim 结束。
     *
     * @param args 最终几何；`cancelled = true` 时调用方应回滚。
     */
    readonly onTrimCommit?: (args: {
        readonly clipId: string;
        readonly edge: TrimEdge;
        readonly startSec: number;
        readonly lengthSec: number;
        readonly cancelled: boolean;
    }) => void;
    /**
     * 吸附偏移拖拽预览（拖拽期间每次位移回调，已按值去重）。
     *
     * 【为什么只给几何】吸附规则（网格 / 其他 clip 边缘与偏移 / 播放光标）与
     * 高亮发布都在面板侧（`snapTimelineDetailed`）。内核不复制这套规则——与
     * `onDragPreview` 同一架构约定：内核只做手势，语义交回面板。
     *
     * @param args `rawOffsetSec` 是**未吸附**的目标偏移，可能为负或超过 clip
     *             长度；调用方负责吸附与钳制后再写入。`modifiers` 为当帧修饰键
     *             快照（免吸附判定用）。
     */
    readonly onSnapOffsetPreview?: (args: {
        readonly clipId: string;
        readonly rawOffsetSec: number;
        readonly modifiers: KernelDragModifiers;
    }) => void;
    /**
     * 吸附偏移拖拽结束。
     *
     * @param args `cancelled = true` 时调用方应回滚；`changed = false` 表示
     *             零位移单击——调用方**不应**写后端（与旧实现同一语义：单击不
     *             产生 undo 步）。最终值由调用方从自身状态读取（拖拽期间已乐观
     *             收敛），内核不代传，避免两份"最终值"。
     */
    readonly onSnapOffsetCommit?: (args: {
        readonly clipId: string;
        readonly cancelled: boolean;
        readonly changed: boolean;
    }) => void;
    /**
     * 指针悬停到淡变控件上（包络线本体 / 区域边缘竖线 / 交叉点抓手）。
     *
     * 【为什么需要】手册：「鼠标悬停在包络线、边缘竖线、交叉点抓手等淡化控件上时，
     * 会显示浮动提示，内容为淡入 / 淡出类型（曲线图标）、长度与曲率」。旧实现靠
     * `FadeHitLayer` / `OverlapEditLayer` 的 DOM 命中块挂 `data-tooltip` 实现；
     * 内核模式下那些层不挂载，必须由宿主在悬停时回调面板，由面板发布浮标内容。
     *
     * 特殊说明：内核只负责**命中与几何**，提示文案的拼装（长度格式化、形状名 i18n、
     * 曲线图标）留在面板——那是渲染无关的领域知识，且与旧实现共用同一套拼装函数。
     *
     * @param args 命中的淡变控件；`null` 表示指针已离开所有淡变控件（应收起浮标）。
     *   `clientX/clientY` 是浮标定位用的视口坐标。
     */
    readonly onFadeHover?: (
        args: {
            readonly clipId: string;
            readonly side: FadeSide;
            /** 是否为包络线本体（false = 区域边缘竖线）。 */
            readonly isLine: boolean;
            /**
             * 交叉点抓手：另一侧（前一个 clip 的淡出）的 clip id。
             *
             * 有值时这是一次**双侧**悬停（抓手同时属于两条淡化曲线），面板应发布
             * 两列内容（前块淡出在前、后块淡入在后），与右键菜单的列序一致。
             */
            readonly partnerClipId?: string;
        } | null,
        clientX: number,
        clientY: number,
    ) => void;
    /**
     * 淡变角预览（拖拽角部时每帧回调，已按值去重）。
     *
     * @param args 新的淡变长度（已钳制到 `[0, clip 长度]`）；`modifiers` 为当帧
     *   修饰键快照（免吸附判定用）。
     */
    readonly onFadePreview?: (args: {
        readonly clipId: string;
        readonly side: FadeSide;
        readonly fadeSec: number;
        readonly deltaSec: number;
        readonly modifiers: KernelDragModifiers;
        /**
         * 曲率拖拽（`modifier.fadeCurvatureDrag` 按住）所需的指针 / 行几何。
         *
         * 曲率要解的是「指针落在包络线上的哪一点」，因此需要指针的**视口 y** 与
         * 该行 body 的顶边 / 高度——两者都在内核的坐标域里（面板拿不到 `rowHeight`
         * 与行偏移）。不传时面板退化为「只按长度拖拽」。
         */
        readonly curveEnv: {
            /** 指针视口 y（CSS px）。 */
            readonly clientY: number;
            /** 该行 body 顶边的视口 y（已含 header 高度）。 */
            readonly envTopClientY: number;
            /** body 高度（CSS px）。 */
            readonly bodyHeightPx: number;
            /** 指针所在的工程时间（秒）——曲率求解需要 x 方向的位置。 */
            readonly pointerSec: number;
        };
    }) => void;
    /**
     * 淡变角结束。
     *
     * @param args 最终长度；`cancelled = true` 时调用方应回滚。
     */
    readonly onFadeCommit?: (args: {
        readonly clipId: string;
        readonly side: FadeSide;
        readonly fadeSec: number;
        readonly cancelled: boolean;
    }) => void;
    /**
     * 框选预览（右键拖拽期间，命中集合变化时才回调）。
     *
     * @param args 框内的 clip id 列表与多选修饰键状态；合并语义（是否保留原选择）
     *   由调用方复用既有 `computeTimelineRectSelection` 决定。
     */
    readonly onBoxSelectPreview?: (args: {
        readonly clipIds: readonly string[];
        readonly additive: boolean;
    }) => void;
    /** 框选结束（`cancelled = true` 时调用方应恢复拖动前的选择）。 */
    readonly onBoxSelectCommit?: (args: {
        readonly clipIds: readonly string[];
        readonly additive: boolean;
        readonly cancelled: boolean;
    }) => void;
    /**
     * 按住 `modifier.clipRangeToParamSelection`（默认 Alt）的右键框选结束：
     * 被框选的 clip 范围**并入**参数编辑器选区。
     *
     * 这是**额外**效果，不替代 clip 多选：同一次手势头还会照常派发
     * `onBoxSelectPreview` / `onBoxSelectCommit`，因此框内 clip 同时也被纳入
     * clip 选择（与未按住该修饰键的普通框选完全一致）。
     *
     * 与单个块的右键单击（`onClipParamSelectionGesture` 的 toggle 语义）同一修饰键：
     * 单击 = 该块并入 / 挖掉（不改 clip 选择），拖框 = 框内全部并入 + 纳入
     * clip 多选。`cancelled`（Esc / 失焦）时调用方不写任何选区。
     */
    readonly onBoxSelectToParamSelection?: (args: {
        readonly clipIds: readonly string[];
        readonly cancelled: boolean;
    }) => void;
    /**
     * 右键菜单请求（未发生框选拖拽的右键单击）。
     *
     * 内核模式下旧的滚动容器不渲染，其 `onContextMenu` 完全不触发——菜单需要由
     * 内核提供**命中信息**，调用方复用既有分支（clip 菜单 / 轨道区菜单）。
     *
     * @param args 指针位置与命中结果；`clipIds` 是指针处该轨道上的**全部** clip
     *   （按 startSec 升序，可能重叠），调用方据此决定是否提供"重叠选择"入口。
     */
    readonly onContextMenu?: (args: {
        readonly clientX: number;
        readonly clientY: number;
        readonly clipIds: readonly string[];
        readonly trackId: string | null;
        /** 指针处的工程时间（秒）：轨道区菜单的"在此处新建"等操作需要它。 */
        readonly sec: number;
    }) => void;
    /**
     * 淡变包络 / 交叉点抓手的**专属右键菜单**请求。
     *
     * 【为什么单独一条通道】旧实现里淡变菜单由三层 DOM 命中块
     * （`ClipItem` 角部、`FadeHitLayer`、`OverlapEditLayer`）各自发起，它们在内核
     * 模式下都不挂载；而菜单宿主（`FadeContextMenuHost`）挂在面板上、经全局总线
     * 接收请求——因此内核只负责命中解析与载荷构造，不直接弹菜单。
     *
     * @param request `primary` 是右键命中的那一侧包络；交叉点抓手时
     *   `primary` = 前一个 clip 的淡出、`secondary` = 后一个 clip 的淡入
     *   （与旧实现 `crossfadeSides.out / .in` 的列序一致）。
     */
    readonly onFadeContextMenu?: (request: {
        readonly clientX: number;
        readonly clientY: number;
        readonly primary: FadeContextSide;
        readonly secondary: FadeContextSide | null;
    }) => void;
    /**
     * 单击 inactive take lane → 切换该 clip 的活跃 Take。
     *
     * 触发条件与旧实现同源：无修饰键、且**未超过拖拽阈值**（拖动仍是移动 clip）。
     *
     * @param clipId 目标 clip。@param takeId 目标 Take。
     * @param sec 按下位置对应的工程时间（暂停时把播放光标带到这里，播放中忽略）。
     */
    readonly onActivateTake?: (clipId: string, takeId: string, sec: number) => void;
}

/** 宿主句柄。 */
export interface TimelineKernelHost {
    /** 标记场景需要重建（内容 / 缩放 / 主题变化后调用）。 */
    invalidateScene(): void;
    /**
     * **立即**提交一帧（不等待下一帧；未标脏时不做任何事）。
     *
     * 【为什么时间轴也需要它——「水平缩放时标尺文本闪烁」的根因】
     * 时间轴的可见内容来自**两个来源**：
     * - React/DOM：标尺的刻度文本（`buildTimelineTicks` 按 React 的 `pxPerSec` 布局）；
     * - 内核：网格 / clip / 波形（GL，用内核真值）以及标尺内容层的 `translate`
     *   （`syncDom` 每帧写入）。
     *
     * 缩放落地时 React 先提交——文本立刻按新缩放排好，而内核的绘制要等下一次 rAF：
     * 被绘制出来的那一帧里**文字是新刻度、网格与 translate 还是旧刻度**，肉眼就是
     * 「标尺文本在缩放过程中闪烁」（文字与网格错开一跳）。旧实现只有一个真值源
     * （React state）、画布也在 React 提交后才画，两层永远同帧，所以没有这个现象。
     *
     * 因此**改动视口**的路径（缩放落地 / 共享视口应用）改为调用本方法：内核写入与
     * 各图层绘制落在同一个任务里，文本与网格同帧切换。
     */
    paintNow(): void;
    /**
     * 把一条**来自容器之外**的滚轮事件交给内核按画布滚轮处理。
     *
     * 【为什么需要】标尺是内核容器**之外**的 DOM 条，它的滚轮进不了容器的监听。
     * 标尺上的滚轮应当与画布内**完全同义**（同一套 keybinding 判定：自由滚动 /
     * 横纵滚动 / 横纵缩放），所以不做任何"另一种语义"的翻译，直接把事件转交过来 ——
     * 命中判定也天然正确：标尺在容器上方，`scrollbarZoneAt` 因指针不在容器矩形内
     * 而返回 null，于是走的就是画布内的那一支；横向锚点 `clientX - rect.left` 与
     * 标尺同一水平坐标系。
     *
     * @param event 原生滚轮事件（`clientX/clientY` 为视口坐标）。
     */
    dispatchWheel(event: WheelEvent): void;
    /**
     * 请求一次**仅重绘**（不重建几何）：播放头每帧移动时调用。
     *
     * 【为什么必须与 `invalidateScene` 分开】`invalidateScene` 会置 `sceneDirty`，
     * 下一帧 `ensureScene` 便重建**全部** GPU 几何并重新上传顶点缓冲。播放头在播放
     * 中是 60fps 的逐帧动画，若走那条路等于每帧重建整个场景——正是内核（"块面几何
     * 常驻 GPU，滚动 / 播放帧只更新 uniform 与 DOM"）要消除的成本，会直接把播放
     * 拖垮。本入口只做一次 `loop.invalidate()`：绘制帧内 `viewChanged / rebuilt`
     * 均为假时，GL 层不提交，代价退化为几次 `style` 写入。
     *
     * 【为什么外部必须主动调用】渲染循环是纯脏标记驱动的（见 `renderKernel/renderLoop`：
     * `start()` 不绘制、无常驻 rAF），而播放头位置经数据镜像流入内核，**镜像变化
     * 不会自动标脏**。不调用它，内核自绘的轨道区播放头就永不重绘（缺陷 #2 的根因）。
     */
    invalidatePlayhead(): void;
    /**
     * 重新钳制滚动位置（工程时长 / 轨道数等**内容域**收缩后调用）。
     *
     * 旧实现靠浏览器原生滚动容器自动完成（`scrollWidth/Height` 变化即被夹回），
     * 内核自持滚动状态，必须由外部在内容域变化时补这一次。少了它，删轨或缩短
     * 工程之后视图会停在越界位置直到下一次滚动。
     */
    reclamp(): void;
    /**
     * 外部请求纵向滚动（左侧轨道头滚动时调用）。
     *
     * 特殊说明：写入后由内核统一钳制并标脏，外部不得自行计算上限
     * （钳制只在 `ScrollKernel` 内做一次）。
     */
    setScrollTop(px: number): void;
    /**
     * 外部请求横向滚动（自动滚屏 / 聚焦播放光标 / 参数编辑器同步）。
     *
     * 特殊说明：与 `setScrollTop` 同一约定——钳制只在 `ScrollKernel` 内做一次；
     * 调用方若需要「浏览器实际接受的值」语义，请在写入后回读 `getViewport()`。
     */
    setScrollLeft(px: number): void;
    /**
     * 读取「宿主上一次写进轨道头容器的竖向位置」。
     *
     * 【为什么需要这个访问器】轨道头容器只是**被动镜像**，其原生 `scroll` 事件
     * 既可能是本次镜像回写的回声，也可能是浏览器原生 scroll-into-view（焦点导航）
     * 的真实输入。两者报来的都是 `el.scrollTop`，**数值本身无法区分**——必须拿
     * "宿主刚写过的值"作基准才能判出来。写这个值的地方只有宿主（`syncDom`），
     * 因此只能由宿主提供。判据见 `timeline/scrollEcho`。
     *
     * @returns 上次镜像写入后容器**实际接受**的位置（CSS px）；从未写过时为 `NaN`。
     *   取读回值而非请求值：浏览器可能按设备像素量化，或在内容高未及时更新时钳制，
     *   以读回值为基准才能让这类被修正的写入同样被认作回声（见 `mirrorTrackListScrollTop`）。
     */
    getMirroredTrackListScrollTop(): number;
    /**
     * 当前是否有画布竖直缩放在途（React 行高尚未落地）。
     *
     * 【为什么面板需要它】在途窗口内轨道头报来的 scroll 事件（内容高变化的钳制回弹、
     * 浏览器滚动锚定补偿）与"上次写入值"不符，会被 `isMirrorEcho` 误判为用户输入。
     * 面板据此把窗口内的回灌一律视为回声；位置由宿主在行高落地后补写（见宿主内
     * `verticalZoomInFlight` 的机制说明）。
     *
     * 特殊说明：主路径（有 `onRowHeightChange` 落地通道）**不会**进入在途状态——它
     * 走"请求 → React 落地 → 同一次提交原子应用"，内核不领先 React。本方法只为兜底
     * 路径而存在，返回 true 只可能来自未接线宿主。
     *
     * @returns 有竖直缩放在途时为 true。
     */
    isVerticalZoomInFlight(): boolean;
    /**
     * 由 React 在**行高落地的同一次提交**里调用：把待定的竖直缩放原子应用到内核。
     *
     * 【为什么必须由 React 调、且必须在同一次提交里】行高落地的那次提交是"轨道头 DOM
     * 重排、波形行几何重建、内核视口切换"三者唯一能对齐的时机（见 `pendingVerticalZoom`）。
     * 调用方应在同一次 layout effect 里紧接着 `invalidateScene()` + `paintNow()`，
     * 使这三者落在**同一个任务、同一次绘制**里。
     *
     * 【守卫语义】只在"提交的行高等于请求的行高"时才应用；否则直接返回并**保留**请求
     * （行高被别的来源改掉时不能把请求错配上去，与 `TrackList` 的 `pendingVerticalZoomRef`
     * 同一守卫）。没有待定请求时，本方法退化为"让内核跟上 React 提交的行高"，即外部
     * 来源（持久化恢复 / 轨道头缩放）仍照常同步。
     *
     * @param committedRowHeight React 本次提交生效的行高（CSS px）。必须传**已提交**的
     *   值而不是请求值：内核对行高的任何写入都不得领先 React。
     * @returns 无返回值；无待定请求且行高未变时不产生任何状态变化。
     */
    applyPendingVerticalZoom(committedRowHeight: number): void;
    /**
     * 诊断（DEV 出口，经 `window.__hfsKernel` 读取）：**几何与视口不同源**的绘制帧数。
     *
     * 【怎么用】在画布上连续竖直缩放，全程读它：修好之后必须恒为 0。竖直缩放的抽动
     * 就是这类帧造成的（几何按旧行高、视口按新行高 → 内容错位一帧再跳回），因此这是
     * 本缺陷最直接的可证伪观测点。
     *
     * 特殊说明：只在 DEV 构建里自增（生产构建该分支被裁剪，恒返回 0）。
     *
     * @returns 累计帧数。
     */
    staleGeometryFrameCount(): number;
    /**
     * 原子地设置缩放与横向滚动位置（键盘缩放 / 视图同步）。
     *
     * 特殊说明：两个字段必须一次提交，否则会出现「用旧上限钳制新缩放」的中间态
     * （缩放放大时横向位置会被错误地卡在旧上限）。pxPerSec 真正变化时会回调
     * `onZoomChange`，调用方无需自己同步 React 侧派生量。
     *
     * @param next 需要覆盖的字段；未给出的沿用当前值。
     * @returns 提交后的真值（已钳制）。
     */
    setViewport(next: { pxPerSec?: number; scrollLeft?: number }): {
        scrollLeft: number;
        pxPerSec: number;
    };
    /**
     * 读取宿主容器的视口矩形（client 坐标）。
     *
     * 供「clientX/clientY → 工程时间 / 轨道」的换算使用（素材拖入落点、右键命中）。
     * 旧实现对应的是原生 scroller 的 `getBoundingClientRect()`；自绘滚动后容器
     * 仍是同一个 DOM（内核容器），但滚动量不再由浏览器维护，必须与
     * `getViewport()` 的 scrollLeft/Top 配套使用。
     *
     * 特殊说明：本方法会触发布局读取，只允许在**低频事件**（拖放 / 右键）中调用，
     * 不得进入每帧路径。
     *
     * @returns 容器矩形；容器已卸载时为 null。
     */
    getContainerRect(): DOMRect | null;
    /**
     * 读取当前视口状态（供外部低频读取，例如保存 / 调试）。
     *
     * `viewportWidth` / `viewportHeight` 是 `ResizeObserver` 缓存的量测值
     * （O(1)、不触发布局），供外部换算「视口宽度」（自动滚屏 / 缩放锚点 /
     * 拖入落点）——**不要**改用 `getContainerRect()`，那会在每帧路径上强制
     * 样式重算。
     */
    getViewport(): {
        scrollLeft: number;
        scrollTop: number;
        pxPerSec: number;
        viewportWidth: number;
        viewportHeight: number;
    };
    /**
     * 读取当前坐标投影（内容坐标 ↔ 视口坐标）。
     *
     * 供需要与内核视口同步的**独立画布**图层使用（例如波形面：它自带 WebGL2
     * 上下文与几何缓存，只需要一个与内核同源的 axis 即可零重建跟随滚动）。
     */
    getAxis(): TimelineAxis;
    /**
     * 读取 clip header 上某控件的锚点（**内容坐标** + 建议宽度）。
     *
     * 供内核态行内编辑浮层定位输入框。返回内容坐标而不是屏幕坐标：浮层需要随
     * 滚动更新位置，只有拿到内容坐标才能与视口量（`scrollLeft/Top`）相减重算。
     *
     * @param clipId 目标 clip。
     * @param field 编辑字段（决定锚点落在名称区还是标签处）。
     * @returns 锚点；clip 或轨道不存在时为 null。
     */
    getClipHeaderAnchor(
        clipId: string,
        field: "name" | "gain" | "rate",
    ): {
        readonly contentLeftPx: number;
        readonly contentTopPx: number;
        readonly widthPx: number;
    } | null;
    /**
     * 该屏幕坐标是否落在某个 Clip 上（触摸输入层用）。
     *
     * 【为什么单独开一个方法而不是让调用方读 `debugHitAt`】触摸意图判定
     * （`features/touch/touchIntent.ts`）在**每次手指按下**时都要跑一次，而
     * `debugHitAt` 是诊断出口（返回整包几何、语义上随时可能改）。这里只承诺
     * 一个稳定的问题：「这一下按在 Clip 上吗」。
     *
     * 命中为空（轨道空白区 / 轨道下方）时返回 `"empty"` —— 那正是触摸平移的
     * 触发条件，不需要任何新几何。
     *
     * @param clientX 屏幕坐标 x。@param clientY 屏幕坐标 y。
     */
    hitTestAt(clientX: number, clientY: number): "clip" | "empty";
    /**
     * 取消当前正在进行的编辑手势（触摸第二根手指落下时调用）。
     *
     * 【为什么必须由宿主提供】手势状态完全在宿主内部（`gesture` 闭包变量），
     * 外部无法从 DOM 观察，也无法用合成 `pointercancel` 精确命中——那个事件
     * 需要真实的 `pointerId`。走宿主自己的收尾路径还能保证语义正确：
     * 回滚乐观位置、**不提交**、释放指针捕获、停掉边缘自动滚屏。
     */
    cancelActiveGesture(): void;

    /**
     * 调试用：报告某屏幕坐标的命中结果与 header 控件判定。
     *
     * 【为什么放进公开句柄】内核是自绘的，命中区无法从 DOM 观察。排查「点不准」
     * 类问题（命中区与绘制区错位、控件分派未触发）必须能读到几何判定的中间结果，
     * 否则只能靠反复试点击猜坐标。配合 `window.__hfsKernel` 使用。
     *
     * @param clientX 屏幕坐标 x。@param clientY 屏幕坐标 y。
     * @returns 命中分区、clip 局部坐标与控件判定（无命中时相应字段缺省）。
     */
    debugHitAt(
        clientX: number,
        clientY: number,
    ): {
        readonly kind: string;
        readonly region?: string;
        readonly control?: string;
        readonly clipId?: string;
        readonly localX?: number;
        readonly localY?: number;
        readonly sec?: number;
    };
    /**
     * 调试用：读某个 clip 的**细节层模型**（lane 几何 / 循环标记 / 音符块）。
     *
     * 【为什么需要】混合 Take 的 lane 对齐、共享音高轴、逐 lane 循环三角都是
     * canvas 里的几何，DOM 上没有任何可读事实。验收要量"三条 lane 是否等高、
     * 同一音高是否同一 y"，只能读模型侧已经算好的那一份 —— 而不是在测试里
     * 重新实现一遍投影（那会变成第二个真值）。
     *
     * @param clipId 目标 clip。
     * @returns 细节模型；clip 不在当前可见窗口时返回 null。
     */
    debugClipDetails(clipId: string): {
        readonly id: string;
        readonly leftPx: number;
        readonly topPx: number;
        readonly widthPx: number;
        readonly heightPx: number;
        readonly bodyTopPx: number;
        readonly bodyHeightPx: number;
        readonly midiLoopMarkerOffsetsPx: readonly number[] | null;
        readonly takeLaneSeparatorOffsetsPx: readonly number[] | null;
        readonly midiTakePreviewLanes: ReadonlyArray<{
            readonly takeId: string;
            readonly topPx: number;
            readonly heightPx: number;
            readonly inactive: boolean;
            readonly loopMarkersPx: readonly number[] | null;
            readonly noteMode: string | null;
            readonly noteBlocks: ReadonlyArray<{
                readonly leftPx: number;
                readonly topPx: number;
                readonly widthPx: number;
                readonly heightPx: number;
            }>;
            readonly pitchCurvePx: ReadonlyArray<{ readonly x: number; readonly y: number }>;
        }> | null;
        readonly midiNotePreviewBlocks: ReadonlyArray<{
            readonly leftPx: number;
            readonly topPx: number;
            readonly widthPx: number;
            readonly heightPx: number;
        }>;
    } | null;
    /**
     * 注册独立画布图层：内核在每次视口提交（滚动 / 缩放 / 重建）后按 order 调用其 paint。
     *
     * 特殊说明：只在**视口变化或几何重建**时调用，播放头移动这类纯 DOM 更新不触发
     * —— 图层自身的复用判定（如波形面的 `canReuse`）会决定是重绘还是只改 uniform。
     *
     * @param layer 图层（name 用于去重，paint 接收当前 axis）。
     * @param order 绘制顺序（小的先画）。
     * @returns 注销函数。
     */
    registerViewportLayer(
        layer: { name: string; paint: (axis: TimelineAxis) => void },
        order: number,
    ): () => void;
    /** 释放全部资源与事件监听。 */
    dispose(): void;
}

/** 横向构建余量（CSS px）：滚动在此范围内不重建几何。 */
const HORIZONTAL_MARGIN_PX = 512;

/** 竖直 overscan 行数：轨道窗口上下各多建若干行。 */
const VERTICAL_OVERSCAN_ROWS = 2;

/** 自绘滚动条厚度（CSS px），与视图中的 thumb 容器一致。 */
const SCROLLBAR_SIZE_PX = 8;

/**
 * 竖直缩放的"在途"兜底超时（毫秒）。
 *
 * 画布竖直缩放等待 React 行高落地后才补写轨道头位置（见 `verticalZoomInFlight`）。
 * 正常一个提交周期内就会落地；超时仅在宿主脱离 React（测试环境）或行高被外部改成
 * 别的值时兜底，避免镜像写入被永久跳过。
 */
const VERTICAL_ZOOM_SETTLE_TIMEOUT_MS = 250;

/**
 * 水平滚动向 React 量化提交的步长（CSS px）。
 *
 * 与旧实现的 `REACT_SCROLL_STEP_PX` 取同一量级：步长越小，标尺越跟手，但 React
 * 重渲染越频繁。
 *
 * 【为什么不再就地写死 256】这个值同时是"刻度窗口必须吸收的滞后上界"：React 侧
 * 的 scrollLeft 最多落后内核真值一个步长，而标尺里"有哪些刻度"是按 React 的位置
 * 生成的。因此步长必须 ≤ 刻度窗口的缓冲（见 `tickWindow.tickWindowBufferPx`）。
 * 两处各自写死 256 时这个约束没有任何地方表达 —— 单独调大任一处都会让标尺在滚动
 * 或缩放后露出没有刻度的空白段。现在二者引用同一个常量，约束成为结构性的。
 */
const SCROLL_COMMIT_STEP_PX = TICK_WINDOW_LAG_PX;

/** 键盘单步滚动量（CSS px）。 */
const KEYBOARD_STEP_PX = 60;

/**
 * 细节层的 GL 块面接收器：**什么都不画**。
 *
 * 作用：`drawTimelineCanvas` 在收到 `glBodies` 时会跳过 Canvas2D 块面绘制，只画
 * 细节（旋钮 / 徽标 / 文字 / 淡变曲线 / 吸附三角）。内核的块面由 GL 层负责，
 * 因此这里传一个空实现，让细节层专注于细节——两层叠加后与旧实现逐像素等价。
 */
const NOOP_GL_BODY_SINK: GlClipBodySink = {
    render: () => undefined,
};

/** 全局帧率探针的最小接口（`dev/frameProfiler` 通过 globalThis 挂载）。 */
interface FrameProfilerLike {
    recordLayer(name: string, ms: number): void;
    recordCommit(ms: number): void;
}

/**
 * 构建轨道行分界线实例（相邻轨道之间的 1 物理像素横线）。
 *
 * 流程：从 `firstRow` 起逐行产出「行底边」横线，覆盖整行宽度。
 *
 * 特殊说明：
 * - 位置与左侧轨道头的行边框同源（行 i 的底边 = (i+1) × rowHeight），两侧
 *   行线必须在同一水平线上，否则左右两列看起来是错开的；
 * - 线宽按**物理像素**折算并吸附栅格（与网格线同一策略），否则分数 DPR 下
 *   会出现"有的行线粗、有的细"；
 * - 纵坐标用 `(row + 1) × rowHeight` 而不是累加，避免浮点误差逐行累积。
 *
 * @param args 构建参数（行窗口、行高、横向窗口、DPR、颜色）。
 * @returns 行分界线实例数组。
 */
function buildRowBorderInstances(args: {
    readonly firstRow: number;
    readonly rowCount: number;
    readonly rowHeight: number;
    readonly windowLeftPx: number;
    readonly windowWidthPx: number;
    readonly dpr: number;
    readonly rgba: Rgba;
}): FlatInstance[] {
    const out: FlatInstance[] = [];
    const rowHeight = Math.max(1, args.rowHeight);
    const lineHeight = 1 / Math.max(1, args.dpr);
    for (let index = 0; index < args.rowCount; index += 1) {
        const bottomPx = (args.firstRow + index + 1) * rowHeight;
        out.push({
            x: args.windowLeftPx,
            y: Math.round(bottomPx * args.dpr) / args.dpr - lineHeight,
            w: args.windowWidthPx,
            h: lineHeight,
            rgba: args.rgba,
        });
    }
    return out;
}

/**
 * 读取全局帧率探针。
 *
 * 特殊说明：每帧读取而不是创建时缓存——探针可在运行时开关（localStorage + 按钮），
 * 缓存会让"中途开启"失效；未启用时只是一次属性查找。
 *
 * @returns 探针实例；未启用时为 undefined。
 */
function readFrameProfiler(): FrameProfilerLike | undefined {
    return (globalThis as unknown as { __hfsFrameProfiler?: FrameProfilerLike }).__hfsFrameProfiler;
}

/**
 * 数值夹取。
 *
 * @param value 待夹取值。
 * @param min 下界。
 * @param max 上界。
 * @returns 夹取结果；`value` 非有限值时返回 `min`。
 */
function clampNumber(value: number, min: number, max: number): number {
    if (!Number.isFinite(value)) return min;
    return Math.min(max, Math.max(min, value));
}

/** 已解析的主题色缓存（键 = CSS 颜色原值）。 */
const themeRgbaCache = new Map<string, Rgba>();

/**
 * 用浏览器把任意 CSS 颜色归一化为 `rgb()/rgba()`。
 *
 * 特殊说明：借 `getComputedStyle` 而不是自己写解析器——CSS 颜色格式太多
 * （hex 3/4/6/8 位、`rgb()` 空格/逗号两种语法、颜色关键字、`color()` 函数），
 * 浏览器已经实现了全部规则且与主题变量的取值方式一致。
 *
 * @param css CSS 颜色字符串。
 * @returns 归一化后的字符串；浏览器不可用或解析失败时原样返回。
 */
function normalizeCssColor(css: string): string {
    if (typeof document === "undefined") return css;
    const probe = document.createElement("span");
    probe.style.color = css;
    probe.style.display = "none";
    document.body.appendChild(probe);
    const computed = getComputedStyle(probe).color;
    probe.remove();
    return computed.length > 0 ? computed : css;
}

/**
 * 把主题变量解析为 RGBA（支持任意 CSS 颜色格式）。
 *
 * 【为什么不能直接用 parseRgbaColor】它只认 `rgb()/rgba()` 两种写法，其他格式
 * （hex / 颜色关键字）会被解析成**不透明洋红**——这是既有实现的故意设计，用来在
 * 真机上暴露"漏解析"。但自定义主题常用 hex 定义颜色，直接套用会让网格线、行分界线
 * 全部变成刺眼的洋红。这里先借浏览器归一化，再交给同一个解析器，并按值缓存
 * （`getComputedStyle` 会触发样式重算，不能进每帧路径）。
 *
 * @param name 主题变量名（如 `--qt-graph-grid-weak`）。
 * @param fallback 变量缺失时的回退值（必须是 `rgb()/rgba()` 写法）。
 * @returns RGBA 四元组。
 */
function resolveThemeRgba(name: string, fallback: string): Rgba {
    const raw = resolveThemeColor(name, fallback);
    const cached = themeRgbaCache.get(raw);
    if (cached !== undefined) return cached;
    const parsed = parseRgbaColor(normalizeCssColor(raw));
    themeRgbaCache.set(raw, parsed);
    return parsed;
}

/**
 * 创建内核宿主。
 *
 * 流程：
 * 1. 建 GL 上下文与 program（失败抛错，由 React 外壳展示回退提示）；
 * 2. 建滚动内核（内容尺寸 / 轨道数 / 视口高从数据镜像与尺寸现读）；
 * 3. 建渲染循环并订阅滚动变更；
 * 4. 绑定输入（wheel / 滚动条 / 键盘 / 尺寸变化）；
 * 5. 首次标脏。
 *
 * @param args 宿主参数。
 * @returns 宿主句柄；调用方须在卸载时 `dispose()`。
 */
export function createTimelineKernelHost(args: TimelineKernelHostArgs): TimelineKernelHost {
    const {
        container,
        canvas,
        hScrollbarThumb,
        vScrollbarThumb,
        hScrollbarTrack,
        vScrollbarTrack,
        data,
        sync,
    } = args;
    const {
        onRowHeightChange,
        onZoomChange,
        onZoomRequest,
        onVisibleRowsChange,
        onScrollLeftCommit,
        onScrollLeftFrame,
        onViewportWidthChange,
        onViewportSizeChange,
        interactions,
    } = args;

    const glCanvas = createGlCanvas(canvas);
    if (!glCanvas) throw new Error("WebGL2 unavailable");
    const gl = glCanvas.gl;
    // 【为什么是 let】上下文恢复后 program 全部失效，必须 dispose + 重建
    // （见 `loop` 之后的 onRestored 注册）。
    let sdfBox = createSdfBoxProgram(gl);

    const readDpr = () => window.devicePixelRatio || 1;
    const clipBuilder = createClipInstanceBuilder();

    // ── 细节层（Canvas2D 覆盖层）─────────────────────────────────────
    // clip 细节（增益旋钮 / 徽标 / 名称与数值标签 / 淡变曲线 / 吸附三角）是逐 clip
    // 的路径与文字绘制：放 GL 需要自建字形图集与曲线三角化，收益与风险不成比例。
    // 这里保留既有 Canvas2D 渲染器（`drawTimelineCanvas`，传空 GL sink 即只画细节），
    // 并把它放在「内容坐标 + 窗口平移」的画布上——滚动在窗口余量内**只更新画布
    // 位置、不重绘**，与 GL 层共用同一套「滚动零重绘」策略。
    const detailCanvas = document.createElement("canvas");
    // Purely visual detail layer (clip labels, fades, badges). Hide it from the
    // accessibility tree; the TimelineA11yLayer above carries the semantics.
    detailCanvas.setAttribute("aria-hidden", "true");
    detailCanvas.style.position = "absolute";
    detailCanvas.style.left = "0px";
    detailCanvas.style.top = "0px";
    detailCanvas.style.pointerEvents = "none";
    // 层序：GL 块面（画布 0）→ 波形（独立画布，由 React 挂载）→ 细节（2）→ 播放头（20）。
    detailCanvas.style.zIndex = "2";
    container.appendChild(detailCanvas);
    const detailCtx = detailCanvas.getContext("2d");

    // ── Clip header 内容层（视口坐标）────────────────────────────────
    //
    // 【为什么单开一层】header 的控件 / 名称 / 标签要随**视点**走：clip 左缘滚出
    // 画面后内容锚定在可见左缘（sticky），可用宽度也改成可见部分的宽度。锚点是
    // `scrollLeft` 的函数，细节层（内容坐标 + 窗口平移、滚动零重绘）做不了这件事，
    // 因此 header 内容单独一层、视口大小，每帧按当前视口重画。
    // 层序与细节层同为 z=2，但 DOM 在后 → 压在细节层之上；snap 高亮等 z-3 层
    // 仍在它之上（与细节层既有的相对次序一致）。
    const headerCanvas = document.createElement("canvas");
    headerCanvas.setAttribute("aria-hidden", "true");
    headerCanvas.style.position = "absolute";
    headerCanvas.style.left = "0px";
    headerCanvas.style.top = "0px";
    headerCanvas.style.pointerEvents = "none";
    headerCanvas.style.zIndex = "2";
    container.appendChild(headerCanvas);
    const headerCtx = headerCanvas.getContext("2d");

    // ── 框选矩形（DOM 虚线框）──────────────────────────────────────
    // 用 DOM 而不是 canvas 绘制：虚线框是瞬态 chrome，DOM 的 border-dashed 与主题
    // 变量天然一致；它只在拖拽期间可见，且位置每帧只写 4 个属性。
    const boxSelectEl = document.createElement("div");
    boxSelectEl.className = "hs-marquee-box";
    boxSelectEl.style.display = "none";
    boxSelectEl.dataset.mode = "normal";
    const boxSelectBadge = document.createElement("div");
    boxSelectBadge.className = "hs-marquee-box__badge";
    boxSelectEl.appendChild(boxSelectBadge);
    container.appendChild(boxSelectEl);
    let marqueeModeDispose: (() => void) | null = null;

    // ── 淡变浮标：把内核容器本身注册为 AppTooltip 的载体 ──────────────
    //
    // 【为什么用容器而不是新建锚点元素】AppTooltipProvider 按**指针下的 DOM 元素**
    // 维护浮标（`closest("[data-tooltip], [data-hs-rich-tooltip]")` + 元素→内容的
    // 注册表）。内核的淡变控件是自绘的、没有对应 DOM，若新建一个跟随指针的 1px
    // 锚点，它必须 `pointer-events: auto` 才能成为事件目标——那会**吞掉所有指针
    // 事件**（淡变拖拽、拖拽移动全部失效）。
    //
    // 容器本身已经是事件目标（内核的全部指针事件都落在它上面），因此让它同时充当
    // 浮标载体：面板按命中结果把内容发布到容器上，指针不在淡变控件上时发布 `null`
    // （空内容 → AppTooltip 不显示）。这样浮标的显示 / 钉住 / 随指针跟随 / 菜单
    // 打开时收起等语义**整体复用**，而不是在内核里再写一套。
    //
    // 特殊说明：标记必须在**创建时**就写好，不能等首次发布内容时才由
    // `publishFadeRichTooltip` 补上。AppTooltip 先按 `closest("[data-tooltip],
    // [data-hs-rich-tooltip]")` 解析"指针下的元素"，再查注册表——若首次悬停时
    // 标记还不存在，`currentElement` 会是 null，随后的内容注册因"元素不等于当前
    // 元素"而不刷新浮标，于是**第一次悬停永远不显示**（移开再回来才正常）。
    //
    // `data-tooltip` 置空串即可：空文案本身不显示（`isRenderable("")` 为 false），
    // 但让元素可被 `closest` 命中，也让 AppTooltip 的"按下钉住"（`onPointerDown`
    // 只查 `data-tooltip`）对淡变拖拽生效——与旧实现发 `data-tooltip` 的语义一致。
    container.setAttribute("data-tooltip", "");
    container.setAttribute("data-hs-fade-tooltip-anchor", "1");

    /** 细节层窗口（内容坐标）：与 GL 几何窗口一致，滚动在余量内不重绘。 */
    let detailWindowStartX = 0;
    let detailWindowStartY = 0;
    let detailWindowWidth = 0;
    let detailWindowHeight = 0;
    let detailDrawClips: Parameters<typeof drawTimelineCanvas>[1]["clips"] = [];
    /**
     * 细节层用的编组状态（与几何同一次重建时更新）。
     *
     * 【为什么必须传】`drawTimelineCanvas` 需要它才能画出：
     * - 编组激活的**深金外圈描边**（`activeGroupIds`）；
     * - 锁链徽标的「已禁用联动」配色（`disabledGroupIds`）。
     * 不传时描边与徽标状态永远停在"未激活 / 未禁用"——表现为「点了锁链没有任何反馈」。
     */
    let detailActiveGroupIds: ReadonlySet<string> = new Set<string>();
    let detailDisabledGroupIds: readonly string[] = [];
    let detailRowGuides: Parameters<typeof drawTimelineCanvas>[1]["rowGuides"];
    let lastDetailLeft = Number.NaN;
    let lastDetailTop = Number.NaN;

    /**
     * 重绘细节层（仅在几何重建时调用）。
     *
     * 流程：按窗口尺寸光栅化 → 设 DPR 变换 → 清屏 → 平移到窗口原点 →
     * 用**内容坐标**调用既有 Canvas2D 渲染器（传空 GL sink，只画细节）。
     *
     * 特殊说明：`drawTimelineCanvas` 内部会自行清屏且用 save/restore 包裹，
     * 不会破坏这里设置的 DPR 变换与平移。
     *
     * @returns 无返回值；细节上下文不可用时静默跳过（不影响块面与网格）。
     */
    function redrawDetails(): void {
        if (detailCtx === null) return;
        if (detailWindowWidth <= 0 || detailWindowHeight <= 0) return;
        const target = rasterize(detailCanvas, detailWindowWidth, detailWindowHeight, readDpr());
        detailCtx.setTransform(target.dpr, 0, 0, target.dpr, 0, 0);
        clearCanvasPhysical(detailCtx, target);
        detailCtx.translate(-detailWindowStartX, -detailWindowStartY);
        drawTimelineCanvas(detailCtx, {
            width: target.cssWidthPx,
            height: target.cssHeightPx,
            clips: detailDrawClips,
            fontFamily: resolveFontFamily(),
            rowGuides: detailRowGuides,
            viewportLeft: detailWindowStartX,
            viewportTopPx: detailWindowStartY,
            darkMode: data().darkMode,
            glBodies: NOOP_GL_BODY_SINK,
            // 编组状态：描边与锁链徽标配色都由它决定（见 `detailActiveGroupIds`）。
            activeGroupIds: detailActiveGroupIds as Set<string>,
            disabledGroupIds: [...detailDisabledGroupIds],
            // 块面归 GL（细节层在波形之上，画块面会盖住波形）；这里只补那一圈描边。
            groupOutlineOverGl: true,
            originXPx: detailWindowStartX,
            originYPx: detailWindowStartY,
        });
    }

    /**
     * 重画 clip header 内容层（视口坐标）。
     *
     * 【为什么每帧重画】header 的锚点与可用宽度都是 scrollLeft 的函数：clip 左缘
     * 滚出后内容粘在可见左缘，滚动一下就要重排。这一层只含可见 clip 的 header
     * 内容（十几个到几十个），远比细节层的淡变曲线 / 音高折线 / 音符预览便宜；
     * 细节层仍保持滚动零重绘。
     *
     * @param view 当前视口状态（渲染吸附后的同一份快照）。
     * @returns 无返回值。
     */
    function redrawClipHeaderLayer(view: TimelineViewportState): void {
        if (headerCtx === null) return;
        if (viewportWidthPx <= 0 || viewportHeightPx <= 0) return;
        const target = rasterize(headerCanvas, viewportWidthPx, viewportHeightPx, readDpr());
        headerCtx.setTransform(target.dpr, 0, 0, target.dpr, 0, 0);
        clearCanvasPhysical(headerCtx, target);
        headerCtx.translate(-view.scrollLeft, -view.scrollTop);
        drawTimelineClipHeaderLayer(headerCtx, {
            width: target.cssWidthPx,
            height: target.cssHeightPx,
            clips: detailDrawClips,
            viewportLeftPx: view.scrollLeft,
            viewportTopPx: view.scrollTop,
            fontFamily: resolveFontFamily(),
            darkMode: data().darkMode,
            activeGroupIds: detailActiveGroupIds,
            disabledGroupIds: detailDisabledGroupIds,
        });
    }

    /**
     * 把细节层平移到当前视口（滚动帧只做这一步，零重绘）。
     *
     * @param view 当前视口状态。
     * @returns 无返回值。
     */
    function positionDetailLayer(view: TimelineViewportState): void {
        const left = detailWindowStartX - view.scrollLeft;
        const top = detailWindowStartY - view.scrollTop;
        if (shouldWrite(left, lastDetailLeft)) {
            lastDetailLeft = left;
            detailCanvas.style.left = `${left}px`;
        }
        if (shouldWrite(top, lastDetailTop)) {
            lastDetailTop = top;
            detailCanvas.style.top = `${top}px`;
        }
    }

    // 尺寸镜像：由 ResizeObserver 维护，供滚动内核与光栅化读取（O(1)，不触发布局）。
    //
    // 【唯一量测来源】一律用 `getBoundingClientRect()`（分数，信息量最大），与下方
    // ResizeObserver 的 `contentRect` 同口径。旧实现此处用 `clientWidth`（整数）、
    // 回调用 `contentRect`（分数），同一个容器量出两个数：GL 画布与波形层据此算出的
    // 物理尺寸可能相差一个设备像素，叠加后互相错位。
    let viewportWidthPx = Math.max(1, container.getBoundingClientRect().width);
    let viewportHeightPx = Math.max(1, container.getBoundingClientRect().height);

    const scroll = createScrollKernel({
        // 初始缩放取 React 侧恢复的持久化值（旧实现从 localStorage 恢复，
        // 内核直接用固定值会让用户每次启动都回到默认缩放）。
        pxPerSec:
            Number.isFinite(data().initialPxPerSec) && data().initialPxPerSec > 0
                ? data().initialPxPerSec
                : DEFAULT_PX_PER_SEC,
        // 行高与左侧轨道头同源（data().rowHeight），否则左右两列行错位。
        rowHeight: Math.max(1, data().rowHeight || DEFAULT_ROW_HEIGHT),
        projectSec: () => Math.max(0, data().projectSec),
        trackCount: () => data().tracks.length,
        // 竖直内容高度 = 轨道行高之和 + 轨道列表底部的「添加轨道」行
        //                + 拖到下方新建轨道时的**幽灵行**。
        //
        // 【为什么必须加「添加轨道」行】左侧轨道头按 `contentHeight`（= 行高之和 +
        // 该行）滚动，而内核原先只算行高之和 → 竖直上限比轨道头少 32px。滚到底后
        // **轨道头还能继续滚、时间轴已停住**，两侧行错位；用户拖拽末段会感觉
        // 「卡住 / 吸附」。旧实现的原生滚动容器内容层用的就是含该行的
        // `contentHeight`，两者必须同源。
        //
        // 【为什么还要加幽灵行】旧实现的 `dropExtraRows` 会把「新建轨道」预览行
        // 也算进内容高，因此拖到轨道区下方时能滚到幽灵行完整可见。内核原先固定
        // 只加 32px → 幽灵行的下沿有约一整行高度够不到。
        extraContentHeightPx: () =>
            TRACK_ADD_ROW_HEIGHT +
            (hasNewTrackSentinelPreview()
                ? Math.max(1, data().rowHeight || DEFAULT_ROW_HEIGHT)
                : 0),
        viewportHeightPx: () => viewportHeightPx,
        // 不传 minPxPerSec / maxPxPerSec：水平缩放没有上下限（内核只保留
        // 1e-9 的数值保护，防除零）。
    });

    // ── 场景缓存（内容坐标常驻；滚动在余量内不重建）─────────────────────
    let combinedInstances = new Float32Array(0);
    let combinedCount = 0;
    let sceneDirty = true;
    /**
     * 当前悬停的 clip（细节层的悬停提示环据此绘制）。
     *
     * 由悬停发布器在**身份变化**时更新（指针不换 clip 就不重绘）；悬停是纯视觉
     * 状态，不参与命中或数据。放在场景状态一起，是为了与 `sceneDirty` 的读写
     * 生命周期一致（都在 `ensureScene` 之前就已初始化）。
     */
    let hoveredClipId: string | null = null;
    /** 实例是否已上传 GPU：true 时滚动帧走 `repaint`（零上传）。 */
    let sceneUploaded = false;
    let builtPxPerSec = Number.NaN;
    let builtScrollLeftPx = Number.NaN;
    let builtScrollTopPx = Number.NaN;
    let builtDarkMode = !data().darkMode;
    // 内容变更判定用引用比较（Redux/Immer 不变时引用稳定），避免每帧字符串签名分配。
    let builtClipsRef: readonly ClipInfo[] | null = null;
    let builtTracksRef: readonly TrackInfo[] | null = null;
    let builtProjectSec = -1;
    let builtGrid = "";
    let builtBpm = -1;
    let builtBeatsPerBar = -1;
    // 刻度生成参数：变化必须触发场景重建，否则网格线会停留在旧档位
    // （`minGridSpacingPx` 改预算、`swingPercent` 改线位置）。
    let builtMinLabelSpacingPx = -1;
    let builtMinGridSpacingPx = -1;
    let builtSwingPercent = -1;
    let builtRowHeight = -1;
    /**
     * 诊断计数：**几何与视口不同源**的绘制帧数（`builtRowHeight !== view.rowHeight`）。
     *
     * 【为什么留着它】竖直缩放的抽动正是这类帧造成的：几何按旧行高、视口按新行高，
     * 画面上"内容先错位再跳回"。修好之后它必须恒为 0，因此这是本缺陷最直接的
     * 可证伪观测点（比"看着不抖了"可靠）。只在 DEV 构建里自增，生产构建被裁剪。
     */
    let staleGeometryFrameCount = 0;
    /**
     * 上一次从 React 镜像**推入内核**的行高。
     *
     * 【为什么需要单独追踪——纵向缩放"跳一下"的根因】
     * `ensureScene` 每帧都可能执行 `scroll.setRowHeight(d.rowHeight)`，而
     * `d.rowHeight` 是 React 镜像，**必然滞后一帧**（要经 state 提交再回流）。
     * 每帧无条件回灌会把内核刚写入的新行高**改回旧值**，制造出「新位置 + 旧行高」的一帧
     * ——实测连续放大时内核真值为
     * `(scrollTop 223.8, rowHeight 80) → (223.8, 88) → (250.58, 88) …`，
     * 即每步缩放多出一帧错配，画布按旧行高绘制 → 用户看到"纵向滚动了一下"。
     *
     * 改为**仅在镜像值真正变化时**同步：连续缩放期间镜像从 80 → 88 只会触发一次同步
     * （且此时内核已是 88，是无操作），中间那一帧不再被回灌旧值。
     *
     * 【现在谁还需要它】竖直缩放的主路径已改为"请求 → React 落地 → 同一次提交原子应用"
     * （见 `applyPendingVerticalZoom`），内核不再领先 React；本回灌通道现在服务的是
     * **外部来源**的行高变化（持久化恢复 / 轨道头缩放 / 兜底路径的镜像回灌）。
     */
    let lastMirroredRowHeight = -1;
    // 选中态影响 clip 描边 / 高亮样式，变化时必须重建（用引用比较：Immer 未变更
    // 时数组引用稳定）。初值用 undefined 与「未选中（null）」区分。
    let builtSelectedClipId: string | null | undefined = undefined;
    let builtMultiSelectedRef: readonly string[] | null = null;

    /**
     * 把**渲染用**的视口偏移吸附到设备像素栅格。
     *
     * 【为什么必须吸附】块面与网格线的几何按**内容坐标**常驻 GPU（滚动只改
     * `u_viewOrigin`），而实例 x 已在内容坐标里按设备像素取整过
     * （`Math.round(x * dpr) / dpr`，见 `buildGridInstances`）。若原点用**带小数的**
     * `scrollLeft`，最终设备位置 = `取整后的内容 x − 小数原点` ——**不再落在设备像素
     * 边界上**：1px 宽（1 物理像素）的网格线会被摊到相邻两个物理像素上，且随滚动
     * 逐帧改变相位。表现就是"水平滚动 / 缩放时网格线抖动、忽粗忽细"（分数 DPR 的
     * Windows 缩放下尤其明显）。
     *
     * 旧实现的对策正是**在视口空间吸附**：`BackgroundGrid` 画线用的是
     * `deviceSnap(内容 x − offset)`。内核模式下几何不能跟着滚动重建（"滚动零重建"
     * 是这套架构的根基），因此改为把**原点**吸到设备栅格——`取整(内容 x) −
     * 取整(原点)` 仍是设备像素的整数倍，线宽恒为整数物理像素且滚动时不抖。
     *
     * 代价：内核层的平移量按设备像素离散（dpr=1 时 1px、dpr=2 时 0.5px），视觉上
     * 不可辨；换来全部内核内容（网格、块面、徽标、播放头）边缘清晰且彼此绝对对齐。
     *
     * 特殊说明：**只有渲染**用这个吸附值。输入换算（命中、指针→时间）与滚动状态
     * 仍用精确值——那里需要连续分辨率，且与渲染无关。
     */
    function snapRenderView(view: TimelineViewportState): TimelineViewportState {
        const dpr = readDpr();
        if (!(dpr > 0)) return view;
        const scrollLeft = snapToDevicePx(view.scrollLeft, dpr);
        const scrollTop = snapToDevicePx(view.scrollTop, dpr);
        if (scrollLeft === view.scrollLeft && scrollTop === view.scrollTop) return view;
        return { ...view, scrollLeft, scrollTop };
    }

    /**
     * 已请求、但 React 还没落地的缩放。
     *
     * 【为什么要有它】缩放经 React 落地（见 `onZoomRequest`）后，`scroll.get()` 在
     * 落地前仍是**旧缩放**。连续滚轮时若以它为基准逐步相乘，每一步都会从同一旧值
     * 重算，中间步进被丢掉（表现为"快速滚轮放不大"）。因此把最后一次请求记在这里，
     * 下一步从它继续；等内核的 `pxPerSec` 追上该值（= React 已应用）即清空。
     *
     * 外部路径（参数编辑器同步、键盘缩放、`setViewport`）改缩放时会一并清空——
     * 那种情况下这个累计基准已经没有意义。
     */
    let pendingZoom: { pxPerSec: number; scrollLeft: number } | null = null;

    /** 组装当前 axis（内容坐标投影）。 */
    function currentAxis(): TimelineAxis {
        const view = scroll.get();
        return createTimelineAxis({
            pxPerSec: view.pxPerSec,
            scrollLeftPx: view.scrollLeft,
            scrollTopPx: view.scrollTop,
            viewportWidthPx,
            dpr: readDpr(),
        });
    }

    /** 同上，但偏移取**渲染吸附后**的值：供每帧绘制的各图层共用同一个原点。 */
    function currentRenderAxis(): TimelineAxis {
        const view = snapRenderView(scroll.get());
        return createTimelineAxis({
            pxPerSec: view.pxPerSec,
            scrollLeftPx: view.scrollLeft,
            scrollTopPx: view.scrollTop,
            viewportWidthPx,
            dpr: readDpr(),
        });
    }

    /**
     * 场景内容是否变化。
     *
     * 用**引用比较**（Redux/Immer 在未变更时保持引用稳定）而不是字段值比较：
     * clip 拖动 / 编辑只改元素内容、不改数组长度，按长度比较会漏掉重建；
     * 引用比较既准确又零分配（不拼字符串）。
     *
     * 特殊说明：**行高不在这里判**。行高改变所有行的内容坐标，必须重建，但判据必须与
     * 几何构建所用行高同源（内核值），因此由 `ensureScene` 交给 `shouldRebuildScene`
     * 统一判（见该模块文件头：用 React 镜像判会漏掉"内核先行"的那一帧）。
     */
    function sceneContentChanged(d: TimelineKernelData): boolean {
        return (
            builtClipsRef !== d.clips ||
            builtTracksRef !== d.tracks ||
            builtProjectSec !== d.projectSec ||
            builtGrid !== d.grid ||
            builtBpm !== d.bpm ||
            builtBeatsPerBar !== d.beatsPerBar ||
            builtMinLabelSpacingPx !== d.minLabelSpacingPx ||
            builtMinGridSpacingPx !== d.minGridSpacingPx ||
            builtSwingPercent !== d.swingPercent ||
            builtSelectedClipId !== d.selectedClipId ||
            builtMultiSelectedRef !== d.multiSelectedClipIds
        );
    }

    /** 重建网格 + clip 实例（写入同一个合并缓冲：网格在前、clip 在后）。 */
    function rebuildInstances(axis: TimelineAxis): void {
        const d = data();
        const view = scroll.get();
        const windowLeft = Math.max(0, view.scrollLeft - HORIZONTAL_MARGIN_PX);
        const windowWidth = viewportWidthPx + HORIZONTAL_MARGIN_PX * 2;

        // 竖直窗口：只构建可见轨道行（含 overscan）。
        const visibleRowCount = Math.max(1, Math.ceil(viewportHeightPx / view.rowHeight));
        const firstRow = Math.max(
            0,
            Math.floor(view.scrollTop / view.rowHeight) - VERTICAL_OVERSCAN_ROWS,
        );
        const lastRow = Math.min(
            d.tracks.length,
            firstRow + visibleRowCount + VERTICAL_OVERSCAN_ROWS * 2,
        );
        const visibleTracks = d.tracks.slice(firstRow, Math.max(firstRow, lastRow));

        // 取刻度用的轴：与 DOM 标尺（`useTimelineState` 的 `createTickAxis`）走
        // **同一个入口**。此前这里直接用几何轴（`currentRenderAxis()`：未量化、
        // 宽度不补量化步长），与标尺的 `viewportWidthPx` 不同 ⇒
        // `resolveGridLineSpacing` 算出的预算不同 ⇒ 两者的 `stepBeats` 可能差一档，
        // 表现为"网格线有、标尺数字没有"（或反之）。刻度位置本身与窗口无关
        // （见 `buildTimelineTicks`），但**步长**依赖视口宽度，必须同源。
        //
        // 几何（clip / 波形 / 网格实例的窗口裁剪）仍用传入的 `axis` —— 那是每帧
        // 绘制吸附后的原点，刻度轴只是"取刻度"用的投影。
        const tickAxis = createTickAxis({
            pxPerSec: view.pxPerSec,
            scrollLeftPx: view.scrollLeft,
            viewportWidthPx,
            dpr: axis.dpr,
        }).axis;
        const ticks: TimelineTick[] = buildTimelineTicks({
            axis: tickAxis,
            bpm: d.bpm,
            beatsPerBar: d.beatsPerBar,
            grid: d.grid,
            primaryUnit: d.primaryTimeUnit,
            secondaryUnit: d.secondaryTimeUnit,
            minLabelSpacingPx: d.minLabelSpacingPx,
            minGridSpacingPx: d.minGridSpacingPx,
            swingPercent: d.swingPercent,
            tempoMap: d.tempoMap,
        });

        // 配色与旧实现同源（`--qt-graph-grid-weak` / `strong`）：硬编码按主题取
        // 灰会让浅色主题的网格几乎不可见（真实弱线是 rgba(74,88,112,0.3)）。
        const gridInstances = buildGridInstances({
            ticks,
            windowLeftPx: windowLeft,
            windowWidthPx: windowWidth,
            contentBottomPx: d.tracks.length * view.rowHeight,
            dpr: axis.dpr,
            weakRgba: resolveThemeRgba("--qt-graph-grid-weak", "rgba(255,255,255,0.1)"),
            strongRgba: resolveThemeRgba("--qt-graph-grid-strong", "rgba(255,255,255,0.22)"),
        });

        // 轨道行分界线：旧实现由 Canvas2D 逐行画 `--qt-border`；位置必须与左侧
        // 轨道头的行边框一致，否则左右两列看起来是错开的。
        const rowBorders = buildRowBorderInstances({
            firstRow,
            rowCount: Math.max(0, lastRow - firstRow),
            rowHeight: view.rowHeight,
            windowLeftPx: windowLeft,
            windowWidthPx: windowWidth,
            dpr: axis.dpr,
            rgba: resolveThemeRgba("--qt-border", "rgba(148,163,184,0.22)"),
        });

        // clip 几何：复用既有稀疏模型（窗口裁剪 + 内容坐标投影）。
        const clipsByTrackId: Record<string, ClipInfo[]> = {};
        for (const track of visibleTracks) clipsByTrackId[track.id] = [];
        const safePxPerSec = Math.max(1e-9, view.pxPerSec);
        const bufferSec = Math.max(1.5, HORIZONTAL_MARGIN_PX / safePxPerSec);
        const startSec = Math.max(0, view.scrollLeft / safePxPerSec - bufferSec);
        const endSec = (view.scrollLeft + viewportWidthPx) / safePxPerSec + bufferSec;
        for (const clip of d.clips) {
            const list = clipsByTrackId[clip.trackId];
            if (list === undefined) continue;
            if (clip.startSec + clip.lengthSec < startSec || clip.startSec > endSec) continue;
            list.push(clip);
        }

        const model = buildSparseClipRenderModel({
            visibleTracks: visibleTracks.map((track) => ({ id: track.id, color: track.color })),
            startTrackIndex: firstRow,
            // ClipInfo 与 SparseRenderClip 的字段结构兼容（缺省字段由模型内部兜底）。
            visibleTrackClipsById: clipsByTrackId as never,
            axis,
            rowHeight: view.rowHeight,
            // 选中态来自数据镜像：内核不持有选中真值，只消费（与旧实现同一套
            // 样式模块，选中描边 / 高亮因此逐像素一致）。
            selectedClipId: d.selectedClipId,
            multiSelectedClipIds: [...d.multiSelectedClipIds],
            renamingClipId: null,
            // 悬停提示环：模型据此给「悬停且不属于任何编组」的 clip 打标，
            // 细节层画那 1px 深色环（旧实现 `ClipItem` 的
            // `interactionHintBoxShadow`）。
            hoveredClipId: hoveredClipId,
            // 编组状态参与两件事：overlay 展开（激活编组的成员一并进 DOM 覆盖层）
            // 与样式（锁链徽标配色）。漏传会让"点锁链禁用联动"没有任何视觉反馈。
            disabledGroupIds: [...d.disabledGroupIds],
            // 静音检测预览：由细节层画半透明红色（旧实现是 ClipItem 内的 DOM 层）。
            silenceSegmentsByClipId: d.silenceSegmentsByClipId as
                Record<string, ReadonlyArray<readonly [number, number]>> | undefined,
            // 多 Take lane 分界线：与波形面 / 点击命中同一套 takeLanes 数学。
            showAllTakes: d.showAllTakes,
        });

        const clipResult = clipBuilder.build({
            clips: model.drawClips,
            darkMode: d.darkMode,
            fontFamily: resolveFontFamily(),
            seamColor: d.darkMode ? "rgb(31, 31, 31)" : "rgb(237, 240, 245)",
            // 编组状态进 GL 样式：激活编组的块面描边/徽标配色与旧实现同源。
            activeGroupIds: model.activeGroupIds,
            disabledGroupIds: [...d.disabledGroupIds],
        });

        // 合并：网格 → 行分界线 → clip（同一 draw call 内的层叠顺序，后者覆盖前者）。
        const gridCount = gridInstances.length;
        const borderCount = rowBorders.length;
        const needed = (gridCount + borderCount + clipResult.count) * CLIP_INSTANCE_FLOATS;
        if (combinedInstances.length < needed) combinedInstances = new Float32Array(needed);
        for (let index = 0; index < gridCount; index += 1) {
            writeFlatInstance(combinedInstances, index, gridInstances[index]);
        }
        for (let index = 0; index < borderCount; index += 1) {
            writeFlatInstance(combinedInstances, gridCount + index, rowBorders[index]);
        }
        combinedInstances.set(
            clipResult.instances.subarray(0, clipResult.count * CLIP_INSTANCE_FLOATS),
            (gridCount + borderCount) * CLIP_INSTANCE_FLOATS,
        );
        combinedCount = gridCount + borderCount + clipResult.count;

        builtPxPerSec = view.pxPerSec;
        builtScrollLeftPx = view.scrollLeft;
        builtScrollTopPx = view.scrollTop;
        builtDarkMode = d.darkMode;
        builtClipsRef = d.clips;
        builtTracksRef = d.tracks;
        builtProjectSec = d.projectSec;
        builtGrid = d.grid;
        builtBpm = d.bpm;
        builtBeatsPerBar = d.beatsPerBar;
        builtMinLabelSpacingPx = d.minLabelSpacingPx;
        builtMinGridSpacingPx = d.minGridSpacingPx;
        builtSwingPercent = d.swingPercent;
        // 记**内核行高**而不是 React 镜像：判据（`shouldRebuildScene`）必须与几何
        // 构建所用行高同源，否则镜像滞后的那一帧会逃过重建（见该模块文件头）。
        builtRowHeight = view.rowHeight;
        builtSelectedClipId = d.selectedClipId;
        builtMultiSelectedRef = d.multiSelectedClipIds;
        // 细节层窗口：与 GL 几何窗口完全一致（同一批 drawClips、同一内容坐标
        // 范围），因此两层在滚动时一起平移，不会出现细节与块面错位。
        detailWindowStartX = windowLeft;
        detailWindowStartY = firstRow * view.rowHeight;
        detailWindowWidth = windowWidth;
        detailWindowHeight = Math.max(1, (lastRow - firstRow) * view.rowHeight);
        detailDrawClips = model.drawClips;
        detailActiveGroupIds = model.activeGroupIds;
        detailDisabledGroupIds = d.disabledGroupIds;
        detailRowGuides = {
            startTrackIndex: firstRow,
            rowCount: Math.max(0, lastRow - firstRow),
            rowHeight: view.rowHeight,
            contentBottomPx: d.tracks.length * view.rowHeight,
        };
        redrawDetails();
        positionDetailLayer(view);

        // 可见行窗口变化：低频通知 React 侧（波形 scene rows 按行构建）。
        const rowCount = Math.max(0, lastRow - firstRow);
        if (lastVisibleFirstRow !== firstRow || lastVisibleRowCount !== rowCount) {
            lastVisibleFirstRow = firstRow;
            lastVisibleRowCount = rowCount;
            onVisibleRowsChange?.(firstRow, rowCount);
        }

        // 几何已重建 → 需要重新上传 GPU（下一帧走 render 而不是 repaint）。
        sceneUploaded = false;
        sceneDirty = false;
    }

    /**
     * 把 React 镜像的行高同步进内核。
     *
     * 行高的真值源在 React（左侧轨道头与内核必须同源），但**只在镜像值真正变化时**才
     * 推入内核：每帧无条件回灌会把缩放分支刚写入的新行高改回滞后的旧值，产生
     * 「新位置 + 旧行高」的错配帧（见 `lastMirroredRowHeight`）。
     *
     * 【为什么必须是独立的一步、且必须在取视口快照**之前**调用】
     * `scroll.setRowHeight` 会顺带按新行高**钳制竖直位置**（见 `ScrollKernel` 的约束 1），
     * 即它可能改变本帧的视口。若先取快照再同步，本帧就会出现"几何按同步后的行高、
     * 各图层按同步前的位置"的错配 —— 与"竖直缩放抽动"同一类缺陷（几何与视口不同源）。
     * 因此调用方（`draw`）必须先调本函数，再取快照，且两者之间不得插入其它写入。
     *
     * @returns 无返回值；镜像未变化时不产生任何状态变化。
     */
    function syncRowHeightFromMirror(): void {
        const d = data();
        if (d.rowHeight === lastMirroredRowHeight) return;
        lastMirroredRowHeight = d.rowHeight;
        scroll.setRowHeight(d.rowHeight);
        // React 行高已落地：结算在途的竖直缩放（补写轨道头位置，见该状态的说明）。
        settleVerticalZoom();
    }

    /**
     * 判断是否需要重建几何（判据本体在 `shouldRebuildScene`，纯函数、可单测）。
     *
     * 触发条件（任一成立即重建）：显式标脏 / 水平缩放变化 / 主题变化 / 内容引用变化 /
     * **行高变化** / 水平滚动超出余量 / 竖直滚动超出 overscan 行。
     * 余量内的纯滚动不重建 —— 这正是"滚动零重绘"的实现点。
     *
     * 【调用契约】`view` 与 `axis` 必须是**行高镜像同步之后**取的同一份快照
     * （见 `syncRowHeightFromMirror`）：行高同步可能钳制竖直位置，取早了本帧的
     * 几何与视口偏移就不同源。
     *
     * 特殊说明：`view` 必须是**未吸附**的视口真值。几何的记账（`built*`）取自未吸附
     * 值，余量比较同口径才不会在边界上随机多重建一帧；吸附值只服务渲染。
     *
     * @param view 同步后的视口真值快照（未吸附）。
     * @param axis 同一快照派生的内容坐标投影（渲染吸附后的值，供几何记账用）。
     * @returns 已重建时为 true。
     */
    function ensureScene(view: TimelineViewportState, axis: TimelineAxis): boolean {
        const d = data();
        const needsRebuild = shouldRebuildScene({
            sceneDirty,
            builtPxPerSec,
            viewPxPerSec: view.pxPerSec,
            builtDarkMode,
            darkMode: d.darkMode,
            contentChanged: sceneContentChanged(d),
            builtScrollLeftPx,
            viewScrollLeft: view.scrollLeft,
            builtScrollTopPx,
            viewScrollTop: view.scrollTop,
            // 行高判据与几何同源：几何用内核值构建（见 rebuildInstances），这里也用内核值。
            viewRowHeight: view.rowHeight,
            builtRowHeight,
            horizontalMarginPx: HORIZONTAL_MARGIN_PX,
            verticalOverscanRows: VERTICAL_OVERSCAN_ROWS,
        });
        if (!needsRebuild) return false;
        rebuildInstances(axis);
        return true;
    }

    // 滚动条 DOM 写入去重：几何取整后未变化时不写 style（避免每帧触发样式重算）。
    let lastHorizontalThumbKey = "";
    let lastVerticalThumbKey = "";

    /**
     * 当前是否有 clip 落在「新建轨道」哨兵上（= 幽灵行正在显示）。
     *
     * 由面板把哨兵轨写进乐观位置来实现（`moveClipTrack(NEW_TRACK_SENTINEL)`）；
     * 内核据此把幽灵行计入竖直内容高（见 `extraContentHeightPx`）。
     *
     * @returns 有哨兵 clip 时为 true。
     */
    function hasNewTrackSentinelPreview(): boolean {
        return data().clips.some((clip) => clip.trackId === NEW_TRACK_SENTINEL);
    }

    /**
     * 自绘滚动条的**竖直内容尺寸**（CSS px）。
     *
     * 【为什么单独成函数】`ScrollKernel` 的竖直上限用的是「轨道行高之和 + 添加轨道行」
     * （见创建处 `extraContentHeightPx`）。滚动条的 thumb 长度 / 翻页量都由内容尺寸
     * 推出，若这里只算行高之和，thumb 长度与滚动范围就会**互相矛盾**：滚到底时
     * thumb 没到轨道末端、点轨道翻页的目标值也与实际上限不符（表现为末段"跳一下"）。
     *
     * 特殊说明：**几何类的轨道内容边界不要用它**——网格线与行分界线的下边界就是
     * 轨道行底部（添加轨道行不画网格），那两处仍按 `tracks × rowHeight`。
     *
     * @returns 竖直内容高度（CSS px）。
     */
    function verticalContentSizePx(): number {
        const view = scroll.get();
        return data().tracks.length * view.rowHeight + TRACK_ADD_ROW_HEIGHT;
    }

    /** 更新自绘滚动条 thumb 的几何（每帧一次，值变化才写 DOM）。 */
    function updateScrollbars(): void {
        const view = scroll.get();
        const horizontal = computeScrollbar({
            contentSizePx: scrollbarContentSizePx(scroll.maxScrollLeft(), viewportWidthPx),
            viewportSizePx: viewportWidthPx,
            scrollPx: view.scrollLeft,
            maxScrollPx: scroll.maxScrollLeft(),
        });
        const horizontalKey = `${horizontal.scrollable ? 1 : 0}|${Math.round(
            horizontal.thumbLengthPx,
        )}|${Math.round(horizontal.thumbStartPx)}`;
        if (horizontalKey !== lastHorizontalThumbKey) {
            lastHorizontalThumbKey = horizontalKey;
            hScrollbarThumb.style.width = `${Math.max(0, horizontal.thumbLengthPx)}px`;
            hScrollbarThumb.style.transform = `translateX(${Math.max(0, horizontal.thumbStartPx)}px)`;
            hScrollbarThumb.style.display = horizontal.scrollable ? "block" : "none";
            // 轨道交互随可滚动性启停：不可滚动时轨道是透明的"幽灵条"，却仍会
            // 拦截下方内容的指针事件（缩放到内容装得下时，底缘 8px 的 clip /
            // 背景全部点不到）。可滚动时轨道承载"点空白翻页"。
            if (hScrollbarTrack) {
                hScrollbarTrack.style.pointerEvents = horizontal.scrollable ? "auto" : "none";
            }
        }

        const vertical = computeScrollbar({
            contentSizePx: verticalContentSizePx(),
            viewportSizePx: viewportHeightPx,
            scrollPx: view.scrollTop,
            maxScrollPx: scroll.maxScrollTop(),
        });
        const verticalKey = `${vertical.scrollable ? 1 : 0}|${Math.round(
            vertical.thumbLengthPx,
        )}|${Math.round(vertical.thumbStartPx)}`;
        if (verticalKey !== lastVerticalThumbKey) {
            lastVerticalThumbKey = verticalKey;
            vScrollbarThumb.style.height = `${Math.max(0, vertical.thumbLengthPx)}px`;
            vScrollbarThumb.style.transform = `translateY(${Math.max(0, vertical.thumbStartPx)}px)`;
            vScrollbarThumb.style.display = vertical.scrollable ? "block" : "none";
            // 同水平条：不可滚动时轨道放行指针事件（见上）。
            if (vScrollbarTrack) {
                vScrollbarTrack.style.pointerEvents = vertical.scrollable ? "auto" : "none";
            }
        }
    }

    // ── 外部 DOM 同步（标尺 / 轨道头 / 播放头）─────────────────────────
    // 全部在 rAF 内命令式写入并做去重：一次样式写入的成本与内容规模无关，
    // 但重复写同一个值会白白触发样式重算，因此只在跨过阈值时写。
    // 去重键必须含**元素身份**——这些目标可能被 React 重建（面板停靠重排），
    // 只用值会漏掉"新元素没收到过写入"（见 `createElementValueWriter`）。
    let lastRulerTranslateX = Number.NaN;
    /** 上一次写入标尺平移的元素（身份变化时强制写一次）。 */
    let lastRulerTranslateEl: HTMLElement | null = null;
    let lastTrackListScrollTop = Number.NaN;
    /** 上一次写入 scrollTop 的轨道头容器（身份变化时强制写一次）。 */
    let lastTrackListEl: HTMLElement | null = null;
    /**
     * 已提出、但 React 还没落地的竖直缩放请求（`null` = 没有待定请求）。
     *
     * 【作用一：行高的累积基准】连续滚轮时 React 会把多次 `setRowHeight` 合并成最后一次
     * 提交，若每步都以内核（还是旧行高）为基准重算，中间步进会被丢掉 —— 与水平缩放的
     * `pendingZoom` 完全同一理由（见 `applyHorizontalWheelZoom`）。
     *
     * 【作用二：锚点不变式的载体】请求里记的是"指针处的行位置"，不是算好的像素位置：
     * 落地时才知道 React 最终提交了哪个行高，届时再乘（见 `verticalZoomRequest`）。
     *
     * 【生命周期】`onWheel` 的竖直缩放分支写入；`applyPendingVerticalZoom` 在行高落地
     * 的那次提交里消费并清空。行高被别的来源改掉（持久化恢复 / 轨道头缩放）时**保留**
     * 待定（与 `TrackList` 的 `pendingVerticalZoomRef` 同一条守卫），以免把请求错配到
     * 别人的行高上。
     */
    let pendingVerticalZoom: VerticalZoomRequest | null = null;
    /**
     * 竖直缩放的"在途"提交；非空期间**跳过**轨道头镜像写入。
     *
     * 【现在只服务哪条路径】竖直缩放的主路径已改为"请求 → React 落地 → 同一次提交里
     * 原子应用"（见 `pendingVerticalZoom` 与 `applyPendingVerticalZoom`）：内核不再领先
     * React，行高与位置落在同一任务里，因此**不需要**在途窗口。本状态只保留给
     * **未接线**的宿主（没有 `onRowHeightChange` 落地通道，内核只能立即生效，见
     * `onWheel` 的兜底分支），与 `applyHorizontalWheelZoom` 的兜底分支同一形状。
     *
     * 【兜底路径为什么仍然需要它】内核当帧改了行高与位置，而 React 侧行高要等下一次
     * 提交才落地。若此刻把新 scrollTop 同步镜像进轨道头 DOM，容器还是**旧行高**的内容高
     * —— 新位置一旦超过旧上限就被浏览器钳制；且该钳制/滚动锚定产生的 scroll 事件与
     * "上次写入值"不符，会被 `isMirrorEcho` 判成用户输入反灌内核，把视口从锚点位置拽回。
     * 处置：在途期间跳过镜像写入；等 React 行高落地（`syncRowHeightFromMirror` 里镜像到
     * 同一值，或兜底超时）后由 `settleVerticalZoom` 补写一次。
     */
    let verticalZoomInFlight: VerticalZoomFlight | null = null;
    /**
     * 播放头元素（轨道区竖线 / 标尺竖线 / 标尺倒三角）的写入器。
     *
     * 【为什么不是 `lastPlayheadViewportX`】去重键必须是「元素身份 + 位置」：只用位置
     * 会漏掉"元素在播放头静止时被重建"（停靠重排搬动 DOM），新元素停在静态位置不动。
     * 且三个元素各占槽位 —— 一个被去重跳过不会牵连另一个。详见
     * `createPlayheadElementWriter`。
     */
    const playheadWriter = createPlayheadElementWriter();
    /**
     * 四个内容层（吸附高亮 / copy ghost / 拖入预览 / 新建轨道幽灵行）的整层变换
     * 写入器。去重键 = 元素身份 + 变换字符串（同时含两轴，天然规避 NaN 初值问题）
     * —— 只用字符串会漏掉"层被 React 重建而滚动值没变"，新层就停在静态位置。
     */
    const layerTransformWriter = createElementValueWriter<string>();
    /** 上一次绘制的视口（引用比较：`ScrollKernel.get()` 的引用在未变化时稳定）。 */
    let lastDrawnView: TimelineViewportState | null = null;
    /**
     * 上一次绘制使用的 dpr。
     *
     * 纯 dpr 变化（浏览器缩放 / 换显示器）不改变视口与几何，`viewChanged` 与
     * `rebuilt` 都为假 —— 若只看这两者，GL 画布的 `resize` 会被整段跳过，
     * backing store 停留在旧 dpr 上。把 dpr 纳入判据即可让下一帧重新光栅化。
     */
    let lastDrawnDpr = Number.NaN;
    /** 上一次绘制的播放头位置（秒），用于判断是否需要继续自驱动。 */
    let lastDrawnPlayheadSec = Number.NaN;
    /** 上一次通知 React 的可见行窗口（去重：同窗口不重复回调）。 */
    let lastVisibleFirstRow = -1;
    let lastVisibleRowCount = -1;
    /** 上一次量化提交给 React 的水平滚动位置（NaN = 从未提交）。 */
    let lastCommittedScrollLeft = Number.NaN;
    let lastCommittedPxPerSec = Number.NaN;
    /** 上一次逐帧通知的水平滚动位置（NaN = 从未通知）；用于去重，避免空转。 */
    let lastFrameScrollLeft = Number.NaN;
    /**
     * 上一次逐帧通知的水平缩放（NaN = 从未通知）；同上，用于去重。
     *
     * 【为什么缩放也参与逐帧通知的去重键】共享视口是一对 `{scrollLeft, pxPerSec}`，
     * 参数编辑器消费的是**整对**。只按位置去重时，「缩放变化但位置不变」的那一步
     * 不会触发任何通知——共享视口停留在旧缩放，参数编辑器就停在旧缩放：两个面板
     * 的网格/标尺从此不同缩放。这不是罕见情形：光标位于工程起点附近缩小时，锚点
     * 位置会被钳回 0（与当前位置相同），缩小每一步都恰好落在这个分支上（放大时位置
     * 会右移、因此"放大没事"），用户看到的就是「缩小时参数编辑器没跟着缩小」。
     */
    let lastFramePxPerSec = Number.NaN;

    /**
     * 独立画布图层（波形等）：内核在视口提交后按 order 调用其 paint。
     *
     * 这些图层自带渲染上下文与几何缓存，只需要一个与内核同源的 axis——把它们
     * 并入内核 GL 上下文等于重写其几何与峰值管线，收益与风险都不成比例。
     */
    const viewportLayers: Array<{
        name: string;
        paint: (axis: TimelineAxis) => void;
        order: number;
    }> = [];

    // ── 命中索引（内容变化时重建）───────────────────────────────────
    // 命中必须覆盖**全部** clip，而不是几何窗口内的可见子集——窗口外的 clip
    // 在滚动回来之前仍需能被点击命中。索引按轨道分桶、桶内按 startSec 升序
    // （命中测试用二分定位候选）。
    let hitClipsByTrack = new Map<string, HitTestClip[]>();
    let hitTracks: readonly TrackInfo[] = [];
    let hitClipsRef: readonly ClipInfo[] | null = null;
    let hitTracksRef: readonly TrackInfo[] | null = null;

    /** 重建命中索引（按 clip / 轨道引用变化判定，避免滚动重建时白做）。 */
    function rebuildHitIndex(): void {
        const d = data();
        const map = new Map<string, HitTestClip[]>();
        for (const track of d.tracks) map.set(track.id, []);
        for (const clip of d.clips) {
            const list = map.get(clip.trackId);
            if (list === undefined) continue;
            list.push({
                id: clip.id,
                origin: clip.origin,
                trackId: clip.trackId,
                startSec: clip.startSec,
                lengthSec: clip.lengthSec,
                // 吸附偏移：**`hitTest` 会消费它**（SnapOffset 手柄的命中区左缘
                // 跟随该值），与下方纯透传的业务字段不同，必须随几何一起更新。
                snapOffsetSec: clip.snapOffsetSec,
                // 以下字段 `hitTest` 本身不消费，只做透传：header 控件级命中需要
                // 它们构造 `buildTimelineClipVisualStyle`（与绘制端同一份样式）。
                muted: clip.muted,
                // 视图片段只带**一层**增益：item 层（旋钮拧的那层）。
                gain: clipItemGain(clip),
                playbackRate: clip.playbackRate,
                name: clip.name,
                groupId: clip.groupId,
                isMidiClip: resolveClipContentKind(clip) !== "audio",
                contentKind: resolveClipContentKind(clip),
                // 身份与监听：MIDI chip 的可见性与"有没有小圆点"都读它们。
                previewIdentityKind: resolveMidiPreviewIdentity(clip).kind,
                midiPreviewEnabled: clip.midiPreviewEnabled === true,
                fadeInSec: clip.fadeInSec,
                autoFadeInSec: clip.autoFadeInSec,
                fadeInShape: clip.fadeInShape,
                fadeInDir: clip.fadeInDir,
                fadeOutSec: clip.fadeOutSec,
                autoFadeOutSec: clip.autoFadeOutSec,
                fadeOutShape: clip.fadeOutShape,
                fadeOutDir: clip.fadeOutDir,
                // 宿主淡化轴随几何一起透传：命中块与画布必须用同一个求值器
                // （见 `fadeHitTargets` 的文件头）。
                hostFades: clip.hostFades,
            });
        }
        for (const list of map.values()) list.sort((a, b) => a.startSec - b.startSec);
        hitClipsByTrack = map;
        hitTracks = d.tracks;
        hitClipsRef = d.clips;
        hitTracksRef = d.tracks;
    }

    /** 按需刷新命中索引（引用比较：Redux/Immer 未变更时引用稳定）。 */
    function ensureHitIndex(): void {
        const d = data();
        if (hitClipsRef !== d.clips || hitTracksRef !== d.tracks) rebuildHitIndex();
    }

    /**
     * 读取本帧的播放头位置。
     *
     * 流程：参数里有 `playheadSec` getter 就调用它；取到有限值即采用，否则回退
     * 数据镜像的 `playheadSec`。
     *
     * 【为什么要走 getter 而不是数据镜像】`data().playheadSec` 由面板在
     * **render 期**写入镜像对象，而视觉插值 ref 是在 `useVisualPlayhead` 的
     * effect 里更新的——镜像因此**滞后一次提交**。用滞后值定位播放头会让它
     * 停在上一次的位置（实测：连续两次 seek，镜像恰好差一次）。
     * getter 直连面板的 ref，读到的是当帧真值。
     *
     * 特殊说明：getter 返回非有限值（NaN / Infinity）时也回退镜像——播放头位置会被
     * 直接乘进 `style.transform`，NaN 会让整层失效且不报错。
     * 缺省回退镜像值：宿主在无 getter 的场景（单测 / 未接线）仍要能工作。
     *
     * @returns 当前播放头位置（工程秒）。
     */
    function readPlayheadSec(): number {
        const live = args.playheadSec;
        return resolvePlayheadSec(live !== undefined ? live() : undefined, data().playheadSec);
    }

    /** 时间轴捕获带的逐帧单调闸（每个内核宿主一份）。 */
    const captureBandGate = createCaptureBandFrontierGate();

    /** 捕获带前沿线的物理像素宽（与旧 CaptureRangeLayer 的 HEAD_PHYSICAL_PX 相同）。 */
    const CAPTURE_HEAD_PHYSICAL_PX = 2;

    /**
     * 时间轴捕获带层：逐段带 + 呈现前沿线，与播放头线**同一次帧提交**。
     *
     * 【为什么由内核写】这条层此前是 React 组件 + 自己的 rAF：5 Hz 轮询的 React 重渲染
     * 每 200 ms 把 inline `left` 写回旧快照，与 rAF 写者抢同一个 style；rAF 的 effect
     * 依赖里还有 `lastEndSec` → 每 200 ms 拆建一次循环。现在几何只在 `syncDom` 里写
     * （与播放头线同一份视口、同一个 `visualPlayheadSec`），React 不再碰 left / width。
     *
     * 【坐标】层是**内容坐标**（外层容器整层 translate 跟随滚动）：几何的
     * `scrollLeftPx` 传 0、视口宽取内容宽。与旧 CaptureRangeLayer 的约定一致。
     */
    function syncCaptureRangeLayer(
        container: HTMLElement,
        head: HTMLElement | null,
        capture: CaptureBands | null,
        view: TimelineViewportState,
    ): void {
        const d = data();
        const rowHeight = Math.max(1, d.rowHeight);
        const rowIndex = d.tracks.findIndex(
            (track) => track.id === "capture-track" || track.id.endsWith("-capture-track"),
        );
        const top = Math.max(0, rowIndex) * rowHeight + CLIP_BODY_PADDING_Y;
        const height = Math.max(2, rowHeight - CLIP_BODY_PADDING_Y * 2);
        const gated = gateCaptureBands(captureBandGate, capture);
        syncCaptureBandElements(
            container,
            gated?.bands ?? null,
            {
                pxPerSec: view.pxPerSec,
                scrollLeftPx: 0,
                viewportWidthPx: sync?.captureContentWidth?.() ?? 0,
                dpr: readDpr(),
            },
            {
                attribute: "data-capture-range-band",
                baseStyle:
                    "position:absolute;left:0;background:var(--qt-danger-border);opacity:0.45;pointer-events:none;will-change:transform;",
                top,
                height,
            },
        );
        if (head === null) return;
        if (gated === null) {
            // 没有捕获时整层不可见（旧实现在 capture === null 时整层 return null）。
            if (head.style.display !== "none") head.style.display = "none";
            return;
        }
        if (head.style.display === "none") head.style.display = "";
        // 前沿线 = 呈现前沿（不是内容写头）。与带子右缘同源：两者都来自 frontierSec。
        const hairline = verticalHairlineGeometry(
            gated.frontierSec * view.pxPerSec,
            CAPTURE_HEAD_PHYSICAL_PX,
            readDpr(),
        );
        const left = `${hairline.left}px`;
        if (head.style.left !== left) head.style.left = left;
        const width = `${hairline.width}px`;
        if (head.style.width !== width) head.style.width = width;
        const topPx = `${top}px`;
        if (head.style.top !== topPx) head.style.top = topPx;
        const heightPx = `${height}px`;
        if (head.style.height !== heightPx) head.style.height = heightPx;
    }

    /**
     * 把内核视口同步到外部 DOM。
     *
     * 流程：
     * 1. 标尺内容层：`translateX(-scrollLeft)`（标尺刻度以内容坐标布局，靠平移跟随）；
     * 2. 轨道头滚动容器：写 `scrollTop`（与内核纵向滚动一致，保证左右行对齐）；
     * 3. 播放头竖线（轨道区 + 标尺）：`playheadSec × pxPerSec − scrollLeft`，
     *    即**视口坐标**（元素位于视口容器内，不随内容滚动）。
     *
     * 特殊说明：轨道头写入 `scrollTop` 会触发其 scroll 事件，若外部把该事件无条件
     * 回灌内核就会形成"内核 → DOM → 内核"的循环。两侧都按 0.5px 容差短路
     * （见 `setScrollTop` 与调用方），因此循环在第一次写入后即收敛。
     *
     * @param view 当前视口状态。
     */
    function syncDom(view: TimelineViewportState): void {
        if (sync === undefined) return;
        // 本帧一次性解析（getter 现读，见 `TimelineKernelDomSync` 的说明）。
        const dom = resolveDomSync(sync);
        const ruler = dom.rulerContent;
        if (ruler != null) {
            // 平移量吸附到设备像素（见 `rulerLayerTranslatePx`）：层原点的分数部分
            // 会让层内每一条标尺竖线跨在两个物理像素上被抗锯齿，粗细随小数部分变化。
            // `draw()` 传入的 view 已经过 `snapRenderView`，这里用同一助手显式表达
            // 契约，避免以后有人把实参换成未吸附的值。
            const translateX = -rulerLayerTranslatePx(view.scrollLeft, readDpr());
            if (ruler !== lastRulerTranslateEl || shouldWrite(translateX, lastRulerTranslateX)) {
                lastRulerTranslateEl = ruler;
                lastRulerTranslateX = translateX;
                ruler.style.transform = `translateX(${translateX}px)`;
            }
        }

        const trackList = dom.trackListScroller;
        if (trackList != null) {
            // 竖直缩放在途时**不得**写入（见 `verticalZoomInFlight`）：此刻 DOM 还是
            // 旧行高，写入会被钳制并触发回声反灌。等 `settleVerticalZoom` 补写。
            if (verticalZoomInFlight == null) {
                // 容差 0.5px：与调用方的回灌判定同量级，避免「内核 → DOM → 内核」循环。
                // 元素身份参与去重：轨道头容器被 React 重建后 scrollTop 归零，
                // 即使值没变也必须补写一次。
                if (
                    trackList !== lastTrackListEl ||
                    shouldWrite(view.scrollTop, lastTrackListScrollTop, 0.5)
                ) {
                    trackList.scrollTop = view.scrollTop;
                    // 读回值作回声基准（与 `mirrorTrackListScrollTop` 同一约定）。
                    lastTrackListEl = trackList;
                    lastTrackListScrollTop = trackList.scrollTop;
                }
            }
        }

        // 吸附高亮内容层：整层平移（内容坐标 → 视口坐标）。
        // 与细节层同一策略——层内元素全用内容坐标布局，滚动只写一次 transform。
        // 去重键 = 元素身份 + 字符串（同时含两轴，天然规避 NaN 初值问题）。
        const snapContent = dom.snapHighlightContent;
        if (snapContent != null) {
            layerTransformWriter(
                "snap",
                snapContent,
                `translate(${-view.scrollLeft}px, ${-view.scrollTop}px)`,
                (target, value) => {
                    target.style.transform = value;
                },
            );
        }

        // Capture 实时录制带：与吸附高亮同一机制（内容坐标 + 整层平移）。
        const captureRange = dom.captureRangeContent;
        if (captureRange != null) {
            layerTransformWriter(
                "capture-range",
                captureRange,
                `translate(${-view.scrollLeft}px, ${-view.scrollTop}px)`,
                (target, value) => {
                    target.style.transform = value;
                },
            );
            // 带子与呈现前沿线：与播放头线**同一次帧提交**（见 syncCaptureRangeLayer）。
            syncCaptureRangeLayer(captureRange, dom.captureRangeHead, dom.captureBands, view);
        }

        // copy ghost 内容层：与吸附高亮同一机制（内容坐标 + 整层平移）。
        const ghostContent = dom.ghostContent;
        if (ghostContent != null) {
            layerTransformWriter(
                "ghost",
                ghostContent,
                `translate(${-view.scrollLeft}px, ${-view.scrollTop}px)`,
                (target, value) => {
                    target.style.transform = value;
                },
            );
        }

        // 拖入预览内容层：同上。
        const dropPreviewContent = dom.dropPreviewContent;
        if (dropPreviewContent != null) {
            layerTransformWriter(
                "drop-preview",
                dropPreviewContent,
                `translate(${-view.scrollLeft}px, ${-view.scrollTop}px)`,
                (target, value) => {
                    target.style.transform = value;
                },
            );
        }

        // 新建轨道幽灵行内容层：同上。
        const newTrackDropContent = dom.newTrackDropContent;
        if (newTrackDropContent != null) {
            layerTransformWriter(
                "new-track-drop",
                newTrackDropContent,
                `translate(${-view.scrollLeft}px, ${-view.scrollTop}px)`,
                (target, value) => {
                    target.style.transform = value;
                },
            );
        }

        // 播放头：两条线**同为视口坐标**，且由同一个函数取左缘。
        //
        // 【为什么不再有"内容坐标 / 视口坐标"之分】标尺播放头曾经位于标尺内容层
        // 内部（靠内容层的 `translateX(-scrollLeft)` 跟随滚动），而轨道区播放头在
        // 内核视口容器里。两者坐标空间不同，就必须各算一遍；而内容层带
        // `will-change: transform` 且平移量是小数，合成层以自己的原点栅格化子元素
        // —— 1 物理像素的竖线因此落在半个设备像素上被抗锯齿，表现为"宽度忽粗忽细、
        // 颜色发淡"，与直接按设备像素绘制的画布线看上去不像同一条线。现在标尺线移
        // 到内容层之外（见 `TimeRuler`），两条线共享 `playheadLineLeftPx` 与同一份
        // 设备像素约定，逐设备像素重合。
        const playheadSec = readPlayheadSec();
        // 三个元素（轨道区竖线 / 标尺竖线 / 标尺倒三角）同帧、同左缘、各占一个槽位。
        // 去重交给写入器（键 = 元素身份 + 位置），这里不再自建 `lastX` 变量。
        const playheadLeft = playheadLineLeftPx(
            createTimelineAxis({
                pxPerSec: view.pxPerSec,
                scrollLeftPx: view.scrollLeft,
                viewportWidthPx,
                dpr: readDpr(),
            }),
            playheadSec,
        );
        playheadWriter.writeTranslateX("body", dom.playheadLine, playheadLeft);
        playheadWriter.writeLeft("rulerLine", dom.rulerPlayheadLine, playheadLeft);
        playheadWriter.writeLeft("rulerHead", dom.rulerPlayheadHead, playheadLeft);
    }

    /**
     * 绘制一帧：清屏 → 网格 + clip（一次 draw call）→ 文字。
     *
     * 特殊说明（性能关键）：滚动帧走 `repaint`——实例缓冲已在 GPU 上，只更新
     * `u_viewOrigin` uniform 后重发 draw call，**不上传任何顶点数据**；只有几何
     * 重建后的第一帧才 `render`（上传）。这是"滚动零重绘"的最后一环。
     *
     * 帧耗时经全局帧率探针（`__hfsFrameProfiler`，见 dev/frameProfiler）上报为
     * `kernel-draw` 图层，便于与既有实现同面板对比；探针未启用时只有一次属性查找。
     */
    function draw(): void {
        /*
         * 阶段标签 timeline.render：与参数编辑器侧同一条理由 —— 整帧提交（GL 块面 +
         * Canvas2D 细节层 + 刻度）此前没有阶段名，于是卡在这里时转储只能报出它前面那个
         * **已经结束**的阶段（2026-12-05 07:03 的 114 秒记录正是这个形状）。
         */
        withStage("timeline.render", drawInner);
    }

    function drawInner(): void {
        const profiler = readFrameProfiler();
        const startMs = profiler === undefined ? 0 : performance.now();
        // 【顺序承重】先把 React 镜像的行高同步进内核，**再**取本帧快照。
        // 行高同步会按新行高钳制竖直位置（`scroll.setRowHeight`），因此同步前后是
        // 两个不同的视口；取早了本帧就会出现"几何按新行高、各图层按旧位置"的错配
        // （即用户报告的竖直缩放抽动）。详见 `syncRowHeightFromMirror`。
        syncRowHeightFromMirror();
        // 渲染原点统一吸附到设备像素（见 `snapRenderView`）：GL 原点、各独立图层、
        // 细节层与 DOM 同步全部用**同一个**吸附值，任何两层都不会出现亚像素相位差。
        // `lastDrawnView` 存的也是吸附值——吸附后没变就不重绘（同一设备像素列内的
        // 滚动不产生任何视觉变化，这正是"零重绘"要的效果）。
        //
        // 【为什么判据用未吸附值】几何的记账（`builtScrollLeftPx` / `builtScrollTopPx` /
        // `builtRowHeight`）都取自未吸附的视口真值，余量比较必须同口径——否则每次滚动
        // 都会多出不到 1 设备像素的账差，在余量边界上随机多重建一帧。
        const exactView = scroll.get();
        const view = snapRenderView(exactView);
        const axis = currentRenderAxis();
        const rebuilt = ensureScene(exactView, axis);
        // 诊断（DEV）：本帧的几何是否与视口同源。重建过就不会错配；没重建而内核行高
        // 已变，说明本帧按旧行高绘制（竖直缩放抽动的直接证据）。生产构建整段被裁剪。
        if (import.meta.env.DEV && builtRowHeight !== exactView.rowHeight) {
            staleGeometryFrameCount += 1;
        }
        const viewChanged = lastDrawnView !== view;
        lastDrawnView = view;
        // dpr 参与 GL backing store 与网格吸附，变化时必须重新光栅化（见 lastDrawnDpr）。
        const dpr = readDpr();
        const dprChanged = dpr !== lastDrawnDpr;
        lastDrawnDpr = dpr;

        // GL 只在「视口变化」「几何重建」或「dpr 变化」时提交：播放头移动这类纯
        // DOM 更新不需要重绘 canvas（播放中的每帧成本因此退化为几次样式写入）。
        if (viewChanged || rebuilt || dprChanged) {
            const target = glCanvas!.resize(viewportWidthPx, viewportHeightPx, dpr);
            glCanvas!.clear();
            if (combinedCount > 0) {
                if (sceneUploaded) {
                    sdfBox.repaint(target, view.scrollLeft, view.scrollTop);
                } else {
                    sdfBox.render(
                        combinedInstances,
                        combinedCount,
                        target,
                        view.scrollLeft,
                        view.scrollTop,
                    );
                    sceneUploaded = true;
                }
            }
            // 独立画布图层（波形）：与 GL 同帧提交，避免两层在滚动时分离。
            // 它们内部自行判定重绘 / 复用（波形的平移帧只更新 uniform）。
            for (const layer of viewportLayers) layer.paint(axis);
            // clip header 内容层（视口坐标）：锚点随 scrollLeft 变，因此与视口同帧重画。
            redrawClipHeaderLayer(view);
        }

        updateScrollbars();
        // 细节层与 GL 层同帧平移：两层共用同一个内容坐标窗口，滚动时一起移动。
        positionDetailLayer(view);
        syncDom(view);

        // 水平视口**逐帧**通知：跨面板同步（参数编辑器）必须逐帧，不能挂在
        // 下面那个量化提交上（256px 死区会造成"阶梯感"，见 onScrollLeftFrame）。
        //
        // 去重键 = `{scrollLeft, pxPerSec}` **整对**（判定见 `shouldNotifySharedViewport`）：
        // 共享视口是一对真值，参数编辑器按整对消费。只看位置会漏掉「缩放变了、位置
        // 没变」的步进——缩小时锚点常被钳回原位，参数编辑器因此停在旧缩放。
        if (
            onScrollLeftFrame !== undefined &&
            shouldNotifySharedViewport({
                scrollLeftPx: view.scrollLeft,
                pxPerSec: view.pxPerSec,
                lastScrollLeftPx: lastFrameScrollLeft,
                lastPxPerSec: lastFramePxPerSec,
            })
        ) {
            lastFrameScrollLeft = view.scrollLeft;
            lastFramePxPerSec = view.pxPerSec;
            onScrollLeftFrame(view.scrollLeft);
        }

        // 水平滚动量化提交：标尺的**刻度范围**由 React 按 scrollLeft 计算，
        // 只写内容层 transform 会让刻度停留在初始视口（滚动后刻度消失）。
        //
        // 【缩放变化也要提交】刻度窗口是 React 侧 `(pxPerSec, scrollLeft)` 的函数，
        // 而屏幕位置由内核视口决定。若只提交位置，"内核已换缩放、React 还不知道"
        // 的路径就会让窗口按新缩放换算旧像素位置（锚点对应的时间错位，标尺某段失去
        // 刻度与文本）。把 pxPerSec 纳入同一判据后，任何改缩放的路径都会在同一帧把
        // **成对**的视口交给 React —— 不变量由内核保证，不依赖各调用方自觉。
        // 相对容差：pxPerSec 是比例量（与 scrollKernel 的 zoomEquals 同一口径）。
        if (onScrollLeftCommit !== undefined) {
            if (
                shouldCommitViewport(
                    { scrollLeftPx: view.scrollLeft, pxPerSec: view.pxPerSec },
                    { scrollLeftPx: lastCommittedScrollLeft, pxPerSec: lastCommittedPxPerSec },
                    SCROLL_COMMIT_STEP_PX,
                )
            ) {
                lastCommittedScrollLeft = view.scrollLeft;
                lastCommittedPxPerSec = view.pxPerSec;
                onScrollLeftCommit(view.scrollLeft, view.pxPerSec);
            }
        }

        const playheadSec = readPlayheadSec();
        const playheadMoved = shouldRepaintForPlayhead(playheadSec, lastDrawnPlayheadSec);
        lastDrawnPlayheadSec = playheadSec;
        // 播放中播放头逐帧移动：继续自驱动；停止后位置不再变化，循环自然收敛。
        // 判定必须是「有意义的位移」而不是严格不等：位置来自 performance.now() 外推，
        // 浮点抖动会让严格不等在空闲时也判定为"变了"，把零成本空闲变成持续刷帧。
        if (playheadMoved) loop.invalidate();

        if (profiler !== undefined) {
            const elapsedMs = performance.now() - startMs;
            // 内核只有一层绘制，图层耗时即整次提交耗时。
            profiler.recordLayer("kernel-draw", elapsedMs);
            profiler.recordCommit(elapsedMs);
        }
    }

    const loop = createRenderLoop({ draw });
    loop.start();
    // ── 上下文恢复：重建 GL program ─────────────────────────────────
    //
    // 【为什么只 invalidateFull 不够】`webglcontextrestored` 之后规范规定
    // context 等同新建 —— program / VAO / buffer 全部失效，本宿主此前没有注册
    // 恢复回调，连"重绘"都不会发生（画布从此空白，直到卸载重挂）。与
    // WaveformSurface / pianoRoll host 的正确姿势一致：恢复 = dispose 旧
    // program + 重建 + 复位上传标记 + 调度一帧。时间轴宿主只有一层 SDF 块面，
    // 几何数据（`combinedInstances`）在宿主侧持有，重建 program 后走 render
    // 全量重传即可，无需重建场景。
    glCanvas.onRestored(() => {
        sdfBox.dispose();
        sdfBox = createSdfBoxProgram(gl);
        // 旧缓冲随上下文失效：复位上传标记，下一帧走 render 而不是 repaint
        // （repaint 只更新 uniform，画出的仍是空缓冲）。
        sceneUploaded = false;
        // 浏览器不会替我们重新调度一帧。
        loop.invalidate();
    });
    /**
     * 把轨道头容器的滚动位置**立即**镜像到内核当前位置。
     *
     * 【为什么不能只在绘制阶段镜像——"纵向缩放像在纵向滚动"的第二半根因】
     * 绘制阶段的 `syncDom` 也会写 `trackList.scrollTop`，但它只在 rAF 绘制里执行。
     * 而滚轮/键盘/拖动等输入是**同步**写滚动内核的；输入后内核只经订阅把绘制
     * `invalidate`（排到下一帧），于是从"内核已改"到"轨道头跟上"之间隔着整整一帧。
     * 实测（指针 x=1000，连续三次 ctrl+滚轮放大）：
     *   kST=3.8 而 domST=0    → 画布行顶 108.2 vs 轨道头行顶 112（错位 3.8px）
     *   kST=8.07 而 domST=4   → 103.93 vs 108（错位 4.07px）
     *   kST=12.82 而 domST=8  → 99.18 vs 104（错位 4.82px）
     * 每步缩放都错位一次，用户看到的就是"缩放时纵向滚动了一下"。
     *
     * 因此把镜像提前到**订阅回调**里：它与内核提交同一次同步调用栈，写入立即生效，
     * 画布与轨道头在同一次合成里取到同一位置。绘制阶段的 `syncDom` 保留——它还要
     * 处理横向平移、吸附层与 ghost 层，且其 `shouldWrite` 去重会让这里已写过的值
     * 不再重复写。
     *
     * 特殊说明：容差与 `syncDom` 一致（0.5px），避免"内核 → DOM → 内核"回声循环
     * （见 `timeline/scrollEcho` 与 `getMirroredTrackListScrollTop`）。
     */
    function mirrorTrackListScrollTop(): void {
        // 竖直缩放在途：此刻轨道头 DOM 还是旧行高，写入会被钳制（见
        // `verticalZoomInFlight`）。跳过，等行高落地后由 `settleVerticalZoom` 补写。
        if (verticalZoomInFlight != null) return;
        const trackList = sync?.trackListScroller?.() ?? null;
        if (trackList == null) return;
        const view = scroll.get();
        if (
            trackList !== lastTrackListEl ||
            shouldWrite(view.scrollTop, lastTrackListScrollTop, 0.5)
        ) {
            trackList.scrollTop = view.scrollTop;
            // 记录**读回值**而非请求值：浏览器可能在内容高未及时更新时钳制写入
            // （轨道头 DOM 的内容高由 React 行渲染决定，未必与内核上限逐像素相等）。
            // 以读回值为回声基准，这次钳制就不会被误判成用户输入而把内核拽回 ——
            // 这是"防拽回"的最后一道防线（见 `timeline/scrollEcho`）。
            // 元素身份同样参与去重：容器被重建后 scrollTop 归零，值没变也要补写。
            lastTrackListEl = trackList;
            lastTrackListScrollTop = trackList.scrollTop;
        }
    }

    /**
     * 结算在途的竖直缩放：React 行高落地（或兜底超时）后补写一次轨道头位置。
     *
     * 由 `ensureScene` 在检测到 React 行高变化时调用（每帧一处，且行高一变就立即结算）。
     * 见 `verticalZoomInFlight` 的完整机制说明。
     */
    function settleVerticalZoom(): void {
        const flight = verticalZoomInFlight;
        if (flight == null) return;
        if (
            !shouldSettleVerticalZoom({
                flight,
                landedRowHeight: data().rowHeight,
                nowMs: performance.now(),
                timeoutMs: VERTICAL_ZOOM_SETTLE_TIMEOUT_MS,
            })
        ) {
            return;
        }
        // 先清标志再补写：`mirrorTrackListScrollTop` 依赖它为 null 才会真正写入。
        verticalZoomInFlight = null;
        mirrorTrackListScrollTop();
    }

    const unsubscribeScroll = scroll.subscribe(() => {
        mirrorTrackListScrollTop();
        // 【视口一变就重放拖拽预览】手势的落点是从"视口 + 指针屏幕位置"算出来的；
        // 视口在拖拽期间被改变（滚轮滚动/缩放、键盘滚动、跨面板同步）而指针没动时，
        // 若不重放，被拖对象会停在旧内容坐标上 —— 表现为"对象与光标脱开"，直到用户
        // 再动一下鼠标才归位。放在视口订阅里（而不是各个滚轮分支里）是为了覆盖
        // **所有**改变视口的路径，包括缩放落地这种异步回来的。
        replayGesturePreviewAtLastPointer();
        loop.invalidate();
    });

    // ── 输入：wheel（滚动 / 缩放，规则与旧实现同源）──────────────────
    /**
     * 滚轮**缩放**方向的累积状态（跨事件，长生命周期）。
     *
     * 【为什么必须是宿主级状态】方向判定带死区，需要跨事件累积；而 `onWheel`
     * 是逐事件回调，局部变量无法承载它。放在这里（而非模块级单例）是为了让
     * 多个内核实例互不污染。
     *
     * 特殊说明：**只有缩放路径读它**——滚动路径不受死区影响（滚动本身不需要
     * 方向判定，逐事件累加即可），否则会让滚动手感变钝。
     */
    const wheelZoomAccumulator: WheelZoomAccumulator = createWheelZoomAccumulator();

    /**
     * 判断指针是否悬停在自绘滚动条上。
     *
     * 规则：竖直条占右侧 `SCROLLBAR_SIZE_PX` 宽，水平条占底部同样高；右下角
     * 交叠处归竖直（与既有 `nativeScrollbarZoneAt` 的判定顺序一致）。
     *
     * 特殊说明：**该轴必须真的可以滚动**才认作悬停区。旧实现的
     * `nativeScrollbarZoneAt` 判的是「原生滚动条是否占位」（`offsetWidth − clientWidth > 0`）
     * ——不可滚动时压根没有滚动条，那块区域也就不该抢滚轮。内核原先无条件按右侧 /
     * 底部 8px 判定，于是内容装得下时右边缘的滚轮会变成"什么也不做"（被吞掉），
     * 而那里本该是正常的平移 / 缩放。
     *
     * @param clientX 指针视口坐标 X。
     * @param clientY 指针视口坐标 Y。
     * @param rect 宿主容器的视口矩形。
     * @returns 命中的滚动条轴；未命中为 null。
     */
    function scrollbarZoneAt(
        clientX: number,
        clientY: number,
        rect: DOMRect,
    ): ScrollbarZone | null {
        if (
            clientX < rect.left ||
            clientX > rect.right ||
            clientY < rect.top ||
            clientY > rect.bottom
        ) {
            return null;
        }
        if (clientX > rect.right - SCROLLBAR_SIZE_PX && scroll.maxScrollTop() > 0) {
            return "vertical";
        }
        if (clientY > rect.bottom - SCROLLBAR_SIZE_PX && scroll.maxScrollLeft() > 0) {
            return "horizontal";
        }
        return null;
    }

    /**
     * 解析并执行滚轮手势。
     *
     * 流程（与 `TimelineScrollArea` 的旧实现逐条对齐）：
     * 1. 悬停滚动条 → 滚轮只归属该轴（无修饰键 = 该轴滚动，`scrollbarZoom` = 该轴缩放），
     *    优先于一切全局绑定；
     * 2. 否则按 keybinding 判定四类请求（none-binding 在**无修饰键**时命中）；
     * 3. `getTimelineWheelAction` 把请求 + delta 主轴映射为具体动作；
     * 4. 滚动类动作直接改视口；缩放类动作走 `resolveHorizontalWheelZoom`
     *    （含播放头锚点与上下限）或行高缩放（锚点 = 指针下的行位置不变）。
     *
     * @param event 原生 wheel 事件。
     * @returns 无返回值。
     */
    function onWheel(event: WheelEvent): void {
        const rect = container.getBoundingClientRect();
        const d = data();
        const kb = d.keybindings;
        const noModifierPressed =
            !event.ctrlKey && !event.metaKey && !event.altKey && !event.shiftKey;
        const isWheelBindingRequested = (binding: Keybinding | null): boolean => {
            // 未提供绑定的动作 = 未请求；none-binding 表示"无修饰键滚轮"。
            if (binding == null) return false;
            if (isNoneBinding(binding)) return noModifierPressed;
            return isModifierActive(binding, event);
        };

        const scrollbarZone = scrollbarZoneAt(event.clientX, event.clientY, rect);
        const scrollbarZoomRequested =
            scrollbarZone != null &&
            kb.scrollbarZoom != null &&
            !isNoneBinding(kb.scrollbarZoom) &&
            isModifierActive(kb.scrollbarZoom, event);

        const horizontalScrollRequested =
            scrollbarZone === "horizontal" && !scrollbarZoomRequested
                ? true
                : scrollbarZone == null && isWheelBindingRequested(kb.scrollHorizontal);
        const verticalScrollRequested =
            scrollbarZone === "vertical" && !scrollbarZoomRequested
                ? true
                : scrollbarZone == null && isWheelBindingRequested(kb.scrollVertical);
        const horizontalZoomRequested =
            scrollbarZone == null
                ? isWheelBindingRequested(kb.horizontalZoom)
                : scrollbarZone === "horizontal" && scrollbarZoomRequested;
        const verticalZoomRequested =
            scrollbarZone == null
                ? isWheelBindingRequested(kb.verticalZoom)
                : scrollbarZone === "vertical" && scrollbarZoomRequested;

        const action = getTimelineWheelAction({
            deltaX: event.deltaX,
            deltaY: event.deltaY,
            horizontalScrollRequested,
            verticalScrollRequested,
            verticalZoomRequested,
            horizontalZoomRequested,
        });

        const ctx = { lineHeightPx: WHEEL_LINE_HEIGHT_PX, pageHeightPx: Math.max(1, rect.height) };
        const deltaY = normalizeWheelDelta(event.deltaY, event.deltaMode, ctx);
        const deltaX = normalizeWheelDelta(event.deltaX, event.deltaMode, ctx);
        const view = scroll.get();

        if (action === "free-scroll") {
            event.preventDefault();
            scroll.setScrollLeft(view.scrollLeft + deltaX);
            scroll.setScrollTop(view.scrollTop + deltaY);
            return;
        }

        if (action === "horizontal-scroll") {
            event.preventDefault();
            // 触摸板横向双指用 deltaX；鼠标滚轮只有 deltaY，回退到它。
            const horizontalDelta = Math.abs(event.deltaX) > 0.5 ? deltaX : deltaY;
            scroll.setScrollLeft(view.scrollLeft + horizontalDelta);
            return;
        }

        if (action === "vertical-scroll") {
            event.preventDefault();
            scroll.setScrollTop(view.scrollTop + deltaY);
            return;
        }

        if (action === "native") {
            // 内核没有原生滚动容器，"native" 等价于双轴自由滚动。
            event.preventDefault();
            scroll.setScrollLeft(view.scrollLeft + deltaX);
            scroll.setScrollTop(view.scrollTop + deltaY);
            return;
        }

        event.preventDefault();
        // 缩放方向：**不能**用 `deltaY < 0 ? 1.1 : 0.9`。该写法把 `deltaY = 0`
        // （纯横向手势 / 纵向噪声归零）判成缩小，且对 precision touchpad 的
        // 变号小幅增量逐事件翻转方向 —— 两者都表现为"ctrl+滚轮剧烈抖动"（Windows
        // 实测行高在同一位置 88 → 80 → 88 → 80 往复）。改走带死区的累积判定：
        // 小幅对称噪声完全不触发，真实滚轮一格恰好一步。
        const zoomStep = resolveWheelZoomStep({
            accumulator: wheelZoomAccumulator,
            // 用**归一化后**的增量：deltaMode=1/2 的浏览器（Firefox）原始值量纲不同，
            // 直接与死区比较会让同一物理手势在不同浏览器下触发次数不同。
            deltaX,
            deltaY,
        });
        wheelZoomAccumulator.pending = zoomStep.accumulator.pending;
        if (zoomStep.direction === 0) return;
        const factor = zoomStep.direction < 0 ? WHEEL_ZOOM_IN_FACTOR : WHEEL_ZOOM_OUT_FACTOR;

        if (action === "vertical-zoom") {
            const pointerY = clampNumber(event.clientY - rect.top, 0, Math.max(1, rect.height));
            // 解析成一条**请求**（目标行高 + 锚点不变式），纯计算见 `verticalZoomRequest`。
            //
            // 【为什么不在内核侧立即生效——这是"竖直缩放抽动"的架构根因】
            // 行高的真值源在 React（左侧轨道头、波形行几何、标尺派生量都按它布局）。
            // 内核先行改行高时，镜像要等下一次提交才落地，于是必然存在一帧"内核已是
            // 新行高、而 React 侧还是旧行高"的窗口；更糟的是几何的脏判据若与几何的
            // 构建来源不同源，那一帧还会**按旧行高绘制**（见 `sceneRebuildPolicy`）。
            // 水平缩放早就按同一理由改成请求式（见 `applyHorizontalWheelZoom`：标尺是
            // DOM、用 React 的 pxPerSec 布局，不同帧切缩放就会抽动），轨道头路径同理
            // （`TrackList` 的 `pendingVerticalZoomRef` + 行高落地后的 layout effect）。
            // 这里收编到同一条契约：**内核只提出请求，React 落地，落地的那次提交里
            // 由 `applyPendingVerticalZoom` 原子应用行高与锚点位置**。
            const request = resolveVerticalZoomStep({
                factor,
                kernelRowHeight: Math.max(1, view.rowHeight),
                scrollTop: view.scrollTop,
                pointerY,
                // 累积基准：未落地的请求优先（连续滚轮不丢中间步进，同 `pendingZoom`）。
                baseRowHeight: pendingVerticalZoom?.rowHeight ?? Math.max(1, view.rowHeight),
                minRowHeight: MIN_ROW_HEIGHT,
                maxRowHeight: MAX_ROW_HEIGHT,
            });
            if (request === null) return;

            if (onRowHeightChange !== undefined) {
                pendingVerticalZoom = request;
                // 只把**行高**交给 React；位置等行高落地时按不变式反算（见上）。
                onRowHeightChange(request.rowHeight);
                return;
            }

            // 兜底：没有 React 落地通道（老调用方 / 未接线宿主）。退回"内核立即生效
            // + 在途窗口"，与 `applyHorizontalWheelZoom` 的兜底分支同一形状，功能不缺失。
            verticalZoomInFlight = createVerticalZoomFlight(request.rowHeight, performance.now());
            scroll.setRowHeightAndScrollTop(
                request.rowHeight,
                resolveVerticalZoomScrollTop(request, request.rowHeight),
            );
            return;
        }

        applyHorizontalWheelZoom(factor, event.clientX - rect.left);
    }

    /**
     * 按滚轮因子做**水平缩放**（锚点、上下限、`pendingZoom` 累计基准都在这里）。
     *
     * 【为什么单独成函数】除了画布滚轮，**标尺**上的滚轮也要走同一条路径（标尺是
     * 内核容器之外的 DOM 条，见 `TimeRuler.onRulerWheel`）。把它抽出来，面板只调用
     * 一个入口，缩放口径不会分叉。
     *
     * @param factor 缩放因子（>1 放大、<1 缩小）。
     * @param anchorScreenX 锚点相对容器左缘的视口 x（标尺与容器同一水平坐标系）。
     */
    function applyHorizontalWheelZoom(factor: number, anchorScreenX: number): void {
        const d = data();
        const totalSec = Math.max(0, d.projectSec);
        // 累计基准：如果有尚未被 React 落地的缩放请求，就从**它**继续算下一步
        // （否则连续滚轮每一步都从内核的旧缩放重算，中间步进会被丢掉）。
        if (pendingZoom !== null && Math.abs(scroll.get().pxPerSec - pendingZoom.pxPerSec) < 1e-9) {
            // React 已把上一次请求落地 → 待定基准完成使命。
            pendingZoom = null;
        }
        const base = scroll.get();
        const zoomBase = pendingZoom ?? { pxPerSec: base.pxPerSec, scrollLeft: base.scrollLeft };
        const zoom = resolveHorizontalWheelZoom({
            factor,
            basePxPerSec: zoomBase.pxPerSec,
            baseScrollLeft: zoomBase.scrollLeft,
            totalSec,
            viewportWidth: viewportWidthPx,
            playheadZoomEnabled: d.playheadZoomEnabled,
            // 与 syncDom / draw 同一实时读取口径：镜像会滞后一次提交，用它当
            // 缩放锚点会让"以播放头为锚"的缩放在播放时锚在旧位置上。
            playheadSec: readPlayheadSec(),
            anchorScreenX,
        });
        if (zoom === null) return;
        // 缩放**不在内核侧立即生效**：标尺是 DOM、由 React 用 `pxPerSec` 布局，而
        // 轨道区归内核；两者若不同帧切缩放，缩放过程中就会整整差一个滚轮步
        // （约 10% 缩放，视口宽 1000px 时末端差上百像素）——即用户报告的
        // 「标尺抽动 / 网格与标尺没对齐」。
        //
        // 旧实现天然一致（缩放只有 React state 一个真值源，画布也在 React 提交后
        // 才画）。这里照旧：把**目标**交给 React，由它在同一次提交的 layout effect 里
        // 应用到内核——于是 DOM 重排与内核缩放落在同一帧的绘制里，任何一层都不会
        // 领先或落后另一层。
        //
        // 累计基准取 `pendingZoom`：React 落地之前连续滚轮时，若仍以内核（旧缩放）为
        // 基准，每一步都会从同一个起点重算而丢掉中间步进。
        const target = { pxPerSec: zoom.nextPxPerSec, scrollLeft: zoom.nextScrollLeft };
        pendingZoom = target;
        if (onZoomRequest === undefined) {
            // 没有 React 落地通道（老调用方）：退回内核立即生效，功能不缺失。
            const appliedPxPerSec = scroll.setZoom(target.pxPerSec, anchorScreenX);
            scroll.setScrollLeft(target.scrollLeft);
            onZoomChange?.(appliedPxPerSec);
            return;
        }
        onZoomRequest(target);
    }
    container.addEventListener("wheel", onWheel, { passive: false });

    // ── 输入：中键平移 ───────────────────────────────────────────────
    // 与旧实现一致：仅鼠标中键（pointerType === "mouse"）、按下期间抓取指针，
    // 位移按 1:1 反向映射到滚动位置（抓取内容而不是"推视口"的手感）。
    let middlePanDispose: (() => void) | null = null;

    // ── 输入：左键手势（选中 / seek）─────────────────────────────────
    /**
     * 手势状态（同一时刻只有一个）。
     *
     * - `pending-select`：按下时命中 clip，等待「抬起（选中）」或「超过位移阈值
     *   （拖拽）」二选一——用阈值区分点击与拖拽是 DAW 的通用手感，避免手抖把
     *   一次点击判成拖拽。
     * - `seek`：按下时命中空白，立即 seek 并在拖拽中持续 seek。
     */
    type Gesture =
        | { kind: "none" }
        | {
              kind: "pending-select";
              startClientX: number;
              startClientY: number;
              clipId: string;
              /** 单击的前景选中目标；拖拽仍使用 clipId 与原命中分区。 */
              overlapClickClipId?: string;
              /** 命中分区：决定超过阈值后升级为拖拽（body/header）还是 trim（边缘）。 */
              region: ClipHitRegion;
              /** 按下时的内容坐标（用于换算拖拽位移）。 */
              startPointerSec: number;
              /**
               * 按下时的水平缩放。
               *
               * 【为什么必须快照】抓取偏移（"按下时指针 − 对象锚点"）要按**屏幕像素**
               * 恒定，而它只有在**按下时**的缩放下才是一个有意义的像素量；之后每次
               * 折算都用当前缩放（见 `anchoredDeltaSec`）。缺了它就只能退回"抓取偏移
               * 按时间恒定"，缩放中拖拽会让对象与光标越离越远。
               */
              startPxPerSec: number;
              startContentY: number;
              /** 按下时 clip 的几何（换算 delta 与跨轨的基准）。 */
              originStartSec: number;
              originTrackId: string;
              lengthSec: number;
              /** 按下时的淡变长度（按 region 取对应侧；非淡变角为 0）。 */
              originFadeSec: number;
              /** 按下时的吸附偏移（秒；非 snap 手柄为 0）。 */
              originSnapOffsetSec: number;
              /**
               * 交叉点抓手的前一个 clip id。
               *
               * 仅 `region === "crossfade-grip"` 时有值：命中结果只给出后一个
               * clip（重叠区里二分的自然结果），而抓手需要同时操作两侧。
               */
              partnerClipId?: string;
              /**
               * 按下时循环修饰键是否按住（仅淡变控件与交叉点抓手会置位）。
               *
               * 收尾时若仍未升级（= 未超过拖拽阈值）→ 视为「循环点击」而不是选中，
               * 与旧实现的「延后判定用户意图」一致：拖动 = 改长度，未拖动 = 循环。
               */
              cycleHeld?: boolean;
              /**
               * 按下时命中的 inactive take lane（多 Take 平铺）。
               *
               * 与旧实现同源：命中只在「无修饰键、无拖动的单击」下生效——拖拽仍走
               * 正常移动流程（`onDragPreview`），编辑修饰键（Alt / Shift / Ctrl）
               * 优先。收尾时若仍未超过阈值 → 切换该 clip 的活跃 Take。
               */
              inactiveTakeId: string | null;
              /** 按下时指针的工程时间（切换 Take 时把播放光标带到这里）。 */
              pressSec: number;
              /**
               * 按下时解析好的选择修饰键。
               *
               * **必须在按下时快照**：收尾（pointerup）时事件已不带修饰键状态。
               * 解析走与旧实现共用的 `resolveClipSelectionModifiers`（含互斥与
               * Alt 旁路规则），不在这里重写一套。
               */
              selectionMods: ReturnType<typeof resolveClipSelectionModifiers>;
              /**
               * 本次命中的分区是否由**重叠区解析**改写而来。
               *
               * 旧实现在重叠区里用的是另一套（更大的）拖拽阈值——见
               * `OVERLAP_DRAG_THRESHOLD_PX` 的说明。分区名本身不足以区分
               * （重叠区里的边缘 / 淡变会映射成与普通情形相同的 region），
               * 因此必须显式带一个来源标记。
               */
              fromOverlapRegion?: boolean;
              /**
               * 按下时命中的 **header 消费型控件**（静音 / 锁链 / 共振峰）。
               *
               * 旧实现这三个是 `<button onClick>` 且 `onPointerDown` 里
               * `stopPropagation`：按下即**吃掉**事件（不选中、不进入拖拽），动作在
               * **松开**时才触发（按下后移出按钮即取消）。内核原先在 pointerdown 直接
               * 派发，于是"按一下静音键再拖走"也会切换静音，且双击静音会落到参数
               * 编辑器选区。这里改成延后到松开、并复用同一套阈值/收尾。
               */
              headerControl: "mute" | "chain" | "formant" | "identity" | null;
          }
        | {
              kind: "clip-fade";
              clipId: string;
              side: FadeSide;
              startPointerSec: number;
              originFadeSec: number;
              lengthSec: number;
              lastDeltaSec: number;
              lastFadeSec: number;
              /**
               * 上一次预览的指针 Y（视口坐标）。
               *
               * 【为什么必须参与去重】按住 `modifier.fadeCurvatureDrag`（默认 Alt）时
               * 曲率由**指针 Y** 决定、X 完全不参与；只按 X 去重会让纵向拖动**只在 X
               * 恰好变化的那几帧**才派发预览，手感就是"一顿一顿"（与
               * `crossfade-grip` 的同款修复一致）。
               */
              lastClientY: number;
          }
        | {
              kind: "crossfade-grip";
              /** 前一个 clip：右缘随拖拽移动。 */
              earlierClipId: string;
              /** 后一个 clip：左缘随拖拽移动。 */
              laterClipId: string;
              startPointerSec: number;
              /** 上一次预览的位移（去重：相同位移不重复派发）。 */
              lastDeltaSec: number;
              /**
               * 上一次预览的指针 Y（视口坐标）。
               *
               * 【为什么必须参与去重】按住 `modifier.fadeCurvatureDrag`（默认 Alt）时
               * 曲率由**指针 Y** 决定、X 完全不参与；只按 X 去重会让纵向拖动**只在 X
               * 恰好变化的那几帧**才派发预览，手感就是"一顿一顿"。
               */
              lastClientY: number;
          }
        | {
              kind: "snap-offset-drag";
              clipId: string;
              startPointerSec: number;
              /**
               * 按下时的指针视口 x（CSS px）。
               *
               * 起手阈值按**水平**位移判定（旧实现 `useSnapOffsetDrag` 判
               * `|ΔclientX| >= 2`）：手柄只沿时间轴移动，纯纵向抖动不应被当成拖拽
               * 而去写后端、留撤销步。
               */
              startClientX: number;
              /** 按下时的吸附偏移（秒）。 */
              originOffsetSec: number;
              /** clip 长度（面板用它钳制；内核只给几何）。 */
              lengthSec: number;
              /**
               * 最近一次派发的**未吸附**偏移（去重）。
               *
               * 初值 `NaN`：收尾时据此判断是否发生过真实位移——零位移单击
               * 不应写后端（与旧实现 `checkpointed` 标志同一语义）。
               */
              lastOffsetSec: number;
          }
        | {
              kind: "box-select";
              startClientX: number;
              startClientY: number;
              startPointerSec: number;
              startContentY: number;
              additive: boolean;
              /** 是否已超过阈值（未超过时不显示框，避免右键单击闪一下）。 */
              active: boolean;
              /** 最近一次命中的 clip 集合（去重：同集合不重复回调）。 */
              lastClipIds: readonly string[];
              /** 临时框选模式：每次手势从 normal 开始，结束即丢弃。 */
              mode: MarqueeMode;
              /**
               * 按下时是否按住了 `modifier.clipRangeToParamSelection`（默认 Alt）。
               *
               * 按住时这条右键手势**不再是 clip 多选框选**：松开（未拖动）= 把该
               * 块范围并入 / 挖掉参数编辑器选区（取代旧的双击手势，见
               * `clipParamSelectionMode` 的说明）；拖动 = 被框选的 clip 全部**并入**
               * 参数选区（`onBoxSelectToParamSelection`）。按下时冻结（快照），
               * 拖拽中途松开修饰键不改变本次手势的语义。
               */
              toParamSelection: boolean;
          }
        | {
              kind: "clip-trim";
              clipId: string;
              edge: TrimEdge;
              startPointerSec: number;
              /** 见 `pending-select.startPxPerSec`。 */
              startPxPerSec: number;
              originStartSec: number;
              originLengthSec: number;
              /** 最近一次派发的实际变化量（去重）。 */
              lastDeltaSec: number;
              /** 最近一次派发的新几何（收尾时直接提交，避免重算）。 */
              lastStartSec: number;
              lastLengthSec: number;
          }
        | {
              kind: "clip-drag";
              clipId: string;
              startPointerSec: number;
              /** 见 `pending-select.startPxPerSec`。 */
              startPxPerSec: number;
              startContentY: number;
              startClientX: number;
              originStartSec: number;
              originTrackId: string;
              lengthSec: number;
              /** 最近一次派发的预览值（去重：同值不重复回调，避免空重建）。 */
              lastDeltaSec: number;
              /**
               * 最近一次派发的**未钳制**位移（见 `onDragPreview.rawDeltaSec`）。
               *
               * 【为什么去重必须同时看它】Slip 消费的是未钳制位移：clip 在
               * `startSec = 0` 时向左拖，`deltaSec` 恒为 0 而 `rawDeltaSec` 持续变化。
               * 只看 `deltaSec` 会把整段手势的预览全部去重掉 —— 现场表现就是
               * "向左 slip 完全拖不动"。
               */
              lastRawDeltaSec: number;
              lastTargetTrackId: string;
          }
        | {
              kind: "gain-drag";
              clipId: string;
              startClientX: number;
              startClientY: number;
              /** 最近一次派发的竖直位移（CSS px，向下为正）。 */
              lastDeltaY: number;
              /**
               * 是否已越过起手阈值。
               *
               * 旧实现的音量旋钮有 3px 起手阈值：阈值内的按下/抬起是**单击**，
               * 不产生任何编辑（只有拖动才改增益）。收尾据此决定是否提交。
               */
              started: boolean;
          }
        | {
              kind: "seek";
              startClientX: number;
              startClientY: number;
              /**
               * 是否已越过拖拽阈值（纯左键点击不是拖拽，不启动边缘自动滚屏）。
               *
               * 按下空白即进入 seek 以保留既有「按下即跳转」语义，但只有指针真实移动
               * 超过阈值、开始拖动播放光标后才允许水平边缘滚屏；否则在边缘单击也会
               * 把视口滚走。
               */
              dragging: boolean;
          };
    let gesture: Gesture = { kind: "none" };

    /** 点击 / 拖拽的位移阈值（CSS px）。 */
    const DRAG_THRESHOLD_PX = 4;
    /**
     * 重叠区内控件的拖拽阈值（CSS px）。
     *
     * 旧实现在重叠区里用的是**更大**的阈值：`OverlapEditLayer` 判 `dx²+dy² < 81`
     * （9px），而 `ClipItem` / `ClipEdgeHandles` / `FadeHitLayer` 都是 `9`（3px）。
     * 重叠区里控件彼此挤得很近，阈值太小会把"想点一下"误判成"拖动边缘/淡变"。
     */
    const OVERLAP_DRAG_THRESHOLD_PX = 9;

    // ── 拖拽边缘自动滚屏 ─────────────────────────────────────────────
    /**
     * 自动滚屏的持续帧循环句柄。
     *
     * 【为什么需要独立的 rAF，而不是挂在渲染循环上】渲染循环是**脏标记驱动**的
     * （见 `renderKernel/renderLoop` 约束 1）：没有内容变更就不调度帧。而自动滚屏
     * 恰恰要求"指针停在边缘不动时也持续推进视口"——指针不动 ⇒ 没有 pointermove
     * ⇒ 没有任何标脏 ⇒ 渲染循环空闲。因此这里必须自己保持一个持续帧循环，
     * 由"指针是否处于边缘带内"决定是否继续。
     *
     * 特殊说明：循环只在**拖拽手势期间**存在，手势结束立即取消（`stopDragAutoScroll`），
     * 因此不会在空闲时占用 CPU。
     */
    let dragAutoScrollFrame: number | null = null;
    /** 上一帧的时间戳（`performance.now()`），用于把速度换算为本帧步长。 */
    let dragAutoScrollLastTs = 0;
    /**
     * 最近一次指针事件（自动滚屏后用**同一个事件**重放预览）。
     *
     * 【为什么存整个事件而不是只存 clientX】各 `apply*Preview` 还会读修饰键
     * （`dragModifiersOf`：Ctrl/Shift/Alt/⌘ 决定 copy / slip / 免吸附等语义）。
     * 只存坐标会让重放丢掉修饰键，表现为"滚屏那一刻修饰键忽然失效"。
     */
    let dragAutoScrollEvent: PointerEvent | null = null;

    /**
     * 停止拖拽边缘自动滚屏（幂等）。
     *
     * 手势结束 / 取消 / 卸载都必须调用：不停会让视口在手势结束后继续滑动。
     */
    function stopDragAutoScroll(): void {
        if (dragAutoScrollFrame !== null) {
            cancelAnimationFrame(dragAutoScrollFrame);
            dragAutoScrollFrame = null;
        }
        dragAutoScrollLastTs = 0;
        dragAutoScrollEvent = null;
    }

    /**
     * 用最近一次指针事件重放一次手势预览。
     *
     * 【为什么需要】各预览器都是从「视口 + 指针相对视口的偏移」算出落点的。
     * 视口改变（自动滚屏、滚轮滚动/缩放、键盘滚动、跨面板同步）而指针没动时，
     * 不复算就会让被拖对象停在旧内容坐标上 —— 表现为「视口动了、对象没跟上」的脱节。
     * 复用最近一次指针事件即得到"指针在屏幕上没动、但视口变了"的正确语义。
     */
    function replayGesturePreviewAtLastPointer(): void {
        const event = dragAutoScrollEvent;
        if (event === null) return;
        dispatchMovePreview(event);
    }

    /**
     * 按当前手势种类派发一次逐帧预览（穷尽性表驱动，见 `resolveMoveDispatch`）。
     *
     * @param event 指针事件（或自动滚屏时重放的最近事件）。
     */
    function dispatchMovePreview(event: PointerEvent): void {
        switch (resolveMoveDispatch(gesture.kind)) {
            case "seek":
                // 拖拽中间帧：阶段交给面板裁决（播放中不写播放头）。
                interactions?.onSeek?.(secAt(event.clientX), "move");
                return;
            case "box-select":
                applyBoxSelect(event);
                return;
            case "drag":
                applyDragPreview(event);
                return;
            case "trim":
                applyTrimPreview(event);
                return;
            case "fade":
                applyFadePreview(event);
                return;
            case "gain":
                applyGainPreview(event);
                return;
            case "crossfade-grip":
                applyCrossfadeGripPreview(event);
                return;
            case "snap-offset":
                applySnapOffsetPreview(event);
                return;
            default:
                return;
        }
    }

    /**
     * 推进一帧自动滚屏。
     *
     * 流程：手势已结束 → 停止 → 否则按指针位置与容器边界算本帧步长 →
     * 有位移则 `scroll.setScrollLeft`（钳制在 ScrollKernel 内）→ 用同一指针位置
     * 重放预览（让被拖对象跟上新内容坐标）→ 继续调度下一帧。
     *
     * 特殊说明：按下空白的 `seek` 手势只有在越过拖拽阈值后（`gesture.dragging`）
     * 才开放**水平轴**——播放光标只有水平移动语义，单纯左键点击也不算拖拽；
     * 竖直方向的拖拽换轨由命中逻辑处理（拖到别的行），同时滚两轴会让跨轨拖拽
     * 变得难以控制。
     */
    function tickDragAutoScroll(): void {
        dragAutoScrollFrame = null;
        const axes = dragAutoScrollAxesForGesture(
            gesture.kind,
            gesture.kind === "box-select" ? gesture.mode : undefined,
            gesture.kind === "seek" ? gesture.dragging : undefined,
        );
        if (!axes.x && !axes.y) {
            stopDragAutoScroll();
            return;
        }
        const now = performance.now();
        const frameMs = dragAutoScrollLastTs > 0 ? now - dragAutoScrollLastTs : 1000 / 60;
        dragAutoScrollLastTs = now;
        const event = dragAutoScrollEvent;
        if (event === null) {
            stopDragAutoScroll();
            return;
        }
        const rect = container.getBoundingClientRect();
        const { dx, dy } = resolveDragEdgeScroll2D({
            clientX: event.clientX,
            clientY: event.clientY,
            leftPx: rect.left,
            rightPx: rect.right,
            topPx: rect.top,
            bottomPx: rect.bottom,
            frameMs,
        });
        let moved = false;
        const view = scroll.get();
        if (axes.x && Math.abs(dx) > 0.01) {
            scroll.setScrollLeft(view.scrollLeft + dx);
            moved = true;
        }
        if (axes.y && Math.abs(dy) > 0.01 && scroll.maxScrollTop() > 0) {
            scroll.setScrollTop(view.scrollTop + dy);
            moved = true;
        }
        if (moved) replayGesturePreviewAtLastPointer();
        dragAutoScrollFrame = requestAnimationFrame(tickDragAutoScroll);
    }

    /**
     * 记录指针位置并确保自动滚屏循环在跑（拖拽手势期间每次 pointermove 调用）。
     *
     * @param event 指针事件。
     */
    function noteDragAutoScrollPointer(event: PointerEvent): void {
        // 先无条件记录：滚轮改变视口后要按"最后一次指针位置"重放预览（见
        // `replayGesturePreviewAtLastPointer`），因此**每个**手势都需要它，
        // 而不只是需要自动滚屏的那些。
        dragAutoScrollEvent = event;
        const axes = dragAutoScrollAxesForGesture(
            gesture.kind,
            gesture.kind === "box-select" ? gesture.mode : undefined,
            gesture.kind === "seek" ? gesture.dragging : undefined,
        );
        if (!axes.x && !axes.y) return;
        if (dragAutoScrollFrame !== null) return;
        dragAutoScrollLastTs = 0;
        dragAutoScrollFrame = requestAnimationFrame(tickDragAutoScroll);
    }

    /**
     * 音量旋钮的起手阈值（CSS px）。
     *
     * 与旧实现 `ClipHeader` 一致（3px）：阈值内的按下/抬起是单击，不产生任何编辑。
     */
    const GAIN_DRAG_THRESHOLD_PX = 3;

    /**
     * 双击判定参数（与旧实现 `ClipItem` 完全一致）。
     *
     * 用手动判定而不是原生 `dblclick`：clip 的 `pointerdown` 会 `preventDefault`，
     * 原生 dblclick 不可靠；且第一次按下后若发生拖拽，待定记录必须失效，否则
     * "拖拽后落点回位"会被误判成双击。
     */
    const DOUBLE_CLICK_MOVE_PX = 6;
    const DOUBLE_CLICK_INTERVAL_MS = 500;

    /** 上一次左键按下（clip 命中时记录，用于双击判定）。 */
    let lastClipPress: {
        pointerId: number;
        clientX: number;
        clientY: number;
        time: number;
    } | null = null;

    /** trim 允许的最小 clip 长度（秒）：再短会难以命中与选中。 */

    /** 框选阈值（CSS px）：与旧实现 `TIMELINE_SELECTION_DRAG_THRESHOLD_PX` 一致。 */
    const BOX_SELECT_THRESHOLD_PX = 5;

    /**
     * 上一次发布的淡变浮标身份（去重键；空串 = 当前无浮标）。
     *
     * 指针沿包络线移动会命中相邻的不同采样块，但**语义身份**（哪个 clip 的哪一侧）
     * 不变——逐帧回调会让面板每帧重建浮标内容、位置抖动。身份变化才回调。
     */
    let lastFadeHoverKey = "";

    /**
     * 上一次发布的 **clip 浮标**身份（去重键；空串 = 当前无 clip 浮标）。
     *
     * 与 `lastFadeHoverKey` 同一口径：身份 = clip + 分区 + header 控件。三者的任一
     * 变化都会换文案（例如从名称区移到旋钮），必须重发；只移动指针不换文案时不能
     * 重发（否则浮标内容重建、位置抖动）。两条通道互斥：淡变控件命中时清 clip 浮标，
     * 反之亦然。
     */
    let lastClipHoverKey = "";

    /**
     * "签名已过期"哨兵：与任何真实键、以及空串都不相等。
     *
     * 【为什么不用空串】空串是"指针不在任何 clip 上"（`lastClipHoverKey`）/
     * "无淡变浮标"（`lastFadeHoverKey`）的**合法**签名。手势结束后若把签名置空，
     * 而指针恰好停在空白处（算出来的键也是空串），去重会认为"没变化"而不再回调
     * —— 浮标清不掉。用一个不可能碰撞的哨兵，两种情形都能重发。
     */
    const HOVER_KEY_STALE = "\u0000stale";

    /**
     * 上一次 hover 命中的**指针签名**（坐标 + 按键 + 修饰键）。
     *
     * `pointermove` 在同一坐标可连续触发（部分平台在捕获/按键状态变化后补发），
     * 而悬停命中测试要走完整管线（`getBoundingClientRect` + hitTest + 淡变 /
     * 重叠控件 + `resolveHeaderControl` 内的样式构建）。签名不变则悬停结果必然
     * 不变——光标、命中分区、浮标身份全部只依赖这组输入——直接跳过整条链。
     */
    let lastHoverPointerKey = "";

    /**
     * 是否需要抑制下一次 `contextmenu`。
     *
     * 右键按下即进入「待框选」，若不做抑制，框选松手时浏览器会补发 contextmenu
     * 弹出右键菜单（与刚完成的框选操作冲突）。
     */
    let suppressNextContextMenu = false;
    /**
     * 「待框选」手势期间被抑制的 contextmenu 位置。
     *
     * 松手时若框选**未成立**（右键单击）则在该位置补发菜单；若框选成立则丢弃。
     */
    let pendingContextMenu: { clientX: number; clientY: number } | null = null;

    /**
     * 把视口内坐标换算为命中结果（内容坐标下的轨道 + clip）。
     *
     * @param clientX 指针视口坐标 X。
     * @param clientY 指针视口坐标 Y。
     * @returns 命中结果。
     */
    function hitAt(clientX: number, clientY: number): KernelHit {
        const rect = container.getBoundingClientRect();
        const view = scroll.get();
        ensureHitIndex();
        const contentX = view.scrollLeft + (clientX - rect.left);
        const contentY = view.scrollTop + (clientY - rect.top);
        const hit = hitTest({
            contentX,
            contentY,
            pxPerSec: view.pxPerSec,
            rowHeight: view.rowHeight,
            tracks: hitTracks,
            clipsByTrack: hitClipsByTrack,
            headerHeightPx: CLIP_HEADER_HEIGHT,
        });
        if (hit.kind !== "clip" || hit.region === "header") return hit;
        // SnapOffset 手柄的层级高于重叠区的边缘/淡变控件；重叠解析不能抢走
        // 重叠区左下角的 ◣ 握把。
        if (hit.region === "snap-offset-handle") return hit;

        // ── 重叠区按位置改写（同轨 ≥ 2 个 clip 才有重叠）──
        // 通用命中取视觉最上层的短片段；重叠区还须提供双方的边缘与淡化控件。
        // 按旧实现 `OverlapEditLayer` 的位置规则解析控件，但保留普通点击的前景目标。
        const track = hitTracks[hit.trackIndex];
        if (track === undefined) return hit;
        const trackClips = hitClipsByTrack.get(track.id) ?? [];
        const overlap =
            trackClips.length >= 2
                ? hitOverlapControl({
                      clips: trackClips,
                      contentX,
                      localY: hit.localY,
                      pxPerSec: view.pxPerSec,
                      rowHeight: view.rowHeight,
                  })
                : null;

        if (overlap !== null) {
            const target = trackClips.find((item) => item.id === overlap.clipId);
            if (target === undefined) return hit;
            const region: ClipHitRegion =
                overlap.kind === "clip-left-edge"
                    ? "left-edge"
                    : overlap.kind === "clip-right-edge"
                      ? "right-edge"
                      : overlap.kind === "crossfade-grip"
                        ? "crossfade-grip"
                        : overlap.fadeSide === "out"
                          ? "fade-out-corner"
                          : "fade-in-corner";
            // 说明：淡变命中（`kind === "fade"`）映射到既有角部区域，复用同一条
            // `clip-fade` 手势——包络线拖拽与角部拖拽在旧实现里是同一个语义（调长度），
            // 只是抓取位置不同。
            // clip 是控件归属，foregroundClip 是 body 前景；二者不能合并。
            // 把 clip 换成 foregroundClip 会让 A 的淡出线去拖 B。
            return {
                kind: "clip",
                clip: target,
                region,
                sec: hit.sec,
                trackIndex: hit.trackIndex,
                localX: contentX - target.startSec * view.pxPerSec,
                localY: hit.localY,
                partnerClipId: overlap.partnerClipId,
                laterClipId: overlap.laterClipId,
                fadeIsLine: overlap.fadeIsLine,
                fromOverlapRegion: true,
                foregroundClip: hit.clip,
            };
        }

        // ── 淡变包络线 / 区域边缘竖线（非重叠情形，**包括同轨只有 1 个 clip**）──
        // 旧实现由 `ClipItem` 内的 `FadeHitLayer` 提供「画线即控件」，沿包络线
        // 任意位置都能抓住调长度；内核原先只有角部小方块能抓，长淡变的曲线
        // 中段完全抓不到。
        //
        // 【必须与重叠判定解耦】淡变控件是**每个 clip 各自**的（旧实现挂在
        // `ClipItem` 内），与"同轨有几个 clip"无关；重叠判定才需要 ≥ 2 个。
        // 曾经这里在 `trackClips.length < 2` 时直接 `return hit`，把单 clip 轨道的
        // 淡变控件整体废掉：按在淡变曲线上会解析成 `body`（拖动 clip），右键也拿不到
        // 淡变菜单。实测（Chrome，同轨仅 1 个 clip）：包络线中段按下的 region 是
        // `body`，而角部小方块仍是 `fade-in-corner`——用户因此"只能碰那个小方块"。
        //
        // 只在 `body` 分区检查：header 有自己的控件；clip 边缘与角部已在
        // `hitTest` 内判过——旧实现的优先级是「clip 边缘 > 淡变边缘线 > 包络线」，
        // 把淡变放在边缘之后正好吻合。
        if (hit.region === "body") {
            const fade = hitClipFadeTarget({
                clip: hit.clip,
                clipLeftPx: hit.clip.startSec * view.pxPerSec,
                clipWidthPx: Math.max(1, hit.clip.lengthSec * view.pxPerSec),
                contentX,
                localY: hit.localY,
                pxPerSec: view.pxPerSec,
                rowHeight: view.rowHeight,
            });
            if (fade !== null) {
                return {
                    kind: "clip",
                    clip: hit.clip,
                    region: fade.side === "out" ? "fade-out-corner" : "fade-in-corner",
                    sec: hit.sec,
                    trackIndex: hit.trackIndex,
                    localX: hit.localX,
                    localY: hit.localY,
                    fadeIsLine: fade.kind === "line",
                };
            }
        }
        return hit;
    }

    /**
     * 把视口内坐标换算为工程时间。
     *
     * @param clientX 指针视口坐标 X。
     * @returns 工程时间（秒，已钳制到 >= 0）。
     */
    function secAt(clientX: number): number {
        const rect = container.getBoundingClientRect();
        const view = scroll.get();
        return Math.max(
            0,
            (view.scrollLeft + (clientX - rect.left)) / Math.max(1e-9, view.pxPerSec),
        );
    }

    /** 判断事件目标是否为可编辑元素（输入框内的中键不应触发平移）。 */
    function isEditableTarget(target: EventTarget | null): boolean {
        const element = target as HTMLElement | null;
        if (element == null) return false;
        const tag = element.tagName;
        return (
            tag === "INPUT" ||
            tag === "TEXTAREA" ||
            tag === "SELECT" ||
            element.isContentEditable === true
        );
    }

    /**
     * 语义层 / 普通控件上的按下不启动时间轴手势。
     *
     * UIA 的 Invoke 会给按钮派发一套完整的 pointerdown → click 序列；它冒泡到
     * 轨道区容器后，旧代码只放行输入框，于是按钮的 pointerdown 被当成空白区
     * 点击（改播放头、清选区），真正的 onClick 反而在错误的播放头位置执行。
     * 这里按「是否属于语义层或交互控件」整体放行，按钮自己的动作照常发生。
     */
    function isControlTarget(target: EventTarget | null): boolean {
        const element = target instanceof Element ? target : null;
        if (element === null) return false;
        return (
            element.closest("[data-hs-a11y]") !== null ||
            element.closest(
                "button, a[href], [role='button'], [role='treeitem'], [role='option'], [role='listbox']",
            ) !== null
        );
    }

    /**
     * 指针按下总入口：按按钮分派到中键平移 / 左键手势。
     *
     * 特殊说明：可编辑元素（输入框等）内的按下必须放行——重命名输入框的文本
     * 光标与选区操作不能被时间轴手势吞掉。
     */
    function onPointerDown(event: PointerEvent): void {
        // 新的指针交互开始：上一次右键交互遗留的「吞掉下一次 contextmenu」标记
        // 必须失效，否则会误吞这一次交互真正需要的菜单。
        suppressNextContextMenu = false;
        if (isEditableTarget(event.target) || isControlTarget(event.target)) return;
        // 数位笔 / 触摸：不启动空白区 seek、框选与 clip 拖拽手势。
        // pen 在感应高度即产生 pointermove，起笔压力与笔尖接触难以和"刻意
        // 按下"区分，误拖播放头 / 误移 clip 的代价远高于收益；时间轴编辑
        // 保留给鼠标（与中键平移仅鼠标的既有门控一致）。
        if (isStylusLike(event)) return;
        if (event.button === 1) {
            if (event.pointerType !== "mouse") return;
            startMiddlePan(event);
            return;
        }
        if (event.button === 2) {
            // 右键按下进入「待框选」：未超过阈值时让 contextmenu 正常弹菜单，
            // 超过阈值才真正开始框选（与旧实现一致）。
            const rect = container.getBoundingClientRect();
            const view = scroll.get();
            // 按住 `modifier.clipRangeToParamSelection`（默认 Alt）= 本次右键
            // 手势**额外**把被框选的 clip 范围并入参数编辑器选区（见手势类型里
            // `toParamSelection` 的说明）。按下时冻结。框选在多选框反馈与 clip
            // 多选上仍与普通框选完全一致，两条效果互相独立、同时成立。
            const paramRangeKb = data().keybindings.clipRangeToParamSelection;
            const toParamSelection = paramRangeKb != null && isModifierActive(paramRangeKb, event);
            gesture = {
                kind: "box-select",
                startClientX: event.clientX,
                startClientY: event.clientY,
                startPointerSec: pointerSecAt({
                    scrollLeftPx: view.scrollLeft,
                    pxPerSec: view.pxPerSec,
                    clientX: event.clientX,
                    rectLeft: rect.left,
                }),
                startContentY: view.scrollTop + (event.clientY - rect.top),
                // 叠加选择用**平台主修饰键**（macOS ⌘ / 其他平台 Ctrl），与旧实现
                // `useTimelineSelectionRect` 的 `isPrimaryModifierDown` 同源——
                // 接受「任一」会在非 mac 平台把 Win 键也当作叠加选择。
                additive: isPrimaryModifierDown(event),
                active: false,
                lastClipIds: [],
                mode: "normal",
                toParamSelection,
            };
            return;
        }
        if (event.button !== 0) return;
        startPrimaryGesture(event);
    }

    /**
     * 收集落在框内的 clip id（内容坐标矩形相交）。
     *
     * 特殊说明：遍历**全部** clip 而不是几何窗口内的子集——窗口外的 clip 同样
     * 可能落在框内（框可以拖出可视区）。
     *
     * @param box 规范化后的内容坐标矩形。
     * @param view 当前视口。
     * @returns 命中的 clip id 列表。
     */
    function collectClipsInMarquee(
        box: BoxBounds,
        view: TimelineViewportState,
        mode: MarqueeMode,
    ): string[] {
        ensureHitIndex();
        const trackIndexById = new Map<string, number>();
        for (let index = 0; index < hitTracks.length; index += 1) {
            trackIndexById.set(hitTracks[index].id, index);
        }
        const pxPerSec = Math.max(1e-9, view.pxPerSec);
        const bandStartSec = box.left / pxPerSec;
        const bandEndSec = box.right / pxPerSec;
        const result: string[] = [];
        for (const clip of data().clips) {
            const trackIndex = trackIndexById.get(clip.trackId);
            if (trackIndex === undefined) continue;
            const rowTop = trackIndex * view.rowHeight;
            if (mode === "horizontal") {
                if (
                    timeBandIntersects(
                        clip.startSec,
                        clip.startSec + Math.max(0, clip.lengthSec),
                        bandStartSec,
                        bandEndSec,
                    )
                ) {
                    result.push(clip.id);
                }
                continue;
            }
            if (mode === "vertical") {
                if (rowBandIntersects(rowTop, view.rowHeight, box.top, box.bottom)) {
                    result.push(clip.id);
                }
                continue;
            }
            if (
                clipIntersectsBox({
                    box,
                    clipStartSec: clip.startSec,
                    clipLengthSec: clip.lengthSec,
                    trackIndex,
                    pxPerSec: view.pxPerSec,
                    rowHeight: view.rowHeight,
                })
            ) {
                result.push(clip.id);
            }
        }
        return result;
    }

    /**
     * 驱动框选（右键拖拽期间每帧调用）。
     *
     * 流程：阈值判定（未超过不显示框）→ 规范化矩形 → 更新 DOM 框（视口坐标）
     * → 收集命中集合 → 按集合去重后回调。
     *
     * @param event 指针事件。
     * @returns 无返回值。
     */
    function applyBoxSelect(event: MouseEvent): void {
        if (gesture.kind !== "box-select") return;
        const dx = event.clientX - gesture.startClientX;
        const dy = event.clientY - gesture.startClientY;
        if (!gesture.active) {
            if (dx * dx + dy * dy < BOX_SELECT_THRESHOLD_PX * BOX_SELECT_THRESHOLD_PX) return;
            gesture.active = true;
            gesture.mode = "normal";
            // 拖拽已成立：抑制随后的 contextmenu（否则松手会弹右键菜单）。
            // 参数选区模式同样抑制——松手语义是"写入参数选区"，不是弹菜单。
            suppressNextContextMenu = true;
            // 同一个语义也要交给**全局**守卫：下面的 `suppressNextContextMenu`
            // 只挂在轨道区容器上，若松手发生在兄弟表面（标尺 / 轨道头），
            // 容器收不到那次 contextmenu，那时由全局守卫兜底。
            armRightDragContextMenuGuard();
            marqueeModeDispose = installConstraintCycler<MarqueeMode>({
                modes: MARQUEE_MODE_ORDER,
                cycleKeybinding: data().keybindings.cycleMarqueeMode,
                fineAdjust: null,
                getMode: () => (gesture.kind === "box-select" ? gesture.mode : "normal"),
                setMode: (mode) => {
                    if (gesture.kind === "box-select") gesture.mode = mode;
                },
                onChanged: (pointer) => {
                    if (gesture.kind !== "box-select") return;
                    // 始终按**当前**指针位置重算：快捷键切换时没有新的指针事件，
                    // 用最近一次记录的指针；左键切换时则是触发切换的那一次事件。
                    // 用安装时捕获的 `event` 会把框留在越过阈值那一刻的位置。
                    const latest = pointer ?? dragAutoScrollEvent ?? event;
                    applyBoxSelect(latest);
                },
            });
        }
        const rect = container.getBoundingClientRect();
        const view = scroll.get();
        const box = resolveBoxBounds(
            gesture.startPointerSec * Math.max(1e-9, view.pxPerSec),
            gesture.startContentY,
            view.scrollLeft + (event.clientX - rect.left),
            view.scrollTop + (event.clientY - rect.top),
        );
        const mode = gesture.mode;
        boxSelectEl.style.display = "block";
        boxSelectEl.dataset.mode = mode;
        boxSelectBadge.textContent = marqueeModeGlyph(mode);
        boxSelectEl.style.left = `${mode === "vertical" ? 0 : box.left - view.scrollLeft}px`;
        boxSelectEl.style.top = `${mode === "horizontal" ? 0 : box.top - view.scrollTop}px`;
        boxSelectEl.style.width = `${mode === "vertical" ? container.clientWidth : Math.max(0, box.right - box.left)}px`;
        boxSelectEl.style.height = `${mode === "horizontal" ? container.clientHeight : Math.max(0, box.bottom - box.top)}px`;

        const ids = collectClipsInMarquee(box, view, mode);
        if (ids.length === gesture.lastClipIds.length) {
            let same = true;
            for (let index = 0; index < ids.length; index += 1) {
                if (ids[index] !== gesture.lastClipIds[index]) {
                    same = false;
                    break;
                }
            }
            if (same) return;
        }
        gesture.lastClipIds = ids;
        // 框选预览一律照常派发 —— 包括按住 `modifier.clipRangeToParamSelection`
        // 的右键框选：它除了把框内 clip 的范围并入参数选区，**同时也**把框内
        // clip 纳入 clip 多选（与未按住该修饰键的普通框选完全一致，见 finalize
        // 处的说明）。两条效果互相独立、同时成立。
        interactions?.onBoxSelectPreview?.({ clipIds: ids, additive: gesture.additive });
    }

    /**
     * 「按下即选中」：旧实现每个 DOM 交互层的 `pointerdown` 都会先把被点的 clip
     * 纳入选中集合。
     *
     * 【为什么要在这里做】旧实现在**按下**那一刻就选中，因此"直接拖动一个未选中的
     * clip"在松手后它是选中的。内核原先只在 pointerup 走选中逻辑，而拖动手势根本
     * 不经过那条分支——表现为「把没选中的 clip 拖到别处，它最后还是没被选中」。
     *
     * 【门控分两档（与旧实现逐层对齐）】
     * - clip 本体 / 边缘 / 淡变角（`ClipItem` / `ClipEdgeHandles`）：受
     *   `selectionMods.shouldPrimeSelection` 门控（改绑与两键互斥规则由
     *   `resolveClipSelectionModifiers` 统一给出，不在这里重写）；
     * - 重叠区控件与 SnapOffset 手柄（`OverlapEditLayer`）：**不看**该标志，
     *   只要 clip 当前不在选中集合里就纳入。
     *
     * @param clipId 被按下的 clip。
     * @param region 命中分区。
     * @param selectionMods 按下时解析的选择修饰键（null = 未解析，跳过）。
     * @param clientX 指针视口 x（记入范围选择的锚点位置）。
     * @param fromOverlapRegion 命中是否由重叠区解析改写而来。
     * @returns 无返回值。
     */
    function primeSelectionOnPress(
        clipId: string,
        region: ClipHitRegion,
        selectionMods: ReturnType<typeof resolveClipSelectionModifiers> | null,
        clientX: number,
        fromOverlapRegion: boolean,
    ): void {
        if (selectionMods === null) return;
        const d = data();
        const isSelected = d.selectedClipIds.includes(clipId);
        if (isSelected) return;
        const ungated = fromOverlapRegion || region === "snap-offset-handle";
        if (!ungated && !selectionMods.shouldPrimeSelection) return;
        // `additive = false` / `rangeSelect = false` 等价于旧实现的
        // `ensureSelected + recordLastClickPosition + selectClipRemote`。
        interactions?.onSelectClip?.(clipId, false, false, clientX);
    }

    /**
     * 单击（未拖动）时播放头应落到哪一秒。
     *
     * 旧实现里每个交互层的"单击"语义都不同，这里逐条对齐：
     * - **clip 本体 / header**：跳到**点击位置**（`ClipItem` 的 `seekFromClientX`）；
     * - **trim 边缘**：跳到**该边缘**（`ClipEdgeHandles` 的 `seekToEdgeClientX`）；
     * - **淡变角 / 包络线**：跳到淡变区的**内侧边缘**——淡入 → `起点 + 淡变长度`，
     *   淡出 → `右端 − 淡变长度`（长度取**生效**值，自动交叉淡化优先）；
     * - **交叉点抓手**：跳到点击位置（旧实现明确"抓手仍按点击位置跳转"）；
     * - **SnapOffset 手柄**：**不** seek（旧实现只把它纳入选中）；
     * - 命中 inactive take lane 的单击：切换 Take，不 seek。
     *
     * 旧实现还在 body / header 的点击上加了一道门：按住物理 Alt 或任一**选择**
     * 修饰键（原始标志，不是解析后的"是否生效"）时不 seek —— 那些是"我要编辑 /
     * 多选"的意图，不该顺带把播放头挪走。
     *
     * @param gesture 待选中手势（携带按下时的几何与修饰键快照）。
     * @param event 抬起事件（取点击位置）。
     * @returns 目标秒；本次单击不应 seek 时为 null。
     */
    function resolveClickSeekSec(
        gesture: Extract<Gesture, { kind: "pending-select" }>,
        event: {
            readonly clientX: number;
            readonly clientY: number;
            readonly ctrlKey: boolean;
            readonly shiftKey: boolean;
            readonly altKey: boolean;
            readonly metaKey: boolean;
        },
    ): number | null {
        if (gesture.region === "snap-offset-handle") return null;
        if (gesture.inactiveTakeId !== null) return null;
        if (gesture.overlapClickClipId !== undefined) return secAt(event.clientX);
        if (gesture.region === "left-edge") return gesture.originStartSec;
        if (gesture.region === "right-edge") {
            return gesture.originStartSec + gesture.lengthSec;
        }
        if (gesture.region === "fade-in-corner" || gesture.region === "fade-out-corner") {
            const clip = data().clips.find((item) => item.id === gesture.clipId);
            if (clip === undefined) return null;
            const fadeSec =
                gesture.region === "fade-in-corner"
                    ? effectiveFadeSec(clip.fadeInSec, clip.autoFadeInSec)
                    : effectiveFadeSec(clip.fadeOutSec, clip.autoFadeOutSec);
            return gesture.region === "fade-in-corner"
                ? gesture.originStartSec + fadeSec
                : gesture.originStartSec + gesture.lengthSec - fadeSec;
        }
        if (gesture.region === "crossfade-grip") return secAt(event.clientX);
        const mods = gesture.selectionMods;
        if (mods.altKeyDown || mods.multiSelectToggleRaw || mods.rangeSelectRaw) return null;
        return secAt(event.clientX);
    }

    /** 左键按下：命中 clip → 待选中/待拖拽；命中空白 → 立即 seek 并进入拖拽 seek。 */ /**
     * 内核命中结果。
     *
     * `hitTest` 的原始结果 + 重叠区解析补充的字段（`partnerClipId` 只在交叉点
     * 抓手上出现：抓手需要同时知道两侧的 clip）。
     */
    type KernelHit = ReturnType<typeof hitTest> & {
        readonly partnerClipId?: string;
        /** 重叠区配对里后开始的 clip（淡化控件的配对信息）。 */
        readonly laterClipId?: string;
        /** 普通左键仍选择绘制在最上层的片段，不受淡化控件归属影响。 */
        readonly foregroundClip?: HitTestClip;
        /**
         * 淡变命中是否为包络线本体（`false` = 区域边缘竖线）。
         *
         * 双击重置曲率只对本体生效（旧实现 `zone.line` / `isLine` 同义）。
         */
        readonly fadeIsLine?: boolean;
        /**
         * 该命中是否由**重叠区解析**改写而来（`hitOverlapControl`）。
         *
         * 用于选择起手阈值：旧实现在重叠区里用的是 9px，其余控件是 3px
         * （见 `OVERLAP_DRAG_THRESHOLD_PX`）。分区名不足以区分来源——重叠区里的
         * 边缘 / 淡变会映射成与普通情形完全相同的 region。
         */
        readonly fromOverlapRegion?: boolean;
    };

    /**
     * 判定指针落在 clip header 的哪个控件上。
     *
     * 流程：按 clip 几何与业务字段构造 `buildTimelineClipVisualStyle`（**与绘制端
     * 同一个函数、同一组参数**）→ 交给 `hitClipHeaderControl` 做控件级命中。
     *
     * 特殊说明：必须传 `activeGroupIds` / `disabledGroupIds` / `isMidiClip`——它们
     * 改变 header 控件的**可见性**，而可见性决定偏移量（静音徽标的 x 依赖链徽标
     * 是否显示）。漏传会让命中区整体偏移，表现为"点静音点到了链"。
     *
     * @param hit `hitTest` 的 clip 命中结果（已含 `localX` / `localY`）。
     * @returns 命中的控件；非 header 分区或未命中控件时为 null。
     */
    /**
     * clip 视觉样式的返回类型。
     *
     * 从函数推导而不是手写接口：字段会随绘制端演进而增删，手写副本迟早漏字段，
     * 而漏掉的往往正是命中端需要的那一个。
     */
    type ClipHeaderStyle = ReturnType<typeof buildTimelineClipVisualStyle>;

    function buildHeaderStyle(clip: HitTestClip, clipWidthPx: number): ClipHeaderStyle {
        const d = data();
        const track = d.tracks.find((item) => item.id === clip.trackId);
        return buildTimelineClipVisualStyle({
            widthPx: clipWidthPx,
            trackColor: track?.color,
            // 描边只问"是否在选中集合里"。焦点环由 header 的 primary 判定另画，
            // 因此"焦点仍在 C、但 C 未被选中"不会在视觉上装成选中。
            selected: d.selectedClipIds.includes(clip.id),
            muted: clip.muted === true,
            gain: clip.gain ?? 0,
            playbackRate: clip.playbackRate ?? 1,
            name: clip.name ?? "",
            fontFamily: resolveFontFamily(),
            contentKind: clip.contentKind,
            origin: clip.origin,
            identityKind: clip.previewIdentityKind ?? null,
            midiPreviewEnabled: clip.midiPreviewEnabled === true,
            groupId: clip.groupId,
            isGroupActive: clip.groupId != null && d.activeGroupIds.includes(clip.groupId),
            isGroupDisabled: clip.groupId != null && d.disabledGroupIds.includes(clip.groupId),
            darkMode: d.darkMode,
        });
    }

    /**
     * header 尾部被后序同轨 Clip 覆盖的像素宽度。
     *
     * 与模型侧 `trailingHeaderOverlapPx` 同一口径：取所有后序块中
     * `startSec` 的最小值，再钳到本 Clip 的宽度。命中端用它把前一个 Clip
     * 的尾部标签与名称收在重叠起点之前。
     */
    function trailingHeaderOverlapPxOf(hit: {
        readonly clip: HitTestClip;
        readonly trackIndex: number;
    }): number {
        const view = scroll.get();
        const track = hitTracks[hit.trackIndex];
        if (track === undefined) return 0;
        const list = hitClipsByTrack.get(track.id) ?? [];
        const clipWidthPx = Math.max(1, hit.clip.lengthSec * view.pxPerSec);
        const clipEndSec = hit.clip.startSec + hit.clip.lengthSec;
        let coveredFromSec = Number.POSITIVE_INFINITY;
        for (const other of list) {
            if (other.id === hit.clip.id) continue;
            const startsAfter =
                other.startSec > hit.clip.startSec + 1e-9 ||
                (Math.abs(other.startSec - hit.clip.startSec) <= 1e-9 &&
                    String(other.id) > String(hit.clip.id));
            if (!startsAfter || other.startSec >= clipEndSec - 1e-9) continue;
            coveredFromSec = Math.min(coveredFromSec, other.startSec);
        }
        if (!Number.isFinite(coveredFromSec)) return 0;
        return Math.max(0, Math.min(clipWidthPx, (clipEndSec - coveredFromSec) * view.pxPerSec));
    }

    function resolveHeaderControl(hit: {
        readonly clip: HitTestClip;
        readonly region: ClipHitRegion;
        readonly trackIndex: number;
        readonly localX: number;
        readonly localY: number;
    }): ClipHeaderControl {
        if (hit.region !== "header") return null;
        const view = scroll.get();
        const clipWidthPx = Math.max(1, hit.clip.lengthSec * view.pxPerSec);
        const trailingHeaderOverlapPx = trailingHeaderOverlapPxOf(hit);
        /*
         * 与绘制端同一套**视口几何**：clip 左缘滚出后内容锚在可见左缘，可用宽度
         * 是可见部分的宽度（sticky）。localX 先减掉锚点，样式也按可见宽度重建，
         * 「看到的 = 可点的」才成立。
         */
        const geometry = resolveClipHeaderViewportGeometry({
            clipLeftPx: hit.clip.startSec * view.pxPerSec,
            clipWidthPx,
            trailingOverlapPx: trailingHeaderOverlapPx,
            viewportLeftPx: view.scrollLeft,
            viewportWidthPx,
        });
        if (geometry.availableWidthPx <= 0) return null;
        const style = buildHeaderStyle(hit.clip, geometry.availableWidthPx);
        return hitClipHeaderControl({
            localX: hit.localX - geometry.contentLeftPx,
            localY: hit.localY,
            clipWidthPx: geometry.availableWidthPx,
            style,
            headerHeightPx: CLIP_HEADER_HEIGHT,
            trailingHeaderOverlapPx: 0,
        });
    }

    /**
     * 把视口内坐标换算为屏幕坐标（供浮层 / 输入框锚点使用）。
     *
     * @param clientX 指针视口坐标 x。@param clientY 指针视口坐标 y。
     * @returns 与指针同位置的屏幕坐标（浮层需要的是 `clientX/Y`，直接透传）。
     */
    function screenAnchor(clientX: number, clientY: number): { x: number; y: number } {
        return { x: clientX, y: clientY };
    }

    function startPrimaryGesture(event: PointerEvent): void {
        /*
         * 重叠区按下：单击目标与拖拽控件归属分开。
         *
         * hitAt 的 clip 是控件归属（A 的淡出线仍是 A），foregroundClip 只是
         * body 的视觉最上层。无修饰键的控件单击保留既有的「选前景」手感；
         * 只有超过拖拽阈值才改选控件归属，并继续编辑原 region。这样既不会让
         * A 的淡出线去拖 B，也不会把一次普通点击变成选中 A。
         *
         * header 控件（静音 / 链 / 共振峰 / 旋钮 / 徽标）仍由
         * resolveHeaderControl 单独识别，不进入重叠区解析。
         */
        const rawHit = hitAt(event.clientX, event.clientY);
        const pressModifiers = modifierView(event);
        const press = resolveOverlapPressTarget(rawHit, {
            altKey: pressModifiers.altKey,
            ctrlKey: pressModifiers.ctrlKey,
            metaKey: pressModifiers.metaKey === true,
            shiftKey: pressModifiers.shiftKey,
        });
        const hit = press.hit;
        const overlapClickClipId = press.plainControlClick
            ? (press.selectionClipId ?? undefined)
            : undefined;
        const clipGeometryReadOnly =
            hit.kind === "clip"
                ? (interactions?.isClipGeometryReadOnly?.(hit.clip.id) ??
                  interactions?.geometryReadOnly)
                : false;
        if (hit.kind === "clip" && clipGeometryReadOnly) {
            const intercepted = interactions?.onClipPointerDownIntercept?.({
                clipId: hit.clip.id,
                clientX: event.clientX,
                clientY: event.clientY,
                pointerId: event.pointerId,
                modifiers: dragModifiersOf(event),
                container,
            });
            if (!intercepted) {
                // 修饰键走统一解析（可改绑 / 互斥 / 物理 Alt 旁路），与其它
                // onSelectClip 调用点同一契约；写死 Ctrl/Shift 会绕过用户的改绑。
                const selectionMods = resolveSelectionMods(event);
                interactions?.onSelectClip?.(
                    overlapClickClipId ?? hit.clip.id,
                    selectionMods.multiSelectToggleActive,
                    selectionMods.rangeSelectActive,
                    event.clientX,
                );
            }
            return;
        }
        if (hit.kind === "clip") {
            // 面板可在此整体接管（例如 `Alt + Shift` 竖直拖 = 调音高，复用旧实现的
            // 状态机）。返回 true 时内核不启动任何自己的手势。
            //
            // 特殊说明：拦截判定放在 **header 控件解析之后**——旧实现里
            // `ClipHeader` 的按钮与 `ClipEdgeHandles` / 淡变控件 / SnapOffset 握把
            // 都在自己的 pointerdown 里 `stopPropagation`，事件根本到不了 clip 本体，
            // 因此 `Alt+Shift` 在**边缘**上仍是"拉伸"、在**徽标/旋钮**上仍是各自的动作。
            // 内核原先把拦截放在所有分区判定之前，导致 `Alt+Shift` 在边缘 / 徽标上
            // 都会变成调音高。
            if (
                resolveHeaderControl(hit) === null &&
                hit.region !== "left-edge" &&
                hit.region !== "right-edge" &&
                hit.region !== "fade-in-corner" &&
                hit.region !== "fade-out-corner" &&
                hit.region !== "snap-offset-handle" &&
                interactions?.onClipPointerDownIntercept?.({
                    clipId: hit.clip.id,
                    clientX: event.clientX,
                    clientY: event.clientY,
                    pointerId: event.pointerId,
                    modifiers: dragModifiersOf(event),
                    container,
                }) === true
            ) {
                return;
            }
            // 双击判定（参数与旧实现 `ClipItem` 一致）：命中后请求参数编辑器按
            // clip 起止范围创建选区，**不**进入选中 / 拖拽手势（旧实现同样在
            // 第二次按下时拦截并 return）。第一次按下只记待定，若随后发生拖拽，
            // 待定记录会在手势升级时失效（见 onGesturePointerMove）。
            const previousPress = lastClipPress;
            const isDoubleClick =
                previousPress != null &&
                previousPress.pointerId === event.pointerId &&
                Math.abs(previousPress.clientX - event.clientX) <= DOUBLE_CLICK_MOVE_PX &&
                Math.abs(previousPress.clientY - event.clientY) <= DOUBLE_CLICK_MOVE_PX &&
                performance.now() - previousPress.time <= DOUBLE_CLICK_INTERVAL_MS;
            lastClipPress = isDoubleClick
                ? null
                : {
                      pointerId: event.pointerId,
                      clientX: event.clientX,
                      clientY: event.clientY,
                      time: performance.now(),
                  };
            // ── 淡变包络线 / 交叉点抓手的双击 = 重置曲率 ──
            // 用旧实现同一套判定（时间窗 + 目标键，见 `fadeLineClickGesture`）：
            // 位置无关——包络线很细，用户两次点击很难落在同一像素上，按位置判双击
            // 会经常失效。循环修饰键按住时循环优先，双击让位（与旧实现一致）。
            const fadeCycleHeld = isFadeShapeCycleModifierHeld(
                data().keybindings.fadeShapeCycle,
                event,
            );
            if (
                hit.region === "fade-in-corner" ||
                hit.region === "fade-out-corner" ||
                hit.region === "crossfade-grip"
            ) {
                const isGrip = hit.region === "crossfade-grip";
                const pressKey = isGrip
                    ? `${hit.clip.id}:${hit.partnerClipId ?? ""}:grip`
                    : `${hit.clip.id}:${hit.region}`;
                if (!fadeCycleHeld && noteFadeLinePointerDown(pressKey) === "double") {
                    // 抓手 = 同时重置两侧；包络线**本体** = 只重置该侧；
                    // 区域边缘竖线不参与（旧实现的 `zone.line` 门槛）。
                    const sides = isGrip
                        ? hit.partnerClipId === undefined
                            ? null
                            : [
                                  { clipId: hit.partnerClipId, isOut: true },
                                  { clipId: hit.clip.id, isOut: false },
                              ]
                        : hit.fadeIsLine === true
                          ? [{ clipId: hit.clip.id, isOut: hit.region === "fade-out-corner" }]
                          : null;
                    const fadeReadOnly =
                        interactions?.isClipFadeCurvatureReadOnly?.(hit.clip.id) ??
                        interactions?.fadeCurvatureReadOnly;
                    if (sides !== null && !fadeReadOnly) {
                        event.preventDefault();
                        interactions?.onResetFadeCurvature?.(sides);
                        return;
                    }
                }
            }

            if (isDoubleClick) {
                // 名称区双击 → 重命名；旋钮双击 → 重置 0 dB；增益 / 速率徽标双击 →
                // 行内编辑。clip **主体**双击**不再**创建参数编辑器选区——它极易与
                // 「选中 clip」的多次点击误触混淆，且会顺带把复制/剪切的焦点切到参数
                // 编辑器侧，干扰 clip 自身的复制/剪切。因此主体双击降级为一次普通
                // 点击，继续往下走选中 / 拖拽逻辑（handled = false 时不在此返回）。
                // 「在参数编辑器内为 Clip 创建选区」统一改由按住 `modifier.clipRangeToParamSelection`
                // （默认 Alt）的右键单击手势承担（见右键手势 finalize 处）。
                //
                // 阻止默认动作：否则浏览器会把焦点移到被点击的容器上，而重命名输入框
                // 是在本次 pointerdown 内同步挂载的——刚聚焦就被夺走焦点，其 onBlur
                // 会把这次编辑当作"点开又点走"立刻取消。
                event.preventDefault();
                const anchor = screenAnchor(event.clientX, event.clientY);
                const control = resolveHeaderControl(hit);
                let handled = true;
                if (control === "name") {
                    interactions?.onRenameClipStart?.(hit.clip.id, anchor.x, anchor.y);
                } else if (control === "gain-knob") {
                    // 双击旋钮 = 恢复 0 dB（手册：「双击恢复为 0 dB」）。
                    interactions?.onGainReset?.(hit.clip.id);
                } else if (control === "identity") {
                    // 双击 chip 与单击同义（幂等）。
                    interactions?.onMidiChipActivate?.(hit.clip.id);
                } else if (control === "gain-label" || control === "rate-label") {
                    // 双击徽标 = 原地输入数值（手册：「双击徽标即可在原位置输入数值」）。
                    interactions?.onBadgeEditStart?.(
                        hit.clip.id,
                        control === "gain-label" ? "gain" : "rate",
                        anchor.x,
                        anchor.y,
                    );
                } else {
                    // clip 主体双击：先问面板（MIDI Clip 打开音符编辑器），
                    // 没有任何接管者时仍退回普通点击。
                    handled = interactions?.onClipDoubleClick?.({ clipId: hit.clip.id }) === true;
                }
                if (handled) return;
            }

            // ── header 控件级分派 ──
            // 位于双击判定之后：双击优先级更高（名称区双击进入重命名，而不是
            // 触发一次"开始编辑"再被双击覆盖）。
            const control = resolveHeaderControl(hit);
            if (control !== null) {
                // 阻止默认动作（焦点转移）：行内编辑输入框是在本次 pointerdown 内
                // 同步挂载并自动聚焦的，浏览器随后把焦点移到容器会让它立刻失焦，
                // 表现为"点了标签但输入框一闪即消"。`name` 不消费（要继续走选中 /
                // 拖拽），因此只对真正被消费的控件生效。
                if (control !== "name") event.preventDefault();
                if (control === "gain-knob") {
                    // 音量旋钮 = **拖动调值**（旧实现 3px 起手阈值），双击重置 0 dB。
                    // 单击不做任何事（手册：「音量旋钮依然可以直接上下拖动，双击恢复为
                    // 0 dB」；数值输入在**徽标**上）。
                    //
                    // 双击不需要在这里判定：旋钮属于 clip 命中，双击记录由上方
                    // `lastClipPress` 统一维护，双击分支（`isDoubleClick`）已按
                    // `control === "gain-knob"` 派发 `onGainReset`。这里若再判一次，
                    // 读到的会是**本次**按下（上方刚写过），永远判成双击。
                    gesture = {
                        kind: "gain-drag",
                        clipId: hit.clip.id,
                        startClientX: event.clientX,
                        startClientY: event.clientY,
                        lastDeltaY: 0,
                        started: false,
                    };
                    return;
                }
                // 增益 / 速率徽标：单击不进入编辑（手册：「双击徽标即可在原位置输入
                // 数值」），因此这里只放行——继续往下走选中 / 拖拽，双击在双击分支处理。
                if (
                    control === "mute" ||
                    control === "chain" ||
                    control === "formant" ||
                    control === "identity"
                ) {
                    // 消费型控件：按下**吃掉**事件（不选中、不拖拽），动作延后到松开
                    // 且指针仍在同一控件上时触发——旧实现是 `<button onClick>` 加法
                    // `onPointerDown` 里的 `stopPropagation`。见手势类型里
                    // `headerControl` 的说明。
                    gesture = {
                        kind: "pending-select",
                        startClientX: event.clientX,
                        startClientY: event.clientY,
                        clipId: hit.clip.id,
                        region: hit.region,
                        headerControl: control,
                        cycleHeld: false,
                        startPointerSec: 0,
                        startPxPerSec: scroll.get().pxPerSec,
                        startContentY: 0,
                        originStartSec: hit.clip.startSec,
                        originTrackId: hit.clip.trackId,
                        lengthSec: hit.clip.lengthSec,
                        originFadeSec: 0,
                        originSnapOffsetSec: 0,
                        inactiveTakeId: null,
                        pressSec: hit.sec,
                        selectionMods: resolveSelectionMods(event),
                    };
                    try {
                        container.setPointerCapture(event.pointerId);
                    } catch {
                        // 捕获失败不影响手势（window 上的 move 监听仍会收到事件）。
                    }
                    return;
                }
                // `name`：单击仍走选中 / 拖拽（只有双击才重命名），继续往下走。
            }

            const rect = container.getBoundingClientRect();
            const view = scroll.get();
            // 淡变角需要当前的淡变长度：命中索引只带几何字段，这里按 region
            // 决定取哪一侧，避免把手势升级时的分支判断散落到多处。
            const fadeSide: FadeSide | null =
                hit.region === "fade-in-corner"
                    ? "in"
                    : hit.region === "fade-out-corner"
                      ? "out"
                      : null;
            const clipInfo =
                fadeSide === null
                    ? undefined
                    : data().clips.find((item) => item.id === hit.clip.id);
            gesture = {
                kind: "pending-select",
                startClientX: event.clientX,
                startClientY: event.clientY,
                clipId: hit.clip.id,
                overlapClickClipId,
                region: hit.region,
                partnerClipId: hit.partnerClipId,
                fromOverlapRegion: hit.fromOverlapRegion === true,
                headerControl: null,
                // 循环修饰键只在淡变控件 / 抓手上起作用（其他分区的单击语义不变）。
                cycleHeld:
                    fadeCycleHeld &&
                    (hit.region === "fade-in-corner" ||
                        hit.region === "fade-out-corner" ||
                        hit.region === "crossfade-grip"),
                startPointerSec: pointerSecAt({
                    scrollLeftPx: view.scrollLeft,
                    pxPerSec: view.pxPerSec,
                    clientX: event.clientX,
                    rectLeft: rect.left,
                }),
                startContentY: view.scrollTop + (event.clientY - rect.top),
                startPxPerSec: view.pxPerSec,
                originStartSec: hit.clip.startSec,
                originTrackId: hit.clip.trackId,
                lengthSec: hit.clip.lengthSec,
                // 淡变角拖拽的**起点长度** = **生效**淡变（自动交叉淡化 > 0 时它赢），
                // 而不是手动值。旧实现 `useEditDrag` 的 `basefadeInSec` 同源：
                // 用户看到的是自动交叉淡化那条包络线，从它开始拖才不会"一跳到底"。
                originFadeSec:
                    fadeSide === "in"
                        ? effectiveFadeSec(clipInfo?.fadeInSec, clipInfo?.autoFadeInSec)
                        : fadeSide === "out"
                          ? effectiveFadeSec(clipInfo?.fadeOutSec, clipInfo?.autoFadeOutSec)
                          : 0,
                // 吸附偏移直接取命中索引里的值（与 hitTest 判定手柄位置用的是
                // 同一份数据，不另查一次 `data().clips`——两份来源迟早漂移）。
                originSnapOffsetSec:
                    hit.region === "snap-offset-handle"
                        ? Math.max(0, Number(hit.clip.snapOffsetSec) || 0)
                        : 0,
                inactiveTakeId: resolveInactiveTakeIdAtPress(hit, event),
                pressSec: hit.sec,
                selectionMods: resolveSelectionMods(event),
            };
            primeSelectionOnPress(
                overlapClickClipId ?? hit.clip.id,
                hit.region,
                gesture.kind === "pending-select" ? gesture.selectionMods : null,
                event.clientX,
                hit.fromOverlapRegion === true,
            );
        } else {
            // 空白按下 = seek。双击空白**不再**创建 MIDI 片段：本项目的工作流
            // 重心是人声编辑，新建片段走显式入口（工具栏 / 菜单 / 对话框）。
            gesture = {
                kind: "seek",
                startClientX: event.clientX,
                startClientY: event.clientY,
                dragging: false,
            };
            // 空白按下：连同**指针所在轨道**一起交给面板——「清空选中 + 按设置
            // 切换当前轨道」是旧实现 pointerdown 捕获分支的语义，不能在面板侧
            // 从 sec 反推（轨道要靠 clientY 换算）。
            //
            // 阶段是 `"press"`：播放中面板据此**不写播放头**（闪回防护），
            // 只执行选中语义；非播放态仍按下即跳转（既有行为）。
            interactions?.onSeek?.(hit.sec, "press", hit.trackId);
        }
        try {
            container.setPointerCapture(event.pointerId);
        } catch {
            // 捕获失败不影响手势（window 上的 move 监听仍会收到事件）。
        }
    }

    /**
     * 悬停光标与淡变浮标：按命中分区设置（光标取值与旧实现一致）。
     *
     * 特殊说明：只在**无手势**时更新——手势期间的光标由 `onGesturePointerMove`
     * 按手势类型设置，否则普通移动会把手势光标覆盖掉（表现为"拖拽时又变回箭头"）。
     * 浮标同理：拖拽中由 AppTooltip 的 pin 语义接管，这里只在空闲悬停时发布。
     *
     * @param event 指针事件。
     * @returns 无返回值。
     */
    function updateHoverCursor(event: PointerEvent): void {
        if (gesture.kind !== "none" || middlePanDispose !== null) {
            // 手势期间的移动不进悬停链；顺手清空指针签名，让手势结束后的第一次
            // 移动必然重算（手势已改变场景，旧签名对应的悬停结果是过期的）。
            // 内容签名同理失效：手势期间发布的浮标是**拖动变体**（增益 / 吸附偏移 /
            // 淡变带 `[增量]`），手势结束后必须重发一次悬停变体，否则增量会一直留在
            // 气泡上。**两条通道都要失效**：淡变分支只在键变化时才发布，若不失效它
            // 会先被"清淡变以外浮标"清空、又因键相同而不再重发 —— 表现为"松手后淡变
            // ToolTip 直接消失"。用哨兵而不是空串 —— 理由见 `HOVER_KEY_STALE`。
            lastHoverPointerKey = "";
            lastClipHoverKey = HOVER_KEY_STALE;
            lastFadeHoverKey = HOVER_KEY_STALE;
            return;
        }
        const pointerKey = `${event.clientX},${event.clientY},${event.buttons},${event.altKey},${event.ctrlKey},${event.metaKey},${event.shiftKey}`;
        if (pointerKey === lastHoverPointerKey) return;
        lastHoverPointerKey = pointerKey;
        // 【滚动条区域不是内容】轨道 / thumb 是容器子元素，指针事件会冒泡到这里；
        // 按坐标命中测试会把滚动条底下的 clip / 淡变控件当成命中对象 —— 光标变
        // 手势、浮标跟着弹出，而这块区域此刻只该与滚动条交互。指针落在滚动条
        // 元素上时按"空白"处理：清悬停环与浮标、光标 default（thumb 的抓取光标
        // 由其自身 CSS 提供）。`data-hs-scrollbar` 见 TimelineKernelView 的 JSX。
        const eventTarget = event.target;
        if (eventTarget instanceof Element && eventTarget.closest("[data-hs-scrollbar]")) {
            publishFadeHover(
                { kind: "empty", sec: 0, trackId: null, trackIndex: -1 },
                event.clientX,
                event.clientY,
                null,
            );
            if (container.style.cursor !== "default") container.style.cursor = "default";
            return;
        }
        const hit = hitAt(event.clientX, event.clientY);
        // header 控件只解析一次：`resolveHeaderControl` 内部要构建 clip 头部样式
        //（含 `measureText`），光标判定与浮标发布共用同一结果，不重复算。
        const headerControl = hit.kind === "clip" ? resolveHeaderControl(hit) : null;
        // 默认分区（body / header）**不设抓取光标**。
        //
        // 旧实现的 clip 本体（`ClipItem` 根元素）与 header（名称 / 徽标）都没有
        // cursor 类，只有边缘与淡变手柄设了 resize —— 继承下来就是 default。
        // 给整块 clip 挂 `grab` 会让「可拖拽」这一个提示盖过其它更具体的语义
        // （header 上的静音 / 共振峰按钮、名称、增益速率标签各有自己的交互），
        // 既与旧实现不一致，也让用户看不出哪些位置是可点的控件。
        let cursor = "default";
        if (hit.kind === "clip") {
            const kb = data().keybindings;
            switch (hit.region) {
                case "left-edge":
                case "right-edge":
                    // 按住拉伸修饰键 = 这条边拖出去是**拉伸**（改速率），光标因此
                    // 换成 `col-resize`；否则是裁短 / 延长（`ew-resize`）。与旧实现
                    // `ClipEdgeHandles` 同一取值。
                    cursor =
                        kb.clipStretch !== null && isModifierActive(kb.clipStretch, event)
                            ? "col-resize"
                            : "ew-resize";
                    break;
                case "fade-in-corner":
                    cursor =
                        kb.fadeCurvatureDrag !== null &&
                        isModifierActive(kb.fadeCurvatureDrag, event)
                            ? "move"
                            : "nwse-resize";
                    break;
                case "fade-out-corner":
                    cursor =
                        kb.fadeCurvatureDrag !== null &&
                        isModifierActive(kb.fadeCurvatureDrag, event)
                            ? "move"
                            : "nesw-resize";
                    break;
                case "snap-offset-handle":
                    // 与旧实现的握把一致（`ClipItem` 的 SnapOffset 命中区）。
                    cursor = "ew-resize";
                    break;
                default:
                    // header 控件：旋钮可竖直拖动、徽标可双击改数值——两者都有
                    // 自己的光标（旧实现 `ClipHeader` 同源）。其余仍是 default。
                    if (headerControl === "gain-knob") {
                        cursor = "ns-resize";
                    } else if (headerControl === "gain-label" || headerControl === "rate-label") {
                        cursor = "text";
                    }
                    break;
            }
        }
        if (container.style.cursor !== cursor) container.style.cursor = cursor;
        publishFadeHover(hit, event.clientX, event.clientY, headerControl);
    }

    /**
     * 淡变浮标的悬停发布（内容由面板拼装）。
     *
     * 流程：命中分区为淡变控件 → 回调面板发布内容到内核容器（AppTooltip 载体）；
     * 否则回调 `null` 让面板清空内容（浮标随之消失）。
     *
     * 特殊说明：**只在命中身份变化时回调**（`lastFadeHoverKey` 去重）。指针沿包络线
     * 移动会命中相邻的不同采样块，身份不变却逐帧回调会让面板每帧重建浮标内容、
     * 位置抖动；AppTooltip 自己按指针位置跟随（既有 hover 语义）。
     *
     * @param hit 命中结果。
     * @param clientX 指针视口坐标 x。@param clientY 指针视口坐标 y。
     * @param headerControl 调用方已解析的 header 控件（`updateHoverCursor` 里
     *   光标判定已经算过一次，避免 `resolveHeaderControl` 的样式构建重复执行；
     *   命中不是 clip 时传 null）。
     * @returns 无返回值。
     */
    function publishFadeHover(
        hit: KernelHit,
        clientX: number,
        clientY: number,
        headerControl: ClipHeaderControl,
    ): void {
        const isFadeTarget =
            hit.kind === "clip" &&
            (hit.region === "fade-in-corner" ||
                hit.region === "fade-out-corner" ||
                hit.region === "crossfade-grip");

        // ── 非淡变：按需发布 clip 浮标内容 ──
        // 分区 + header 控件 + clip 三者共同决定文案，任一变化才重发（理由见
        // `onClipHover` 的说明：逐帧重发会让浮标重建、位置抖动）。
        const hoverControl = hit.kind === "clip" ? headerControl : null;
        const clipKey =
            hit.kind !== "clip" ? "" : `${hit.clip.id}:${hit.region}:${hoverControl ?? ""}`;
        if (!isFadeTarget) {
            if (lastFadeHoverKey !== "") {
                lastFadeHoverKey = "";
                interactions?.onFadeHover?.(null, clientX, clientY);
            }
            if (clipKey !== lastClipHoverKey) {
                lastClipHoverKey = clipKey;
                // 悬停提示环：身份变化才重绘（细节层要重画那一圈描边）。
                const nextHovered = hit.kind === "clip" ? hit.clip.id : null;
                if (nextHovered !== hoveredClipId) {
                    hoveredClipId = nextHovered;
                    sceneDirty = true;
                    loop.invalidate();
                }
                interactions?.onClipHover?.(
                    hit.kind === "clip"
                        ? {
                              clipId: hit.clip.id,
                              region: hit.region,
                              headerControl: hoverControl,
                          }
                        : null,
                );
            }
            return;
        }

        // 淡变控件：清淡变以外的浮标，再发布淡变富内容。
        if (lastClipHoverKey !== "") {
            lastClipHoverKey = "";
            interactions?.onClipHover?.(null);
        }
        if (interactions?.onFadeHover === undefined) return;
        const isGrip = hit.kind === "clip" && hit.region === "crossfade-grip";
        const key =
            hit.kind !== "clip"
                ? ""
                : isGrip
                  ? `${hit.partnerClipId ?? ""}:${hit.clip.id}:grip`
                  : `${hit.clip.id}:${hit.region}`;
        if (key === lastFadeHoverKey) return;
        lastFadeHoverKey = key;
        if (hit.kind !== "clip") return;
        interactions.onFadeHover(
            {
                clipId: hit.clip.id,
                side: hit.region === "fade-out-corner" ? "out" : "in",
                isLine: hit.fadeIsLine !== false,
                partnerClipId: isGrip ? hit.partnerClipId : undefined,
            },
            clientX,
            clientY,
        );
    }

    /** 左键手势的移动处理（中键平移由 onPanPointerMove 单独负责）。 */
    function onGesturePointerMove(event: PointerEvent): void {
        if (gesture.kind === "seek" && !gesture.dragging) {
            const dx = event.clientX - gesture.startClientX;
            const dy = event.clientY - gesture.startClientY;
            if (dx * dx + dy * dy >= DRAG_THRESHOLD_PX * DRAG_THRESHOLD_PX) {
                gesture.dragging = true;
            }
        }
        // 记录指针位置并确保边缘自动滚屏循环在跑（仅横向位置类手势，见
        // `shouldAutoScrollForGesture`）。必须在分派**之前**调用：循环用的是
        // 最近一次指针事件，晚记录会让本帧按旧位置判定边缘。
        noteDragAutoScrollPointer(event);
        // 手势光标（与旧实现取值一致）：拖拽 grab→grabbing、trim/fade 用 resize、
        // 框选用 crosshair。
        if (gesture.kind === "clip-drag") {
            container.style.cursor = "grabbing";
        } else if (gesture.kind === "clip-trim") {
            container.style.cursor = "ew-resize";
        } else if (gesture.kind === "clip-fade") {
            container.style.cursor = gesture.side === "in" ? "nwse-resize" : "nesw-resize";
        } else if (gesture.kind === "crossfade-grip") {
            // 抓手是水平移动双方边缘，光标与旧实现的 crossfade_edges 一致。
            container.style.cursor = "ew-resize";
        } else if (gesture.kind === "box-select") {
            container.style.cursor = "crosshair";
        }
        // seek / 框选的分派**只保留在末尾的穷尽性表里**（`resolveMoveDispatch`）：
        // 这里再判一次会让同一帧重复派发。
        if (gesture.kind === "pending-select") {
            // 消费型 header 控件（静音 / 锁链 / 共振峰）：按下已吃掉事件，**永不升级**
            // 为拖拽（旧实现的按钮在 pointerdown 里 stopPropagation）。松开时再判定
            // 指针是否仍在同一控件上。
            if (gesture.headerControl !== null) return;
            const dx = event.clientX - gesture.startClientX;
            const dy = event.clientY - gesture.startClientY;
            // 阈值按命中来源分档：重叠区内用旧实现 `OverlapEditLayer` 的 9px，
            // 其余分区用 `ClipItem` / `ClipEdgeHandles` / `FadeHitLayer` 的 3px
            // （内核原先一律 4px，两侧都不对）。
            const thresholdPx =
                gesture.fromOverlapRegion === true ? OVERLAP_DRAG_THRESHOLD_PX : DRAG_THRESHOLD_PX;
            if (dx * dx + dy * dy < thresholdPx * thresholdPx) return;
            if (
                gesture.overlapClickClipId !== undefined &&
                gesture.overlapClickClipId !== gesture.clipId
            ) {
                primeSelectionOnPress(
                    gesture.clipId,
                    gesture.region,
                    gesture.selectionMods,
                    gesture.startClientX,
                    gesture.fromOverlapRegion === true,
                );
            }
            // 发生拖拽 → 双击待定记录失效：否则"拖拽后落点回位"（第二次按下
            // 恰好落在首次按下附近）会被误判成双击（旧实现同样在拖拽分支清空）。
            lastClipPress = null;
            // 交叉点抓手最先判：它在重叠区里优先级最高（旧实现给抓手显式
            // zIndex 400，注释写明「应高于所有淡入淡出/边缘控件」）。
            if (gesture.region === "crossfade-grip") {
                if (gesture.partnerClipId === undefined) {
                    // 理论上不会发生（region 由重叠解析连同 partner 一起给出）；
                    // 真出现就放弃这次手势，而不是拿单个 clip 去移动双方边缘。
                    gesture = { kind: "none" };
                    return;
                }
                gesture = {
                    kind: "crossfade-grip",
                    earlierClipId: gesture.partnerClipId,
                    laterClipId: gesture.clipId,
                    startPointerSec: gesture.startPointerSec,
                    lastDeltaSec: Number.NaN,
                    lastClientY: Number.NaN,
                };
                applyCrossfadeGripPreview(event);
                return;
            }
            // SnapOffset 手柄：优先级仅次于交叉点抓手（旧实现 z-400 抓手 >
            // z-70 手柄 > z-65 淡变角 > z-60 边缘）。
            if (gesture.region === "snap-offset-handle") {
                gesture = {
                    kind: "snap-offset-drag",
                    clipId: gesture.clipId,
                    startPointerSec: gesture.startPointerSec,
                    startClientX: gesture.startClientX,
                    originOffsetSec: gesture.originSnapOffsetSec,
                    lengthSec: gesture.lengthSec,
                    lastOffsetSec: Number.NaN,
                };
                applySnapOffsetPreview(event);
                return;
            }
            // 超过阈值：按按下时的命中分区升级——淡变角 → fade、边缘 → trim、
            // 其余 → 拖拽移动。淡变角与边缘在水平方向重叠，命中层已按竖直方向
            // 切分（见 hitTest 的 ClipHitRegion 注释），这里只需按 region 分派。
            if (gesture.region === "fade-in-corner" || gesture.region === "fade-out-corner") {
                gesture = {
                    kind: "clip-fade",
                    clipId: gesture.clipId,
                    side: gesture.region === "fade-in-corner" ? "in" : "out",
                    startPointerSec: gesture.startPointerSec,
                    originFadeSec: gesture.originFadeSec,
                    lengthSec: gesture.lengthSec,
                    lastDeltaSec: Number.NaN,
                    lastFadeSec: gesture.originFadeSec,
                    lastClientY: Number.NaN,
                };
                applyFadePreview(event);
                return;
            }
            const isEdge = gesture.region === "left-edge" || gesture.region === "right-edge";
            if (isEdge) {
                gesture = {
                    kind: "clip-trim",
                    clipId: gesture.clipId,
                    edge: gesture.region === "left-edge" ? "left" : "right",
                    startPointerSec: gesture.startPointerSec,
                    startPxPerSec: gesture.startPxPerSec,
                    originStartSec: gesture.originStartSec,
                    originLengthSec: gesture.lengthSec,
                    lastDeltaSec: Number.NaN,
                    lastStartSec: gesture.originStartSec,
                    lastLengthSec: gesture.lengthSec,
                };
                applyTrimPreview(event);
                return;
            }
            const originTrackId = gesture.originTrackId;
            gesture = {
                kind: "clip-drag",
                clipId: gesture.clipId,
                startPointerSec: gesture.startPointerSec,
                startPxPerSec: gesture.startPxPerSec,
                startContentY: gesture.startContentY,
                startClientX: gesture.startClientX,
                originStartSec: gesture.originStartSec,
                originTrackId,
                lengthSec: gesture.lengthSec,
                lastDeltaSec: 0,
                lastRawDeltaSec: 0,
                lastTargetTrackId: originTrackId,
            };
            applyDragPreview(event);
            return;
        }
        // 已升级手势的逐帧分派走**穷尽性表**（`resolveMoveDispatch`）。
        //
        // 【为什么不再手写 if 链】旧实现是一串 `if (gesture.kind === …)`，没有任何
        // 穷尽性保障：`snap-offset-drag` 就是漏掉的那一种（9 种里唯一缺失），
        // 于是吸附偏移 ◣ 手柄的预览只在跨越 4px 阈值时发生一次、随即冻结
        // —— 用户报告为「对齐标记无法正确的被移动」。抽表后由
        // `moveDispatch.test.ts` 对全集做表驱动断言，漏登记会直接测试失败。
        dispatchMovePreview(event);
    }

    /**
     * 计算并派发一次 trim 预览（拖拽边缘期间每帧调用）。
     *
     * 流程：内容坐标位移 → `resolveTrimEdge`（新起始时间 + 新长度 + 最小长度
     * 钳制）→ 与上次值比较去重 → 回调。
     *
     * @param event 指针事件。
     * @returns 无返回值。
     */
    function applyTrimPreview(event: PointerEvent): void {
        if (gesture.kind !== "clip-trim") return;
        const rect = container.getBoundingClientRect();
        const view = scroll.get();
        const result = resolveTrimEdge({
            edge: gesture.edge,
            deltaContentXPx: deltaSecToContentPx(
                anchoredDeltaSec({
                    // 锚点 = 被拖的**那条边**：左边缘就是 clip 起点，右边缘是起点+长度。
                    // 拖拽中被抓住的正是这条边，它必须始终贴在光标下的同一处。
                    anchorSec:
                        gesture.edge === "left"
                            ? gesture.originStartSec
                            : gesture.originStartSec + gesture.originLengthSec,
                    startPointerSec: gesture.startPointerSec,
                    startPxPerSec: gesture.startPxPerSec,
                    pointerSec: pointerSecAt({
                        scrollLeftPx: view.scrollLeft,
                        pxPerSec: view.pxPerSec,
                        clientX: event.clientX,
                        rectLeft: rect.left,
                    }),
                    pxPerSec: view.pxPerSec,
                }),
                view.pxPerSec,
            ),
            pxPerSec: view.pxPerSec,
            startSec: gesture.originStartSec,
            lengthSec: gesture.originLengthSec,
            // 最小长度 0（旧实现 `useEditDrag` 的 `minLen = 0.0`，可裁到极限）；
            // 右边界**不**钳到工程末端——越界由 `moveClipStart` 自动扩展工程时长。
            minLengthSec: 0,
        });
        if (result.deltaSec === gesture.lastDeltaSec) return;
        gesture.lastDeltaSec = result.deltaSec;
        gesture.lastStartSec = result.startSec;
        gesture.lastLengthSec = result.lengthSec;
        interactions?.onTrimPreview?.({
            clipId: gesture.clipId,
            edge: gesture.edge,
            startSec: result.startSec,
            lengthSec: result.lengthSec,
            deltaSec: result.deltaSec,
            modifiers: dragModifiersOf(event),
        });
    }

    /**
     * 计算并派发一次淡变角预览（拖拽角部期间每帧调用）。
     *
     * 流程：内容坐标位移 → `resolveFadeDrag`（方向按侧翻转 + 钳制到 clip 长度）
     * → 与上次值比较去重 → 回调。
     *
     * @param event 指针事件。
     * @returns 无返回值。
     */
    /**
     * 交叉点抓手的拖拽预览。
     *
     * 语义（与旧实现 `crossfade_edges` 一致）：拖动抓手 = 同时把前一个 clip 的
     * 右缘与后一个 clip 的左缘按**同一位移**移动，因此重叠长度不变（手动 /
     * 自动淡变长度都不受影响）。
     *
     * 内核只给位移，具体几何（谁的长度加减多少）由面板按预览原点换算——与
     * trim / fade 同一条分工。
     *
     * @param event 指针事件。
     * @returns 无返回值。
     */
    /**
     * 曲率拖拽的几何环境：把指针 y 映射到**该行 body 内**的归一化增益（1 = 包络基线）。
     *
     * 行下标由 clip 的轨道解析——淡变类手势本身不携带行号（它们由 `pending-select`
     * 升级而来，只带 region 与几何）。单侧淡变与交叉点两侧**共用**这一份环境：交叉
     * 点的两个 clip 必在同一轨道，几何完全一致。
     *
     * @param clipId 目标 clip（取它所在的行）。
     * @param event 指针事件。
     * @param contentX 指针的内容坐标 x（用于换算 `pointerSec`）。
     * @returns 环境；行高非法时退化为 1px body（不抛错，求解器会自行钳制 gain）。
     */
    function curveEnvAt(
        clipId: string,
        event: PointerEvent,
        contentX: number,
    ): { clientY: number; envTopClientY: number; bodyHeightPx: number; pointerSec: number } {
        const rect = container.getBoundingClientRect();
        const view = scroll.get();
        const d = data();
        const clip = d.clips.find((item) => item.id === clipId);
        const trackIndex =
            clip === undefined ? -1 : d.tracks.findIndex((track) => track.id === clip.trackId);
        const rowTop = rect.top - view.scrollTop + Math.max(0, trackIndex) * view.rowHeight;
        return {
            clientY: event.clientY,
            envTopClientY: rowTop + CLIP_HEADER_HEIGHT,
            bodyHeightPx: Math.max(1, view.rowHeight - CLIP_BODY_PADDING_Y - CLIP_HEADER_HEIGHT),
            pointerSec: contentX / Math.max(1e-9, view.pxPerSec),
        };
    }

    function applyCrossfadeGripPreview(event: PointerEvent): void {
        if (gesture.kind !== "crossfade-grip") return;
        const rect = container.getBoundingClientRect();
        const view = scroll.get();
        // 【为什么这里仍用纯时间位移】抓取点就是抓手本身（十几像素宽的小控件），
        // 抓取偏移可忽略；而"抓手的锚点"（两段的重叠边界）没有进手势快照，
        // 猜一个只会引入新错误。见 `anchoredDeltaSec` 的说明。
        const deltaSec = dragDeltaSec(
            gesture.startPointerSec,
            pointerSecAt({
                scrollLeftPx: view.scrollLeft,
                pxPerSec: view.pxPerSec,
                clientX: event.clientX,
                rectLeft: rect.left,
            }),
        );
        // 【去重键必须把「曲率模式」算进来】按 `modifier.fadeCurvatureDrag`（默认 Alt）
        // 拖拽时改的是**曲率**：求解输入是指针的 **Y**，X 不参与。只按 X 去重会让纵向
        // 拖动只在 X 恰好变化的那几帧才派发预览——用户报告为"拖拽一顿一顿的"。
        const kb = data().keybindings;
        const curvatureMode =
            kb.fadeCurvatureDrag !== null && isModifierActive(kb.fadeCurvatureDrag, event);
        if (
            deltaSec === gesture.lastDeltaSec &&
            (!curvatureMode || event.clientY === gesture.lastClientY)
        ) {
            return;
        }
        gesture.lastDeltaSec = deltaSec;
        gesture.lastClientY = event.clientY;
        interactions?.onCrossfadeGripPreview?.({
            earlierClipId: gesture.earlierClipId,
            laterClipId: gesture.laterClipId,
            deltaSec,
            // 修饰键必须透出：按住 `modifier.crossfadeGrip`（默认 Ctrl/⌘）= **反向**
            // 模式（两侧相向移动、重叠变化、淡变按比例缩放），语义与同向完全不同；
            // 按住 `modifier.fadeCurvatureDrag`（默认 Alt）= **曲率**模式（两侧包络线
            // 各解自己的曲率，边缘位置与长度都不动）。
            modifiers: dragModifiersOf(event),
            // 曲率模式用**指针的绝对内容位置**解包络线（与滚动/缩放同源、实时换算）。
            curveEnv: curveEnvAt(
                gesture.earlierClipId,
                event,
                view.scrollLeft + (event.clientX - rect.left),
            ),
        });
    }

    function applyFadePreview(event: PointerEvent): void {
        if (gesture.kind !== "clip-fade") return;
        const rect = container.getBoundingClientRect();
        const view = scroll.get();
        const result = resolveFadeDrag({
            side: gesture.side,
            // 【为什么这里仍用纯时间位移】同交叉点抓手：抓取点是十几像素宽的淡变角
            // 控件本身，抓取偏移可忽略（见 `anchoredDeltaSec`）。
            deltaContentXPx: deltaSecToContentPx(
                dragDeltaSec(
                    gesture.startPointerSec,
                    pointerSecAt({
                        scrollLeftPx: view.scrollLeft,
                        pxPerSec: view.pxPerSec,
                        clientX: event.clientX,
                        rectLeft: rect.left,
                    }),
                ),
                view.pxPerSec,
            ),
            pxPerSec: view.pxPerSec,
            currentSec: gesture.originFadeSec,
            lengthSec: gesture.lengthSec,
        });
        // 【去重键必须把「曲率模式」算进来】按 `modifier.fadeCurvatureDrag`（默认 Alt）
        // 拖拽时改的是**曲率**：求解输入是指针的 **Y**，X 不参与。只按 X 去重会让纵向
        // 拖动只在 X 恰好变化的那几帧才派发预览——与 `crossfade-grip` 的同款修复。
        const kb = data().keybindings;
        const curvatureMode =
            kb.fadeCurvatureDrag !== null && isModifierActive(kb.fadeCurvatureDrag, event);
        if (
            result.deltaSec === gesture.lastDeltaSec &&
            (!curvatureMode || event.clientY === gesture.lastClientY)
        ) {
            return;
        }
        gesture.lastDeltaSec = result.deltaSec;
        gesture.lastFadeSec = result.fadeSec;
        gesture.lastClientY = event.clientY;
        const fadeClipId = gesture.clipId;
        interactions?.onFadePreview?.({
            clipId: fadeClipId,
            side: gesture.side,
            fadeSec: result.fadeSec,
            deltaSec: result.deltaSec,
            modifiers: dragModifiersOf(event),
            // 曲率模式同上：绝对内容位置，实时换算。
            curveEnv: curveEnvAt(fadeClipId, event, view.scrollLeft + (event.clientX - rect.left)),
        });
    }

    /**
     * 计算并派发一次音量旋钮拖拽预览（拖拽期间每帧调用）。
     *
     * 流程：先判起手阈值（3px，与旧实现一致）→ 取**相对按下点**的竖直位移 →
     * 与上次值比较去重 → 回调。
     *
     * 特殊说明：内核只给竖直位移（CSS px）——dB 换算（`CLIP_GAIN_DRAG_DB_PER_PX`）、
     * 精细调整修饰键、±12dB 钳制与批量应用都在面板侧（与「内核只做几何」的既有分工一致）。
     *
     * @param event 指针事件。
     * @returns 无返回值。
     */
    function applyGainPreview(event: PointerEvent): void {
        if (gesture.kind !== "gain-drag") return;
        if (!gesture.started) {
            const dx = event.clientX - gesture.startClientX;
            const dy = event.clientY - gesture.startClientY;
            if (dx * dx + dy * dy < GAIN_DRAG_THRESHOLD_PX * GAIN_DRAG_THRESHOLD_PX) return;
            gesture.started = true;
        }
        const deltaY = event.clientY - gesture.startClientY;
        if (deltaY === gesture.lastDeltaY) return;
        gesture.lastDeltaY = deltaY;
        interactions?.onGainDragPreview?.({
            clipId: gesture.clipId,
            deltaYPx: deltaY,
            modifiers: dragModifiersOf(event),
        });
    }

    /**
     * 计算并派发一次吸附偏移预览（拖拽期间每帧调用）。
     *
     * 与旧实现同源：位移按 `pxPerSec` 换算为秒，叠加在按下时的偏移上。**不在此处
     * 吸附、也不钳制**——吸附引擎与边界都在面板侧（见 `onSnapOffsetPreview`）。
     *
     * @param event 指针事件。
     */
    function applySnapOffsetPreview(event: PointerEvent): void {
        if (gesture.kind !== "snap-offset-drag") return;
        // 起手阈值：旧实现 `useSnapOffsetDrag` 要求**水平**位移 >= 2px 才算拖拽
        // （`lastOffsetSec` 仍为 NaN 表示尚未起手）。纯纵向移动是 no-op ——
        // 否则上下抖一下就会写后端并留下一个撤销步。
        if (
            !Number.isFinite(gesture.lastOffsetSec) &&
            Math.abs(event.clientX - gesture.startClientX) < 2
        ) {
            return;
        }
        const rect = container.getBoundingClientRect();
        const view = scroll.get();
        // 【为什么这里仍用纯时间位移】同交叉点抓手：抓取点是 ◣ 手柄本身，抓取偏移
        // 可忽略；且 `originOffsetSec` 是**时长**而非位置，其锚点（clip 起点 + 偏移）
        // 未进快照（见 `anchoredDeltaSec`）。
        const deltaSec = dragDeltaSec(
            gesture.startPointerSec,
            pointerSecAt({
                scrollLeftPx: view.scrollLeft,
                pxPerSec: view.pxPerSec,
                clientX: event.clientX,
                rectLeft: rect.left,
            }),
        );
        const rawOffsetSec = gesture.originOffsetSec + deltaSec;
        if (rawOffsetSec === gesture.lastOffsetSec) return;
        gesture.lastOffsetSec = rawOffsetSec;
        interactions?.onSnapOffsetPreview?.({
            clipId: gesture.clipId,
            rawOffsetSec,
            modifiers: dragModifiersOf(event),
        });
    }

    /**
     * 计算并派发一次拖拽预览（拖拽期间每帧调用）。
     *
     * 流程：内容坐标位移 → `resolveDragDelta`（时间位移，仅下界 0）→
     * 指针行解析落点轨道 → 与上次值比较去重 → 回调。
     *
     * 特殊说明：去重是必要的——调用方每次预览都写 Redux，而 Redux 变更会触发
     * 内核重建几何；不去重时指针静止也会持续重建。
     *
     * @param event 指针事件。
     * @returns 无返回值。
     */
    /**
     * 取修饰键快照（指针 / 键盘事件都带这四个字段）。
     *
     * @param event 事件。
     * @returns 快照，形状与 `isModifierActive` 的 `event` 参数一致。
     */
    function dragModifiersOf(event: {
        ctrlKey: boolean;
        shiftKey: boolean;
        altKey: boolean;
        metaKey: boolean;
    }): KernelDragModifiers {
        // 走 `modifierView`：移动端的虚拟修饰键（屏幕上的芯片）必须与桌面上
        // 按住的 Ctrl 产生**同一份**快照。这里是内核所有拖拽（移动 / 修剪 /
        // 淡变 / 增益 / 交叉淡化抓手）的**唯一**修饰键入口 —— 换掉这一处，
        // 复制拖动、slip 编辑、边缘拉伸在触摸形态下才第一次可达。
        const view = modifierView(event);
        return {
            ctrlKey: view.ctrlKey,
            shiftKey: view.shiftKey,
            altKey: view.altKey,
            metaKey: view.metaKey === true,
        };
    }

    /**
     * 解析「点击选择」的两个修饰键（多选切换 / 范围选择）。
     *
     * 【为什么必须在宿主这里解析】选中语义属于面板（它持有锚点与多选集合），但
     * **「按了什么键」必须在按下那一刻由宿主快照**——收尾时才读事件早就没有
     * 修饰键状态了（指针事件只在按下/移动时携带）。
     *
     * 复用旧实现的 `resolveClipSelectionModifiers`（单一事实来源）：它同时处理
     * 「两个修饰键互斥」与「物理 Alt 旁路」两条规则。各写一份必然分叉——用户把
     * 拉伸绑到 Ctrl/Shift 时，写死 Ctrl 的内核会连选择一起搞错。
     *
     * @param event 指针事件。
     * @returns 面板可直接消费的解析结果。
     */
    function resolveSelectionMods(event: PointerEvent | MouseEvent) {
        const kb = data().keybindings;
        return resolveClipSelectionModifiers({
            // 与 `dragModifiersOf` 同一口径：虚拟修饰键必须参与「多选切换 /
            // 范围选择」的判定，否则手机上永远只能单选。
            event: modifierView(event),
            multiSelectToggleKb: kb.clipMultiSelectToggle ?? { key: "Control" },
            rangeSelectKb: kb.clipRangeSelect ?? { key: "Shift" },
        });
    }

    function applyDragPreview(event: PointerEvent): void {
        if (gesture.kind !== "clip-drag") return;
        const rect = container.getBoundingClientRect();
        const view = scroll.get();
        const d = data();
        const contentY = view.scrollTop + (event.clientY - rect.top);
        const delta = resolveDragDelta({
            deltaContentXPx: deltaSecToContentPx(
                anchoredDeltaSec({
                    // 锚点 = clip 起点：用户抓的是 clip 的**某一点**（可能离起点几百像素），
                    // 那个点必须始终贴在光标下（见 `anchoredDeltaSec`）。
                    anchorSec: gesture.originStartSec,
                    startPointerSec: gesture.startPointerSec,
                    startPxPerSec: gesture.startPxPerSec,
                    pointerSec: pointerSecAt({
                        scrollLeftPx: view.scrollLeft,
                        pxPerSec: view.pxPerSec,
                        clientX: event.clientX,
                        rectLeft: rect.left,
                    }),
                    pxPerSec: view.pxPerSec,
                }),
                view.pxPerSec,
            ),
            pxPerSec: view.pxPerSec,
            startSec: gesture.originStartSec,
            // 不传 projectSec / lengthSec：右移**不再**被工程末端钳制（该上界是
            // 自指边界，会让自动扩展永不触发，表现为"向右拖有隐形边界"）。
            // 工程时长增长交给面板的 moveClipStart 与后端 ensure_project_end_sec。
        });
        /*
         * Target row follows the pointer exactly. There is no row snap and no
         * row highlight: vertical movement only chooses the destination track,
         * while horizontal alignment is owned by the panel's drag-origin snap.
         */
        const rowHeight = Math.max(1, view.rowHeight);
        const rowIndex = Math.min(
            d.tracks.length,
            Math.max(0, Math.floor(Math.max(0, contentY) / rowHeight)),
        );
        const targetTrackId =
            rowIndex >= d.tracks.length
                ? NEW_TRACK_SENTINEL
                : (d.tracks[rowIndex]?.id ?? gesture.lastTargetTrackId);
        const effectiveDeltaSec = delta.deltaSec;
        const effectiveRawDeltaSec = delta.rawDeltaSec;

        if (
            effectiveDeltaSec === gesture.lastDeltaSec &&
            effectiveRawDeltaSec === gesture.lastRawDeltaSec &&
            targetTrackId === gesture.lastTargetTrackId
        ) {
            return;
        }
        gesture.lastDeltaSec = effectiveDeltaSec;
        gesture.lastRawDeltaSec = effectiveRawDeltaSec;
        gesture.lastTargetTrackId = targetTrackId;
        interactions?.onDragPreview?.({
            clipId: gesture.clipId,
            deltaSec: effectiveDeltaSec,
            rawDeltaSec: effectiveRawDeltaSec,
            targetTrackId,
            modifiers: dragModifiersOf(event),
        });
    }

    /**
     * 左键手势收尾。
     *
     * @param event 指针事件。
     * @param cancelled true = 取消（pointercancel / 卸载）：拖拽应回滚而不提交。
     */
    function onGesturePointerUp(event: PointerEvent, cancelled = false): void {
        finalizeActiveGesture(event, cancelled, event.pointerId);
    }

    /**
     * 左键手势的**统一收尾**（pointerup / pointercancel / 窗口失焦共用）。
     *
     * 【为什么失焦必须走这里而不是取消路径】见 `onWindowBlur` 的说明：旧实现
     * `gestureFocusGuard` 的收尾与 pointerup **完全相同**（提交当前值），取消会把
     * 用户已完成的拖动回滚掉。pointerup 与 pointercancel 传入真实事件与各自的
     * `cancelled`；失焦没有事件，传全 false 修饰键、零坐标，并置 `synthetic`
     * （坐标是合成的，seek 类提交必须跳过）。
     *
     * @param event 抬起 / 取消的真实指针事件；失焦时为形状兼容的最小对象。
     * @param cancelled true = 回滚乐观值（pointercancel / Esc），false = 提交。
     * @param synthetic true = 无真实指针事件（失焦 / 页面隐藏），坐标不可信。
     */
    function finalizeActiveGesture(
        event: {
            readonly clientX: number;
            readonly clientY: number;
            readonly ctrlKey: boolean;
            readonly shiftKey: boolean;
            readonly altKey: boolean;
            readonly metaKey: boolean;
        },
        cancelled = false,
        /** 真实指针事件才有：失焦收尾没有，释放 pointer capture 时跳过。 */
        pointerId: number | null = null,
        /**
         * true = 失焦 / 页面隐藏等**无真实指针事件**的收尾（`event` 的坐标是合成
         * 的 0，见 `onWindowBlur`）。此类收尾只能保留拖拽 / 修剪 / 淡变等"按下时
         * 已定死语义、收尾不读坐标"的提交；**seek 类提交必须跳过** —— `secAt(0)`
         * 会把播放头错误地拖到视口起点（或任意已滚动时间）。
         */
        synthetic = false,
    ): void {
        if (gesture.kind === "clip-drag") {
            interactions?.onDragCommit?.({
                clipId: gesture.clipId,
                deltaSec: gesture.lastDeltaSec,
                targetTrackId: gesture.lastTargetTrackId,
                cancelled,
                modifiers: dragModifiersOf(event),
            });
        }
        if (gesture.kind === "clip-trim") {
            interactions?.onTrimCommit?.({
                clipId: gesture.clipId,
                edge: gesture.edge,
                startSec: gesture.lastStartSec,
                lengthSec: gesture.lastLengthSec,
                cancelled,
            });
        }
        if (gesture.kind === "clip-fade") {
            interactions?.onFadeCommit?.({
                clipId: gesture.clipId,
                side: gesture.side,
                fadeSec: gesture.lastFadeSec,
                cancelled,
            });
        }
        if (gesture.kind === "gain-drag") {
            interactions?.onGainDragCommit?.({
                clipId: gesture.clipId,
                // `changed = false` 表示未越起手阈值的单击——调用方不应提交
                // （旧实现同样只在真正拖动后才写增益）。
                changed: gesture.started,
                cancelled,
            });
        }
        if (gesture.kind === "crossfade-grip") {
            interactions?.onCrossfadeGripCommit?.({
                earlierClipId: gesture.earlierClipId,
                laterClipId: gesture.laterClipId,
                deltaSec: gesture.lastDeltaSec,
                cancelled,
            });
        }
        if (gesture.kind === "snap-offset-drag") {
            interactions?.onSnapOffsetCommit?.({
                clipId: gesture.clipId,
                cancelled,
                // 零位移单击：`lastOffsetSec` 从未被赋值（NaN）→ 未发生真实位移。
                // 与旧实现一致：单击不写后端、不产生 undo 步。
                changed: Number.isFinite(gesture.lastOffsetSec),
            });
        }
        if (gesture.kind === "box-select") {
            marqueeModeDispose?.();
            marqueeModeDispose = null;
            const boxActive = gesture.active;
            if (gesture.toParamSelection) {
                // ── `modifier.clipRangeToParamSelection`（默认 Alt）模式 ──
                // 拖动松手 = 被框选的 clip 范围**并入**参数编辑器选区，**同时**
                // 把这些 clip 纳入 clip 多选 —— 与未按住该修饰键的普通框选在
                // clip 选择上的表现完全一致（用户要求：按住修饰键只是**额外**
                // 并入参数选区，不改变 clip 选择的行为）。
                // 未拖动（右键单击）= 单块手势：并入 / 挖掉该块范围（取代旧的双击，
                // 见 `onClipParamSelectionGesture` 与 `clipParamSelectionMode` 的说明）；
                // 单击是"点击语义"，不改变 clip 选择，因此只在拖动时提交。
                if (boxActive) {
                    interactions?.onBoxSelectToParamSelection?.({
                        clipIds: gesture.lastClipIds,
                        cancelled,
                    });
                    // clip 选择的收尾必须与普通框选走同一入口：它负责释放
                    // `kernelBoxSelectOriginRef` 基线（预览写入时的快照），并在
                    // 取消时回滚、框内为空且非叠加时清空。漏掉它会让基线泄漏到
                    // 下一次框选。
                    interactions?.onBoxSelectCommit?.({
                        clipIds: gesture.lastClipIds,
                        additive: gesture.additive,
                        cancelled,
                    });
                }
                boxSelectEl.style.display = "none";
                // 未拖动的单击在本平台上没有 pendingContextMenu（contextmenu 在
                // 松手后才触发）；若有（按下即触发的平台），同样丢弃——它的语义
                // 已被单块手势取代。
                pendingContextMenu = null;
                if (boxActive) {
                    suppressNextContextMenu = true;
                } else if (!cancelled && !synthetic) {
                    // 未拖动的右键单击：吞掉菜单（本平台上 contextmenu 在松手**之后**
                    // 触发，此时 pendingContextMenu 还未设置——见 onContextMenu 的
                    // 事件顺序），改为单块并入 / 挖掉。命中按**松开时**的指针位置
                    // 解析（修饰键单块手势是点击语义；正常交互下指针未移动，与按下
                    // 时的命中一致）。`suppressNextContextMenu` 同样在这里置位：
                    // 稍后到达的 contextmenu（松手后派发）会被 onContextMenu 吞掉。
                    suppressNextContextMenu = true;
                    const release = hitAt(event.clientX, event.clientY);
                    if (release.kind === "clip") {
                        interactions?.onClipParamSelectionGesture?.(
                            release.clip.id,
                            resolveClipParamSelectionMode(
                                data().keybindings.clipRangeToParamSelection,
                                event,
                            ),
                        );
                    }
                }
            } else {
                // 未超过阈值（右键单击）不提交：交给 contextmenu 弹菜单。
                if (boxActive) {
                    interactions?.onBoxSelectCommit?.({
                        clipIds: gesture.lastClipIds,
                        additive: gesture.additive,
                        cancelled,
                    });
                }
                boxSelectEl.style.display = "none";
                // 菜单延迟到松手判定（见 `onContextMenu` 的说明）：
                // - 框选成立 → 丢弃按下时被抑制的菜单，并吞掉紧随的那一次 contextmenu
                //   （兼容「松手后才触发 contextmenu」的平台）；
                // - 框选未成立（右键单击）→ 在按下位置补发菜单（旧实现同一语义）。
                const pending = pendingContextMenu;
                pendingContextMenu = null;
                if (boxActive) {
                    suppressNextContextMenu = true;
                } else if (pending !== null && !cancelled) {
                    suppressNextContextMenu = true;
                    dispatchContextMenuAt(pending.clientX, pending.clientY);
                }
            }
        }
        if (gesture.kind === "seek") {
            // 空白区 seek 手势收尾：补发一次**提交式**落点。旧实现
            // `startDeferredPlayheadSeek` 的 `finish()` 正是在松手时发这一次
            // `seekPlayhead`（拖动中间帧只预览、不写后端）。
            //
            // 播放中这是**唯一**会写播放头的一拍（按下与拖拽都被面板按阶段挡掉），
            // 提交后引擎 seek 到该处且传输层保持播放 —— 即"延续播放状态"。
            // 失焦 / 页面隐藏也走本函数（`onWindowBlur`），但那时没有真实指针事件：
            // 坐标是合成的 0（`synthetic`），跳过提交，否则 `secAt(0)` 会把播放头
            // 拖到视口起点。只有真实 pointerup 才按松手位置提交。
            if (!cancelled && !synthetic) {
                interactions?.onSeek?.(secAt(event.clientX), "release");
            }
        }
        if (gesture.kind === "pending-select" && !cancelled) {
            if (gesture.headerControl !== null) {
                // 消费型 header 控件：松开时指针仍在**同一控件**上才触发动作——
                // 旧实现是 `<button onClick>`，按下后移出按钮即取消（不选中、不
                // seek、不拖拽）。这里重算一次命中分区并比对控件身份。
                const pressedClipId = gesture.clipId;
                const pressedControl = gesture.headerControl;
                const release = hitAt(event.clientX, event.clientY);
                if (
                    release.kind === "clip" &&
                    release.clip.id === pressedClipId &&
                    resolveHeaderControl(release) === pressedControl
                ) {
                    const anchor = screenAnchor(event.clientX, event.clientY);
                    if (pressedControl === "mute") {
                        const muted = data().clips.find((item) => item.id === pressedClipId)?.muted;
                        interactions?.onToggleClipMute?.(pressedClipId, muted !== true);
                    } else if (pressedControl === "formant") {
                        interactions?.onOpenClipFormant?.(pressedClipId, anchor.x, anchor.y);
                    } else if (pressedControl === "identity") {
                        // chip 左键 = 打开 MIDI 编辑器（报告 4）。
                        interactions?.onMidiChipActivate?.(pressedClipId);
                    } else {
                        const groupId = data().clips.find(
                            (item) => item.id === pressedClipId,
                        )?.groupId;
                        if (groupId != null && groupId !== "") {
                            interactions?.onToggleGroupDisabled?.(groupId);
                        }
                    }
                }
                gesture = { kind: "none" };
                try {
                    if (pointerId !== null) container.releasePointerCapture(pointerId);
                } catch {
                    // 已释放 / 未捕获：忽略。
                }
                return;
            }
            if (gesture.region === "snap-offset-handle") {
                // 手柄上的单击**不改选中**：旧实现的握把在 pointerdown 里
                // `stopPropagation`，点击不会落到 clip 上——只有拖动才有意义。
            } else if (gesture.cycleHeld === true) {
                // 循环修饰键 + 未超过拖拽阈值（= 单击）→ 切换淡变形状。
                // 不派发选中：循环点击是编辑操作，不是选择操作（旧实现同样不选中）。
                if (gesture.region === "crossfade-grip") {
                    if (gesture.partnerClipId !== undefined) {
                        interactions?.onCrossfadeCycle?.([
                            { clipId: gesture.partnerClipId, isOut: true },
                            { clipId: gesture.clipId, isOut: false },
                        ]);
                    }
                } else {
                    interactions?.onFadeShapeCycle?.(
                        gesture.clipId,
                        gesture.region === "fade-out-corner" ? "out" : "in",
                    );
                }
            } else {
                // 修饰键取自**按下时**的快照（`selectionMods`）。
                //
                // 与旧实现同源：`useClipDrag` 也在 `startClipDrag` 里解析并存进
                // `drag.multiSelectToggleActive`，收尾时读该字段。按下时解析是必须
                // 的——选择修饰键支持用户改绑（`modifier.clipMultiSelectToggle` /
                // `clipRangeSelect`），且要与「物理 Alt 旁路 / 两键互斥」规则一致；
                // 现读 `event.ctrlKey || event.metaKey` 既绕过绑定，也绕过互斥。
                interactions?.onSelectClip?.(
                    gesture.overlapClickClipId ?? gesture.clipId,
                    gesture.selectionMods.multiSelectToggleActive,
                    gesture.selectionMods.rangeSelectActive,
                    gesture.startClientX,
                );
                // 单击 = 同时把播放头带到该控件对应的位置（旧实现每个交互层都这么做）。
                // 循环点击（`cycleHeld`）与 SnapOffset 手柄不进这个分支——它们的单击
                // 不是"移动播放头"的语义。
                // 失焦 / 页面隐藏收尾（`synthetic`）没有真实坐标：跳过 seek，否则
                // `secAt(0)` 会把播放头拖到视口起点；选中 / Take 语义照常。
                const seekSec = synthetic ? null : resolveClickSeekSec(gesture, event);
                if (seekSec !== null) {
                    interactions?.onSeekTo?.(seekSec);
                }
            }
            // inactive take lane 上的单击：切换该 clip 的活跃 Take（旧实现还会在
            // 暂停 / 停止时把播放光标带到点击位置——由面板按播放状态决定）。
            if (gesture.inactiveTakeId !== null) {
                interactions?.onActivateTake?.(
                    gesture.clipId,
                    gesture.inactiveTakeId,
                    gesture.pressSec,
                );
            }
        }
        if (gesture.kind !== "none") {
            try {
                if (pointerId !== null) container.releasePointerCapture(pointerId);
            } catch {
                // 已释放 / 未捕获：忽略。
            }
            gesture = { kind: "none" };
            // 手势结束立即停掉边缘自动滚屏：不停会让视口在松手后继续滑动，
            // 且循环每帧都会读到已失效的手势状态。
            stopDragAutoScroll();
            // 交回悬停逻辑（下一次 pointermove 会按命中分区重设）。
            container.style.cursor = "";
        }
    }

    /**
     * 指针取消（系统抢占 / 触摸中断 / 浏览器手势接管）：按取消处理。
     *
     * 与 `pointerup` 分开注册的原因：取消路径必须让调用方**回滚**乐观位置，
     * 而正常抬起要提交——两者语义相反，共用一个入口会漏掉取消分支。
     */
    function onGesturePointerCancel(event: PointerEvent): void {
        onGesturePointerUp(event, true);
    }

    /** 中键平移：交给共享原语；这里只提供轨道区的轴与滚动写入。 */
    function startMiddlePan(event: PointerEvent): void {
        middlePanDispose?.();
        middlePanDispose = beginMiddlePan({
            event,
            root: container,
            regions: [
                {
                    axis: "none",
                    matches: (target) => target.closest("[data-hs-scrollbar]") != null,
                    onPan: () => undefined,
                },
                {
                    axis: "xy",
                    matches: () => true,
                    onPan: ({ dx, dy }) => {
                        const view = scroll.get();
                        scroll.setScrollLeft(view.scrollLeft - dx);
                        scroll.setScrollTop(view.scrollTop - dy);
                    },
                },
            ],
        });
    }

    /** 中键的 auxclick（抬起）与浏览器"自动滚动"：内核自绘滚动，必须全部吞掉。 */
    function onAuxClick(event: MouseEvent): void {
        if (event.button === 1) event.preventDefault();
    }

    /**
     * 框选拖拽结束后抑制一次右键菜单。
     *
     * 右键按下即进入「待框选」，若不做抑制，框选松手时浏览器补发的 contextmenu
     * 会弹出右键菜单（与刚完成的框选操作冲突）。
     */
    function onContextMenu(event: MouseEvent): void {
        // 右键交互（待框选）尚未结束：菜单要等**松手**才决定是否弹出。
        //
        // 【为什么不能在这里直接弹】macOS / 部分 Chromium 平台在右键**按下**时就
        // 触发 contextmenu，而框选是否成立要等指针移动超过阈值才知道。按下即弹的
        // 后果是：框选确实完成了，但菜单也已经挂在画面上（且它的 backdrop 会吞掉
        // 下一次左键——表现为"框选之后拖不动 clip"）。旧实现同样把右键单击的菜单
        // 延迟到松手重放（见 `useTimelineSelectionRect`）。
        if (gesture.kind === "box-select") {
            event.preventDefault();
            event.stopPropagation();
            pendingContextMenu = { clientX: event.clientX, clientY: event.clientY };
            return;
        }
        if (suppressNextContextMenu) {
            event.preventDefault();
            event.stopPropagation();
            suppressNextContextMenu = false;
            return;
        }
        event.preventDefault();
        dispatchContextMenuAt(event.clientX, event.clientY);
    }

    /**
     * 在指定屏幕位置派发通用右键菜单（命中解析 + 速率标签优先）。
     *
     * 流程：命中测试 → 速率角标优先（旧实现同样在速率角标上拦截右键）→
     * 收集指针处的 clip 列表 → 交给面板的 `onContextMenu`。
     *
     * 特殊说明：被「待框选」手势抑制的 contextmenu 会在松手且**未发生框选**时
     * 由本函数补发（位置取按下时的指针位置），语义与右键单击一致。
     *
     * @param clientX 指针视口坐标 X。@param clientY 指针视口坐标 Y。
     */
    function dispatchContextMenuAt(clientX: number, clientY: number): void {
        const hit = hitAt(clientX, clientY);
        // 右键点 clip = **先选中它**（旧实现 `ClipItem.onContextMenu` 同源）：
        // 多选集合里已有多个 clip 时保留整套选择，否则把右键的那个设为选中。
        // 不这么做的话菜单里"删除 / 编组 / 复制"的作用对象会与用户的右键目标不一致
        // ——右键的直觉就是"我要操作这个东西"。
        if (hit.kind === "clip" && data().selectedClipIds.length <= 1) {
            interactions?.onSelectClip?.(hit.clip.id, false, false, clientX);
        }
        // 淡变包络 / 交叉点抓手右键 → **淡变专属菜单**（曲率、形状、长度、重置…），
        // 优先于 clip 通用菜单。旧实现由 `FadeHitLayer` / `OverlapEditLayer`
        // 这两层 DOM 命中块拦截，内核模式下它们不挂载——必须在这里补。
        if (
            hit.kind === "clip" &&
            interactions?.onFadeContextMenu !== undefined &&
            (hit.region === "fade-in-corner" ||
                hit.region === "fade-out-corner" ||
                hit.region === "crossfade-grip")
        ) {
            const isGrip = hit.region === "crossfade-grip";
            // 抓手 = 双侧：primary 是**前一个** clip 的淡出、secondary 是后一个的淡入
            //（与旧实现 `crossfadeSides.out / .in` 的列序一致）。
            const primary = isGrip
                ? hit.partnerClipId === undefined
                    ? null
                    : fadeSideAt(hit.partnerClipId, true)
                : fadeSideAt(hit.clip.id, hit.region === "fade-out-corner");
            const secondary = isGrip ? fadeSideAt(hit.clip.id, false) : null;
            if (primary !== null) {
                interactions.onFadeContextMenu({ clientX, clientY, primary, secondary });
                return;
            }
        }
        // 速率标签右键 → 速率高级编辑（BPM 换算对话框），优先于通用右键菜单
        // （旧实现同样在速率角标上拦截右键）。其余位置仍走通用菜单。
        if (
            hit.kind === "clip" &&
            interactions?.onRateBadgeMenu !== undefined &&
            resolveHeaderControl(hit) === "rate-label"
        ) {
            interactions.onRateBadgeMenu(hit.clip.id, clientX, clientY);
            return;
        }
        if (interactions?.onContextMenu === undefined) return;
        const trackId = hit.kind === "clip" ? hit.clip.trackId : hit.trackId;
        interactions.onContextMenu({
            clientX,
            clientY,
            clipIds: trackId === null ? [] : clipsAtPointer(trackId, hit.sec),
            trackId,
            sec: hit.sec,
        });
    }

    /**
     * 按下时解析命中的 inactive take lane（多 Take 平铺）。
     *
     * 流程：只接管「body 分区 + 无修饰键」的按下（与旧实现 `ClipItem` 的
     * `!altKeyDown && !doShiftRangeSelect && !doCtrlToggleOnly` 同源——拖拽仍走正常
     * 移动流程，编辑修饰键优先）→ 用与波形 / DOM 命中同一套 `takeLanes` 数学
     * 判定指针落在哪条非活跃 lane 上。
     *
     * @param hit 命中结果。@param event 指针事件（取修饰键与指针位置）。
     * @returns 命中的 take id；未命中或条件不满足时为 null。
     */
    function resolveInactiveTakeIdAtPress(
        hit: {
            readonly clip: HitTestClip;
            readonly region: ClipHitRegion;
            readonly localY: number;
        },
        event: PointerEvent,
    ): string | null {
        if (hit.region !== "body") return null;
        // 插件模式不提供 take 切换。
        //
        // 【为什么】插件里的 take 是**宿主**的所有物：切本地的 active take 不会改变
        // 宿主播放的内容，下一次宿主清单刷新还会把 `takes` / `active_take_id` 覆盖回去
        // —— 那是"点了没反应"的假控件，比不提供更糟。lane 本身仍作为**元数据**绘制
        // （宿主枚举到几个 take、哪个是 active、哪个倒放），只是不可点。
        if (isPluginMode()) return null;
        // 编辑修饰键优先于「点击切换 Take」（旧实现 `ClipItem` 同源）：物理 Alt
        // 旁路 + **解析后**的多选 / 范围选择修饰键。不能写死物理 Ctrl/Shift/Cmd——
        // 用户改绑选择修饰键后，写死的判定会把"选择 + 点击 lane"误当成切换 Take，
        // 反过来也会让改绑后的选择修饰键无法在选择的同时切换 Take。
        const selectionMods = resolveSelectionMods(event);
        if (
            event.altKey ||
            selectionMods.multiSelectToggleActive ||
            selectionMods.rangeSelectActive
        ) {
            return null;
        }
        const clip = data().clips.find((item) => item.id === hit.clip.id);
        if (clip === undefined) return null;
        const rowHeight = scroll.get().rowHeight;
        const bodyHeightPx = Math.max(1, rowHeight - CLIP_BODY_PADDING_Y - CLIP_HEADER_HEIGHT);
        return (
            hitInactiveTakeLane(
                clip,
                data().showAllTakes,
                bodyHeightPx,
                hit.localY - CLIP_HEADER_HEIGHT,
            )?.takeId ?? null
        );
    }

    /**
     * 构造淡变专属菜单的单侧载荷（形状 / 方向 / 生效长度）。
     *
     * 特殊说明：长度取**生效值**（自动交叉淡化 > 0 时覆盖手动值），与绘制端和旧实现
     * `OverlapEditLayer.effectiveFadeInSec` 同一规则——菜单里显示的必须是画面上真正
     * 生效的那个长度，否则会出现「菜单写 0.8s、包络线却是 1.2s」。
     *
     * @param clipId 目标 clip。
     * @param isOut true = 淡出侧，false = 淡入侧。
     * @returns 载荷；clip 已不存在时为 null（调用方退化为不弹菜单）。
     */
    function fadeSideAt(clipId: string, isOut: boolean): FadeContextSide | null {
        const clip = data().clips.find((item) => item.id === clipId);
        if (clip === undefined) return null;
        return {
            clipId,
            isOut,
            shape: (isOut ? clip.fadeOutShape : clip.fadeInShape) ?? 0,
            dir: (isOut ? clip.fadeOutDir : clip.fadeInDir) ?? 0,
            // S 轴只对 continuous 宿主存在；legacy/独立 App 恒 0。
            s: Number((isOut ? clip.fadeOutS : clip.fadeInS) ?? 0) || 0,
            lengthSec: effectiveFadeSec(
                isOut ? clip.fadeOutSec : clip.fadeInSec,
                isOut ? clip.autoFadeOutSec : clip.autoFadeInSec,
            ),
            hostFades: clip.hostFades,
        };
    }

    /**
     * 收集某轨道上覆盖指定时间点的全部 clip（按 startSec 升序）。
     *
     * 特殊说明：用**闭区间**（`sec <= 右端`）而不是命中测试的半开区间——右键菜单
     * 要列出"指针处有哪些 clip"，相邻紧贴的两个在交界处都该出现（用户可能想选
     * 被压住的那个）。
     *
     * @param trackId 轨道 id。
     * @param sec 工程时间（秒）。
     * @returns clip id 列表。
     */
    function clipsAtPointer(trackId: string, sec: number): string[] {
        ensureHitIndex();
        const list = hitClipsByTrack.get(trackId) ?? [];
        const result: string[] = [];
        for (const clip of list) {
            if (sec >= clip.startSec && sec <= clip.startSec + clip.lengthSec) {
                result.push(clip.id);
            }
        }
        return result;
    }

    /** 指针离开轨道区：清掉自定义光标与所有悬停态。 */
    function onPointerLeave(): void {
        if (gesture.kind === "none") container.style.cursor = "";
        // 指针离开轨道区：淡变浮标必须收起，否则它会因为没有后续 move 事件而
        // 永久停在画面上。
        if (lastFadeHoverKey !== "") {
            lastFadeHoverKey = "";
            interactions?.onFadeHover?.(null, 0, 0);
        }
        // **clip 悬停通道同理**：离开容器后不再有 pointermove，而悬停提示环与浮标
        // 内容都只在"命中身份变化"时才更新 —— 不在这里收尾，环会一直亮在画面上
        //（用户报告的那类"高亮没清掉"）。清掉去重键还能让**再次进入**同一个 clip
        // 时重新发布一次，读数不会停在离开前的旧值上（淡变通道已是这个口径）。
        if (lastClipHoverKey !== "") {
            lastClipHoverKey = "";
            interactions?.onClipHover?.(null);
        }
        if (hoveredClipId !== null) {
            hoveredClipId = null;
            sceneDirty = true;
            loop.invalidate();
        }
    }

    container.addEventListener("pointerdown", onPointerDown);
    container.addEventListener("auxclick", onAuxClick);
    container.addEventListener("contextmenu", onContextMenu);
    container.addEventListener("pointermove", updateHoverCursor);
    container.addEventListener("pointerleave", onPointerLeave);
    // 中键平移的监听由 `beginMiddlePan` 自己安装/卸载。
    window.addEventListener("pointermove", onGesturePointerMove);
    window.addEventListener("blur", () => middlePanDispose?.());
    window.addEventListener("pointerup", onGesturePointerUp);
    window.addEventListener("pointercancel", onGesturePointerCancel);
    // 窗口失焦 / 页面隐藏也要中止手势（旧实现 `registerDragAbort` 的等价物）：
    // 在别的窗口松手不会把 pointerup 送回本窗口，手势会永久停在拖拽态。
    window.addEventListener("blur", onWindowBlur);
    document.addEventListener("visibilitychange", onVisibilityChange);

    // ── 输入：滚动条拖拽 ─────────────────────────────────────────────
    let dragAxis: "x" | "y" | null = null;
    let dragPointerId: number | null = null;
    let dragStartPointer = 0;
    let dragStartScroll = 0;

    /** 造一个 thumb 拖拽的按下处理器。 */
    function makeThumbPointerDown(axis: "x" | "y") {
        return (event: PointerEvent) => {
            // 数位笔 / 触摸不拖 thumb：8px 窄命中 + 无按钮校验，悬停划过或
            // 起笔误触即劫持滚动；滚动保留给鼠标 / 滚轮 / 触控板。
            if (isStylusLike(event)) return;
            event.preventDefault();
            event.stopPropagation();
            dragAxis = axis;
            dragPointerId = event.pointerId;
            dragStartPointer = axis === "x" ? event.clientX : event.clientY;
            dragStartScroll = axis === "x" ? scroll.get().scrollLeft : scroll.get().scrollTop;
            (event.currentTarget as HTMLElement).setPointerCapture?.(event.pointerId);
        };
    }

    /** 把拖拽位移换算为滚动位置增量并提交。 */
    function applyThumbDrag(pointerDeltaPx: number): void {
        if (dragAxis === "x") {
            const geometry = computeScrollbar({
                contentSizePx: scrollbarContentSizePx(scroll.maxScrollLeft(), viewportWidthPx),
                viewportSizePx: viewportWidthPx,
                scrollPx: dragStartScroll,
                maxScrollPx: scroll.maxScrollLeft(),
            });
            scroll.setScrollLeft(
                dragStartScroll +
                    scrollDeltaFromThumbDrag(pointerDeltaPx, geometry, scroll.maxScrollLeft()),
            );
            return;
        }
        const geometry = computeScrollbar({
            contentSizePx: verticalContentSizePx(),
            viewportSizePx: viewportHeightPx,
            scrollPx: dragStartScroll,
            maxScrollPx: scroll.maxScrollTop(),
        });
        scroll.setScrollTop(
            dragStartScroll +
                scrollDeltaFromThumbDrag(pointerDeltaPx, geometry, scroll.maxScrollTop()),
        );
    }

    function onPointerMove(event: PointerEvent): void {
        if (dragAxis === null || event.pointerId !== dragPointerId) return;
        applyThumbDrag((dragAxis === "x" ? event.clientX : event.clientY) - dragStartPointer);
    }

    function endThumbDrag(): void {
        dragAxis = null;
        dragPointerId = null;
    }

    function onPointerUp(event: PointerEvent): void {
        // 只收起手的那枚指针：另一根手指 / 另一支笔的 pointercancel 不能把
        // 正在拖滚动条的这本手势半路取消（与 pointerup 同一份判据）。
        if (event.pointerId !== dragPointerId) return;
        endThumbDrag();
    }

    const onHDown = makeThumbPointerDown("x");
    const onVDown = makeThumbPointerDown("y");
    hScrollbarThumb.addEventListener("pointerdown", onHDown);
    vScrollbarThumb.addEventListener("pointerdown", onVDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    // pointercancel 与 pointerup 同收尾：数位笔抬笔 / 触摸被打断时若不解除
    // dragAxis，后续**无按键**的指针移动会继续滚动视图（与中键平移、主手势
    // 路径的 cancel 处理同一纪律）。
    window.addEventListener("pointercancel", onPointerUp);

    /**
     * 造一个「点击轨道翻页」的按下处理器。
     *
     * 语义与原生滚动条一致：点在 thumb **之前** 向该方向翻一页，**之后** 向后翻一页。
     * 翻页量 = 该轴视口尺寸（与键盘 PageUp/PageDown 的 0.9 倍略有不同：浏览器的
     * 轨道翻页按整屏走）。
     *
     * 特殊说明：thumb 的处理器已 `stopPropagation`，所以能到达这里的按下必然不在
     * thumb 上——不需要再查一次 `hitTestScrollbarThumb`（那会引入第二份命中判据）。
     * 目标值可能越界，交给 `ScrollKernel` 钳制（与所有写入路径同一约定）。
     *
     * @param axis 轴别。
     * @returns 事件处理器。
     */
    function makeTrackPointerDown(axis: "x" | "y") {
        return (event: PointerEvent) => {
            // 数位笔 / 触摸不触发轨道翻页（与 thumb 同一防误触约定）。
            if (isStylusLike(event)) return;
            event.preventDefault();
            event.stopPropagation();
            const track = event.currentTarget as HTMLElement;
            const trackRect = track.getBoundingClientRect();
            const view = scroll.get();
            if (axis === "x") {
                const geometry = computeScrollbar({
                    contentSizePx: scrollbarContentSizePx(scroll.maxScrollLeft(), viewportWidthPx),
                    viewportSizePx: viewportWidthPx,
                    scrollPx: view.scrollLeft,
                    maxScrollPx: scroll.maxScrollLeft(),
                });
                const target = scrollTargetFromTrackClick(
                    event.clientX - trackRect.left,
                    geometry,
                    view.scrollLeft,
                    viewportWidthPx,
                );
                if (target !== null) scroll.setScrollLeft(target);
                return;
            }
            const geometry = computeScrollbar({
                contentSizePx: verticalContentSizePx(),
                viewportSizePx: viewportHeightPx,
                scrollPx: view.scrollTop,
                maxScrollPx: scroll.maxScrollTop(),
            });
            const target = scrollTargetFromTrackClick(
                event.clientY - trackRect.top,
                geometry,
                view.scrollTop,
                viewportHeightPx,
            );
            if (target !== null) scroll.setScrollTop(target);
        };
    }

    const onHTrackDown = makeTrackPointerDown("x");
    const onVTrackDown = makeTrackPointerDown("y");
    hScrollbarTrack?.addEventListener("pointerdown", onHTrackDown);
    vScrollbarTrack?.addEventListener("pointerdown", onVTrackDown);

    // ── 输入：键盘滚动 ───────────────────────────────────────────────
    /**
     * 键盘滚动。
     *
     * 流程：竖向四键（PageUp / PageDown / Home / End）经共享解析器
     * `resolveKeyboardScrollTarget` 求目标 → `scroll.setScrollTop`（内核钳制）；
     * 横向两键（方向键）按固定步长走 `setScrollLeft`。
     *
     * 【为什么竖向四键走"纵向"而不是横向——与既有实现对齐】
     * 内核模式下原生 scroller 是**被动镜像**，其原生滚动被回声判据忽略；而旧实现
     * 下这四个键的纵向位移**正是浏览器原生滚动**提供的（实测 legacy：PageDown
     * top 0 → 132、End top → 361，left 恒为 0）。内核早先的处理器把同样四个键
     * 用于**横向**翻页（实测 left 0 → 1497.6、top 恒为 0），等于在用户无感的情况下
     * 把纵向翻页**替换**掉了——这不是"新功能"，是输入回归。改为纵向后与旧实现一致。
     *
     * 【为什么复用 `renderKernel/keyboardScroll` 而不是再写一份】
     * 参数编辑器内核已有同一语义的实现（同一批按键、同样"不钳制、交给内核"的约定），
     * 且它按"视口高 − 20"计算整页位移。两份实现会各自漂移；共享一份后两个面板的
     * 翻页行为天然一致。该解析器对不处理的键返回 null。
     *
     * 特殊说明 1：解析器**不钳制**，目标可能越界（PageUp 在顶部会得到负值）——这是
     * 刻意的，内核（`ScrollKernel`）是唯一钳制点，此处再夹一次会产生第二份上限来源。
     *
     * 特殊说明 2：只有解析器认得的键才 `preventDefault`，其余按键继续走既有的
     * 编辑 / 快捷键路径（与"不处理则放行"的约定一致）。
     *
     * 特殊说明 3：方向键的横向步进保留（不与竖向四键冲突）；但需注意方向键在
     * 当前应用里会被上层焦点路由消费，本函数通常收不到——保留分支是为了在焦点
     * 直达容器时仍有横向键盘滚动可用。
     *
     * @param event 容器的 keydown 事件。
     */
    /**
     * 取消当前进行中的左键手势（Esc / 窗口失焦 / 页面隐藏共用一条路径）。
     *
     * 【为什么失焦也要走这里】旧实现的每个 DOM 手势都注册 `registerDragAbort`
     * （window blur / visibilitychange）→ 手势**中止**而不是挂起。内核原先只监听
     * pointerup / pointercancel：Alt+Tab 切走后在其他窗口松手，pointerup 不会回到
     * 本窗口，手势会**永久停在拖拽态**——乐观值不回滚、交互锁与后端 undo group
     * 也不释放，后续所有远程快照都被交互锁挡掉。这里与 Esc 共用同一套取消语义，
     * 避免两处各写一份而产生分叉。
     *
     * @param mods 修饰键快照（失焦时没有事件可读，传全 false）。
     * @returns 是否确实取消了某个手势（供调用方决定是否 `preventDefault`）。
     */
    function cancelActiveGesture(mods: KernelDragModifiers): boolean {
        if (gesture.kind === "clip-drag") {
            interactions?.onDragCommit?.({
                clipId: gesture.clipId,
                deltaSec: gesture.lastDeltaSec,
                targetTrackId: gesture.lastTargetTrackId,
                cancelled: true,
                modifiers: mods,
            });
            gesture = { kind: "none" };
            return true;
        }
        if (gesture.kind === "clip-trim") {
            interactions?.onTrimCommit?.({
                clipId: gesture.clipId,
                edge: gesture.edge,
                startSec: gesture.lastStartSec,
                lengthSec: gesture.lastLengthSec,
                cancelled: true,
            });
            gesture = { kind: "none" };
            return true;
        }
        if (gesture.kind === "clip-fade") {
            interactions?.onFadeCommit?.({
                clipId: gesture.clipId,
                side: gesture.side,
                fadeSec: gesture.lastFadeSec,
                cancelled: true,
            });
            gesture = { kind: "none" };
            return true;
        }
        if (gesture.kind === "gain-drag") {
            // 音量旋钮拖拽中取消：回滚到按下时的增益（未起手时无副作用）。
            interactions?.onGainDragCommit?.({
                clipId: gesture.clipId,
                changed: gesture.started,
                cancelled: true,
            });
            gesture = { kind: "none" };
            return true;
        }
        if (gesture.kind === "crossfade-grip") {
            // 交叉点抓手拖拽中取消：回滚双方边缘（length / start 三处乐观值）。
            interactions?.onCrossfadeGripCommit?.({
                earlierClipId: gesture.earlierClipId,
                laterClipId: gesture.laterClipId,
                deltaSec: gesture.lastDeltaSec,
                cancelled: true,
            });
            gesture = { kind: "none" };
            return true;
        }
        if (gesture.kind === "snap-offset-drag") {
            // `changed` 仍按「是否发生过真实位移」给出——未起手的单击无副作用，但
            // 调用方仍需释放交互锁（它按 `wasActive` 自行判定）。
            interactions?.onSnapOffsetCommit?.({
                clipId: gesture.clipId,
                cancelled: true,
                changed: Number.isFinite(gesture.lastOffsetSec),
            });
            gesture = { kind: "none" };
            return true;
        }
        if (gesture.kind === "box-select") {
            marqueeModeDispose?.();
            marqueeModeDispose = null;
            // 框选取消：恢复拖动前的选择，且**不补发**被抑制的右键菜单——Esc /
            // 失焦的语义是「放弃这次交互」，再弹菜单与之相悖。待发菜单一并丢弃，
            // 并抑制紧随的 contextmenu（部分平台在松开右键时才触发），避免它在下
            // 一次右键时被误重放。
            if (gesture.active) {
                // 未超过阈值（右键单击）时从未预览过，无需回滚。
                interactions?.onBoxSelectCommit?.({
                    clipIds: gesture.lastClipIds,
                    additive: gesture.additive,
                    cancelled: true,
                });
            }
            boxSelectEl.style.display = "none";
            pendingContextMenu = null;
            suppressNextContextMenu = true;
            gesture = { kind: "none" };
            return true;
        }
        return false;
    }

    /**
     * 窗口失焦 / 页面隐藏 → **提交式收尾**进行中的手势（旧 `registerDragAbort`
     * 的等价物）。
     *
     * 【语义必须与旧实现一致：失焦 = 提交，不是取消】旧实现的每个 DOM 手势把
     * "事件无关的 end()"（与 pointerup 完全相同的收尾路径）注册进
     * `gestureFocusGuard`，失焦时统一调用——用户 Alt+Tab 切走并在窗口外松手时，
     * 已拖出的位移**被保留**（提交当前值、关闭 undo group、归还交互锁）。
     * 内核曾把失焦接到取消路径上：同样的操作会**回滚**用户已完成的拖动——
     * 与旧实现相反，属于回归。
     *
     * 【为什么必须收尾而不能什么都不做】在别的窗口松手不会把 pointerup 送回本
     * 窗口，手势会永久停在拖拽态：乐观值悬置、交互锁与后端 undo group 泄漏、
     * 后续所有远程快照被交互锁挡掉（旧 `gestureFocusGuard` 文件头记录的同一问题）。
     *
     * 失焦没有 PointerEvent 可读：提交路径只在 copy/slip 等按下时定死语义、
     * 收尾不读修饰键，传全 false 即可；clientX/Y 只被 seek 分支使用，但失焦时
     * 挂起的手势**可能**正是 seek / pending-select（按下空白或 clip 后 Alt+Tab、
     * 最小化）—— 合成坐标 0 不能当作用户意图，因此传 `synthetic = true` 让
     * `finalizeActiveGesture` 跳过 seek 提交（见该参数说明）。
     */
    function onWindowBlur(): void {
        // 自绘滚动条的 thumb 拖拽同样收不到失焦后的 pointerup：不在这里清掉,
        // 重新聚焦后无按键的悬停移动会继续滚动画布。
        endThumbDrag();
        // 中键平移也必须收尾：window 失焦后 pointerup 不会派发到本窗口，
        // 悬挂的中键平移会在重新聚焦后继续吃 move（没有按键
        // 却在滚动），grabbing 光标 / 禁选中也会一直挂着 —— 与其他手势统一
        // 走失焦收尾（dispose 自身幂等，无平移时是空操作）。
        middlePanDispose?.();
        middlePanDispose = null;
        finalizeActiveGesture(
            {
                clientX: 0,
                clientY: 0,
                ctrlKey: false,
                shiftKey: false,
                altKey: false,
                metaKey: false,
            },
            false,
            null,
            true,
        );
    }

    /** 页面切到后台（切换标签 / 最小化）按失焦处理。 */
    function onVisibilityChange(): void {
        if (document.visibilityState === "hidden") onWindowBlur();
    }

    function onKeyDown(event: KeyboardEvent): void {
        const view = scroll.get();
        // 竖向四键：与旧实现的浏览器原生纵向翻页语义对齐（见上方说明）。
        const verticalTarget = resolveKeyboardScrollTarget({
            key: event.key,
            scrollTopPx: view.scrollTop,
            viewportHeightPx,
            maxScrollTopPx: scroll.maxScrollTop(),
        });
        if (verticalTarget !== null) {
            event.preventDefault();
            scroll.setScrollTop(verticalTarget);
            return;
        }
        switch (event.key) {
            case "ArrowLeft":
                event.preventDefault();
                scroll.setScrollLeft(view.scrollLeft - KEYBOARD_STEP_PX);
                break;
            case "ArrowRight":
                event.preventDefault();
                scroll.setScrollLeft(view.scrollLeft + KEYBOARD_STEP_PX);
                break;
            case "Escape": {
                // 拖拽 / trim 中按 Esc = 取消：回调 cancelled 让调用方回滚乐观值。
                // 取消路径与「窗口失焦 / 页面隐藏」共用（见 `cancelActiveGesture`）。
                if (cancelActiveGesture(dragModifiersOf(event))) {
                    event.preventDefault();
                }
                break;
            }
            default:
                break;
        }
    }
    container.addEventListener("keydown", onKeyDown);

    // ── 尺寸与 DPR 变化 ──────────────────────────────────────────────
    const resizeObserver = new ResizeObserver((entries) => {
        let widthChanged = false;
        let sizeChanged = false;
        for (const entry of entries) {
            const nextWidth = Math.max(1, entry.contentRect.width);
            const nextHeight = Math.max(1, entry.contentRect.height);
            if (nextWidth !== viewportWidthPx) {
                widthChanged = true;
                sizeChanged = true;
            }
            if (nextHeight !== viewportHeightPx) sizeChanged = true;
            viewportWidthPx = nextWidth;
            viewportHeightPx = nextHeight;
        }
        // 宽度变化会改变标尺的刻度窗口（React 侧按它算 ticks）。
        if (widthChanged) onViewportWidthChange?.(viewportWidthPx);
        // 完整尺寸广播给各图层（波形 / 吸附高亮等），保证它们与 GL 层同尺寸。
        if (sizeChanged) onViewportSizeChange?.(viewportWidthPx, viewportHeightPx);
        // 外部边界变化后必须重新钳制（见 ScrollKernel 的约束 1）。
        scroll.reclamp();
        sceneDirty = true;
        loop.invalidate();
    });
    resizeObserver.observe(container);
    /*
     * 【为什么还要一个 IntersectionObserver】
     *
     * 非活动的停靠标签页通常保留布局盒（隐藏的是可见性，不是尺寸），于是
     * `ResizeObserver` **不会**触发；而浏览器完全可能在元素不可见期间丢弃画布的
     * backing store。回来时尺寸没变、没人标脏，画布就一直是空白的 —— 直到用户
     * 滚动或缩放才被顺手重绘。这正是"切到时间轴只看到空轨道，动一下才出来"。
     *
     * 交集变化是**独立于尺寸变化**的信号，正好覆盖这一格。它只在真正
     * 不可见→可见时触发，正常滚动/缩放不会让它变红，因此不引入额外重绘。
     */
    let wasVisible = false;
    const intersectionObserver = new IntersectionObserver(
        (entries) => {
            const entry = entries[entries.length - 1];
            if (!entry) return;
            const visible = entry.isIntersecting && entry.intersectionRatio > 0;
            if (visible && !wasVisible) {
                // 刚回到可见：重新量一次尺寸、广播给各图层，并整帧重绘。
                // 【唯一量测来源】与上方初始化、ResizeObserver 同口径
                // （getBoundingClientRect 的分数值）；RO 在 CSS 尺寸未变时不会重发，
                // 这里若用整数的 clientWidth，分数容器会让各图层错一个设备像素。
                viewportWidthPx = Math.max(1, container.getBoundingClientRect().width);
                viewportHeightPx = Math.max(1, container.getBoundingClientRect().height);
                onViewportWidthChange?.(viewportWidthPx);
                onViewportSizeChange?.(viewportWidthPx, viewportHeightPx);
                scroll.reclamp();
                sceneDirty = true;
                loop.invalidate();
            }
            wasVisible = visible;
        },
        { threshold: 0 },
    );
    intersectionObserver.observe(container);

    // 面板宿主被停靠层搬回来时整帧重绘（见 `useDockSlot` 的广播注释）。
    const onPanelReattached = () => {
        // 与上方「唯一量测来源」同口径：getBoundingClientRect（见 IntersectionObserver 分支的说明）。
        viewportWidthPx = Math.max(1, container.getBoundingClientRect().width);
        viewportHeightPx = Math.max(1, container.getBoundingClientRect().height);
        onViewportWidthChange?.(viewportWidthPx);
        onViewportSizeChange?.(viewportWidthPx, viewportHeightPx);
        scroll.reclamp();
        sceneDirty = true;
        loop.invalidate();
    };
    window.addEventListener(PANEL_REATTACHED_EVENT, onPanelReattached);
    // 初始回写：ResizeObserver 的首次回调是异步的，而标尺在首帧就需要正确的刻度
    // 窗口（否则首屏标尺只画得出前一段），各图层也需要首帧的尺寸。
    onViewportWidthChange?.(viewportWidthPx);
    onViewportSizeChange?.(viewportWidthPx, viewportHeightPx);

    function onWindowResize(): void {
        sceneDirty = true;
        loop.invalidate();
    }
    window.addEventListener("resize", onWindowResize);

    // DPR 变化（浏览器缩放 / 换显示器 / 改系统缩放）必须重绘并重新光栅化。
    // `ResizeObserver` **不会**为此触发（它观察 CSS 布局盒，纯 dpr 变化不改 CSS
    // 尺寸），而 GL 画布的物理尺寸、字形图集与网格吸附全部依赖 dpr。没有这条订阅，
    // 换屏后画面会停留在旧 dpr 的 backing store 上直到下一次交互。
    const unsubscribeDpr = subscribeDevicePixelRatio(() => {
        sceneDirty = true;
        loop.invalidate();
    });

    // 首次标脏（尺寸与数据就绪后绘制第一帧）。
    loop.invalidate();

    return {
        invalidateScene() {
            sceneDirty = true;
            loop.invalidate();
        },

        paintNow() {
            // 与 rAF 帧**同一条** `draw()`（唯一绘制路径），并取消已排队的那一帧；
            // 未标脏时是空操作（见 `renderLoop.flush`）。
            loop.flush();
        },

        dispatchWheel(event) {
            onWheel(event);
        },

        invalidatePlayhead() {
            // 刻意不置 sceneDirty：见接口处的说明（几何重建是 60fps 不可承受的成本）。
            // 卸载后无需自查：`dispose` 会 `loop.stop()`，其后的 `invalidate()`
            // 因 `running === false` 不再调度（见 renderLoop 的设计约束 3）。
            loop.invalidate();
        },

        reclamp() {
            // 内容域（工程时长 / 轨道数）收缩后必须重新钳制滚动位置。
            //
            // 【为什么必须由外部主动调用】旧实现是浏览器的原生滚动容器：`scrollWidth`
            // / `scrollHeight` 一变，浏览器立刻把 `scrollLeft/Top` 夹回合法范围并发
            // 一次 `scroll` 事件。内核自己持有滚动状态，没有这层自动兜底——少了这一
            // 次钳制，删轨 / 缩短工程之后视图会停在越界位置（画面上是空白或错位），
            // 直到用户下次滚动才被纠正。`ScrollKernel` 的契约里写明由宿主负责调用
            // （原先只有 ResizeObserver 那一处）。
            scroll.reclamp();
            sceneDirty = true;
            loop.invalidate();
        },

        setScrollTop(px: number) {
            // 由 ScrollKernel 统一钳制；值未变化时不会通知订阅者（因此不会空重绘）。
            scroll.setScrollTop(px);
        },

        setScrollLeft(px: number) {
            scroll.setScrollLeft(px);
        },

        getMirroredTrackListScrollTop() {
            return lastTrackListScrollTop;
        },

        isVerticalZoomInFlight() {
            return verticalZoomInFlight != null;
        },

        applyPendingVerticalZoom(committedRowHeight: number) {
            if (!Number.isFinite(committedRowHeight)) return;
            const pending = pendingVerticalZoom;
            if (pending === null) {
                // 没有待定请求：让内核跟上 React 提交的行高（外部来源：持久化恢复 /
                // 轨道头缩放）。与 `ensureScene` 的镜像回灌同一口径，此处只是让"行高
                // 落地"这一时机不必等到下一次绘制。
                scroll.setRowHeight(committedRowHeight);
                return;
            }
            // 行高还没轮到本次请求（本次提交是别的原因触发的，或行高被别的来源改过）
            // → 保留请求，等真正落地的那次提交。**不得**在此消费掉请求：一旦丢掉，
            // 行高落地时就只剩"改行高、不改位置"，锚点丢失即视口跳动。
            if (Math.abs(pending.rowHeight - committedRowHeight) > 1e-6) return;
            pendingVerticalZoom = null;
            // 行高与位置**一次**提交：读侧不会观察到"新行高 + 旧位置"的中间态。
            // 用**已提交**的行高反算位置（不是请求值）——内核不得领先 React。
            scroll.setRowHeightAndScrollTop(
                committedRowHeight,
                resolveVerticalZoomScrollTop(pending, committedRowHeight),
            );
        },

        staleGeometryFrameCount() {
            return staleGeometryFrameCount;
        },

        setViewport(next: { pxPerSec?: number; scrollLeft?: number }) {
            const beforePxPerSec = scroll.get().pxPerSec;
            const applied = scroll.setViewport(next);
            // 外部路径改了缩放 → 滚轮缩放的累计基准作废（见 `pendingZoom` 的说明）。
            if (applied.pxPerSec !== beforePxPerSec) pendingZoom = null;
            // 缩放真值源在内核：变化时必须回调 React 侧派生量（标尺刻度 / 内容宽度），
            // 否则「网格已缩放、标尺还在旧刻度」。
            if (applied.pxPerSec !== beforePxPerSec) onZoomChange?.(applied.pxPerSec);
            return { scrollLeft: applied.scrollLeft, pxPerSec: applied.pxPerSec };
        },

        getContainerRect() {
            return container.getBoundingClientRect();
        },

        getViewport() {
            const view = scroll.get();
            return {
                scrollLeft: view.scrollLeft,
                scrollTop: view.scrollTop,
                pxPerSec: view.pxPerSec,
                viewportWidth: viewportWidthPx,
                viewportHeight: viewportHeightPx,
            };
        },

        getAxis() {
            return currentAxis();
        },

        getClipHeaderAnchor(clipId, field) {
            const d = data();
            const clip = d.clips.find((item) => item.id === clipId);
            if (clip === undefined) return null;
            const rowIndex = d.tracks.findIndex((item) => item.id === clip.trackId);
            if (rowIndex < 0) return null;
            const view = scroll.get();
            const clipLeftPx = clip.startSec * view.pxPerSec;
            const clipWidthPx = Math.max(1, clip.lengthSec * view.pxPerSec);
            const hitClip: HitTestClip = {
                id: clip.id,
                origin: clip.origin,
                trackId: clip.trackId,
                startSec: clip.startSec,
                lengthSec: clip.lengthSec,
                muted: clip.muted,
                gain: clipItemGain(clip),
                playbackRate: clip.playbackRate,
                name: clip.name,
                groupId: clip.groupId,
                isMidiClip: resolveClipContentKind(clip) !== "audio",
                contentKind: resolveClipContentKind(clip),
            };
            /*
             * 与绘制 / 命中同一套视口几何：clip 左缘滚出后锚点跟着视口左缘走
             * （sticky），宽度用可见部分的重排档位。行内编辑浮层必须落在这块
             * 可见布局上，否则滚动后输入框会停在屏幕外的旧内容坐标。
             */
            const trailingOverlapPx = trailingHeaderOverlapPxOf({
                clip: hitClip,
                trackIndex: rowIndex,
            });
            const geometry = resolveClipHeaderViewportGeometry({
                clipLeftPx,
                clipWidthPx,
                trailingOverlapPx,
                viewportLeftPx: view.scrollLeft,
                viewportWidthPx,
            });
            if (geometry.availableWidthPx <= 0) return null;
            const style = buildHeaderStyle(hitClip, geometry.availableWidthPx);
            const anchorLeftPx = clipLeftPx + geometry.contentLeftPx;
            const rowTopPx = rowIndex * view.rowHeight;
            const headerLayout = resolveClipHeaderLayout({
                clipWidthPx: geometry.availableWidthPx,
                trailingOverlapPx: 0,
                leadingControlsWidth: style.leadingControlsWidth,
                showGainLabel: style.showGainLabel,
                showPlaybackRate: style.showPlaybackRate,
                gainLabelWidth: style.gainLabelWidth,
                rateLabelWidth: style.rateLabelWidth,
            });
            if (field === "name") {
                const left = anchorLeftPx + headerLayout.nameLeftPx;
                const available = headerLayout.nameWidthPx;
                return {
                    contentLeftPx: left,
                    contentTopPx: rowTopPx,
                    widthPx: Math.max(60, Math.min(240, available)),
                };
            }
            if (field === "gain") {
                return {
                    contentLeftPx: anchorLeftPx + headerLayout.gainLabelLeftPx,
                    contentTopPx: rowTopPx,
                    widthPx: CLIP_HEADER_RATE_BADGE_ANCHOR_WIDTH_PX,
                };
            }
            return {
                contentLeftPx: anchorLeftPx + headerLayout.rateLabelLeftPx,
                contentTopPx: rowTopPx,
                widthPx: CLIP_HEADER_RATE_BADGE_ANCHOR_WIDTH_PX,
            };
        },

        hitTestAt(clientX: number, clientY: number) {
            return hitAt(clientX, clientY).kind === "clip" ? "clip" : "empty";
        },

        cancelActiveGesture() {
            // 与系统抢占（pointercancel）走**同一条**收尾路径：回滚乐观值、
            // 不提交、释放捕获、停掉边缘自动滚屏。合成事件只用来满足形状，
            // 坐标全零且标记 synthetic —— seek 类提交必须跳过（见收尾函数的说明）。
            finalizeActiveGesture(
                {
                    clientX: 0,
                    clientY: 0,
                    ctrlKey: false,
                    shiftKey: false,
                    altKey: false,
                    metaKey: false,
                },
                true,
                null,
                true,
            );
        },

        debugClipDetails(clipId: string) {
            const clip = detailDrawClips.find((entry) => entry.id === clipId);
            if (!clip) return null;
            const headerHeight = Math.max(1, Math.min(clip.heightPx, clip.headerHeightPx));
            const noteBlocks = (preview: unknown) => {
                const value = preview as
                    | {
                          mode?: string;
                          blocks?: readonly {
                              leftPx: number;
                              topPx: number;
                              widthPx: number;
                              heightPx: number;
                          }[];
                      }
                    | undefined;
                if (value?.mode !== "blocks" || value.blocks == null) return [];
                return value.blocks.slice(0, 256).map((block) => ({
                    leftPx: block.leftPx,
                    topPx: block.topPx,
                    widthPx: block.widthPx,
                    heightPx: block.heightPx,
                }));
            };
            return {
                id: clip.id,
                leftPx: clip.leftPx,
                topPx: clip.topPx,
                widthPx: clip.widthPx,
                heightPx: clip.heightPx,
                bodyTopPx: clip.topPx + headerHeight,
                bodyHeightPx: Math.max(1, clip.heightPx - headerHeight),
                midiLoopMarkerOffsetsPx: clip.midiLoopMarkerOffsetsPx ?? null,
                takeLaneSeparatorOffsetsPx: clip.takeLaneSeparatorOffsetsPx ?? null,
                midiTakePreviewLanes:
                    clip.midiTakePreviewLanes?.map((lane) => ({
                        takeId: lane.takeId,
                        topPx: lane.topPx,
                        heightPx: lane.heightPx,
                        inactive: lane.inactive,
                        loopMarkersPx: lane.loopMarkersPx ?? null,
                        noteMode: lane.notePreview?.mode ?? null,
                        noteBlocks: noteBlocks(lane.notePreview),
                        pitchCurvePx: (lane.pitchCurvePx ?? []).slice(0, 256),
                    })) ?? null,
                midiNotePreviewBlocks: noteBlocks(clip.midiNotePreviewPx),
            };
        },

        debugHitAt(clientX: number, clientY: number) {
            const hit = hitAt(clientX, clientY);
            if (hit.kind !== "clip") {
                return { kind: hit.kind, sec: hit.sec };
            }
            return {
                kind: hit.kind,
                region: hit.region,
                control: resolveHeaderControl(hit) ?? undefined,
                clipId: hit.clip.id,
                localX: hit.localX,
                localY: hit.localY,
                sec: hit.sec,
            };
        },

        registerViewportLayer(layer, order) {
            viewportLayers.push({ name: layer.name, paint: layer.paint, order });
            viewportLayers.sort((a, b) => a.order - b.order);
            return () => {
                const index = viewportLayers.findIndex((item) => item.name === layer.name);
                if (index >= 0) viewportLayers.splice(index, 1);
            };
        },

        dispose() {
            unsubscribeScroll();
            loop.stop();
            // 卸载时停掉自动滚屏循环：rAF 回调持有容器与 scroll 内核的引用，
            // 不停会在组件卸载后继续滚动并阻止相关对象被回收。
            stopDragAutoScroll();
            resizeObserver.disconnect();
            intersectionObserver.disconnect();
            window.removeEventListener(PANEL_REATTACHED_EVENT, onPanelReattached);
            container.removeEventListener("wheel", onWheel);
            container.removeEventListener("keydown", onKeyDown);
            container.removeEventListener("pointerdown", onPointerDown);
            container.removeEventListener("auxclick", onAuxClick);
            container.removeEventListener("contextmenu", onContextMenu);
            container.removeEventListener("pointermove", updateHoverCursor);
            container.removeEventListener("pointerleave", onPointerLeave);
            marqueeModeDispose?.();
            marqueeModeDispose = null;
            boxSelectEl.remove();
            window.removeEventListener("pointermove", onGesturePointerMove);
            window.removeEventListener("pointerup", onGesturePointerUp);
            window.removeEventListener("pointercancel", onGesturePointerCancel);
            window.removeEventListener("blur", onWindowBlur);
            document.removeEventListener("visibilitychange", onVisibilityChange);
            hScrollbarThumb.removeEventListener("pointerdown", onHDown);
            vScrollbarThumb.removeEventListener("pointerdown", onVDown);
            hScrollbarTrack?.removeEventListener("pointerdown", onHTrackDown);
            vScrollbarTrack?.removeEventListener("pointerdown", onVTrackDown);
            window.removeEventListener("pointermove", onPointerMove);
            window.removeEventListener("pointerup", onPointerUp);
            window.removeEventListener("pointercancel", onPointerUp);
            middlePanDispose?.();
            middlePanDispose = null;
            window.removeEventListener("resize", onWindowResize);
            unsubscribeDpr();
            detailCanvas.remove();
            headerCanvas.remove();
            // 这两个属性写在**调用方**的容器上（见创建时的 tooltip 锚点说明），
            // 不属于内核自建的 DOM。重挂载（StrictMode / HMR / 面板重建）会复用
            // 同一个容器，残留的空 `data-tooltip` 会让 AppTooltip 的 closest 命中
            // 一个已无内容注册的死锚点。dispose 必须把自己加的标记一并撤掉。
            container.removeAttribute("data-tooltip");
            container.removeAttribute("data-hs-fade-tooltip-anchor");
            sdfBox.dispose();
            glCanvas.dispose();
        },
    };
}
