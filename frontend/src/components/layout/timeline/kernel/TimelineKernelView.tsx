/**
 * 时间轴渲染内核 · React 外壳
 *
 * 【主要内容】
 * 承载新内核的 React 外壳：提供容器 / 画布 / 自绘滚动条 DOM，把 session 数据与
 * 键位绑定以「镜像 ref」形式喂给命令式宿主（`createTimelineKernelHost`），并把
 * 标尺 / 轨道头 / 播放头等**保留为 DOM** 的外部元素交给宿主在 rAF 内同步。
 * 播放头位置另以实时 getter（`getPlayheadSec`）注入宿主：镜像滞后一次提交，
 * 只有 getter 读得到当帧真值（见 `readPlayheadSec`）。
 *
 * 【作用】
 * React 只做三件事：提供 DOM、提供低频数据、接收低频回调（行高 / 缩放 / 场景标脏）；
 * 高频滚动、渲染、DOM 同步全部由宿主在 rAF 内完成，不经 React。
 * 宿主句柄经 `hostRef` 外泄给面板，供播放头桥接每帧请求重绘
 * （`invalidatePlayhead`：镜像变化不会自动标脏）。
 *
 * 【与其他模块的关系】
 * - 上游：`TimelinePanel` 在开关开启时渲染本组件（替换旧轨道区）。
 * - 下游：`host/timelineKernelHost` 持有全部 GL 与输入资源。
 * - 数据：`useAppSelector` 读 session（tracks / clips / 网格参数 / 主题）与
 *   keybindings（滚轮手势语义）。
 *
 * 【边界（为什么标尺与轨道头不是自绘）】
 * 标尺（含 Tempo Map 行）与左侧轨道头是重交互、低频变化的 DOM 子树：搬进 canvas
 * 等于重写 Tempo 旗帜拖拽、内联编辑、右键菜单与电平表。这里只把「跟随视口」的部分
 * 收敛为每帧一次 transform / scrollTop 写入——成本与图层数无关，且视觉天然与旧实现
 * 一致。轨道区（网格 / clip / 波形 / 交互）才是滚动性能的瓶颈所在，由内核自绘。
 */

import React from "react";

import { useAppSelector } from "../../../../app/hooks";
import { resolveScrollableProjectSec } from "../../../../features/session/projectBoundary";
import {
    getCaptureBandsAt,
    subscribeCapture,
    useCaptureScrollExtent,
} from "../../../../features/capture/captureRange";
import { readVisualPlayheadSec } from "../../../../features/capture/visualPlayheadBus";
import { useAppTheme } from "../../../../theme/AppThemeProvider";
import { selectKeybinding } from "../../../../features/keybindings/keybindingsSlice";
import { readDevicePixelRatio, wholeDevicePxLength } from "../../../../utils/devicePixelLine";
import type { ClipInfo } from "../../../../features/session/sessionTypes";
import { SnapHighlightLayer } from "../SnapHighlightLayer";
import { TrackDropTargetLayer } from "../TrackDropTargetLayer";
import { CLIP_BODY_PADDING_Y, CLIP_HEADER_HEIGHT } from "../constants";
import { KernelClipInlineEditor } from "./KernelClipInlineEditor";
import { createTimelineAxis, type TimelineAxis } from "../../renderKernel/timelineAxis";
import { TimelineWaveformSurface } from "../TimelineWaveformSurface";
import { TimelineA11yLayer } from "../a11y/TimelineA11yLayer";
import {
    createTimelineKernelHost,
    type TimelineKernelData,
    type TimelineKernelHost,
    type TimelineKernelInteractions,
} from "./host/timelineKernelHost";
import { frontendLog } from "../../../../services/frontendLog";
import {
    useViewportGestures,
    dispatchPinchWheel,
} from "../../../../features/touch/useViewportGestures";
import { resolveTouchIntent } from "../../../../features/touch/touchIntent";
import { surfaceProfile, subscribeSurfaceProfile } from "../../../../services/surfaceProfileStore";

/** `activeGroupIds` / `disabledGroupIds` 缺省时的稳定空数组（`?? []` 每渲染换新引用）。 */
const NO_GROUP_IDS: readonly string[] = [];

/**
 * 渲染期镜像 ref 的浅 diff 写入：逐字段 `Object.is` 比较，全等复用旧对象、
 * 任何字段变化才整体替换（约定详见 TimelineKernelView 内「渲染期镜像」注记）。
 *
 * 首帧配合 `useRef({} as T)` 哨兵使用：哨兵必有字段不等而被整体替换，
 * 哨兵本身不会存活到任何读取点。
 */
function shallowDiffRef<T extends object>(ref: React.MutableRefObject<T>, build: () => T): void {
    const next = build();
    const prev = ref.current;
    for (const key of Object.keys(next) as Array<keyof T>) {
        if (!Object.is(prev[key], next[key])) {
            ref.current = next;
            return;
        }
    }
}

export interface TimelineKernelViewProps {
    /** 行高（与左侧轨道头同源；内核不自行维护行高）。 */
    readonly rowHeight: number;
    /** 竖直缩放请求：内核解析手势后回调，由面板写入行高状态。 */
    readonly onRowHeightChange: (rowHeightPx: number) => void;
    /** 初始水平缩放（持久化恢复值），仅用于首次创建滚动内核。 */
    readonly initialPxPerSec: number;
    /** 水平缩放变化（内核为真值源），用于驱动标尺刻度等 React 侧派生量。 */
    readonly onPxPerSecChange: (pxPerSec: number) => void;
    /**
     * 滚轮缩放请求：内核算好目标后交给 React 落地。
     *
     * 标尺是 DOM、由 React 用 `pxPerSec` 布局；若内核自己先切缩放，缩放过程中标尺
     * 会整整落后一个滚轮步。实现方必须在同一次提交的 layout effect 里把这个
     * `{pxPerSec, scrollLeft}` 应用到内核（`setViewport`），两层才会同帧切换。
     */
    readonly onZoomRequest?: (next: { pxPerSec: number; scrollLeft: number }) => void;
    /**
     * 水平滚动位置的量化提交（每 256px 一次，**缩放变化时必定提交**）。
     *
     * 标尺的**刻度范围**由 React 按 `(pxPerSec, scrollLeft)` 计算（`timelineTicks`），
     * 内核只写标尺内容层的 transform 会让刻度停留在初始视口——滚动后刻度消失。
     * 缩放也必须随同提交：只给位置会让刻度窗口按新缩放换算旧像素位置（见宿主
     * 同名 option 的说明）。
     */
    readonly onScrollLeftCommit?: (scrollLeftPx: number, pxPerSec: number) => void;
    /**
     * 水平滚动位置的逐帧通知（跨面板同步用）。
     *
     * 【为什么与 `onScrollLeftCommit` 分开】后者是量化 256px 的 React 对齐
     * 提交；把它当同步通道会让参数编辑器滞后一跳一跳（见宿主同名 option 说明）。
     */
    readonly onScrollLeftFrame?: (scrollLeftPx: number) => void;
    /**
     * 视口宽度回写（尺寸变化时一次）。
     *
     * 标尺的刻度窗口按 `[scrollLeft, scrollLeft + viewportWidth]` 计算；内核模式下
     * 旧的滚动容器不存在，其 ResizeObserver 不会触发——不回写时窗口宽度停在初始值，
     * 标尺只显示得出前面一段刻度。
     */
    readonly onViewportWidthChange?: (widthPx: number) => void;
    /** 播放头位置读取（工程秒）：取视觉插值后的实时值，避免播放时滞后。 */
    readonly getPlayheadSec: () => number;
    /** 标尺内容层（宿主在 rAF 内写 transform 跟随水平滚动）。 */
    readonly rulerContentRef?: React.MutableRefObject<HTMLElement | null>;
    /** 轨道头滚动容器（宿主在 rAF 内写 scrollTop 跟随纵向滚动）。 */
    readonly trackListScrollerRef?: React.MutableRefObject<HTMLElement | null>;
    /**
     * 标尺播放头竖线（**位于标尺内容层之外**，视口坐标）。
     *
     * 宿主写它的 `left`：与轨道区播放头同帧、同左缘（`playheadLineLeftPx`）。
     * 位置由内核逐帧命令式驱动，React 只给首帧初值（见 `TimeRulerPlayhead`）。
     */
    readonly rulerPlayheadLineRef?: React.MutableRefObject<HTMLElement | null>;
    /**
     * 标尺播放头**倒三角**（与竖线同帧、同视口左缘）。
     *
     * 【为什么也要由内核写】三角此前只在面板的挂载 layout effect 里定位过一次，
     * 宿主接管后不再更新 —— 表现为"三角停在工程起始处不动"。
     */
    readonly rulerPlayheadHeadRef?: React.MutableRefObject<HTMLElement | null>;
    /** 宿主句柄出口：面板用它把「轨道头滚动」等外部意图转发给内核。 */
    readonly hostRef?: React.MutableRefObject<TimelineKernelHost | null>;
    /**
     * 交互回调（内核只做命中与手势，编辑语义交回面板 / Redux）。
     *
     * 引用须稳定（用 `useCallback`）：内核在创建时取一次，引用抖动不会生效。
     */
    readonly interactions?: TimelineKernelInteractions;
    /**
     * 激活 / 禁用的分组 id（header 控件命中需要）。
     *
     * 分组状态会改变链徽标的**可见性**，而可见性决定后续徽标的 x 偏移——不传会让
     * 命中区与绘制区错位（表现为「点静音点到了链」）。由面板传入：面板是分组语义
     * 的唯一持有者（激活集合由选中态派生）。
     */
    readonly activeGroupIds?: readonly string[];
    readonly disabledGroupIds?: readonly string[];
    /**
     * 静音检测预览区段（`session.silencePreviewSegments`）：clip id → 工程秒区间。
     *
     * 由面板传入（它是检测状态的唯一持有者）；内核只负责画成半透明红色覆盖层。
     */
    readonly silenceSegmentsByClipId?: Readonly<
        Record<string, ReadonlyArray<readonly [number, number]>>
    >;
    /**
     * 是否平铺显示全部 Take（`session.showAllTakes`）。
     *
     * 影响多 Take 的 lane 命中（分界线绘制由波形面与模型各自消费同一份设置）；
     * 缺省 true（与 session 默认值一致）。
     */
    readonly showAllTakes?: boolean;
    /**
     * 内核态行内编辑（重命名 / 增益 / 速率）。
     *
     * 由面板提供：面板持有编辑状态与提交语义（值的格式化与解析是领域知识——
     * 增益是 dB、速率有 `x` / `%` 前缀，不属于输入框）。视图只负责把它定位到
     * clip header 上，并在滚动时随视口更新位置。
     */
    readonly inlineEdit?: {
        readonly clipId: string;
        readonly field: "name" | "gain" | "rate";
        readonly initialValue: string;
        readonly inputMode?: "text" | "decimal";
        readonly onCommit: (value: string) => void;
        readonly onCancel: () => void;
    } | null;
    /**
     * 吸附高亮层的上下文（缺省不渲染该层）。
     *
     * 层内元素用**内容坐标**布局（与旧实现一致：吸附竖线是 `marker.sec × pxPerSec`），
     * 由宿主整层平移跟随视口（见 `TimelineKernelDomSync.snapHighlightContent`）。
     * 旧实现靠原生滚动平移它，内核自绘滚动后必须显式补上这一层平移，否则
     * 吸附高亮要么不显示（挂在旧分支里），要么位置不随滚动。
     *
     * `pxPerSec` / 行高 / 轨道列表都取自 React 侧（与面板同源）：拖拽期间缩放与
     * 行高是低频操作，不需要内核在 rAF 内写。
     */
    readonly snapHighlight?: {
        /** 当前水平缩放（CSS px/秒）。 */
        readonly pxPerSec: number;
        /** 内容层宽度（含右侧虚拟延伸，与旧实现同源）。 */
        readonly contentWidth: number;
        /** 内容层高度（全部轨道总高）。 */
        readonly contentHeight: number;
    };
    /**
     * 素材拖入预览（缺省不渲染；拖入期间由面板给出）。
     *
     * 几何为**内容坐标**（与旧实现一致：`startSec × pxPerSec`），由宿主整层平移
     * 跟随视口。纵向位置按 `rowHeight` 换算（面板没有行高）。
     */
    readonly dropPreview?: {
        /** 内容坐标左缘。 */
        readonly leftPx: number;
        /** 内容坐标宽度（`durationSec × pxPerSec`）。 */
        readonly widthPx: number;
        /**
         * 落点轨道；`null` = 落在**全部轨道之下**（将新建轨道）。
         *
         * 旧实现同样允许 `null`，并用 `rowTopForTrackId(null) = tracks.length × rowHeight`
         * 把预览画在**新轨道那一行**——拖到下方时用户能看到素材预览（新前端曾漏掉
         * 这一支：`null` 直接不渲染，拖到下方就没有任何预览）。
         */
        readonly trackId: string | null;
        readonly fileName: string;
        readonly contentWidth: number;
        readonly contentHeight: number;
    };
    /**
     * 素材拖入（由面板提供）。
     *
     * 【为什么挂在内核容器上】旧实现的 `onDragOver` / `onDrop` 挂在
     * `TimelineScrollArea` 上，而内核模式下该组件不挂载——拖入会走浏览器默认
     * 行为（打开文件）。处理器内部用 `e.currentTarget` 的 bounds 算落点，因此
     * **必须挂在真正承载时间轴的容器上**，不能挪到含标尺的外层（会整体偏移一个
     * 标尺高度，落点算到错误轨道）。
     */
    readonly onDragOver?: React.DragEventHandler<HTMLDivElement>;
    readonly onDrop?: React.DragEventHandler<HTMLDivElement>;
    /**
     * 拖出容器。
     *
     * 与 `onDragOver` / `onDrop` 挂在同一处：旧实现靠它在拖离时清掉落点预览，
     * 缺了它预览会一直挂在画面上（没有任何后续事件会清它）。
     */
    readonly onDragLeave?: React.DragEventHandler<HTMLDivElement>;
    /**
     * 拖入预览**内层元素**的 ref（供调用方命令式移动）。
     *
     * 与 `onDragOver` / `onDrop` 同一目的：`useTimelineDragDrop` 在拖动期间用
     * 直接写 `style` 的方式移动预览（不 setState，避免每帧重渲染整个面板）。旧实现
     * 把这个 ref 挂在旧滚动容器渲染的元素上；内核模式下那块 DOM 不挂载，ref 恒为
     * null，于是**同一条轨道内**移动指针时预览完全不动（state 里的 trackId / path
     * 没变 → React 不重渲染，而命令式写入又落空）。
     */
    readonly dropPreviewItemRef?: React.MutableRefObject<HTMLDivElement | null>;
    /**
     * 拖到**全部轨道之下**（新建轨道）时的幽灵行（缺省不渲染）。
     *
     * 旧实现把它画在最后一条轨道正下方（`clipDropNewTrack` 分支）：一行虚线框 +
     * 待落库 clip 的半透明预览。行位置按 `tracks.length * rowHeight` 换算，因此
     * 这里只需要内容坐标的左缘 / 宽度。
     */
    readonly newTrackDrop?: {
        /** 待落库 clip 的内容坐标几何。 */
        readonly items: readonly {
            readonly key: string;
            readonly leftPx: number;
            readonly widthPx: number;
        }[];
        /** 内容层宽度（用于横向裁剪，与其它内容层同源）。 */
        readonly contentWidth: number;
    } | null;
    /**
     * copy 拖拽的 ghost 预览（缺省不渲染该层）。
     *
     * 【为什么内核需要一个独立图层】移动语义下"乐观位置"就够——内核重建几何时
     * 把 clip 画到新位置即可。但 copy 模式下**原 clip 不动**，没有乐观位置可依赖，
     * 必须由面板给出 ghost。
     *
     * 【坐标系】与 `snapHighlight` 同一机制：层内元素用**内容坐标**布局，宿主在
     * rAF 内整层 `translate(-scrollLeft, -scrollTop)`（见 `TimelineKernelDomSync.ghostContent`）。
     * 背景色由面板算好传入（`color-mix` 的轨道色归一化在面板侧，内核不重复该逻辑）。
     */
    readonly ghost?: {
        readonly items: readonly {
            /** React key。 */
            readonly key: string;
            /** 内容坐标左缘（= 目标起始时间 × pxPerSec）。 */
            readonly leftPx: number;
            /** 内容坐标宽度（= clip 长度 × pxPerSec）。 */
            readonly widthPx: number;
            /** 落点轨道：纵向位置由视图按 `rowHeight` 换算（面板没有行高）。 */
            readonly trackId: string;
            /**
             * 已算好的 CSS 背景（header 条 / body 区）。
             *
             * 由面板给出而不是视图算：轨道色归一化（`normalizedTrackColorCss`）
             * 需要 `darkMode`，那是面板的渲染模式状态；视图重复这套配色逻辑
             * 迟早与真实 clip 分叉。
             */
            readonly headerBackground: string;
            readonly bodyBackground: string;
        }[];
        readonly contentWidth: number;
        readonly contentHeight: number;
    };
    /**
     * 内核**不可用**时通知面板（当前只有一种原因：WebGL2 上下文创建失败）。
     *
     * 【为什么必须由面板接手】
     * 内核的网格与 clip 几何**只有 GL 一条渲染路径**——本视图内没有 Canvas2D 的等效
     * 绘制。旧的 `TimelineScrollArea` / `TimelineCanvasViewport` 曾持有那条路径，但它们
     * 已随"渲染内核唯一路径"改造**删除**，因此**没有可回退的第二套实现**：面板收到本
     * 回报后渲染 `KernelUnavailableNotice`（可自助排障的失败界面），而不是切换到另一套
     * 渲染器。
     *
     * 【为什么必须显式告知用户（不能只留一行红字或静默空白）】
     * WebGL2 不可用（老驱动 / 远程桌面 / GPU 黑名单 / 上下文数超限）是**预期内的环境
     * 差异**，不是程序缺陷。失败界面给出原因、排查清单与可复制的诊断信息，用户才能自助
     * 判断；这是"绝不静默降级"结论（Phase 3 计划 R8）的落地方式。
     *
     * 特殊说明：面板收到后应当把内核开关**永久置为不可用**（本次会话内），否则
     * 每次重渲染都会再挂一次内核、再失败一次。
     *
     * @param reason 失败原因（用于日志 / 诊断，不面向最终用户展示）。
     */
    readonly onUnavailable?: (reason: string) => void;
}

export const TimelineKernelView: React.FC<TimelineKernelViewProps> = (props) => {
    const {
        rowHeight,
        onRowHeightChange,
        initialPxPerSec,
        onPxPerSecChange,
        onZoomRequest,
        getPlayheadSec,
        rulerContentRef,
        trackListScrollerRef,
        rulerPlayheadLineRef,
        rulerPlayheadHeadRef,
        hostRef,
        interactions,
        snapHighlight,
        ghost,
        dropPreview,
        onDragOver,
        onDragLeave,
        dropPreviewItemRef,
        onDrop,
        newTrackDrop,
        inlineEdit,
        activeGroupIds,
        disabledGroupIds,
        silenceSegmentsByClipId,
        showAllTakes,
        onScrollLeftCommit,
        onScrollLeftFrame,
        onViewportWidthChange,
        onUnavailable,
    } = props;

    const containerRef = React.useRef<HTMLDivElement | null>(null);
    const canvasRef = React.useRef<HTMLCanvasElement | null>(null);
    const hThumbRef = React.useRef<HTMLDivElement | null>(null);
    const vThumbRef = React.useRef<HTMLDivElement | null>(null);
    /** 滚动条轨道容器：承接「点击空白翻页」（原生滚动条的等效交互）。 */
    const hTrackRef = React.useRef<HTMLDivElement | null>(null);
    const vTrackRef = React.useRef<HTMLDivElement | null>(null);
    const playheadLineRef = React.useRef<HTMLDivElement | null>(null);
    /** 吸附高亮内容层容器（宿主在 rAF 内整层平移，跟随视口）。 */
    const snapContentRef = React.useRef<HTMLDivElement | null>(null);
    const captureRangeRef = React.useRef<HTMLDivElement | null>(null);
    /** 捕获带池子（内核逐帧写子元素）与呈现前沿线（内核逐帧写几何）。 */
    const captureBandsRef = React.useRef<HTMLDivElement | null>(null);
    const captureHeadRef = React.useRef<HTMLDivElement | null>(null);
    /**
     * 最新一次渲染的 snapHighlight。
     *
     * 【为什么是 ref】内核宿主只创建一次（挂载 effect 的依赖为空）：直接把 `snapHighlight`
     * 关进 getter 会永远读到首帧的内容宽。这里与 `interactionsRef` 同一约定 —— 渲染期
     * 写入镜像 ref，宿主在帧里现读。
     */
    const snapHighlightRef = React.useRef(snapHighlight);
    snapHighlightRef.current = snapHighlight;
    /** copy ghost 内容层容器（同上）。 */
    const ghostContentRef = React.useRef<HTMLDivElement | null>(null);
    /** 拖入预览内容层容器（同上）。 */
    const dropPreviewContentRef = React.useRef<HTMLDivElement | null>(null);
    /** 新建轨道幽灵行的内容层（同上：常驻容器 + 整层平移）。 */
    const newTrackDropContentRef = React.useRef<HTMLDivElement | null>(null);
    /** 行内编辑浮层根元素（位置与宽度都由宿主在 rAF 内写入）。 */
    const inlineEditorRef = React.useRef<HTMLDivElement | null>(null);
    const localHostRef = React.useRef<TimelineKernelHost | null>(null);
    /** 宿主是否已创建：波形层依赖内核视口源，必须等宿主就绪后再挂载。 */
    const [hostReady, setHostReady] = React.useState(false);
    /** 可见轨道行窗口（内核低频回调）：波形 scene rows 按行构建。 */
    const [visibleRows, setVisibleRows] = React.useState({ firstRow: 0, rowCount: 0 });
    /** 波形层使用的投影快照（行窗口变化时刷新；滚动由视口源驱动，不经 React）。 */
    const [waveformAxis, setWaveformAxis] = React.useState<TimelineAxis | null>(null);
    const [viewportSize, setViewportSize] = React.useState({ width: 0, height: 0 });

    const tracks = useAppSelector((state) => state.session.tracks);
    const clips = useAppSelector((state) => state.session.clips);
    // 可滚域时长必须与参数编辑器**同源**（见 `resolveScrollableProjectSec`）：
    // 两处各取一个来源时内容宽会分叉，同步 scrollLeft 会被浏览器钳制而错位（缺陷 7）。
    // 捕获中的实时位置不在 session.projectSec 里，必须单独并入，否则内容宽在工程
    // 末端就被截断，滚动条到不了当前捕获点、捕获带层也会被裁掉。
    const sessionProjectSec = useAppSelector((state) => state.session.projectSec);
    const captureExtentSec = useCaptureScrollExtent(sessionProjectSec);
    const projectSec = React.useMemo(
        () => resolveScrollableProjectSec(sessionProjectSec, clips, captureExtentSec),
        [sessionProjectSec, clips, captureExtentSec],
    );
    const bpm = useAppSelector((state) => state.session.bpm);
    const beatsPerBar = useAppSelector((state) => state.session.beats);
    const grid = useAppSelector((state) => state.session.grid);
    const primaryTimeUnit = useAppSelector((state) => state.session.primaryTimeUnit);
    const secondaryTimeUnit = useAppSelector((state) => state.session.secondaryTimeUnit);
    const minLabelSpacingPx = useAppSelector((state) => state.session.rulerLabelSpacingPx);
    // 网格密度 / Swing 与 DOM 标尺**同源**（`useTimelineState` 用同一对字段）。
    // 内核此前漏传这两个值，GL 网格便按默认值取步长、且不做 swing 位移，与标尺
    // 的刻度档位和位置分叉 —— 表现为"网格线与标尺刻度对不上"。
    const timelineSnap = useAppSelector((state) => state.session.timelineSnap);
    const minGridSpacingPx = timelineSnap.gridMinSpacingPx;
    const swingPercent = timelineSnap.swingEnabled ? timelineSnap.swingPercent : 0;
    const tempoMap = useAppSelector((state) => state.session.tempoMap);
    const playheadZoomEnabled = useAppSelector((state) => state.session.playheadZoomEnabled);
    /*
     * Clip 选择只有一个真值：`clipSelection`。两个旧字段是它的**投影**（由同一个
     * reducer 写入），这里仍然传下去，是因为内核里还有几处旧消费者；描边与命中
     * 已经改读 `selectedClipIds`。
     */
    const selectedClipIds = useAppSelector((state) => state.session.clipSelection.ids);
    const primaryClipId = useAppSelector((state) => state.session.clipSelection.primaryId);
    const selectedClipId = useAppSelector((state) => state.session.selectedClipId);
    const multiSelectedClipIds = useAppSelector((state) => state.session.multiSelectedClipIds);
    const horizontalZoomKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.horizontalZoom"),
    );
    // 竖直缩放复用 `modifier.pianoRollVerticalZoom`：时间轴与参数编辑器共用
    // 同一个「纵向缩放」语义绑定（旧实现同样如此，见 useTimelineState）。
    const verticalZoomKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.pianoRollVerticalZoom"),
    );
    const scrollHorizontalKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.scrollHorizontal"),
    );
    const scrollVerticalKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.scrollVertical"),
    );
    const scrollbarZoomKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.scrollbarZoom"),
    );
    // 淡变形状循环：修饰键 + 单击包络线切换形状（拖动仍是改长度）。
    const fadeShapeCycleKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.fadeShapeCycleClick"),
    );
    // 点击选择的两个修饰键：与旧实现（`TrackLane` / `ClipItem`）同一套绑定。
    // 写死 Ctrl/Shift 会让用户改绑后两种渲染模式的行为分叉。
    const clipMultiSelectToggleKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.clipMultiSelectToggle"),
    );
    const clipRangeSelectKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.clipRangeSelect"),
    );
    // 音频块范围 → 参数编辑器选区：修饰键 + 双击 block（默认 Alt）。与上面两个
    // 同源读取，用户改绑后内核手势随之改变。
    const clipRangeToParamKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.clipRangeToParamSelection"),
    );
    const cycleMarqueeModeKb = useAppSelector((state) =>
        selectKeybinding(state, "selection.cycleMarqueeMode"),
    );
    // 拉伸 / 曲率修饰键：内核只用于**悬停光标**（按住 = 这个拖拽会做别的事）。
    const clipStretchKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.clipStretch"),
    );
    const fadeCurvatureKb = useAppSelector((state) =>
        selectKeybinding(state, "modifier.fadeCurvatureDrag"),
    );
    const { mode } = useAppTheme();

    const buildKeybindings = () => ({
        horizontalZoom: horizontalZoomKb,
        verticalZoom: verticalZoomKb,
        scrollHorizontal: scrollHorizontalKb,
        scrollVertical: scrollVerticalKb,
        scrollbarZoom: scrollbarZoomKb,
        // 【为什么不再把键位设成 null】此前"形状/曲率不可写"时把这两个键位置空，
        // 于是 Alt 悬停的 `move` 光标形态也一起消失、Ctrl+点击的循环也静默失效 ——
        // 用户看到的是"控件没了"。现在键位**保留**，由语义层按能力决定做什么
        // （能做就做，不能做就明确不做并说明原因）。见 `interactions` 的两个只读标志。
        fadeShapeCycle: fadeShapeCycleKb,
        clipMultiSelectToggle: clipMultiSelectToggleKb,
        clipRangeSelect: clipRangeSelectKb,
        clipRangeToParamSelection: clipRangeToParamKb,
        cycleMarqueeMode: cycleMarqueeModeKb,
        clipStretch: clipStretchKb,
        fadeCurvatureDrag: fadeCurvatureKb,
    });

    const buildData = (): TimelineKernelData => ({
        tracks,
        clips,
        projectSec,
        darkMode: mode === "dark",
        bpm,
        beatsPerBar,
        grid,
        primaryTimeUnit,
        secondaryTimeUnit,
        minLabelSpacingPx,
        minGridSpacingPx,
        swingPercent,
        tempoMap,
        rowHeight,
        playheadSec: getPlayheadSec(),
        keybindings: keybindingsRef.current,
        playheadZoomEnabled,
        initialPxPerSec,
        selectedClipIds,
        primaryClipId,
        selectedClipId,
        multiSelectedClipIds,
        activeGroupIds: activeGroupIds ?? NO_GROUP_IDS,
        disabledGroupIds: disabledGroupIds ?? NO_GROUP_IDS,
        silenceSegmentsByClipId,
        showAllTakes: showAllTakes ?? true,
    });

    // ── 渲染期镜像（数据/回调 ref 均经浅 diff 写入）─────────────────────────
    //
    // 镜像在渲染期写 ref，宿主在 rAF 内读取（避免宿主订阅 React 状态）。
    //
    // 【为什么要浅 diff 而不是无条件重建】无条件 `ref.current = build()` 意味着
    // 每次渲染都换全新对象——外层 20+ 字段、keybindings 11 字段、两个 `?? []`
    // 兜底数组全是新引用。宿主每帧 rAF 都读这份数据，引用抖动会让它把"数据
    // 没变"当成"变了"；同时也把面板每次重渲都变成一批稳定分配。逐字段
    // `Object.is` 比较，全等就复用上一份对象（引用保持稳定），任何字段变化
    // 才整体替换。嵌套对象（keybindings）同样走浅 diff，保证全等时复用旧引用。
    //
    // `{} as T` 哨兵只存在于本轮渲染体内、浅 diff 之前：首帧必有一个字段
    // 不等（undefined ≠ 值），整个哨兵对象会被真实构建结果替换。
    const keybindingsRef = React.useRef<ReturnType<typeof buildKeybindings>>(
        {} as ReturnType<typeof buildKeybindings>,
    );
    const dataRef = React.useRef<TimelineKernelData>({} as TimelineKernelData);
    shallowDiffRef(keybindingsRef, buildKeybindings);
    shallowDiffRef(dataRef, buildData);

    /**
     * 可见行窗口变化（内核低频回调）：刷新行窗口与波形投影快照。
     *
     * 频率约束：内核只在「行窗口真正变化」时回调（每滚过一行一次），因此这里
     * 的 setState 不会进入滚动热路径。
     */
    const handleVisibleRowsChange = React.useCallback((firstRow: number, rowCount: number) => {
        setVisibleRows((prev) =>
            prev.firstRow === firstRow && prev.rowCount === rowCount
                ? prev
                : { firstRow, rowCount },
        );
        const host = localHostRef.current;
        if (host === null) return;
        const next = host.getAxis();
        // 只在**真正参与渲染的字段**变化时替换 state：总线驱动下 axis 的
        // scrollLeft / scrollTop 恒被总线快照覆盖（不参与绘制），若每次跨行都
        // 换一个新对象，只会白白让 `WaveformSurface.visualSignature` 失效、
        // 多走一轮 React 提交与重绘。pxPerSec / viewportWidthPx / dpr 才是
        // 波形面从 props.axis 实际读取的字段。
        setWaveformAxis((prev) =>
            prev !== null &&
            prev.pxPerSec === next.pxPerSec &&
            prev.viewportWidthPx === next.viewportWidthPx &&
            prev.dpr === next.dpr
                ? prev
                : next,
        );
    }, []);

    /**
     * 视口尺寸由内核统一量测并广播，本组件不再自行 `clientWidth` 量测。
     *
     * 【为什么】内核、GL 画布、波形层、吸附高亮层挂在同一个容器上。旧实现两处
     * 量测：内核用 `contentRect`（分数），本组件用 `clientWidth`（整数）——同一个
     * 容器得出两个数，各层算出的物理尺寸可能相差一个设备像素，叠加后互相错位。
     * 现在只有内核一处量测（`getBoundingClientRect`，与 `contentRect` 同口径）。
     */
    const handleViewportSizeChange = React.useCallback((width: number, height: number) => {
        setViewportSize((prev) =>
            prev.width === width && prev.height === height ? prev : { width, height },
        );
    }, []);

    // 回调镜像：宿主持有的是稳定函数，函数内部读取最新回调，避免重建宿主。
    // 同样走浅 diff：回调引用没变时保持对象引用稳定（哨兵语义同上）。
    const buildCallbacks = () => ({
        onRowHeightChange,
        onPxPerSecChange,
        onZoomRequest,
        getPlayheadSec,
        onVisibleRowsChange: handleVisibleRowsChange,
        onScrollLeftCommit,
        onScrollLeftFrame,
        onViewportWidthChange,
        onViewportSizeChange: handleViewportSizeChange,
        onUnavailable,
    });
    const callbacksRef = React.useRef<ReturnType<typeof buildCallbacks>>(
        {} as ReturnType<typeof buildCallbacks>,
    );
    shallowDiffRef(callbacksRef, buildCallbacks);

    // 交互回调镜像：同上（面板用 useCallback 提供，但引用仍可能在依赖变化时更新）。
    const interactionsRef = React.useRef<TimelineKernelInteractions | undefined>(interactions);
    interactionsRef.current = interactions;
    /**
     * 稳定引用的交互回调集合（内核创建时只取一次，引用抖动不生效）。
     *
     * ⚠️ **这里是手工维护的转发清单**：`TimelineKernelInteractions` 上新增的每一个
     * 回调都必须同步加进来，否则宿主调用的是 `undefined`——表现为「功能完全没反应，
     * 但也没有任何报错」（已在 `onSelectClip` 新增参数与 `onFadeHover` 上各踩一次）。
     * 新增回调时请连同参数一并转发。
     */
    const stableInteractions = React.useMemo<TimelineKernelInteractions>(
        () => ({
            get geometryReadOnly() {
                return interactionsRef.current?.geometryReadOnly;
            },
            get fadeShapeReadOnly() {
                return interactionsRef.current?.fadeShapeReadOnly;
            },
            get fadeCurvatureReadOnly() {
                return interactionsRef.current?.fadeCurvatureReadOnly;
            },
            onSeek: (sec, phase, trackId) => interactionsRef.current?.onSeek?.(sec, phase, trackId),
            onSeekTo: (sec) => interactionsRef.current?.onSeekTo?.(sec),
            onSelectClip: (clipId, additive, rangeSelect, clientX) =>
                interactionsRef.current?.onSelectClip?.(clipId, additive, rangeSelect, clientX),
            onClipParamSelectionGesture: (clipId, mode) =>
                interactionsRef.current?.onClipParamSelectionGesture?.(clipId, mode),
            onToggleClipMute: (clipId, nextMuted) =>
                interactionsRef.current?.onToggleClipMute?.(clipId, nextMuted),
            onOpenClipFormant: (clipId, screenX, screenY) =>
                interactionsRef.current?.onOpenClipFormant?.(clipId, screenX, screenY),
            onToggleGroupDisabled: (groupId) =>
                interactionsRef.current?.onToggleGroupDisabled?.(groupId),
            onBadgeEditStart: (clipId, field, screenX, screenY) =>
                interactionsRef.current?.onBadgeEditStart?.(clipId, field, screenX, screenY),
            onClipPointerDownIntercept: (args) =>
                interactionsRef.current?.onClipPointerDownIntercept?.(args) ?? false,
            onClipDoubleClick: (args) =>
                interactionsRef.current?.onClipDoubleClick?.(args) ?? false,
            onMidiChipActivate: (clipId) => interactionsRef.current?.onMidiChipActivate?.(clipId),
            onGainDragPreview: (args) => interactionsRef.current?.onGainDragPreview?.(args),
            onGainDragCommit: (args) => interactionsRef.current?.onGainDragCommit?.(args),
            onGainReset: (clipId) => interactionsRef.current?.onGainReset?.(clipId),
            onRateBadgeMenu: (clipId, screenX, screenY) =>
                interactionsRef.current?.onRateBadgeMenu?.(clipId, screenX, screenY),
            onRenameClipStart: (clipId, screenX, screenY) =>
                interactionsRef.current?.onRenameClipStart?.(clipId, screenX, screenY),
            onCrossfadeGripPreview: (args) =>
                interactionsRef.current?.onCrossfadeGripPreview?.(args),
            onCrossfadeGripCommit: (args) => interactionsRef.current?.onCrossfadeGripCommit?.(args),
            onSnapOffsetPreview: (args) => interactionsRef.current?.onSnapOffsetPreview?.(args),
            onSnapOffsetCommit: (args) => interactionsRef.current?.onSnapOffsetCommit?.(args),
            onFadeShapeCycle: (clipId, side) =>
                interactionsRef.current?.onFadeShapeCycle?.(clipId, side),
            onCrossfadeCycle: (sides) => interactionsRef.current?.onCrossfadeCycle?.(sides),
            onResetFadeCurvature: (sides) => interactionsRef.current?.onResetFadeCurvature?.(sides),
            onDragPreview: (args) => interactionsRef.current?.onDragPreview?.(args),
            onDragCommit: (args) => interactionsRef.current?.onDragCommit?.(args),
            onTrimPreview: (args) => interactionsRef.current?.onTrimPreview?.(args),
            onTrimCommit: (args) => interactionsRef.current?.onTrimCommit?.(args),
            onFadePreview: (args) => interactionsRef.current?.onFadePreview?.(args),
            onFadeCommit: (args) => interactionsRef.current?.onFadeCommit?.(args),
            onBoxSelectPreview: (args) => interactionsRef.current?.onBoxSelectPreview?.(args),
            onBoxSelectCommit: (args) => interactionsRef.current?.onBoxSelectCommit?.(args),
            onBoxSelectToParamSelection: (args) =>
                interactionsRef.current?.onBoxSelectToParamSelection?.(args),
            onContextMenu: (args) => interactionsRef.current?.onContextMenu?.(args),
            onFadeContextMenu: (request) => interactionsRef.current?.onFadeContextMenu?.(request),
            onFadeHover: (args, clientX, clientY) =>
                interactionsRef.current?.onFadeHover?.(args, clientX, clientY),
            onClipHover: (args) => interactionsRef.current?.onClipHover?.(args),
            onActivateTake: (clipId, takeId, sec) =>
                interactionsRef.current?.onActivateTake?.(clipId, takeId, sec),
        }),
        [],
    );

    /**
     * 内核视口源适配器（供波形面订阅）。
     *
     * 引用必须稳定：`WaveformSurface` 在 `props.viewportSource` 变化时会重新注册
     * 图层，引用抖动会导致反复注销 / 注册。
     */
    const kernelViewportSource = React.useMemo(
        () => ({
            getAxis: (): TimelineAxis => {
                const host = localHostRef.current;
                if (host !== null) return host.getAxis();
                // 宿主未就绪：返回占位投影（波形此时尚未挂载，不会被读到）。
                return createTimelineAxis({
                    pxPerSec: 1,
                    scrollLeftPx: 0,
                    scrollTopPx: 0,
                    viewportWidthPx: 1,
                    dpr: 1,
                });
            },
            register: (
                layer: { name: string; paint: (axis: TimelineAxis) => void },
                order: number,
            ) => localHostRef.current?.registerViewportLayer(layer, order) ?? (() => undefined),
        }),
        [],
    );

    /** 波形行数据：只构建可见行窗口内的轨道（每行都会触发 peaks 预加载）。 */
    const waveformTracks = React.useMemo(
        () => tracks.slice(visibleRows.firstRow, visibleRows.firstRow + visibleRows.rowCount),
        [tracks, visibleRows],
    );
    const waveformClipsByTrackId = React.useMemo(() => {
        const map: Record<string, ClipInfo[]> = {};
        for (const track of waveformTracks) map[track.id] = [];
        for (const clip of clips) {
            const list = map[clip.trackId];
            if (list !== undefined) list.push(clip);
        }
        return map;
    }, [waveformTracks, clips]);

    // 视口尺寸由内核发布（见 handleViewportSizeChange）：波形画布与内核视口同尺寸
    // （竖直由 axis.scrollTopPx 平移）。此处不再自行量测。

    // 挂载：创建宿主（GL 初始化失败时展示回退提示而不是崩溃）。
    React.useEffect(() => {
        const container = containerRef.current;
        const canvas = canvasRef.current;
        const hThumb = hThumbRef.current;
        const vThumb = vThumbRef.current;
        if (!container || !canvas || !hThumb || !vThumb) return;
        let host: TimelineKernelHost | null = null;
        try {
            host = createTimelineKernelHost({
                container,
                canvas,
                hScrollbarThumb: hThumb,
                vScrollbarThumb: vThumb,
                hScrollbarTrack: hTrackRef.current ?? undefined,
                vScrollbarTrack: vTrackRef.current ?? undefined,
                data: () => dataRef.current,
                // 播放头实时读取：宿主构造时只取一次实参，因此这里必须传**稳定**的
                // 包装函数，内部经 callbacksRef 转发到最新的 getPlayheadSec。
                //
                // 【为什么不能只靠 data().playheadSec】镜像由本组件在 render 期写入，
                // 而视觉插值 ref 是在 `useVisualPlayhead` 的 effect 里更新的——镜像
                // 因此滞后一次提交，用它定位播放头会停在上一次的位置（实测连续两次
                // seek，镜像恰好差一次）。getter 直连面板 ref，读到当帧真值。
                playheadSec: () => callbacksRef.current.getPlayheadSec(),
                // 全部传 getter：这些元素可能在本视图（宿主）创建之后才挂载或被重建，
                // 按值捕获会让宿主永久持有 null / 脱离文档的节点，写入从此静默失效。
                sync: {
                    rulerContent: () => rulerContentRef?.current ?? null,
                    trackListScroller: () => trackListScrollerRef?.current ?? null,
                    playheadLine: () => playheadLineRef?.current ?? null,
                    rulerPlayheadLine: () => rulerPlayheadLineRef?.current ?? null,
                    rulerPlayheadHead: () => rulerPlayheadHeadRef?.current ?? null,
                    snapHighlightContent: () => snapContentRef.current,
                    captureRangeContent: () => captureRangeRef.current,
                    captureRangeHead: () => captureHeadRef.current,
                    captureBands: () => getCaptureBandsAt(readVisualPlayheadSec()),
                    captureContentWidth: () => snapHighlightRef.current?.contentWidth ?? 0,
                    ghostContent: () => ghostContentRef.current,
                    dropPreviewContent: () => dropPreviewContentRef.current,
                    newTrackDropContent: () => newTrackDropContentRef.current,
                },
                onRowHeightChange: (px) => callbacksRef.current.onRowHeightChange(px),
                onZoomChange: (pxPerSec) => callbacksRef.current.onPxPerSecChange(pxPerSec),
                onZoomRequest: (next) => callbacksRef.current.onZoomRequest?.(next),
                onVisibleRowsChange: (firstRow, rowCount) =>
                    callbacksRef.current.onVisibleRowsChange(firstRow, rowCount),
                interactions: stableInteractions,
                onScrollLeftCommit: (px, pxPerSec) =>
                    callbacksRef.current.onScrollLeftCommit?.(px, pxPerSec),
                onScrollLeftFrame: (px) => callbacksRef.current.onScrollLeftFrame?.(px),
                onViewportWidthChange: (px) => callbacksRef.current.onViewportWidthChange?.(px),
                onViewportSizeChange: (width, height) =>
                    callbacksRef.current.onViewportSizeChange(width, height),
            });
        } catch (error) {
            // 内核没有 Canvas2D 等效绘制（GL 是唯一路径），本视图无法自行降级：
            // 回报给面板，由它渲染失败界面（见 `onUnavailable` 的说明）。
            const reason = error instanceof Error ? error.message : String(error);
            frontendLog(
                "warn",
                "[TimelineKernelView] kernel unavailable; reporting to the panel to show the troubleshooting UI",
                error,
            );
            callbacksRef.current.onUnavailable?.(reason);
            return;
        }
        localHostRef.current = host;
        if (hostRef !== undefined) hostRef.current = host;
        // dev-only 调试出口：浏览器里读取内核视口真值（缩放 / 滚动 / 投影），
        // 用于核对「标尺（React 派生量）与网格（内核真值）是否一致」这类问题。
        // 生产构建不挂载（`import.meta.env.DEV` 为 false 时整段被裁剪）。
        if (import.meta.env.DEV) {
            (window as unknown as { __hfsKernel?: TimelineKernelHost }).__hfsKernel = host;
        }
        // 宿主就绪后再挂载波形层：它需要内核视口源（见 kernelViewportSource）。
        setWaveformAxis(host.getAxis());
        setHostReady(true);
        return () => {
            host?.dispose();
            localHostRef.current = null;
            if (hostRef !== undefined) hostRef.current = null;
            if (import.meta.env.DEV) {
                // 与钢琴卷帘的 `__hsPianoRollKernel` 同一条纪律：宿主一旦销毁，调试
                // 全局也必须跟着摘掉 —— 否则 dev 工具读到的是带陈旧场景缓冲的死宿主。
                delete (window as unknown as { __hfsKernel?: TimelineKernelHost }).__hfsKernel;
            }
            setHostReady(false);
        };
        // 只在挂载时创建：宿主是长生命周期运行时对象，数据经 dataRef 流入。
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    // 捕获状态每 200 ms 推进一次：请内核补一帧**叠加层**（不重建场景几何）。
    // 参数编辑器早就有同一条订阅（见 usePianoRollViewport）；时间轴此前靠
    // CaptureRangeLayer 的 React 订阅重渲染，那条路已删（几何现在只在 syncDom 里写）。
    React.useEffect(() => {
        return subscribeCapture(() => {
            localHostRef.current?.invalidatePlayhead();
        });
    }, []);

    // ── 触摸视口手势（平移 / 捏合）──────────────────────────────────
    //
    // 【为什么挂在这里而不是面板】手势必须比编辑手势**更早**看到 pointerdown：
    // 宿主把编辑手势挂在容器的冒泡阶段，本 hook 用 capture 阶段拦截并在平移
    // 成立时 stopPropagation，编辑手势因此完全看不到那一次按下（不会「边滚边
    // 拖 Clip」）。容器就是这个组件的根节点，挂载点天然稳定。
    //
    // 【能力位为假时零注册】桌面 `input.two_finger_gesture === false`，hook 连
    // 监听器都不装 —— 桌面交互路径逐字节不变（含触摸屏笔记本）。
    const touchGesturesEnabled = React.useSyncExternalStore(
        subscribeSurfaceProfile,
        () => surfaceProfile().input.two_finger_gesture,
        () => false,
    );
    const gestureAdapter = React.useMemo(
        () => ({
            panBy(dx: number, dy: number) {
                const host = localHostRef.current;
                if (host === null) return;
                const view = host.getViewport();
                // 手指向右拖 = 内容跟着走 = 视口向左滚。
                host.setScrollLeft(view.scrollLeft - dx);
                host.setScrollTop(view.scrollTop - dy);
            },
            zoomBy(factor: number, clientX: number, clientY: number) {
                const host = localHostRef.current;
                const container = containerRef.current;
                if (host === null || container === null) return;
                // 复用内核既有的滚轮缩放通道：锚点换算、上下限钳制、与参数编辑器
                // 的共享视口同步全部已在里面，捏合只是换了个输入源。
                dispatchPinchWheel(container, clientX, clientY, factor);
            },
            cancelActiveEdit() {
                localHostRef.current?.cancelActiveGesture();
            },
        }),
        [],
    );
    const shouldPanOnPress = React.useCallback((event: PointerEvent) => {
        const host = localHostRef.current;
        if (host === null) return false;
        const hit = host.hitTestAt(event.clientX, event.clientY);
        const intent = resolveTouchIntent({
            hit: hit === "clip" ? "clip-body" : "empty",
            pointerCount: 1,
            tool: "select",
            gestureEnabled: true,
        });
        return intent === "pan";
    }, []);
    useViewportGestures({
        elementRef: containerRef,
        enabled: touchGesturesEnabled,
        adapter: gestureAdapter,
        shouldPanOnPress,
    });

    /**
     * 内容域（工程时长 / 轨道数）变化后重新钳制滚动位置。
     *
     * 旧实现用的是原生滚动容器：`scrollWidth/Height` 一变小，浏览器立刻把
     * `scrollLeft/Top` 夹回合法范围。内核自持滚动状态没有这层兜底，必须在数据
     * 变化时主动补一次——否则删轨 / 缩短工程之后视图停在越界位置（空白或错位），
     * 直到用户下一次滚动才被纠正。
     *
     * 特殊说明：依赖里用**标量与长度**而不是 `clips` 数组本身——数组引用每次
     * Redux 更新都会变，用它当依赖等于每帧 reclamp（`reclamp` 会标脏重建场景）。
     */
    React.useEffect(() => {
        localHostRef.current?.reclamp();
    }, [projectSec, tracks.length, rowHeight]);

    /**
     * 行内编辑浮层：定位到 clip header 上，并随视口更新位置。
     *
     * 位置由宿主在 rAF 内命令式写入（复用视口图层注册）——用 React state 每帧
     * 更新会让输入框在滚动时抖动，甚至因重渲染丢失焦点与已输入内容。
     */
    React.useEffect(() => {
        if (inlineEdit == null) return;
        const host = localHostRef.current;
        if (host == null) return;
        if (host.getClipHeaderAnchor(inlineEdit.clipId, inlineEdit.field) == null) return;
        const reposition = (axis: TimelineAxis): void => {
            const el = inlineEditorRef.current;
            if (el == null) return;
            // 【每次绘制都重取锚点，不能用挂载时捕获的那份】锚点的 contentLeftPx 含
            // `pxPerSec` 换算：编辑期间滚轮缩放（内核容器内的 wheel 缩放可达）会让
            // 捕获值整体漂移，输入框就不再跟着 clip 走。宿主按数据镜像现算
            // （O(轨道查找)），每次绘制重取的成本可忽略；clip 中途消失则保持原位。
            const anchor = host.getClipHeaderAnchor(inlineEdit.clipId, inlineEdit.field);
            if (anchor == null) return;
            // 宽度与位置一起写：把宽度留给 React state 会让「挂载」与「拿到宽度」
            // 分成两次渲染，切换编辑目标时出现"状态已更新但浮层没出现"的空档。
            el.style.width = `${anchor.widthPx}px`;
            el.style.left = `${anchor.contentLeftPx - axis.scrollLeftPx}px`;
            el.style.top = `${anchor.contentTopPx - axis.scrollTopPx}px`;
        };
        // 首帧立即写一次：浮层刚挂载，不能等下一次视口提交才定位。
        reposition(host.getAxis());
        const unregister = host.registerViewportLayer(
            { name: "inline-editor", paint: reposition },
            100,
        );
        return unregister;
    }, [inlineEdit]);

    // 低频数据变化 → 场景重建（几何 / 主题 / 网格参数 / 行高 / **选中态**）。
    //
    // ⚠️ 这个依赖数组是「场景重建」的**唯一触发器**：宿主的绘制走脏标记
    // （`sceneDirty` + renderLoop 的 `dirty`），数据变了但没进这里，画面就**不会
    // 重绘**——表现为「状态明明变了，却看不到任何变化」（点击 clip 选不中的根因）。
    //
    // 因此凡是**影响 clip 外观**的数据都必须列在这里。已知会影响外观的：
    // - `selectedClipId` / `multiSelectedClipIds`：选中描边（白 2px）
    // - `activeGroupIds` / `disabledGroupIds`：编组激活的金色描边
    // - `silenceSegmentsByClipId`：静音检测预览的红色覆盖层
    //
    // 【为什么是 layout effect 且立即绘制，而不是被动 effect 标脏】
    // 可见内容来自两个来源：React/DOM 的**标尺刻度文本**，与内核 GL 的**网格线**
    // （两者都按 `buildTimelineTicks` 排布，但一个走 React 提交、一个走 rAF）。
    // 被动 effect 在浏览器绘制之后才跑，于是"文本已是新刻度、网格还是旧刻度"会
    // 被真实绘制出来一帧 —— 连续手势（滚轮调 BPM）下这帧差异每帧重复，肉眼就是
    // **标尺与网格一起抽搐**（两者相对错动）。改成 layout effect + `paintNow()`
    // 后，内核的几何重建与 DOM 文本落在**同一个任务、同一次绘制**里，与缩放落地
    // 的既有做法（`TimelinePanel` 的缩放 layout effect）完全一致。
    React.useLayoutEffect(() => {
        const host = localHostRef.current;
        if (!host) return;
        // 【必须先落地竖直缩放，再标脏绘制】竖直缩放走"请求 → React 落地 → 原子应用"
        // 契约（见宿主 `pendingVerticalZoom`）：本提交生效的行高就是内核该采用的行高，
        // 位置按锚点不变式反算。放在 `invalidateScene()` **之前**，是为了让"轨道头 DOM
        // 重排（本次提交已发生）、波形行几何重建（子组件 layout effect 先跑）、内核几何
        // 与视口切换"落在同一个任务、同一次绘制里 —— 任何一层领先或落后都会表现为
        // 竖直缩放后的抽动。
        host.applyPendingVerticalZoom(rowHeight);
        host.invalidateScene();
        // 同一任务内提交：文本与网格同帧切换（见上方说明）。
        host.paintNow();
    }, [
        tracks,
        clips,
        projectSec,
        bpm,
        beatsPerBar,
        grid,
        primaryTimeUnit,
        secondaryTimeUnit,
        minLabelSpacingPx,
        minGridSpacingPx,
        swingPercent,
        tempoMap,
        mode,
        rowHeight,
        selectedClipIds,
        primaryClipId,
        selectedClipId,
        multiSelectedClipIds,
        activeGroupIds,
        disabledGroupIds,
        // 静音检测预览：改变细节层的红色覆盖层（检测对话框实时写入）。
        silenceSegmentsByClipId,
        // 多 Take 平铺开关：改变 lane 分界线。
        showAllTakes,
    ]);

    return (
        <div
            ref={containerRef}
            data-hs-timeline-kernel="1"
            data-hs-timeline-track-area
            /* `data-timeline-scroller`：旧实现挂在原生滚动容器上，被
               `measureTimelineViewportOffsetPx()`（参数编辑器同步的左右偏移测量）与
               参数编辑器的 ResizeObserver 当作「时间轴轨道区视口元素」查询。
               内核模式下该容器不存在，不回填这个标记会让同步偏移恒为 0
               （两个面板的网格线无法按同一屏幕位置对齐）。此处语义相同：
               它是轨道区的视口元素（只是滚动由内核自绘而非浏览器维护）。 */
            data-timeline-scroller
            className="relative flex-1 overflow-hidden bg-qt-graph-bg outline-hidden"
            style={{ touchAction: "none" }}
            onDragOver={onDragOver}
            onDrop={onDrop}
            onDragLeave={onDragLeave}
        >
            <canvas
                ref={canvasRef}
                aria-hidden="true"
                className="pointer-events-none absolute inset-0"
            />
            <TimelineA11yLayer />
            {/* 波形层：独立 WebGL2 画布，由内核视口源驱动（滚动帧只更新 uniform）。
                位于 clip 块面之上、细节层之下（细节层由宿主创建，z-index 2）。
                【音高线不在此层】Pitch Reference / MIDI 块的原始音高折线与环回
                标记由细节层（`timelineCanvasRenderer`）绘制，与波形同一次内容
                坐标提交；此处**不得**再挂一个音高线面，否则同一批 clip 会被画
                两遍（合并 feature/tools 时其独立 sticky 音高线层即因此移除，
                数学统一在 `features/midiEditor/pitchCurve.ts`）。 */}
            {hostReady && waveformAxis !== null && visibleRows.rowCount > 0 ? (
                <div className="pointer-events-none absolute inset-0 z-1">
                    <TimelineWaveformSurface
                        tracks={waveformTracks}
                        startTrackIndex={visibleRows.firstRow}
                        clipsByTrackId={waveformClipsByTrackId}
                        rowHeight={rowHeight}
                        widthPx={viewportSize.width}
                        heightPx={viewportSize.height}
                        axis={waveformAxis}
                        viewportSource={kernelViewportSource}
                        /* 窗口已含末行时向波形层承诺「纵向到底」：末行之下没有更多
                           轨道，视口底边越出几何底端是内容终点之外的正确留白——
                           否则少轨道 + 高窗口的工程会让底部包含判定每帧失败、
                           波形层退化成每帧全量重建（见 geometryCache）。 */
                        rowsEndAtContentBottom={
                            visibleRows.firstRow + visibleRows.rowCount >= tracks.length
                        }
                    />
                </div>
            ) : null}
            {/* 吸附高亮层：内容坐标系（层内元素用 `marker.sec × pxPerSec` 布局），
                由宿主整层 translate 跟随视口。旧实现靠原生滚动平移它，内核自绘
                滚动后必须显式补上，否则该层要么不挂载、要么位置不随滚动。
                注意：transform 会创建 stacking context，因此容器需显式 z-index
                （层内部的 z-13 只在容器内生效）。 */}
            {snapHighlight !== undefined ? (
                <div
                    ref={snapContentRef}
                    data-hs-snap-content="1"
                    className="pointer-events-none absolute left-0 top-0 z-3 overflow-hidden"
                    style={{
                        width: snapHighlight.contentWidth,
                        // 层高取「内容 ∪ 可视区」的并集：通栏吸附竖线（网格线 / 播放
                        // 光标 / 采样率等无轨道归属的目标）要一路画到**轨道区底部**，
                        // 而内容高度只到「轨道行之和 + 添加轨道行」。轨道少、视口高时
                        // 内容高 < 视口高，只按内容高会把这层连同容器一起裁断。
                        height: Math.max(snapHighlight.contentHeight, viewportSize.height),
                    }}
                >
                    <SnapHighlightLayer
                        pxPerSec={snapHighlight.pxPerSec}
                        rowHeight={rowHeight}
                        tracks={tracks}
                        contentHeight={snapHighlight.contentHeight}
                        viewportHeightPx={viewportSize.height}
                        layerWidth={snapHighlight.contentWidth}
                    />
                    {/* 跨轨落点反馈：独立于吸附线，跨轨拖动全程显示目标轨道整行描边。 */}
                    <TrackDropTargetLayer
                        rowHeight={rowHeight}
                        tracks={tracks}
                        contentWidth={snapHighlight.contentWidth}
                        contentHeight={snapHighlight.contentHeight}
                    />
                </div>
            ) : null}
            {/* Capture 实时录制带：与吸附高亮同一机制（内容坐标 + 整层平移）。
                容器**常驻**：宿主每帧调 getter 取元素，按需挂载会让它在需要平移时
                仍是 null。带子与前沿线的几何由内核在**帧提交**里写（与播放头线同帧、
                同源，见 host 的 syncCaptureRangeLayer）——React 在这里不再写 left /
                width：此前 5 Hz 轮询的重渲染会把 inline 几何写回旧快照，与 rAF 写者
                抢同一个 style，那正是"一顿一顿"的另一半。 */}
            {snapHighlight !== undefined ? (
                <div
                    ref={captureRangeRef}
                    data-hs-capture-range="1"
                    className="pointer-events-none absolute left-0 top-0 z-3 overflow-hidden"
                    style={{
                        width: snapHighlight.contentWidth,
                        height: snapHighlight.contentHeight,
                    }}
                >
                    <div
                        ref={captureBandsRef}
                        data-capture-range-bands="1"
                        className="absolute inset-0"
                    />
                    <div
                        ref={captureHeadRef}
                        data-capture-range-head="1"
                        className="absolute"
                        style={{ background: "var(--qt-danger-text)", display: "none" }}
                    />
                </div>
            ) : null}
            {/* copy 拖拽 ghost：内容坐标系，由宿主整层 translate 跟随视口。
                移动语义下内核靠"乐观位置"显示，copy 语义下原 clip 不动，
                必须靠这一层——否则 ⌘+拖拽期间画面毫无反馈。 */}
            {/* 容器**常驻**（无 ghost 时为空）：宿主在挂载时一次性抓取 ref 快照，
                按需挂载会让它在需要平移时仍是 null——表现为"ghost 不随滚动走"。 */}
            <div
                ref={ghostContentRef}
                data-hs-ghost-content="1"
                className="pointer-events-none absolute left-0 top-0 z-4 overflow-hidden"
                style={{
                    width: ghost?.contentWidth ?? 0,
                    height: ghost?.contentHeight ?? 0,
                }}
            >
                {(ghost?.items ?? []).map((item) => {
                    const trackIndex = tracks.findIndex((t) => t.id === item.trackId);
                    if (trackIndex < 0) return null;
                    return (
                        <div
                            key={item.key}
                            className="absolute opacity-50"
                            style={{
                                left: item.leftPx,
                                top: trackIndex * rowHeight,
                                width: item.widthPx,
                                height: Math.max(1, rowHeight - CLIP_BODY_PADDING_Y),
                            }}
                        >
                            <div
                                className="absolute left-0 right-0 top-0"
                                style={{
                                    height: CLIP_HEADER_HEIGHT,
                                    backgroundColor: item.headerBackground,
                                }}
                            />
                            <div
                                className="absolute left-0 right-0 bottom-0 border border-dashed border-black/40"
                                style={{
                                    top: CLIP_HEADER_HEIGHT,
                                    backgroundColor: item.bodyBackground,
                                }}
                            />
                        </div>
                    );
                })}
            </div>
            {/* 素材拖入预览：与 ghost 同一机制（内容坐标 + 宿主整层平移）。
                容器同样**常驻**——原因见上。 */}
            <div
                ref={dropPreviewContentRef}
                data-hs-drop-preview="1"
                className="pointer-events-none absolute left-0 top-0 z-5 overflow-hidden"
                style={{
                    width: dropPreview?.contentWidth ?? 0,
                    height: dropPreview?.contentHeight ?? 0,
                }}
            >
                {dropPreview === undefined
                    ? null
                    : (() => {
                          // `trackId === null` = 拖到全部轨道之下 → 预览画在**新轨道行**
                          // （`tracks.length`），与旧实现 `rowTopForTrackId(null)` 一致。
                          const trackIndex =
                              dropPreview.trackId === null
                                  ? tracks.length
                                  : tracks.findIndex((t) => t.id === dropPreview.trackId);
                          if (trackIndex < 0) return null;
                          return (
                              <div
                                  // 命令式移动的目标：`useTimelineDragDrop` 在
                                  // **同一轨道内**移动时只改这里的 `style`（不 setState，
                                  // 避免每帧重渲染整个面板）。旧实现把它挂在旧滚动容器
                                  // 渲染的元素上；内核模式下那块 DOM 不存在，必须把这
                                  // 个 ref 接到这里，否则指针在一条轨道内移动时预览
                                  // 完全不动（state 的 trackId/path 都没变 → 不重渲染）。
                                  ref={dropPreviewItemRef}
                                  // 【样式必须与旧实现逐类一致】旧实现的素材拖入预览是
                                  // `rounded-sm` + **1px 虚线 `--qt-highlight`** 边框 +
                                  // `color-mix(in oklab, var(--qt-highlight) 20%, transparent)`
                                  // 底，文件名用 `px-2 pt-1 text-qt-micro text-qt-text truncate`
                                  // 顶对齐贴在左上角。这里照搬同一组类（含 `truncate` 需要
                                  // 的块级容器，因此文件名用 div 而不是 inline 的 span）。
                                  className="absolute overflow-hidden rounded-sm border border-dashed border-qt-highlight bg-[color-mix(in_oklab,var(--qt-highlight)_20%,transparent)]"
                                  style={{
                                      left: dropPreview.leftPx,
                                      top: trackIndex * rowHeight + 8,
                                      width: Math.max(1, dropPreview.widthPx),
                                      height: Math.max(1, rowHeight - 16),
                                  }}
                              >
                                  <div className="truncate px-2 pt-1 text-qt-micro text-qt-text">
                                      {dropPreview.fileName}
                                  </div>
                              </div>
                          );
                      })()}
            </div>
            {/* 新建轨道幽灵行：拖到全部轨道之下时出现在最后一行正下方。
                **内容坐标系**（`startSec × pxPerSec`），由宿主整层平移跟随视口——
                与 ghost / dropPreview 同一机制。行位置用 `tracks.length * rowHeight`
                换算（哨兵轨不在 tracks 里，因此不能靠 findIndex 定位）。 */}
            <div
                ref={newTrackDropContentRef}
                data-hs-new-track-content="1"
                className="pointer-events-none absolute left-0 top-0 z-6 overflow-hidden"
                style={{
                    width: newTrackDrop?.contentWidth ?? 0,
                    // 高度按"全部轨道 + 幽灵行"算：幽灵行在最后一行之下。
                    height: (tracks.length + 1) * rowHeight,
                }}
            >
                {newTrackDrop == null ? null : (
                    <div
                        className="absolute left-0"
                        style={{
                            top: tracks.length * rowHeight,
                            // 虚线框横跨整条轨道（与旧实现 `left-0 right-0` 一致）；
                            // 滚动时由父层整层平移。
                            width: newTrackDrop.contentWidth,
                            height: rowHeight,
                        }}
                    >
                        <div
                            className="absolute inset-0"
                            style={{
                                border: "1px dashed var(--qt-highlight)",
                                backgroundColor:
                                    "color-mix(in oklab, var(--qt-highlight) 10%, transparent)",
                            }}
                        />
                        {newTrackDrop.items.map((item) => (
                            <div
                                key={item.key}
                                className="absolute opacity-60"
                                style={{
                                    left: Math.max(0, item.leftPx),
                                    width: Math.max(1, item.widthPx),
                                    top: 0,
                                    height: Math.max(1, rowHeight - 8),
                                    paddingTop: 8,
                                }}
                            >
                                <div
                                    className="absolute left-0 right-0 top-0 rounded-t-sm"
                                    style={{
                                        height: CLIP_HEADER_HEIGHT,
                                        backgroundColor:
                                            "color-mix(in oklab, var(--qt-highlight) 55%, transparent)",
                                    }}
                                />
                                <div
                                    className="absolute left-0 right-0 bottom-0 rounded-sm border border-dashed border-white/70"
                                    style={{
                                        top: CLIP_HEADER_HEIGHT,
                                        backgroundColor:
                                            "color-mix(in oklab, var(--qt-highlight) 20%, transparent)",
                                    }}
                                />
                            </div>
                        ))}
                    </div>
                )}
            </div>
            {/* 行内编辑浮层（重命名 / 增益 / 速率）：旧实现由 ClipHeader 的 DOM
                输入框承担，内核模式下 clip 是自绘的，必须自备输入框。位置由宿主
                在 rAF 内写入（内容坐标 − 滚动量），避免滚动时抖动或丢焦点。 */}
            {inlineEdit != null ? (
                <KernelClipInlineEditor
                    ref={inlineEditorRef}
                    key={`${inlineEdit.clipId}:${inlineEdit.field}`}
                    initialValue={inlineEdit.initialValue}
                    inputMode={inlineEdit.inputMode}
                    onCommit={inlineEdit.onCommit}
                    onCancel={inlineEdit.onCancel}
                />
            ) : null}
            {/* 轨道区播放头：位置由宿主在 rAF 内写 translateX（视口坐标）；
                线宽按物理像素取整，与旧实现同为恒 1 物理像素。 */}
            <div
                ref={playheadLineRef}
                className="pointer-events-none absolute top-0 bottom-0 z-20 bg-qt-playhead"
                style={{
                    left: 0,
                    width: wholeDevicePxLength(1, readDevicePixelRatio()),
                }}
            />
            {/* 自绘滚动条：thumb 的几何由宿主每帧写入（见 updateScrollbars）。
                样式对齐旧实现（`.custom-scrollbar` 上的原生滚动条）：
                - thumb 取 `--qt-scrollbar-thumb`（浅色 #b4bac7 / 深色 #555555），
                  而不是固定的半透明黑——后者在浅色主题下几乎看不见；
                - 轨道**透明**（旧实现是 `scrollbar-color: … transparent`），
                  加底色会在时间轴上多出一条灰带；
                - 8px 宽 + 胶囊圆角，对应 macOS 的 overlay thin 滚动条
                  （旧实现的原生滚动条不占布局，这里用绝对定位叠加，行为等价）。
                - 外层即**轨道**：承接「点空白翻页」（原生滚动条的等效交互）。
                  宿主的 thumb 处理器 `stopPropagation`，因此到达轨道的按下必然
                  不在 thumb 上，无需二次命中判定。 */}
            {/* `z-20`：滚动条必须**盖在所有内容之上**。
                旧实现用的是**原生**滚动条——浏览器把它画在内容层之外，永远不会被
                clip 遮住；改自绘后若不给 z-index（auto ≈ 0），就会被
                `z-index: 2` 的 clip 细节层压在下面，clip 一滚到右缘/底缘就把
                滚动条盖掉，且该处无法拖动。
                取值与参数编辑器的自绘滚动条一致（那里也是 `z-20`），
                两者观感与层级语义保持统一。 */}
            {/* `data-hs-scrollbar`：宿主的悬停光标 / 浮标逻辑据此把滚动条区域按
                "非内容"处理（轨道 / thumb 是容器子元素，事件会冒泡，按坐标命中
                会把滚动条底下的 clip / 淡变当成命中对象）。`cursor-default` /
                `cursor-grab` 是声明式光标：子元素自身的 cursor 覆盖宿主写入在
                容器上的 inline cursor，滚动条区域的光标因此不再继承内容手势。 */}
            <div
                ref={vTrackRef}
                data-hs-scrollbar="1"
                className="absolute right-0 top-0 bottom-0 z-20 w-2 cursor-default"
            >
                <div
                    ref={vThumbRef}
                    data-hs-scrollbar="1"
                    className="absolute left-0 w-full cursor-grab rounded-full bg-(--qt-scrollbar-thumb)"
                />
            </div>
            <div
                ref={hTrackRef}
                data-hs-scrollbar="1"
                className="absolute bottom-0 left-0 right-0 z-20 h-2 cursor-default"
            >
                <div
                    ref={hThumbRef}
                    data-hs-scrollbar="1"
                    className="absolute top-0 h-full cursor-grab rounded-full bg-(--qt-scrollbar-thumb)"
                />
            </div>
        </div>
    );
};
