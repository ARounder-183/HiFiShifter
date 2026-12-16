import { resolveParamEditorBlockValue } from "../../paramEditorRenderFrame";
/**
 * 参数编辑器内核 · 宿主（阶段 1：滚动 / 视口所有权）
 *
 * 【主要内容】
 * 命令式宿主：持有滚动容器、两条自绘滚动条的 thumb、尺寸量测、`ScrollKernel`
 * 与帧循环，并把这些拼成唯一的视口真值源。面板不再从 `scroller.scrollLeft /
 * scrollTop` 读滚动状态，改为调用本宿主的 API。
 *
 * 【作用】
 * 旧实现把**原生 scroller 当唯一事实源**：滚动量由浏览器维护，面板经
 * `syncScrollLeft` → `applyScrollLayers` → 总线 → 每帧 `reconcile` 把它推给各图层。
 * 阶段 1 反转这个关系：`ScrollKernel` 持有真值，DOM scroller 退化为兼容镜像。
 * 这样后续阶段（GL 网格、曲线三角化）才能做到「滚动帧只改一个 uniform」。
 *
 * 【阶段 1 的范围（刻意很小）】
 * - **阶段 1 不含 WebGL**：绘制由面板的 Canvas2D 完成，宿主经 `onFrame(axis)` 交回。
 *   因此本模块的滚动 / 视口逻辑可在无 jsdom 的 node 环境单测（见同目录 `.test.ts`）。
 *   阶段 2/3 已在本文件之上叠加 4 条 GL 管线（静态场景 / 键盘与数值轴 / 文字字形 /
 *   曲线）。**这些管线现在没有 Canvas2D 备份**——面板侧的 `skip*` 恒为 true（GL 是
 *   这些图层的唯一绘制者），因此本文件内的"失败软着陆"只指**不抛错、只把句柄置空**
 *   这一层；失败后那些图层无人绘制（已知并接受的限制，见
 *   `docs/superpowers/specs/2026-09-13-timeline-single-path-design.md` §2.4）。
 * - **输入按轴分配所有权**：滚动条 thumb 拖拽与轨道翻页、以及**竖向键盘翻页**
 *   （PageUp / PageDown / Home / End，见 `renderKernel/keyboardScroll`）由宿主注册监听；
 *   其余手势（滚轮、中键平移、绘制）仍在面板与 `usePianoRollInteractions`。
 *   竖向键盘之所以必须收进来：内核模式下原生 scroller 只是被动镜像，其 `scroll`
 *   事件会被面板当作回声忽略，原生滚动的那次位移就没人采纳了——四个键会彻底失效。
 *   `dispose()` 释放全部监听、订阅、帧循环与尺寸观察。
 * - **不迁移缩放**：`pxPerSec` 由面板解析后经 `setPxPerSec` 写入；内核只据此算
 *   内容宽度与横向上限。竖向 `span` 同理，仍由面板决定。
 *
 * 【竖向为什么用「额外高度」凑出 1600】
 * 参数编辑器的竖向不是像素行而是**值域**。内核只认像素，因此把值域范围表达为
 * 内容高度：`extraContentHeightPx = 1600 + 视口高`，配合 `trackCount = 0` 得到
 * `maxScrollTop = (1600 + vh) − vh = 1600`——与旧实现 1600px spacer 的实测上限
 * **逐值相等**（浏览器实测：spacer 1600px、原生 maxScrollTop 1600）。换算仍全部走
 * `verticalValueScroll`，不在本文件重写比值公式。
 *
 * 【与其他模块的关系】
 * - 上游：`PianoRollPanel` 在挂载 effect 里创建并持有，卸载时 `dispose()`。
 * - 复用：`renderKernel/scrollKernel`（视口真值）、`renderLoop`（帧调度）、
 *   `renderKernel/scrollbars`（滚动条几何）、`timelineAxis`（投影）、
 *   `scene/gridView`（实时视口快照与几何签名）、`renderKernel/keyboardScroll`（键盘目标，与时间轴共用）。
 * - 下游：`onFrame` 把投影交回面板绘制（标尺 / 网格 / 画布 / 波形 / 播放头）；
 *   `onScrollTopFrame` 把竖向真值逐帧交回面板刷新其值域视口 ref。
 */

import { PANEL_REATTACHED_EVENT } from "../../../../dock/useDockSlot";
import { readDevicePixelRatio } from "../../../../../utils/devicePixelLine";
import { subscribeDevicePixelRatio } from "../../../../../hooks/useDevicePixelRatio";
import { isStylusLike } from "../../../../../utils/penInput";
import { invokeGridRedrawHandler } from "../../../timeline/gridRedrawBridge";
import {
    scrollDeltaFromThumbDrag,
    scrollTargetFromTrackClick,
} from "../../../renderKernel/scrollbars";
import { createGlCanvas, type GlCanvasHandle } from "../../../renderKernel/gl/glContext";
import {
    createPolylineProgram,
    type PolylineProgram,
} from "../../../renderKernel/gl/polylineProgram";
import { buildPolylineVertices } from "../../../renderKernel/gl/polylineGeometry";
import { buildSelectionBandInstances } from "../scene/selectionBandInstances";
import {
    buildParamBlockScene,
    snapParamBlockRect,
    type ParamBlockRectInput,
} from "../scene/blockInstances";
import {
    blockRowHeightPx,
    projectParamBlockCenterY,
    PARAM_BLOCK_ROW_HEIGHT_MULTIPLIER,
} from "../../paramBlocks";
import { resolveParamBlockFrameValue } from "../../paramBlockFrame";
import { decimatePolylinePoints } from "../../../renderKernel/gl/polylineDecimation";
import {
    projectClipPitchPoints,
    projectClipboardPreviewPoints,
    projectCurvePoints,
    type CurvePoint,
} from "../scene/curvePoints";
import {
    CLIP_INSTANCE_FLOATS,
    writeBoxFillInstance,
    writeFlatInstance,
} from "../../../renderKernel/gl/instanceLayout";
import { createSdfBoxProgram, type SdfBoxProgram } from "../../../renderKernel/gl/sdfBoxProgram";
import { createRenderLoop } from "../../../renderKernel/renderLoop";
import { createScrollKernel, type TimelineViewportState } from "../../../renderKernel/scrollKernel";
import { withStage } from "../../../../../services/mainThreadBeacon";
import { isBlackKey } from "../../utils";
import {
    AXIS_TICK_LABEL_DESCENT_PX,
    AXIS_TICK_LABEL_FONT_SIZE_PX,
    axisTickLabelAnchorBounds,
    type TextRequest,
} from "../glyph/pianoRollGlyphs";
import { buildKeyboardLabelRequests } from "../scene/keyboardLabels";
import { buildAxisMarkInstances, resolveAxisKind } from "../scene/axisMarkInstances";
import { buildKeyboardInstances } from "../scene/keyboardInstances";
import type { GlyphQuad } from "../../../renderKernel/gl/glyphQuads";
import { createGlyphSurface, type GlyphSurface } from "./glyphSurface";
import {
    createTimelineAxis,
    playheadLineLeftPx,
    secToViewportPx,
    type TimelineAxis,
    rulerLayerTranslatePx,
} from "../../../renderKernel/timelineAxis";
import { createPlayheadElementWriter } from "../../../renderKernel/playheadElements";
import type { FlatInstance } from "../../../renderKernel/instanceTypes";
import { wholeDevicePxLength } from "../../../../../utils/devicePixelLine";
import { captureBandGeometry } from "../scene/captureBandGeometry";
import {
    buildPitchGridInstances,
    buildValueGridInstances,
    type GridInstance,
    type GridScaleSegment,
} from "../scene/gridInstances";
import {
    gridGeometrySignature,
    keyboardGeometrySignature,
    resolveLiveGridView,
    resolveLiveSpan,
    type LiveGridView,
} from "../scene/gridView";
import {
    resolvePianoRollScrollbarGeometries,
    type PianoRollScrollbarGeometries,
} from "../scroll/scrollbarSpec";
import {
    centerFromKernelScrollTop,
    kernelScrollTopFromCenter,
    PIANO_ROLL_VERTICAL_SCROLL_RANGE_PX,
} from "../scroll/verticalValueScroll";
import { resolveKeyboardScrollTarget } from "../../../renderKernel/keyboardScroll";
import { TICK_WINDOW_LAG_PX } from "../../../timeline/runtime/tickWindow";
import type {
    PianoRollKernelData,
    PianoRollGridSpec,
    PianoRollParamBlockSpec,
} from "./pianoRollKernelData";

/**
 * 水平滚动向 React 量化提交的步长（CSS px）。
 *
 * 标尺的**刻度范围**由 React 按当前视口计算，只写内容层 transform 会让刻度停留在
 * 初始视口。量化提交保证 React 不进滚动热路径。
 *
 * 【与时间轴共用同一常量】本值同时是"刻度窗口必须吸收的滞后上界"：React 侧的
 * scrollLeft 最多落后内核真值一个步长，而窗口缓冲（`tickWindow.tickWindowBufferPx`）
 * 必须覆盖它。参数编辑器与时间轴消费同一份刻度源（`buildTimelineTicks`），因此
 * 两处的提交步长不能各自取值 —— 各自写死时这个约束没有任何地方表达。
 */
const SCROLL_COMMIT_STEP_PX = TICK_WINDOW_LAG_PX;

/**
 * 宿主需要跟随视口的 DOM（阶段 1：标尺内容层与背景网格）。
 *
 * 【为什么全部是 getter 而不是元素本身】这些元素可能在**宿主创建之后**才挂载
 * （标尺随视图出现、面板被停靠重排后重建 DOM）。若在构造时按值捕获，宿主会永久
 * 持有一个 `null` 或已脱离文档的节点，对应的写入（平移、播放头线、播放头三角）
 * 从此静默失效 —— 表现为"播放头线跟着走、三角却停在原地"这类只差一半的症状。
 * 与 `horizontalOffsetPx` 同一约定：运行时可能变化的东西一律经 getter 现读。
 */
export interface PianoRollKernelDomSync {
    /** 标尺内容层：按绘制坐标反向平移。 */
    readonly rulerContent?: () => HTMLElement | null;
    /**
     * 标尺上的播放头竖线与三角头。
     *
     * 【为什么由内核写，而不是面板自己写】标尺线在**内容坐标**里，而内容坐标 ↔
     * 屏幕坐标的换算依赖当前缩放与滚动；主体播放头由 GL 用**内核视口**绘制。
     * 只要两者取自不同的来源（面板的 React 状态 vs 内核真值），就会出现
     * `播放头秒数 × 缩放差` 的水平分离 —— 缩放越大、播放头越靠后越明显。
     * 面板宽度变化（停靠、拉宽）会让内核按新视口重新钳制缩放，这正是分离最容易
     * 被看见的时机。把这两条线收进内核的同一次帧提交，与 GL 播放头同源同帧，
     * 分离在结构上就不可能发生。
     */
    readonly rulerPlayheadLine?: () => HTMLElement | null;
    readonly rulerPlayheadHead?: () => HTMLElement | null;
    /**
     * 标尺上的**捕获区间带**（插件形态录制时的高亮条）。
     *
     * 【为什么由内核写】与播放头线同一理由，且更强：这条带子的位置每秒变十几次，
     * 而它的参照物（标尺刻度）是内核按绘制坐标平移的。任何"第二个时钟"都会让它
     * 与刻度分离 —— 用户报障里那句"伪影像是和参数编辑器标尺完全分离了一样"就是它。
     */
    /**
     * 捕获带的**容器**：内核按段数池化增删子元素（见 `syncCaptureBands`）。
     *
     * 【为什么是容器而不是单个元素】捕获可以是多段（用户跳播再继续录），而并集会把
     * 中间没录到的部分也画成"已录"。段数由后端给，元素由内核管。
     */
    readonly captureBands?: () => HTMLElement | null;
    /** 背景网格层：经 `gridRedrawBridge` 重绘（自行判定是否真的重画）。 */
    readonly gridLayer?: () => HTMLElement | null;
}

/** 宿主构造参数。 */
export interface PianoRollKernelHostArgs {
    /** 宿主容器（尺寸来源；`ResizeObserver` 目标）。 */
    readonly container: HTMLElement;
    /** 水平滚动条 thumb。 */
    readonly hScrollbarThumb: HTMLElement;
    /** 竖直滚动条 thumb。 */
    readonly vScrollbarThumb: HTMLElement;
    /**
     * 水平滚动条**轨道**（thumb 的父元素）。
     *
     * 【为什么需要】自绘滚动条隐藏了原生滚动条，拖动 thumb 之外还必须补上
     * 「点击轨道空白翻页」——旧实现由浏览器按平台默认提供，自绘后必须自己实现，
     * 否则用户失去除拖 thumb 与滚轮之外的第三种定位手段。
     */
    readonly hScrollbarTrack?: HTMLElement;
    /** 竖直滚动条轨道。 */
    readonly vScrollbarTrack?: HTMLElement;
    /** 数据镜像读取（每帧调用；面板每次 render 更新字段）。 */
    readonly data: () => PianoRollKernelData;
    /** 初始水平缩放（每秒像素数）。缩放真值仍在面板，见文件头。 */
    readonly initialPxPerSec: number;
    /**
     * GL 场景层画布（阶段 2）。缺省 / 传 null 时只用 Canvas2D 路径。
     *
     * 特殊说明：宿主**不**创建画布，只接收面板已经渲染好的 `<canvas>`。画布的
     * 可见性、层级（z-index）与是否挂载由 React 侧决定——宿主只负责在里面画。
     */
    readonly glCanvas?: HTMLCanvasElement | null;
    /**
     * 键盘轴 GL 画布（阶段 2，Task 4）。缺省 / null 时不画键盘。
     *
     * 【为什么需要**第二块**画布】键盘位于左侧轴列，DOM 上是主画布的**兄弟**
     * 元素（固定 56px 宽、不随横向滚动移动），而主 GL 画布在 sticky 视口层内、
     * 宽度等于视口宽。把键盘画在主画布上会跟着 sticky 层一起被裁切，位置也对不上。
     * 因此键盘单独一块画布，几何坐标即"轴列视口坐标"，与 Canvas2D 的布局一一对应。
     */
    readonly glAxisCanvas?: HTMLCanvasElement | null;
    /**
     * 动态叠加层 GL 画布（阶段 2，Task 6）：播放头与选区。
     *
     * 【为什么必须是**独立的、位于曲线之上的**画布】播放帧只改播放头位置。曲线留在
     * Canvas2D 细节层（阶段 2 不迁移曲线），若播放头也画在 Curve 画布上，每帧都得
     * 重绘整张画布（含曲线）——那正是阶段 2 要消除的开销。把播放头放到**曲线上方的
     * 独立 GL 画布**后：曲线画布只在内容/滚动/缩放变化时重绘，播放帧只清一块空画布
     * + 提交 1 个实例。
     *
     * 层序：GL 静态层（网格/键盘/轴文字）→ Canvas2D 曲线层 → 本层（播放头/选区）。
     */
    readonly glOverlayCanvas?: HTMLCanvasElement | null;
    /**
     * 键盘轴宽度（CSS px）。缺省用 `AXIS_W` 的值（56）。
     *
     * 特殊说明：由调用方注入而不是在此硬编码——轴宽是**布局**常量，属于面板；
     * 宿主硬编码会在轴宽调整时悄悄画错宽度。
     */
    readonly axisWidthPx?: number;
    /**
     * 是否启用 GL 场景层。缺省 `false`（**不传就退化为纯滚动内核**）。
     *
     * 特殊说明 1：这是**运行时入参**而不是模块常量，便于测试两种路径而不必重新
     * 导入模块（模块级常量在 dev 下还会被 HMR 缓存）。
     *
     * 特殊说明 2：生产调用方（`PianoRollPanel`）现在**恒传 `true`**——GL 已接管
     * 网格 / 键盘 / 轴文字 / 播放头 / 曲线，面板侧的 `skip*` 也恒为 true，因此
     * "不开 GL"在生产上已不是一种可用的组合（见设计文档 §2.4）。保留该入参是为了
     * 让本文件仍可被单测以 `false` 覆盖纯滚动路径。
     */
    readonly glSceneEnabled?: boolean;
    /** 测试注入口：按画布上下文创建独立字形表面。 */
    readonly glyphSurfaceFactory?: (gl: WebGL2RenderingContext, dpr: number) => GlyphSurface | null;
    /**
     * 水平同步偏移（CSS px）：内容层相对绘制区原点的右移量，缺省 0。
     *
     * 【为什么必须注入】「同步时间轴视图」开启时，参数编辑器的绘制区比轨道区窄
     * （少一个「轨道头 − 键盘列」的宽度差），内容必须整体右移一个偏移量，两边网格线
     * 才能在屏幕上对齐。偏移是**纯投影量**：它只改变内容画在屏幕上的位置，不改变
     * 可滚范围——内核的**原生**水平域恒为 `[0, 内容宽]`，与轨道视图逐值相等。
     *
     * 【为什么偏移不进可滚范围（关键不变量）】同步模式下两个面板共享同一个水平位置，
     * 该位置就是轨道视图的原生 `scrollLeft`。若把偏移做进参数编辑器的可滚范围
     * （曾经的 `[0, 内容宽 + 偏移]`），它就会比轨道视图多出一段「只有自己能滚」的
     * 空白：滚到最右时轨道视图停在工程宽度处（工程结尾落在轨道区左缘），参数编辑器
     * 却能再滚一个偏移量（工程结尾落到轨道区左缘以左），两个面板从此不再对齐——用户
     * 看到的就是「工程结尾右侧的额外空白长度不同」。
     *
     * 内核的位置字段恒被钳到 `[0, max]`（无法表示负值），因此内核持有的是**原生
     * 坐标**（域 `[0, 内容宽]`），偏移在本文件的两个边界各换算一次：
     * - 产出投影 / 读视口时：`drawing = native − offset`（域 `[−偏移, 内容宽 − 偏移]`）；
     * - 外部按绘制坐标写入时：`native = drawing + offset`。
     *
     * 偏移为 0（未开启同步）时两个坐标系重合，行为与既有调用方完全一致。
     */
    readonly horizontalOffsetPx?: () => number;
    /** 需要跟随视口的外部 DOM。 */
    readonly sync?: PianoRollKernelDomSync;
    /**
     * 帧提交回调：宿主每帧把当前投影交回面板。
     *
     * 阶段 1 的绘制（画布 / 波形总线 / 播放头 DOM）仍全部由面板实现，因此这里传
     * `axis` 而不是让宿主自己画——保持绘制逻辑单一来源，Phase 2 再逐步收进内核。
     */
    readonly onFrame?: (axis: TimelineAxis) => void;
    /** 水平滚动位置的量化提交（跨步长才回调）。 */
    readonly onScrollLeftCommit?: (scrollLeftPx: number) => void;
    /**
     * 水平滚动位置的**逐帧**回报（绘制坐标）。
     *
     * 【为什么必须与 `onScrollLeftCommit` 分开】后者按 `SCROLL_COMMIT_STEP_PX`
     *（256px）量化，只为把标尺的刻度范围提交给 React；而"推给共享视口"经不起这个
     * 精度 —— 时间轴侧早在 `syncScrollLeftFrame` 的注释里记下实测：拖 480px 时
     * 只有 2 步、单次跳 260px，表现为"先不动、然后突然跳一大段"。
     *
     * 【为什么必须有这条通道】本面板此前**只有**量化回报，于是共享视口只在少数
     * 显式入口（拖 thumb / 滚轮分支 / 缩放落地）被写入；而**自动滚屏、播放跟随**等
     * 直接写内核的路径推不出去 —— 启用"同步到时间轴"时表现为"参数编辑器滚动了、
     * 时间轴滞后"（反向正常，因为时间轴有专门的逐帧通道）。
     *
     * 特殊说明：每帧都可能触发；实现必须只做赋值 + 广播（不进 React），与时间轴
     * 的 `syncScrollLeftFrame` 同一约定。
     *
     * @param scrollLeftPx 当前水平位置（绘制坐标）。
     */
    readonly onScrollLeftFrame?: (scrollLeftPx: number) => void;
    /**
     * **用户手势**改变了水平滚动位置（绘制坐标）。
     *
     * 【为什么必须与 `onScrollLeftCommit` 分开】宿主每帧把真值写回原生 scroller
     * （镜像），这会触发 `scroll` 事件。面板若在该事件里把位置推给共享视口，就会把
     * 宿主的**自身回写**误当成用户滚动；若不推送，则**滚动条拖拽 / 轨道翻页**这类
     * 真实手势又会漏掉同步。
     *
     * 两者无法靠比较数值区分（拖拽后的镜像回写与用户原生滚动值相同），因此由
     * **来源**区分：只有宿主自己解析出的用户手势（拖 thumb、点轨道翻页）走本回调。
     * 面板据此推送共享视口，而不必依赖 `scroll` 事件。
     *
     * @param drawingScrollLeft 新的水平位置（绘制坐标）。
     */
    readonly onUserScrollLeft?: (drawingScrollLeft: number) => void;
    /**
     * **竖向**滚动由内核改变时通知面板（含用户手势与键盘翻页）。
     *
     * 【为什么竖向要单独开一条通道】横向有 `onFrame` 逐帧回报（面板据此更新
     * `scrollLeftRef` 并重绘），竖向却**没有**：`axis.scrollTopPx` 只喂给
     * `applyScrollLayers` 之外的地方。于是面板持有的值域视口（`pitchViewRef` /
     * `paramViewsRef`）在竖向滚动期间只能靠原生 `scroll` 事件 + 反向回写来"猜"，
     * 而那条路正是镜像回声的来源（内核刚写下的位置被滞后读回并覆盖回去）。
     *
     * 本回调把内核的竖向真值直接交给面板，面板据此**正向**刷新自己的视口 ref。
     * 回声因此不再承担任何职责，可以在面板侧被安全忽略。
     *
     * 特殊说明：每帧都可能触发；实现必须只做赋值（不进 React），与
     * `onScrollLeftFrame` 同一约定。
     *
     * @param scrollTopPx 内核竖向真值（CSS px，0..1600）。
     */
    readonly onScrollTopFrame?: (scrollTopPx: number) => void;
    /** 帧调度注入（默认 rAF；测试注入手动实现）。 */
    readonly requestFrame?: (callback: FrameRequestCallback) => number;
    /** 取消帧注入。 */
    readonly cancelFrame?: (handle: number) => void;
}

/** 宿主句柄。 */
export interface PianoRollKernelHost {
    /** 请求水平滚动（自动滚屏 / 时间轴同步）。钳制由内核完成。 */
    setScrollLeft(px: number): void;
    /** 请求竖向滚动（像素域，0..1600）。钳制由内核完成。 */
    setScrollTop(px: number): void;
    /**
     * 一次性提交水平滚动与缩放。
     *
     * 特殊说明：两个字段必须一次提交，否则会出现「用旧上限钳制新缩放」的中间态。
     */
    setViewport(next: { pxPerSec?: number; scrollLeft?: number }): void;
    /** 更新水平缩放（内容宽度随之变化，内部按新边界钳制滚动）。 */
    setPxPerSec(pxPerSec: number): void;
    /** 读取当前视口真值。 */
    getViewport(): {
        scrollLeft: number;
        scrollTop: number;
        pxPerSec: number;
        viewportWidth: number;
        viewportHeight: number;
    };
    /** 读取当前投影（供面板绘制与波形图层复用）。 */
    getAxis(): TimelineAxis;
    /** 读取当前值域中心（由内核像素位置换算）。 */
    getValueCenter(): number;
    /** 写入值域中心（换算为内核像素位置后提交）。 */
    setValueCenter(center: number): void;
    /** 读取两条滚动条的几何（供面板绘制 / 调试）。 */
    getScrollbarGeometries(): PianoRollScrollbarGeometries;
    /** 读取本帧块几何（与画面同源）；参数块选择模式做命中时使用。 */
    getParamBlockHitRects(): ReadonlyArray<{
        readonly id: string;
        readonly startSec: number;
        readonly endSec: number;
        readonly topPx: number;
        readonly heightPx: number;
        /** 与像素同源的代表值（live 曲线主簇中心）。 */
        readonly averageValue: number;
        /** 块是否被完整选中 / 悬停；过渡手柄只在可见时参与命中。 */
        readonly selected?: boolean;
        readonly hovered?: boolean;
        /** 与像素同源的块中心 y（CSS px，视口坐标）。 */
        readonly centerYPx: number;
        /** 相接块边界的圆滑手柄；null = 该块右侧没有相接邻居。 */
        readonly transitionHandle?: {
            readonly sec: number;
            readonly leftId: string;
            readonly rightId: string;
            readonly widthSec: number;
        } | null;
    }>;
    /**
     * 按当前外部边界重新钳制两轴位置。
     *
     * 特殊说明：钳制只在写入时发生，因此**同步偏移变化**（开启 / 关闭同步、布局位移）
     * 会改变水平上限，宿主必须被显式告知才能把已提交位置收回新边界内。尺寸变化由
     * 宿主自己的 `ResizeObserver` 处理，无需调用方关心。
     */
    reclamp(): void;
    /**
     * 读取 GL 场景层的运行状态（供面板提示与浏览器验证使用）。
     *
     * 【为什么放进公开句柄】GL 失败时**不抛错**（只把句柄置空），面板外观不一定
     * 立刻可辨（曲线等图层本就归 GL，网格则整片消失）。于是"GL 到底有没有生效"
     * 必须能读到明确状态，否则验证会误把"GL 未生效"当成"GL 正常"。
     *
     * @returns `active` 表示 GL 已建好并在绘制；
     *          `failureReason` 在尝试启用但失败时给出原因（未启用时为 null）；
     *          `gridInstanceCount` 是当前上传的几何实例数（0 = 没有网格）。
     */
    getGlStatus(): {
        readonly active: boolean;
        readonly failureReason: string | null;
        readonly gridInstanceCount: number;
        /** 键盘层已上传的实例数（仅 pitch 参数非零）。 */
        readonly keyboardInstanceCount: number;
        /**
         * 当前用于 GL 几何的网格输入快照（诊断用）。
         *
         * 【为什么暴露它】两条渲染路径必须几何一致，而"不一致"只体现在像素上、
         * 极难归因。有了这份快照，浏览器验证可以直接复算构建器的输出并与像素
         * 对照，而不必从像素反推 view（那条路会引入大量猜测）。
         */
        readonly gridSpec: PianoRollGridSpec | null;
        readonly paramBlockCount: number;
        readonly paramBlockSpecBlocks: number;
        readonly paramBlockSpec: PianoRollParamBlockSpec | null;
        /**
         * 本帧**实际用于几何**的实时视口（`gridSpec` + 内核真值解析后的结果）。
         *
         * 【为什么与 `gridSpec` 并列暴露】`gridSpec` 是面板写下的 render 期快照，
         * 而几何用的是解析后的实时值；竖向滚动 / 竖向缩放会让两者分叉，且分叉只
         * 体现在像素上。暴露解析结果后，验证可以直接断言"几何用的是实时 span /
         * 实时 center"，不必从像素反推（曾出现"缩放出空白带"这类问题）。
         */
        readonly liveView: LiveGridView | null;
    };
    /** 标脏：请求下一帧提交（完整失效：场景 / 键盘 / 曲线 / 叠加层都会重绘）。 */
    invalidate(): void;
    /**
     * **播放头专用**标脏：只重绘动态叠加层，跳过网格 / 键盘 / 曲线层。
     *
     * 【为什么需要】播放头每帧前进时，曲线的**几何完全不变** —— 它是视口坐标，
     * 而视口没动。原实现里 `onFrame` 每帧调 `invalidate()`，于是每个播放帧都要
     * 重建全部曲线几何：本文件自己的文档块实测抽稀后仍有约 20 万顶点 / 3 MB，
     * 约 3 ms/帧 —— 播放期间纯属浪费，还会持续制造 GC 压力。
     *
     * 【与 `invalidate()` 的关系】两者走**同一条** `draw()`；区别只是本方法把
     * "本帧只需叠加层"告诉绘制路径，让它跳过不需要重绘的图层。这与
     * `timelineKernelHost` 的 `invalidatePlayhead()` 是同一套做法（那边注释写的
     * "几何重建是 60fps 不可承受的成本"正是这里的同一笔账）。
     *
     * 【前提】调用方必须保证**视口与数据都没变** —— 滚动、缩放、尺寸变化、dpr
     * 变化、曲线数据变化都必须走 `invalidate()`（它们都会重建几何）。尺寸 / dpr
     * 变化由本文件内部的订阅走完整失效，不经过本方法。
     */
    invalidatePlayhead(): void;
    /**
     * **立即**提交一帧（不等待下一帧；未标脏时不做任何事）。
     *
     * 【为什么需要：DOM / Canvas2D 与 GL 必须落在同一个任务里】
     * 默认的 `invalidate` 把绘制交给 rAF 合并。但面板的输入路径（缩放落地、共享视口
     * 应用、值域平移/缩放）会在事件任务里**同步**写下 DOM / Canvas2D，此时若 GL 侧
     * 等下一帧，同一份视口就会被两套图层分帧呈现：曲线 / 原始音高线 / 播放头比同屏的
     * 标尺、网格、主画布慢一拍到几帧（用户报告"这些线迟缓几帧渲染"）。
     *
     * 实测（Chrome，参数编辑器内滚轮缩小）：面板 t=6384 写 DOM/Canvas2D，GL t=6446 才用
     * 同一个 scrollLeft 重绘。改为本方法后两者同任务提交。
     *
     * 特殊说明：本方法走的是**同一条** `draw()`（唯一绘制路径），并取消已排队的那一帧
     * ——不会重复绘制，也不会漏掉绘制内的新标脏。
     */
    paintNow(): void;
    /** 释放全部资源（帧循环、滚动订阅、尺寸观察）。重复调用安全。 */
    dispose(): void;
}

/**
 * 判断数值是否值得写入 DOM（跨过容差）。
 *
 * 特殊说明：用**取反**写法是刻意的——`previous` 为 NaN（从未写入）时
 * `Math.abs(next - NaN) <= eps` 恒为 false，若正着写会得到「无需写入」，
 * 表现为标尺在第一次交互前完全不动。取反让 NaN 稳定走「需要写入」分支
 * （与时间轴宿主同一写法）。
 *
 * @param next 本次要写入的值。
 * @param previous 上一次写入的值（NaN = 从未写入）。
 * @param epsilon 视为「无变化」的最大差值。
 * @returns 需要写入时为 true。
 */
function shouldWrite(next: number, previous: number, epsilon = 0.01): boolean {
    return !(Math.abs(next - previous) <= epsilon);
}

/**
 * 创建参数编辑器内核宿主。
 *
 * 流程：
 * 1. 量测容器尺寸（初值取 `clientWidth/Height`，有 `ResizeObserver` 时持续更新）；
 * 2. 建 `ScrollKernel`（竖向经「额外高度」表达 1600px 值域范围，见文件头）；
 * 3. 建帧循环并订阅滚动变更（变化即标脏）；
 * 4. 标脏首帧，使首屏与旧实现同样立即画出。
 *
 * @param args 宿主参数。
 * @returns 宿主句柄；调用方须在卸载时 `dispose()`。
 */
export function createPianoRollKernelHost(args: PianoRollKernelHostArgs): PianoRollKernelHost {
    const { container, hScrollbarThumb, vScrollbarThumb, hScrollbarTrack, vScrollbarTrack } = args;
    const {
        data,
        sync,
        onFrame,
        onScrollLeftCommit,
        onScrollLeftFrame,
        onUserScrollLeft,
        onScrollTopFrame,
    } = args;

    /** 待释放的资源（倒序执行；幂等由 `disposed` 保证）。 */
    const teardown: Array<() => void> = [];
    let disposed = false;

    /**
     * 登记一个事件监听并在 `dispose()` 时摘除。
     *
     * 【为什么要统一登记】宿主最典型的泄漏是「加了 window 监听却忘了摘」，卸载后
     * 仍持有回调并继续写 DOM。把 add 与 remove 配成一条记录，使配平由结构保证，
     * 而不是靠每处记得写 cleanup。
     *
     * @param target 事件目标。
     * @param type 事件类型。
     * @param handler 事件处理器。
     */
    function registerListener(target: EventTarget, type: string, handler: EventListener): void {
        target.addEventListener(type, handler);
        teardown.push(() => target.removeEventListener(type, handler));
    }

    // ── 尺寸量测 ────────────────────────────────────────────────────
    // 量测值必须 O(1) 读取且**不触发布局**：内核的写入路径每次都会读视口高，
    // 直接读 clientHeight 会强制样式重算（见 ScrollKernelOptions 的注入契约）。
    let viewportWidthPx = Math.max(1, container.clientWidth || 1);
    let viewportHeightPx = Math.max(1, container.clientHeight || 1);

    /**
     * 竖向「内容高度」的额外量：把值域滚动范围表达为像素内容。
     *
     * 取 `1600 + 视口高` 使 `maxScrollTop` 恰好等于 1600（见文件头推导），与旧实现
     * 的 1600px spacer 逐值一致；随视口高变化可保证该等式在任意窗口尺寸下成立。
     *
     * @returns 额外内容高度（CSS px）。
     */
    function verticalExtraHeightPx(): number {
        return PIANO_ROLL_VERTICAL_SCROLL_RANGE_PX + viewportHeightPx;
    }

    /**
     * 读取当前水平同步偏移（CSS px）。
     *
     * @returns 偏移量（非有限值按 0 处理）。
     */
    function horizontalOffsetPx(): number {
        const raw = args.horizontalOffsetPx?.() ?? 0;
        return Number.isFinite(raw) ? raw : 0;
    }

    // ── 滚动内核 ────────────────────────────────────────────────────
    const scroll = createScrollKernel({
        pxPerSec: Number.isFinite(args.initialPxPerSec) ? Math.max(1e-9, args.initialPxPerSec) : 1,
        // 参数编辑器没有「行」：行高与轨道数恒为 0，竖向范围全部经额外高度表达。
        rowHeight: 0,
        projectSec: () => data().projectSec,
        trackCount: () => 0,
        extraContentHeightPx: verticalExtraHeightPx,
        // 水平域 = 内容宽（**不含**同步偏移，与轨道视图逐值相等）：见
        // `horizontalOffsetPx` 的「关键不变量」——偏移是纯投影量，进了可滚范围
        // 就会让参数编辑器比轨道视图多出一段「只有自己能滚」的空白。
        viewportHeightPx: () => viewportHeightPx,
    });

    // 【为什么还需要 IntersectionObserver】坑位里的非活动标签页常常用 `display: none`
    // 隐藏。此时布局尺寸从 N 变成 0、再变回 N，ResizeObserver **应该**触发，但浏览器
    // 也可能在元素不可见期间直接丢弃画布的 backing store：尺寸回来时它已经是一张空白
    // 画布，而"尺寸没变"意味着没有任何一次重绘被排上。
    //
    // 交集从 0 变回正数是一个**独立于尺寸变化**的信号，正好覆盖这种情形。
    // 它只在真正不可见→可见时触发，正常滚动/缩放不会让它变红，因此不会引入额外重绘。
    const intersectionCtor = (globalThis as { IntersectionObserver?: typeof IntersectionObserver })
        .IntersectionObserver;
    if (typeof intersectionCtor === "function") {
        let wasVisible = false;
        const observer = new intersectionCtor((entries) => {
            const entry = entries[entries.length - 1];
            if (!entry) return;
            const visible = entry.isIntersecting && entry.intersectionRatio > 0;
            if (visible && !wasVisible) {
                // 刚回到可见：重新量一次尺寸并整帧重绘，不依赖"尺寸一定变了"。
                viewportWidthPx = Math.max(1, container.clientWidth || 1);
                viewportHeightPx = Math.max(1, container.clientHeight || 1);
                scroll.reclamp();
                invalidateFull();
            }
            wasVisible = visible;
        });
        observer.observe(container);
        teardown.push(() => observer.disconnect());
    }

    // 面板宿主被停靠层搬回来时整帧重绘（见 `useDockSlot` 的广播注释）。
    // 尺寸没变、可见性没变、数据也没变 —— 只有"刚被搬回来"这一件事能作为重绘依据。
    // 【为什么守卫 window】本模块的既定契约是"无 jsdom 的 node 环境可测"（见测试
    // 文件头注释）：浏览器/WebView 恒有 window，node 测试环境没有——那里的记录型桩
    // 不会触发停靠搬移，跳过该监听不影响被测语义（与下方 ResizeObserver 同款守卫）。
    const reattachTarget: Window | null = typeof window !== "undefined" ? window : null;
    if (reattachTarget !== null) {
        const onPanelReattached = () => {
            viewportWidthPx = Math.max(1, container.clientWidth || 1);
            viewportHeightPx = Math.max(1, container.clientHeight || 1);
            scroll.reclamp();
            invalidateFull();
        };
        reattachTarget.addEventListener(PANEL_REATTACHED_EVENT, onPanelReattached);
        teardown.push(() =>
            reattachTarget.removeEventListener(PANEL_REATTACHED_EVENT, onPanelReattached),
        );
    }

    const resizeObserverCtor = (globalThis as { ResizeObserver?: typeof ResizeObserver })
        .ResizeObserver;
    if (typeof resizeObserverCtor === "function") {
        const observer = new resizeObserverCtor(() => {
            viewportWidthPx = Math.max(1, container.clientWidth || 1);
            viewportHeightPx = Math.max(1, container.clientHeight || 1);
            // 尺寸变化会改变横向上限（视口宽影响滚动条几何）与竖向上限的组成项，
            // 必须按新边界重新钳制，否则已提交位置可能越界。
            scroll.reclamp();
            invalidateFull();
        });
        observer.observe(container);
        teardown.push(() => observer.disconnect());
    }

    // DPR 变化（浏览器缩放 / 换显示器）不会触发 ResizeObserver（它观察 CSS 布局盒，
    // 纯 dpr 变化不改 CSS 尺寸），但 GL backing store、网格半像素取向与字形图集全部
    // 依赖 dpr。这里只负责标脏：下一帧重新光栅化，并按 `glyphAtlasDpr` 重建字形图集。
    teardown.push(
        subscribeDevicePixelRatio(() => {
            invalidateFull();
        }),
    );

    // ── GL 场景层（阶段 2）──────────────────────────────────────────
    //
    // 【职责】把**静态**图层（网格等）画到独立画布上：几何按内容坐标构建并常驻
    // GPU，滚动帧只更新 `u_viewOrigin`、播放帧不重绘几何。这正是阶段 2 的收益点。
    //
    // 【失败不抛错，只把句柄置空】WebGL2 不可用（老驱动 / 远程桌面 / 上下文数超限）
    // 是预期内的环境差异。任一步失败都只记原因并让这些 GL 图层**无人绘制**——面板侧
    // 的 `skip*` 恒为 true，已经没有 Canvas2D 备份可退（已知并接受的限制，
    // 见设计文档 §2.4）。这里仍不抛错：抛错会让整个面板崩掉，而"图层缺失"至少
    // 还能显示曲线与波形，且失败原因可经 `getGlStatus()` 读到。
    let glHandle: GlCanvasHandle | null = null;
    let glProgram: SdfBoxProgram | null = null;
    let glFailureReason: string | null = null;
    if (args.glSceneEnabled === true && args.glCanvas != null) {
        try {
            glHandle = createGlCanvas(args.glCanvas);
            if (glHandle === null) {
                glFailureReason = "WebGL2 unavailable";
            } else {
                glProgram = createSdfBoxProgram(glHandle.gl);
            }
        } catch (error) {
            glHandle = null;
            glProgram = null;
            glFailureReason = error instanceof Error ? error.message : String(error);
        }
    }

    // 键盘轴 GL 层（Task 4）：独立画布 + 独立 program / 实例缓冲。
    // 与主画布各自持有 program，是因为两者尺寸与绘制时机不同（轴列不随横向滚动），
    // 共用会引入"谁负责 resize"的耦合。
    let glAxisHandle: GlCanvasHandle | null = null;
    let glAxisProgram: SdfBoxProgram | null = null;
    if (args.glSceneEnabled === true && args.glAxisCanvas != null) {
        try {
            glAxisHandle = createGlCanvas(args.glAxisCanvas);
            if (glAxisHandle === null) {
                // 主画布可能已经成功；键盘单独失败时只跳过键盘，不影响网格。
                glAxisHandle = null;
            } else {
                glAxisProgram = createSdfBoxProgram(glAxisHandle.gl);
            }
        } catch {
            glAxisHandle = null;
            glAxisProgram = null;
        }
    }
    /** 键盘轴宽度（CSS px）。 */
    const axisWidthPx =
        Number.isFinite(args.axisWidthPx) && (args.axisWidthPx as number) > 0
            ? (args.axisWidthPx as number)
            : 56;
    // 字形层：主画布与轴画布各有一套 program / rasterizer / atlas 上传页。
    // 轴文字只进轴 surface，块标签只进主 surface；共用一个 program 会把块标签
    // 提交到轴上下文（表现为轴列白色噪点、块内无标签）。
    /**
     * 建当前字形图集时使用的 dpr。
     *
     * 字形位图与物理像素一一对应（`glyphRasterizer` 的显式契约：dpr 变化后必须整体
     * 重建，否则旧图集会被采样成模糊字形）。绘制路径每帧比对本值，变化时重建两套
     * surface，避免轴文字与块标签出现半恢复状态。
     */
    let glyphAtlasDpr = readDevicePixelRatio();
    const glyphSurfaceFactory =
        args.glyphSurfaceFactory ??
        ((gl: WebGL2RenderingContext, dpr: number) => createGlyphSurface(gl, dpr));
    const createSurfaceFor = (gl: WebGL2RenderingContext): GlyphSurface | null => {
        try {
            return glyphSurfaceFactory(gl, glyphAtlasDpr);
        } catch {
            return null;
        }
    };
    let mainGlyphSurface: GlyphSurface | null =
        glHandle !== null ? createSurfaceFor(glHandle.gl) : null;
    let axisGlyphSurface: GlyphSurface | null =
        glAxisHandle !== null ? createSurfaceFor(glAxisHandle.gl) : null;
    /** 本帧待绘制的轴文字四边形。 */
    let glTextQuads: GlyphQuad[] = [];

    // 曲线层（阶段 3）：复用**主 GL 画布**（网格/键盘之上），program 独立。
    // 与网格共用一个上下文是有意的：曲线与网格是同一张画布的先后绘制，
    // 共用上下文避免再多申请一个 WebGL context（上下文数量有上限）。
    let glCurveProgram: PolylineProgram | null = null;
    if (glHandle !== null) {
        try {
            glCurveProgram = createPolylineProgram(glHandle.gl);
        } catch {
            glCurveProgram = null;
        }
    }

    // 选区块层：复用**主 GL 画布**，独立 program 与独立实例缓冲。
    //
    // 【为什么必须在这一层（这是一个真实缺陷的根因）】层序契约是「选区在曲线
    // **之下**」，但曲线迁上 GL 后选区块仍留在 Canvas2D 主画布，而主画布的 DOM
    // 顺序在 GL 场景画布**之后**——浏览器按"后画的在上"合成，层序被反转，8% 的
    // 蓝填充盖到了曲线上（用户报告：未被选中的参数线在选区内泛蓝）。
    //
    // 【为什么独立缓冲而不是塞进网格实例】网格几何按内容签名缓存（滚动零重建），
    // 选区每帧都变；塞进去会让"几何未变就 repaint"的优化把它冻住。
    let glSelectionProgram: SdfBoxProgram | null = null;
    if (glHandle !== null) {
        try {
            glSelectionProgram = createSdfBoxProgram(glHandle.gl);
        } catch {
            glSelectionProgram = null;
        }
    }
    /** 选区块实例缓冲（每帧按当前选区全量重建）。 */
    let glSelectionInstances = new Float32Array(0);
    /** 本帧选区块的实例数（0 表示没有选区）。 */
    let glSelectionUploadedCount = 0;

    // 参数块层：与选区块复用同一个 GL program / 画布，独立缓冲。
    // 层序放在选区块之后、曲线之前；块只画边框，不遮挡曲线。
    let glBlockInstances = new Float32Array(0);
    let glBlockUploadedCount = 0;
    /** 本帧块的实际纵向几何（与像素同源，供命中测试读取）。 */
    let blockHitRects: Array<{
        id: string;
        startSec: number;
        endSec: number;
        topPx: number;
        heightPx: number;
        averageValue: number;
        centerYPx: number;
    }> = [];
    /** 块层文字四边形；块边框与文字共用同一个 GL 画布。 */
    let glBlockTextQuads: GlyphQuad[] = [];

    // 动态叠加层（Task 6）：独立画布 + program，位于曲线层之上。
    let glOverlayHandle: GlCanvasHandle | null = null;
    let glOverlayProgram: SdfBoxProgram | null = null;
    if (args.glSceneEnabled === true && args.glOverlayCanvas != null) {
        try {
            glOverlayHandle = createGlCanvas(args.glOverlayCanvas);
            if (glOverlayHandle === null) {
                glOverlayHandle = null;
            } else {
                glOverlayProgram = createSdfBoxProgram(glOverlayHandle.gl);
            }
        } catch {
            glOverlayHandle = null;
            glOverlayProgram = null;
        }
    }
    /** 叠加层实例缓冲与上传状态。 */
    let glOverlayInstances = new Float32Array(0);
    let glOverlayUploadedCount = 0;

    /** 键盘轴实例缓冲与上传状态。 */
    let glAxisInstances = new Float32Array(0);
    let glAxisUploadedCount = 0;
    let glAxisGeometryUploaded = false;
    let lastKeyboardSignature = "";

    /** GL 实例缓冲（跨帧复用，容量按需增长）。 */
    let glInstances = new Float32Array(0);
    /** 当前已上传到 GPU 的实例数。 */
    let glUploadedCount = 0;
    /** 几何是否已上传（false 时下一帧走 `render` 全量上传）。 */
    let glGeometryUploaded = false;
    /** 上一次构建几何用的**内容签名**（变化才重建，见 `gridGeometrySignature`）。 */
    let lastGridSignature = "";
    /**
     * 本帧是否**只需要**叠加层。由 `invalidatePlayhead()` 置位、`draw()` 读取后立即复位。
     */
    let playheadOnlyFrame = false;
    /**
     * 最近一次请求是否要求**完整**重绘（`invalidateFull` 置位、`draw()` 读取后复位）。
     *
     * 【为什么需要这个闩锁】`playheadOnlyFrame` 是单布尔、后写者胜：播放期间共享视觉
     * 时钟（`useVisualPlayhead` 的模块级 rAF）每帧调用 `invalidatePlayhead()`，而它
     * 在每次 tick **末尾**才重新注册下一帧的 rAF —— 于是"帧间到达的完整失效"（曲线
     * 数据到位、选区变化、切换参数、主题 / DPR 变化）注册得更晚，却在时钟 tick
     * **之前**执行：`invalidateFull()` 先清位、时钟 tick 再置位，随后本帧绘制按
     * "只画叠加层"消费掉这个标记 —— 完整失效被静默丢弃，且没有任何机制重发：GL
     * 各层（网格 / 键盘 / 选区带 / 参数块 / 曲线）在播放停止前一直显示旧内容。
     * 闩锁让完整失效**存活**过后续的 playhead-only 请求：draw 按
     * `playheadOnlyFrame && !fullFramePending` 判定，时钟的置位降级不了完整帧。
     */
    let fullFramePending = false;

    // ── 上下文恢复：重建全部 GL 资源 ─────────────────────────────────
    //
    // 【为什么 invalidateFull 不够】`webglcontextrestored` 之后规范规定 context
    // 等同新建 —— program / VAO / buffer / texture 句柄**全部失效**，旧实现的
    // 恢复回调只作废重绘，用死句柄画出来的仍是空白（且永久如此，直到卸载）。
    // 与 WaveformSurface 的正确姿势一致：恢复 = 释放旧资源 + 走与首次挂载相同
    // 的创建路径 + 全量作废重绘。
    //
    // 【失效的不只是句柄】签名缓存的几何（`lastGridSignature` /
    // `lastKeyboardSignature`）还留在**旧 program 的缓冲里**；新 program 是空的，
    // 签名不变就不会重新上传 —— 表现为网格/键盘/文字永久缺失。恢复时把签名
    // 缓存清零，强制下一帧全量重建。
    const disposeGlResources = (): void => {
        glProgram?.dispose();
        glProgram = null;
        glAxisProgram?.dispose();
        glAxisProgram = null;
        mainGlyphSurface?.dispose();
        mainGlyphSurface = null;
        axisGlyphSurface?.dispose();
        axisGlyphSurface = null;
        glCurveProgram?.dispose();
        glCurveProgram = null;
        glSelectionProgram?.dispose();
        glSelectionProgram = null;
        glOverlayProgram?.dispose();
        glOverlayProgram = null;
    };
    const recreateGlResources = (): void => {
        disposeGlResources();
        if (glHandle !== null) {
            try {
                glProgram = createSdfBoxProgram(glHandle.gl);
                glCurveProgram = createPolylineProgram(glHandle.gl);
                glSelectionProgram = createSdfBoxProgram(glHandle.gl);
                mainGlyphSurface = createSurfaceFor(glHandle.gl);
            } catch (error) {
                glFailureReason = error instanceof Error ? error.message : String(error);
                glProgram = null;
                glCurveProgram = null;
                glSelectionProgram = null;
                mainGlyphSurface = null;
            }
        }
        if (glAxisHandle !== null) {
            try {
                glAxisProgram = createSdfBoxProgram(glAxisHandle.gl);
                axisGlyphSurface = createSurfaceFor(glAxisHandle.gl);
            } catch {
                glAxisProgram = null;
                axisGlyphSurface = null;
            }
        }
        if (glOverlayHandle !== null) {
            try {
                glOverlayProgram = createSdfBoxProgram(glOverlayHandle.gl);
            } catch {
                glOverlayProgram = null;
            }
        }
        // 新 program 的缓冲是空的：签名缓存与上传状态全部复位，下一帧
        // （恢复回调 → invalidateFull 调度的全量帧）重建几何与字形图集。
        lastGridSignature = "";
        lastKeyboardSignature = "";
        glTextQuads = [];
        glBlockTextQuads = [];
        glGeometryUploaded = false;
        glAxisGeometryUploaded = false;
        // 浏览器不会替我们重新调度一帧；全量作废是恢复后内容重现的唯一入口。
        invalidateFull();
    };
    for (const handle of [glHandle, glAxisHandle, glOverlayHandle]) {
        if (handle !== null) {
            teardown.push(handle.onRestored(recreateGlResources));
        }
    }

    /**
     * 解析**本帧的实时视口**（中心与跨度都取自实时来源，不用 render 期快照）。
     *
     * 【为什么不能直接用 `spec.view` 的两个字段】那是面板在 React render 期写下的
     * 快照。而竖向的两个量都会**绕过 React** 变化：
     * - `center`：竖向滚动的真值在内核（`scrollTop`）——拖竖向滚动条 / 中键竖向
     *   平移 / 键盘翻页都不进 React。用快照会让中心在滚动期间恒定，几何永不重建
     *   （实测：内核中心 72 → 79.29，GL 画布像素逐点相同）。
     * - `span`：竖向缩放由面板改 `pitchViewRef.current.span` 后直接 `invalidate()`
     *   （见 `setPitchView`），同样不触发渲染。用快照会让几何只按**旧的**跨度枚举
     *   半音位置，而位置用的是实时跨度 → 只覆盖旧窗口，屏幕留下空白带
     *   （实测 dpr 2：实时 span 24 → 42.5，而快照与实例数都不变；旧实现同手势最大
     *   空白带 398px）。
     * 详见 `scene/gridView` 的文件头。
     *
     * 【span 为什么读 `valueDomain` 而不是 `spec.view`】
     * `valueDomain` 由面板在 `syncVerticalScrollbarForViewport` 里**就地刷新**
     * （竖向缩放 / 滚动 / 切参数都会走那里），因此它与滚动位置同一时效。两者在
     * 构建期同源（都来自 `getCurrentViewportForScrollbar`），读它不会引入新的分叉。
     *
     * @param spec 当前网格输入；空时返回 null。
     * @returns 实时视口；无网格时为 null。
     */
    function liveGridView(spec: PianoRollGridSpec | null | undefined): LiveGridView | null {
        if (spec == null) return null;
        const view = resolveLiveGridView({
            absMin: spec.absMin,
            absMax: spec.absMax,
            // 实时跨度（见上方说明与 `resolveLiveSpan`）；`spec.view.span` 只是
            // render 期快照，仅作镜像不可用时的兜底。
            span: resolveLiveSpan({
                domainSpan: data().valueDomain.span,
                snapshotSpan: spec.view.span,
            }),
            scrollTop: scroll.get().scrollTop,
        });
        /*
         * 同一帧把**实时值域视口**暴露给块层。块的位置由 valueToY 决定，
         * 而 valueToY 读的是面板 ref；宿主必须把本帧解析后的 center/span
         * 放进内核数据，否则纵向拖动时块会停在旧位置。
         */
        const drawer = data() as { valueViewport?: { center: number; span: number } | null };
        drawer.valueViewport = { center: view.center, span: view.span };
        return view;
    }

    /** 没有网格 spec 时，用值域真值给块提供同一帧的视口。 */
    function ensureBlockViewport(): void {
        const domain = data().valueDomain;
        // 块高随纵向缩放；`valueDomain` 的 span 由面板在缩放落地时刷新。
        // 它与 `ensureBlockViewport` 读到的内核 scrollTop 一样，都是同一帧真值。
        const span = Math.max(1e-9, domain.span);
        const center = centerFromKernelScrollTop({
            min: domain.min,
            max: domain.max,
            span,
            scrollTop: scroll.get().scrollTop,
        });
        const drawer = data() as { valueViewport?: { center: number; span: number } | null };
        drawer.valueViewport = { center, span };
    }

    /**
     * 计算网格几何的**内容签名**（含实时竖向中心）。
     *
     * 【作用】几何只在这些输入变化时才需要重建。把输入拼成字符串做比较，比逐字段
     * 深比较便宜，也比"每帧重建"省下大量分配——网格逐行构建在 formant 参数下
     * 可达近百个实例，每帧重建纯属浪费。
     *
     * 【必须含实时中心】签名是"要不要重建"的唯一判据。含快照中心等于用一个在竖向
     * 滚动期间恒定的量，重建条件退化成"只有 React 重渲染才重建"——这就是"拖竖向
     * 滚动条网格不动"的直接原因。
     *
     * 特殊说明：**不含横向滚动位置**——横线横跨整个视口、竖线的 y 也已在视口坐标
     * 里算好，因此横向滚动确实无需重建（"横向滚动零重建"成立）。视口宽高要含
     * （分别决定横线长度与可见行数）；dpr 要含（决定半像素取向与线厚）。
     * 全部颜色与音阶音级集合（`blackKeyRowBandRgba` / `scaleNotes` /
     * `scaleHighlightRgba`）也必须含——漏掉任何一个，该图层就会在输入变化后停在
     * 旧状态（切主题背景带不换色 / 开音阶高亮画面不动，即缺陷 #6 的同类）。
     *
     * @param spec 当前网格输入。
     * @returns 内容签名；无网格时为空串。
     */
    function gridSignature(spec: PianoRollGridSpec | null | undefined): string {
        const view = liveGridView(spec);
        if (spec == null || view === null) return "";
        return gridGeometrySignature({
            kind: spec.kind,
            axisDirection: spec.axisDirection,
            view,
            absMin: spec.absMin,
            absMax: spec.absMax,
            viewportWidthPx,
            viewportHeightPx,
            dpr: readDevicePixelRatio(),
            strongRgba: spec.strongRgba,
            weakRgba: spec.weakRgba,
            blackKeyRowBandRgba: spec.blackKeyRowBandRgba,
            scaleNotes: spec.scaleNotes,
            scaleSegments: projectScaleSegments(spec),
            scaleHighlightRgba: spec.scaleHighlightRgba,
        });
    }

    /**
     * 把 spec 的**分段音阶**（时间域）投影成视口 x 区间。
     *
     * 【为什么在宿主侧投影而不是面板侧】面板的网格镜像 effect 只在低频输入变化时
     * 重跑（其中一步是 `parseRgbaColor` 的 DOM 探针）；把 `prAxis` 加进它的依赖数组
     * 会让**每一帧滚动**都做一次颜色解析。宿主持有实时轴（`currentAxis()`），每帧
     * 本来就在比签名字符串——投影放这里只多几次乘法，且只重建网格层几何（曲线层
     * 另有缓存，不受影响）。
     *
     * @param spec 网格输入。
     * @returns 投影后的分段；无分段时为空数组（构建器据此退回均匀路径）。
     */
    function projectScaleSegments(
        spec: PianoRollGridSpec | null | undefined,
    ): readonly GridScaleSegment[] {
        const segments = spec?.scaleSegments;
        if (segments === undefined || segments.length === 0) return [];
        const axis = currentAxis();
        const projected: GridScaleSegment[] = [];
        for (const segment of segments) {
            projected.push({
                x0: secToViewportPx(axis, segment.startSec),
                x1: secToViewportPx(axis, segment.endSec),
                notes: segment.notes,
            });
        }
        return projected;
    }

    /**
     * 按当前镜像重建网格几何并标记需要重新上传。
     *
     * 流程：取镜像的 grid spec → 分派到对应构建器（pitch / 值域步进）→ 写入实例缓冲。
     *
     * 特殊说明：构建器返回的 `GridInstance` 里 `w` 是**横向范围**、`h` 是**线厚**，
     * 而 `writeFlatInstance` 的矩形语义就是 `(x, y, w, h)`，两者一致、无需换序。
     *
     * @param spec 当前网格输入；null 时清空几何。
     */
    function rebuildGlGeometry(spec: PianoRollGridSpec | null | undefined): void {
        const view = liveGridView(spec);
        const items: GridInstance[] =
            spec == null || view === null
                ? []
                : spec.kind === "pitch"
                  ? buildPitchGridInstances({
                        view,
                        absMin: spec.absMin,
                        absMax: spec.absMax,
                        heightPx: viewportHeightPx,
                        viewportWidthPx,
                        dpr: readDevicePixelRatio(),
                        valueToY: spec.valueToY,
                        colorC: spec.strongRgba,
                        colorOther: spec.weakRgba,
                        blackKeyRowBandRgba: spec.blackKeyRowBandRgba,
                        scaleNotes: spec.scaleNotes,
                        scaleSegments: projectScaleSegments(spec),
                        scaleHighlightRgba: spec.scaleHighlightRgba,
                    })
                  : buildValueGridInstances({
                        kind: spec.kind,
                        view,
                        heightPx: viewportHeightPx,
                        viewportWidthPx,
                        dpr: readDevicePixelRatio(),
                        valueToY: spec.valueToY,
                        strongRgba: spec.strongRgba,
                        weakRgba: spec.weakRgba,
                    });

        const needed = items.length * CLIP_INSTANCE_FLOATS;
        if (glInstances.length < needed) glInstances = new Float32Array(needed);
        for (let index = 0; index < items.length; index += 1) {
            writeFlatInstance(glInstances, index, items[index]);
        }
        glUploadedCount = items.length;
        // 标记需要重新上传：实例数据变了，不能用 `repaint`（它只改 uniform）。
        glGeometryUploaded = false;
    }

    /**
     * 绘制 GL 场景层。
     *
     * 流程：尺寸同步 → 清屏 → 几何变化时 `render` 全量上传，否则 `repaint` 只更新
     * 视口原点。
     *
     * 【为什么视口原点恒为 (0, 0)】横向网格线**横跨整个视口**、与滚动位置无关
     * （Canvas2D 路径就是 `moveTo(0, y) → lineTo(w, y)`）；竖向网格线的 y 同样是
     * 在视口坐标里算好的（见 `rebuildGlGeometry` 传 `heightPx = viewportHeightPx`）。
     * 因此网格几何**本就是视口坐标**，不能再减视口原点——减了会把整组线按滚动量
     * 平移，表现为"参数编辑器左侧有一条与滚动量同宽的空白带"（实测静置时左侧
     * 200px 没有网格线，恰好等于同步偏移量）。
     *
     * 特殊说明：这**不**违反"滚动零重建"——恰恰相反：几何是视口坐标，滚动时
     * 既不需要重建几何、也不需要改 uniform，是真正的零成本滚动。后续把曲线等
     * **内容坐标**图层搬上 GL 时，才需要用到视口原点平移。
     */
    function drawGlScene(): void {
        if (glHandle === null || glProgram === null) return;
        const target = glHandle.resize(viewportWidthPx, viewportHeightPx, readDevicePixelRatio());
        glHandle.clear();
        if (glUploadedCount === 0) return;
        if (glGeometryUploaded) {
            glProgram.repaint(target, 0, 0);
        } else {
            glProgram.render(glInstances, glUploadedCount, target, 0, 0);
            glGeometryUploaded = true;
        }
    }

    /**
     * 计算键盘几何的**内容签名**（变化才重建）。
     *
     * 特殊说明：含轴宽与视口高——两者都直接决定键体几何；**不含**横向滚动位置
     * （键盘不随横向滚动变化），因此横向滚动是零重建的。
     *
     * 注意：签名在**非 pitch 参数之间也必须互不相同**（`paramName` 参与签名）。
     * 早期版本对非 pitch 恒返回 `""`，导致 `volume → dyn` 切换时签名不变、
     * 轴几何永不重建，上一参数的刻度被原样 repaint。
     *
     * @param spec 当前网格输入（键盘复用它的值域信息）。
     * @returns 内容签名；pitch 为键盘签名，其余为数值轴签名。
     */
    function keyboardSignature(spec: PianoRollGridSpec | null | undefined): string {
        const view = liveGridView(spec);
        if (spec == null || view === null) return "";
        return keyboardGeometrySignature({
            kind: spec.kind,
            paramName: spec.paramName,
            axisUnit: spec.axisUnit,
            axisDirection: spec.axisDirection,
            fontFamily: spec.fontFamily,
            view,
            absMin: spec.absMin,
            absMax: spec.absMax,
            viewportHeightPx,
            axisWidthPx,
            dpr: readDevicePixelRatio(),
            strongRgba: spec.strongRgba,
            weakRgba: spec.weakRgba,
            whiteKeyRgba: spec.whiteKeyRgba,
            blackKeyRgba: spec.blackKeyRgba,
            blackKeyGradientRgba: spec.blackKeyGradientRgba,
            cSeparatorRgba: spec.cSeparatorRgba,
            keySeparatorRgba: spec.keySeparatorRgba,
            axisBorderRgba: spec.axisBorderRgba,
        });
    }

    /**
     * 重建键盘轴几何并标记需要重新上传。
     *
     * 特殊说明 1：只有**音高**参数才有键盘（其余参数画的是刻度标签），因此非 pitch
     * 时清空几何——否则切到别的参数后键盘会残留在 GL 画布上。
     *
     * 特殊说明 2：视口走 `liveGridView`（竖向中心取自内核真值），与签名同源。
     * 两边取不同来源会让"签名说该重建、几何却按旧视口建"，线条依旧不动。
     *
     * @param spec 当前网格输入。
     */
    function rebuildKeyboardGeometry(spec: PianoRollGridSpec | null | undefined): void {
        const view = liveGridView(spec);
        if (
            spec == null ||
            view === null ||
            spec.kind !== "pitch" ||
            spec.whiteKeyRgba === undefined
        ) {
            glAxisUploadedCount = 0;
            glAxisGeometryUploaded = false;
            return;
        }
        const items = buildKeyboardInstances({
            view,
            absMin: spec.absMin,
            absMax: spec.absMax,
            heightPx: viewportHeightPx,
            axisWidthPx,
            dpr: readDevicePixelRatio(),
            valueToY: spec.valueToY,
            isBlackKey,
            whiteKeyRgba: spec.whiteKeyRgba,
            blackKeyRgba: spec.blackKeyRgba ?? spec.whiteKeyRgba,
            blackKeyGradientRgba: spec.blackKeyGradientRgba ?? [0, 0, 0, 0],
            cSeparatorRgba: spec.cSeparatorRgba ?? [0, 0, 0, 0],
            keySeparatorRgba: spec.keySeparatorRgba ?? [0, 0, 0, 0],
            axisBorderRgba: spec.axisBorderRgba ?? [0, 0, 0, 0],
        });
        const needed = items.length * CLIP_INSTANCE_FLOATS;
        if (glAxisInstances.length < needed) glAxisInstances = new Float32Array(needed);
        for (let index = 0; index < items.length; index += 1) {
            writeFlatInstance(glAxisInstances, index, items[index]);
        }
        glAxisUploadedCount = items.length;
        glAxisGeometryUploaded = false;
    }

    /**
     * 绘制**选区块**（在曲线之下）。
     *
     * 流程：读镜像的选区时间段 → 投影成视口矩形实例（整高填充 + 四条 1px 边框）
     * → 写入实例缓冲 → 一次 `render` 上传并绘制。
     *
     * 【为什么必须排在 `drawGlCurves` 之前】层序契约：选区在曲线之下。GL 的
     * `INSTANCE_MODE_FLAT` 与折线共用同一个帧缓冲，按 draw call 顺序合成，因此
     * "先画选区、再画曲线"就得到与迁移前 Canvas2D 完全一致的层序。反过来（或让
     * 选区块留在 Canvas2D 主画布上）会让 8% 的蓝填充盖住曲线——这正是用户报告的
     * "未选中的参数线被染色"。
     *
     * 【为什么在清屏之后调用】`drawGlScene` 会 `clear()`（画布是按 draw call 顺序
     * 累积的），因此本层必须排在它之后；`draw()` 里的调用顺序即最终层序。
     */
    function drawGlSelectionBand(): void {
        if (glSelectionProgram === null || glHandle === null) return;
        const band = data().selectionBand;
        const axis = currentAxis();
        glSelectionUploadedCount = 0;
        if (band === null || band === undefined || band.spansSec.length === 0) return;

        const items = buildSelectionBandInstances({
            axis,
            viewportHeightPx,
            spansSec: band.spansSec,
            fillRgba: band.fillRgba,
            borderRgba: band.borderRgba,
        });
        if (items.length === 0) return;

        const needed = items.length * CLIP_INSTANCE_FLOATS;
        if (glSelectionInstances.length < needed) glSelectionInstances = new Float32Array(needed);
        for (let index = 0; index < items.length; index += 1) {
            writeFlatInstance(glSelectionInstances, index, items[index]);
        }
        glSelectionUploadedCount = items.length;

        const target = glHandle.resize(viewportWidthPx, viewportHeightPx, readDevicePixelRatio());
        glSelectionProgram.render(glSelectionInstances, glSelectionUploadedCount, target, 0, 0);
    }

    /**
     * 绘制参数块层（选区块之后、曲线之前）。
     *
     * 块是实心音符：先画圆角填充 / 顶部高光，再画 1px 描边，曲线最后压上。
     * 几何与曲线共用本帧实时值域与 live 曲线，因此滚动、缩放、拖动、绘制
     * 都不会让块落后一帧。
     */
    function drawGlParamBlocks(): void {
        glBlockUploadedCount = 0;
        glBlockTextQuads = [];
        blockHitRects = [];
        if (data().paramBlocksVisible === false) return;
        if (glSelectionProgram === null || glHandle === null) return;
        const renderFrame = data().paramEditorFrame;
        const spec = renderFrame ? renderFrame.blocks : data().paramBlocks;
        const target = glHandle.resize(viewportWidthPx, viewportHeightPx, readDevicePixelRatio());
        if (spec === null || spec === undefined) return;
        if (spec.blocks.length === 0) return;
        const liveView = data().valueViewport ?? null;
        const param = spec.param;
        const samples = data().paramBlockSamples ?? null;
        const hitRects: Array<{
            id: string;
            startSec: number;
            endSec: number;
            topPx: number;
            heightPx: number;
            averageValue: number;
            selected?: boolean;
            hovered?: boolean;
            centerYPx: number;
            transitionHandle?: {
                readonly sec: number;
                readonly leftId: string;
                readonly rightId: string;
                readonly widthSec: number;
            } | null;
        }> = [];
        /*
         * 拖动期间，参与拖动的块已经由面板冻结成**各自的矩形**（见
         * `paramBlockSpecForDragSnapshot`）。宿主只按每个块自己的区间采样，
         * 不再把多选块合并成一个跨整个选区的矩形：否则两个不相邻的块会被
         * 画成一块横跨中间空白的大块。
         */
        const blockAxis = currentAxis();
        const visibleStart = blockAxis.scrollLeftPx / blockAxis.pxPerSec;
        const visibleEnd =
            (blockAxis.scrollLeftPx + blockAxis.viewportWidthPx) / blockAxis.pxPerSec;
        /*
         * 【分配纪律】本函数在滚动 / 缩放 / 拖动的每一帧运行，属于 GC 关键路径
         * （见 geometry.ts 的实测注释）。旧实现三趟：filter+map（每可见块一次
         * 展开拷贝）、filter（又一次数组）、map（再一次展开拷贝）。这里融合成
         * 一趟：可见性判断前移（视口外的块不再付展开拷贝的成本），行高兜底与
         * fallback 派生直接在 pass 1 算出最终值，视口剔除用写指针就地压缩本帧
         * 临时数组 —— 最终交给 `buildParamBlockScene` 的字段值与旧实现逐项一致。
         */
        const defaultBlockHeightPx = blockRowHeightPx(
            spec.valueToY ?? data().grid?.valueToY,
            viewportHeightPx,
            param,
        );
        const liveBlocks: Array<ParamBlockRectInput & { averageValue: number }> = [];
        for (const block of spec.blocks) {
            if (!(block.endSec > visibleStart && block.startSec < visibleEnd)) continue;
            const value = renderFrame
                ? resolveParamEditorBlockValue(renderFrame, block)
                : resolveParamBlockFrameValue({
                      block,
                      samples,
                      param,
                      curveOwned: spec.curveOwned,
                  });
            /*
             * A block in the derived view must always be drawn. Its own
             * source note, panel fallback or the live value center are
             * display-only fallbacks; never use the viewport midpoint and
             * never write a fallback into the parameter curve.
             */
            const fallbackValue =
                param === "pitch" && Number.isFinite(block.sourceNote)
                    ? (block.sourceNote as number)
                    : Number.isFinite(block.fallbackValue)
                      ? (block.fallbackValue as number)
                      : null;
            const boundsMidpoint =
                Number.isFinite(spec.valueMin) && Number.isFinite(spec.valueMax)
                    ? (spec.valueMin + spec.valueMax) / 2
                    : null;
            // A derived view block must always get geometry. The midpoint is
            // only a last-resort pixel position, never a curve value.
            const liveCenter =
                liveView !== null && Number.isFinite(liveView.center) ? liveView.center : null;
            const displayValue =
                value ?? block.averageValue ?? fallbackValue ?? liveCenter ?? boundsMidpoint ?? 0;
            const geometryFallback =
                value == null &&
                block.averageValue == null &&
                fallbackValue === null &&
                (liveView === null ||
                    !Number.isFinite(liveView.center) ||
                    !Number.isFinite(liveView.span) ||
                    liveView.span <= 1e-9);
            const usedFallback =
                (value === null || value === undefined) &&
                (block.averageValue === null || block.averageValue === undefined) &&
                (fallbackValue !== null || geometryFallback);
            /*
             * 块中心的唯一投影口径：交给共用函数处理 pitch 的 +0.5，
             * 再走与曲线同一个 valueToY。这里不能自己展开 normalized：
             * 那样既会漏半键补偿，也会在非整数行高时和曲线错位。
             */
            const centerYPx = projectParamBlockCenterY({
                param,
                value: displayValue,
                heightPx: viewportHeightPx,
                valueToY: spec.valueToY ?? data().grid?.valueToY ?? (() => viewportHeightPx / 2),
                /* 实时拖动 / 过渡预览必须连续；普通显示吸附到行心。 */
                snapToSemitone:
                    block.centerPolicy === "locked" || spec.curveOwned
                        ? false
                        : block.displayCenterSnapToSemitone !== false,
            });
            /*
             * 块高恒为当前参数一行的 1.2 倍，由**本帧**投影求值；纵向缩放
             * 会同时改变键高、曲线与块高。不沿用 React 快照里的 heightPx。
             */
            const heightPx = blockRowHeightPx(
                spec.valueToY ?? data().grid?.valueToY,
                viewportHeightPx,
                param,
            );
            /*
             * 时间伸缩 / 过渡预览期间，面板传入手势起点的块高快照。
             * 它必须覆盖“按当前实时行高重算”，否则曲线预览改变代表值时
             * 块会随视觉重心上下漂移；持久化仍只保存时间区间。
             */
            const displayHeightPx =
                Number.isFinite(block.displayHeightPx) && (block.displayHeightPx as number) > 0
                    ? (block.displayHeightPx as number)
                    : Number.isFinite(spec.rowHeightPx) && (spec.rowHeightPx as number) > 0
                      ? (spec.rowHeightPx as number) * PARAM_BLOCK_ROW_HEIGHT_MULTIPLIER
                      : heightPx;
            /*
             * 只由 live 曲线的代表值决定纵向位置；不叠加指针像素位移。
             * 拖动已把预览写进 live 曲线，再叠加会与最终值错位。
             */
            const rawTopPx = centerYPx - displayHeightPx / 2;
            const snappedRect = snapParamBlockRect({
                x0: secToViewportPx(blockAxis, block.startSec),
                x1: secToViewportPx(blockAxis, block.endSec),
                rawTop: rawTopPx,
                rawBottom: rawTopPx + displayHeightPx,
                viewportWidthPx: blockAxis.viewportWidthPx,
                viewportHeightPx,
                dpr: blockAxis.dpr,
            });
            const topPx = snappedRect?.top ?? rawTopPx;
            const hitHeightPx = snappedRect?.height ?? displayHeightPx;
            hitRects.push({
                id: block.id,
                startSec: block.startSec,
                endSec: block.endSec,
                topPx,
                heightPx: hitHeightPx,
                averageValue: displayValue,
                selected: block.selected === true,
                hovered: (block as { hovered?: boolean }).hovered === true,
                centerYPx,
                transitionHandle: block.transitionHandle ?? null,
            });
            liveBlocks.push({
                ...block,
                averageValue: displayValue,
                // 最终可绘高度：快照无效时兜底当前行高（旧第三趟 map 的逻辑）。
                heightPx:
                    Number.isFinite(hitHeightPx) && hitHeightPx > 0
                        ? hitHeightPx
                        : defaultBlockHeightPx,
                topPx,
                // 旧第三趟 map：centerPolicy 被覆写成 "fallback"，或本来
                // 就是 "fallback" 的块按 display-only 兜底样式绘制。
                fallback: usedFallback || block.centerPolicy === "fallback",
                ...(usedFallback ? { centerPolicy: "fallback" as const } : {}),
            });
        }
        blockHitRects = hitRects;
        /*
         * 块与曲线的纵向位置都取**本帧实时值域**。宿主重算之后再做一次视口拼接：
         * 完全离开上下视口的块直接丢掉，绝不把 top 夹到边缘画成假条。
         * 【就地压缩】写指针前移保留存活项，不再分配第二个数组。
         */
        let keptCount = 0;
        for (let i = 0; i < liveBlocks.length; i += 1) {
            const block = liveBlocks[i];
            if (block.topPx + block.heightPx > 0 && block.topPx < viewportHeightPx) {
                liveBlocks[keptCount] = block;
                keptCount += 1;
            }
        }
        liveBlocks.length = keptCount;
        const drawableBlocks = liveBlocks;
        const scene = buildParamBlockScene({
            axis: currentAxis(),
            viewportHeightPx,
            blocks: drawableBlocks,
            borderRgba: spec.borderRgba,
            selectedRgba: spec.selectedRgba,
            groupedRgba: spec.groupedRgba,
            labelRgba: spec.labelRgba,
            selectedLabelRgba: spec.selectedLabelRgba,
            fillRgba: spec.fillRgba,
            selectedFillRgba: spec.selectedFillRgba,
            groupedFillRgba: spec.groupedFillRgba,
            topHighlightRgba: spec.topHighlightRgba,
            handleRgba: spec.selectedRgba,
            transitionRgba: spec.transitionRgba,
            transitionPointRgba: spec.transitionPointRgba,
            transitionPointRadiusPx: spec.transitionPointRadiusPx,
            topHighlightPx: spec.topHighlightPx,
            cornerRadiusPx: spec.cornerRadiusPx,
        });
        const items = scene.items;
        glBlockTextQuads = mainGlyphSurface?.build(scene.labels) ?? [];
        if (items.length === 0 && scene.fills.length === 0) return;
        const needed =
            (items.length + scene.fills.length + scene.highlights.length + scene.handles.length) *
            CLIP_INSTANCE_FLOATS;
        if (glBlockInstances.length < needed) glBlockInstances = new Float32Array(needed);
        // 先填充、再边框：音符块的底必须是圆角柔色，边框最后压在上面。
        let writeIndex = 0;
        for (const fill of scene.fills) {
            writeBoxFillInstance(glBlockInstances, writeIndex, fill);
            writeIndex += 1;
        }
        for (const highlight of scene.highlights) {
            writeBoxFillInstance(glBlockInstances, writeIndex, highlight);
            writeIndex += 1;
        }
        for (const item of items) {
            writeFlatInstance(glBlockInstances, writeIndex, item);
            writeIndex += 1;
        }
        for (const handle of scene.handles) {
            writeBoxFillInstance(glBlockInstances, writeIndex, handle);
            writeIndex += 1;
        }
        glBlockUploadedCount = writeIndex;
        glSelectionProgram.render(glBlockInstances, glBlockUploadedCount, target, 0, 0);
        /*
         * 过渡曲线与常规曲线共用 polyline program：一次上传、一次 draw call，
         * 且与块在同一帧里投影。端点点已在上面作为圆角实例画出。
         */
        if (glCurveProgram !== null) {
            const color = spec.transitionRgba;
            if (color !== undefined) {
                for (const points of scene.transitions) {
                    if (points.length < 2) continue;
                    const vertices = buildPolylineVertices({
                        points,
                        lineWidth: 1.5,
                        miterLimit: 10,
                    });
                    if (vertices.length === 0) continue;
                    glCurveProgram.draw({
                        vertices,
                        vertexCount: vertices.length / 4,
                        target,
                        viewOriginX: 0,
                        viewOriginY: 0,
                        halfWidthPx: 0.75,
                        color,
                        aaWidthPx: 1 / readDevicePixelRatio(),
                        dash: null,
                    });
                }
            }
        }
        if (mainGlyphSurface !== null && glBlockTextQuads.length > 0) {
            mainGlyphSurface.render(glBlockTextQuads, target, 0, 0, glHandle.gl);
        }
    }

    /**
     * 绘制曲线图层（阶段 3）。
     *
     * 流程：逐层投影采样值 → **按设备像素列抽稀** → 构建折线顶点 → 一次 upload + draw call。
     *
     * 【为什么每帧重建】滚动/缩放会改变**每个点**的视口 x，因此曲线层没有像网格层
     * 那样的"零重建"路径——这是它与静态图层的本质区别。
     *
     * 【为什么必须抽稀（实测依据）】取数侧 `stride = 1`（200 点/秒）不可改——编辑路径
     * 依赖全分辨率（`selectionEditData` 的零 IPC 快路径要求 `stride === 1`）。于是最小
     * 缩放（4 px/s，视口覆盖 466 秒）下视口内有 ~93,200 个采样点，却只有 3,728 个设备
     * 像素列，**每列 25 个点渲染在同一个像素上**。这些点全额进入几何构建：
     *
     * | | 点数 | 顶点数 | 每帧成本 |
     * |---|---|---|---|
     * | 抽稀前 | 213,595 | 1,922,315（30 MB） | 32 ms |
     * | 抽稀后 | ~22,000 | ~200,000（3 MB） | ~3 ms |
     *
     * 抽稀按列保留 y 的 min/max，因此**不丢包络**（曲线折返的极值仍在）；弧长取自
     * 原始序列，虚线相位不会漂移。详见 `polylineDecimation` 的精度契约。
     *
     * 特殊说明 1：绘制顺序即数组顺序（后画的在上），因此**面板必须按期望的层序**
     * 提供图层：参考线/检测/副参数在下，原始/编辑曲线在中，选区高亮/剪贴板在上。
     * 这与 Canvas2D 路径的调用顺序一一对应。
     *
     * 特殊说明 2：`u_viewOrigin` 传 (0, 0)——投影函数已用 `axis.secToViewportPx`
     * 减去了 scrollLeft，所以几何本身就是**视口坐标**，与网格/键盘层同一约定。
     *
     * 特殊说明 3：抗锯齿宽度取 `1/dpr`（1 个设备像素），与 Canvas2D 的边缘过渡
     * 尺度一致；`u_halfWidth` 取线宽的一半（**不含**几何的 AA 余量）。
     */
    function drawGlCurves(): void {
        if (glCurveProgram === null || glHandle === null) return;
        const layers = data().paramEditorFrame?.curves ?? data().curves;
        if (layers === null || layers === undefined || layers.length === 0) return;

        const target = glHandle.resize(viewportWidthPx, viewportHeightPx, readDevicePixelRatio());
        const dpr = readDevicePixelRatio();
        const axis = currentAxis();

        for (const layer of layers) {
            // 每条图层用自己的投影（副参数值域与主参数不同，见 spec 说明）。
            const valueToY = layer.valueToY;
            // 三种投影的时间基准不同（见 `PianoRollCurveLayer.projection` 说明）：
            // Clip 源音高参考线按工程帧 `startFrame + i`，剪贴板预览锚定选区起点，
            // 其余按 `startFrame + i × stride`。混用会造成平移。
            //
            // 虚线相位（`dashPhasePx`）：只有 `"curve"` 投影（原始参数线是唯一
            // 的虚线用户）由投影给出锚在**数据**上的相位 —— 相位 = 首个可见点
            // 相对曲线起点的内容坐标距离，滚动时不变，虚线跟着内容走而不是在
            // 屏幕上原地重排（"蠕动"）。Clip / 剪贴板投影的子路径起点本身就是
            // 数据锚定的（startFrame / selStartSec），无需补偿。
            let points: CurvePoint[];
            let dashPhasePx = 0;
            if (layer.projection === "clip") {
                points = projectClipPitchPoints({
                    values: layer.values,
                    startFrame: layer.startFrame,
                    frameCount: layer.frameCount ?? Number.POSITIVE_INFINITY,
                    sampleStartIndex: layer.curveSampleStartIndex ?? 0,
                    framePeriodMs: layer.framePeriodMs,
                    axis,
                    valueToY,
                });
            } else if (layer.projection === "clipboard") {
                points = projectClipboardPreviewPoints({
                    values: layer.values,
                    param: layer.param,
                    framePeriodMs: layer.framePeriodMs,
                    selStartSec: layer.clipboardStartSec ?? 0,
                    selEndSec: layer.clipboardEndSec ?? 0,
                    axis,
                    valueToY,
                });
            } else {
                const projected = projectCurvePoints({
                    values: layer.values,
                    param: layer.param,
                    startFrame: layer.startFrame,
                    stride: layer.stride,
                    framePeriodMs: layer.framePeriodMs,
                    axis,
                    valueToY,
                    // 只有虚线图层消费相位；实线图层跳过"曲线起点 → 首个可见点"
                    // 的前缀扫描（最小缩放下可达数万点/层/帧）。
                    needsDashPhase: layer.dash != null,
                });
                points = projected.points;
                dashPhasePx = projected.dashPhasePx;
            }
            if (points.length < 2) continue;

            // 按设备像素列抽稀（见上方"为什么必须抽稀"）。
            const reduced = decimatePolylinePoints({ points, dpr, viewportWidthPx });
            if (reduced.points.length < 2) continue;

            const vertices = buildPolylineVertices({
                points: reduced.points,
                lineWidth: layer.lineWidthPx,
                // 与 Canvas2D 的默认 lineJoin="miter" + 默认 miterLimit=10 一致
                // （本工程从未设置过 lineJoin，见 Phase 3 计划的 R2）。
                miterLimit: 10,
                // 抽稀后必须用**原始**弧长推进虚线相位，否则图案会随缩放漂移。
                alongOverride: reduced.along ?? undefined,
            });
            if (vertices.length === 0) continue;

            glCurveProgram.draw({
                vertices,
                vertexCount: vertices.length / 4,
                target,
                viewOriginX: 0,
                viewOriginY: 0,
                halfWidthPx: layer.lineWidthPx / 2,
                color: layer.rgba,
                aaWidthPx: 1 / dpr,
                dash: layer.dash ?? null,
                dashPhasePx,
                clipRect: layer.clipRect ?? null,
            });
        }
    }

    /**
     * 重建动态叠加层的几何（选区块 + 播放头）。
     *
     * 流程：选区块（半透明填充 + 边框）→ 播放头竖线（单实例）→ 写入实例缓冲。
     *
     * 【为什么播放头是"一个实例"就够】播放帧只改播放头的 x：实例缓冲的其余部分
     * （选区块）不变。因此这里按"每帧重建、但只有 2~3 个实例"来做——重建成本可以
     * 忽略，而**画布清屏范围**从"整张曲线画布"降到"一块空画布"，这才是收益所在。
     *
     * 【为什么选区也放这一层】选区块是时间区间，滚动/缩放会改变它的像素位置，
     * 但它与曲线层的内容变化时机**不同**（拖动选区时曲线不变）。放在叠加层后，
     * 拖动选区只重绘叠加层，曲线层保持缓存。
     *
     * 特殊说明：坐标是**绘制坐标**（视口坐标），因此 `u_viewOrigin` 传 (0, 0)——
     * 与网格/键盘层同一约定；`axis.secToViewportPx` 内部已减去 scrollLeft。
     */
    function rebuildOverlayGeometry(): void {
        const overlay = data().overlay;
        const axis = currentAxis();
        const h = viewportHeightPx;
        const items: FlatInstance[] = [];

        // 【为什么这里只有播放头，没有选区块】选区块属于**曲线之下**的图层：
        // Canvas2D 路径先画选区、再画各条曲线。而本叠加层位于曲线**之上**，
        // 若把选区放这里，它的半透明填充与边框会盖住曲线——与迁移前的观感相反。
        // 阶段 2 曾把两者一起搬进来，阶段 3 修正为：选区块回主画布（`render.ts` 的
        // `selection` 段），叠加层只保留播放头（它在 Canvas2D 里本就是最上层）。

        if (overlay?.playheadSec !== null && overlay?.playheadSec !== undefined) {
            // 与 render.ts:1148-1154 同一对齐：线宽取整物理像素，奇数宽度补半个设备像素。
            const phWidthPx = wholeDevicePxLength(1, axis.dpr);
            // 左缘取自与标尺 DOM 线**同一个函数**（`playheadLineLeftPx`）：两条线
            // 因此逐设备像素一致，而不是"各自实现、靠巧合对齐"。
            const phx = playheadLineLeftPx(axis, overlay.playheadSec, phWidthPx);
            items.push({
                x: phx,
                y: 0,
                w: phWidthPx,
                h,
                rgba: overlay.playheadRgba ?? [0, 0, 0, 0.2],
            });
        }

        const needed = items.length * CLIP_INSTANCE_FLOATS;
        if (glOverlayInstances.length < needed) glOverlayInstances = new Float32Array(needed);
        for (let index = 0; index < items.length; index += 1) {
            writeFlatInstance(glOverlayInstances, index, items[index]);
        }
        glOverlayUploadedCount = items.length;
    }

    /**
     * 绘制动态叠加层。
     *
     * 特殊说明：视口原点恒为 (0, 0)——几何本就是视口坐标（见
     * `rebuildOverlayGeometry`）。每帧都重建几何：实例数只有 1~3 个，重建成本
     * 远低于"判断是否需要重建"的复杂度；而清屏范围是**空画布**，与曲线层无关。
     */
    function drawGlOverlay(): void {
        if (glOverlayHandle === null || glOverlayProgram === null) return;
        const target = glOverlayHandle.resize(
            viewportWidthPx,
            viewportHeightPx,
            readDevicePixelRatio(),
        );
        glOverlayHandle.clear();
        if (glOverlayUploadedCount === 0) return;
        glOverlayProgram.render(glOverlayInstances, glOverlayUploadedCount, target, 0, 0);
    }

    /**
     * 收集本帧要绘制的文字请求（键盘音名 + 数值轴刻度标签）。
     *
     * 流程：按网格种类分派 → pitch 走键盘音名（仅键高足够时）→ 其余走刻度标签与
     * 刻度线 → 组装为 `TextRequest[]`（视口坐标，中间对齐）。
     *
     * 【为什么键高不足 6px 时不画音名】`render.ts:464` 有 `keyH >= 6` 的门槛：
     * 键太矮时音名会互相重叠成一片。这是既有的可读性保护，必须保留。
     *
     * 【坐标约定】全部是**轴列视口坐标**（x 从轴列左缘 0 起、y 为视口 y），与键盘
     * 几何同一套坐标，因此 GL 侧 `u_viewOrigin` 传 (0, 0)。
     *
     * @param spec 当前网格输入。
     * @returns 文字请求序列；无字形渲染器时为空数组。
     */
    function collectAxisTextRequests(spec: PianoRollGridSpec | null | undefined): TextRequest[] {
        if (spec === null || spec === undefined) return [];
        // 实时视口（竖向中心取自内核真值）：与几何同源，否则文字与线条会错位。
        const view = liveGridView(spec);
        if (view === null) return [];
        const family = spec.fontFamily ?? "sans-serif";
        const requests: TextRequest[] = [];

        if (spec.kind === "pitch") {
            const whiteRgba = spec.whiteKeyLabelRgba;
            const blackRgba = spec.blackKeyLabelRgba;
            const cRgba = spec.cLabelRgba;
            if (whiteRgba === undefined || blackRgba === undefined || cRgba === undefined) {
                return [];
            }
            const range = spec.absMax - spec.absMin;
            if (!Number.isFinite(range) || range <= 0) return [];
            const span = Math.min(Math.max(view.span, 1e-6), range);
            const min = Math.min(Math.max(view.center - span / 2, spec.absMin), spec.absMax - span);
            const startMidi = Math.min(Math.max(Math.floor(min), spec.absMin), spec.absMax);
            const endMidi = Math.min(Math.max(Math.ceil(min + span), spec.absMin), spec.absMax);

            /*
             * 标签规则**只有一份**：`buildKeyboardLabelRequests`（MIDI 卷帘也用它）。
             *
             * 旧实现把"每个键写音名 / 黑键 8px / C 加粗 9px / 键高 < 6px 不画"这套
             * 规则写在这里，MIDI 那边又写了一份"只标 C"—— 两个面板并排时两架钢琴
             * 长得不一样。抽出去之后，改规则只改一处。
             */
            requests.push(
                ...buildKeyboardLabelRequests({
                    lowPitch: startMidi,
                    highPitch: Math.max(startMidi, endMidi - 1),
                    heightPx: viewportHeightPx,
                    valueToY: (pitch: number) => spec.valueToY(pitch, viewportHeightPx),
                    fontFamily: family,
                    colors: {
                        whiteKeyLabel: whiteRgba,
                        blackKeyLabel: blackRgba,
                        cLabel: cRgba,
                    },
                }),
            );
            return requests;
        }

        // 非音高参数：数值轴刻度标签
        const labelRgba = spec.tensionLabelRgba;
        if (labelRgba === undefined || spec.paramName === undefined) return [];
        const marks = buildAxisMarkInstances({
            kind: resolveAxisKind(spec.paramName),
            view,
            heightPx: viewportHeightPx,
            axisWidthPx,
            dpr: readDevicePixelRatio(),
            valueToY: spec.valueToY,
            paramName: spec.paramName,
            axisUnit: spec.axisUnit,
        });
        // 标签锚点的安全区间：值域两端映射到绘图区上下边缘，而 `middle` 基准的文字
        // 有一半在锚点外侧，不夹取就会让最上/最下那条刻度各缺半截（见
        // `axisTickLabelAnchorBounds` 的推导）。只夹**文字位置**，刻度线不动。
        const labelAnchorBounds = axisTickLabelAnchorBounds(
            AXIS_TICK_LABEL_FONT_SIZE_PX,
            viewportHeightPx,
        );
        for (const mark of marks) {
            const anchorY = mark.line.y + mark.line.h / 2 - 0.5;
            // 【先判越界再夹取】夹取只该作用于"锚点本就落在绘图区内、但文字外缘会
            // 出界"的边缘刻度。若锚点在绘图区**之外**（degrees 无条件补的 0 刻度
            // 在视口不含 0 时正是如此：−14..14 的值域、视口 [5,12] 时 0 映射到画布
            // 外），夹取会把一个幻影「0」标签钉在画布底/顶边 —— 而 legacy 的
            // `fillText(0)` 会被画布裁掉、不可见。这里按 legacy 语义直接跳过。
            if (anchorY < 0 || anchorY > viewportHeightPx) continue;
            requests.push({
                text: mark.label,
                fontKey: `${AXIS_TICK_LABEL_FONT_SIZE_PX}px ${family}`,
                // render.ts:555 的标签锚点 x=6
                x: 6,
                y: Math.min(Math.max(anchorY, labelAnchorBounds.minY), labelAnchorBounds.maxY),
                align: "left",
                baseline: "middle",
                rgba: labelRgba,
            });
        }
        return requests;
    }

    /**
     * 重建数值轴刻度线几何（非音高参数）。
     *
     * 特殊说明 1：pitch 参数的轴列是键盘（由 `rebuildKeyboardGeometry` 负责），
     * 此函数只处理数值轴；两者互斥，因此可以共用同一块轴画布与实例缓冲。
     *
     * 特殊说明 2：视口走 `liveGridView`（竖向中心取自内核真值），与签名同源。
     *
     * @param spec 当前网格输入。
     * @returns 刻度线实例数（供调用方决定是否上传）。
     */
    function rebuildAxisMarkGeometry(spec: PianoRollGridSpec | null | undefined): number {
        const view = liveGridView(spec);
        if (
            spec === null ||
            spec === undefined ||
            view === null ||
            spec.kind === "pitch" ||
            spec.paramName === undefined ||
            spec.tensionLineRgba === undefined
        ) {
            // 必须与 `rebuildKeyboardGeometry` 的清空分支对称。
            //
            // 若这里只 `return 0` 而不复位计数，`drawGlKeyboard()` 会看到
            // `glAxisUploadedCount > 0 && glAxisGeometryUploaded === true`，
            // 于是把上一帧的 GPU 缓冲原样 repaint —— 表现为"切到非音高参数后
            // 左侧纵轴仍残留钢琴键盘"。
            glAxisUploadedCount = 0;
            glAxisGeometryUploaded = false;
            return 0;
        }
        const marks = buildAxisMarkInstances({
            kind: resolveAxisKind(spec.paramName),
            view,
            heightPx: viewportHeightPx,
            axisWidthPx,
            dpr: readDevicePixelRatio(),
            valueToY: spec.valueToY,
            paramName: spec.paramName,
            axisUnit: spec.axisUnit,
        });
        // `lineOnly` 的项只画标签、没有配对的分隔线（见 axisMarkInstances 的说明）
        const lines = marks.filter((m) => !m.lineOnly);
        const needed = lines.length * CLIP_INSTANCE_FLOATS;
        if (glAxisInstances.length < needed) glAxisInstances = new Float32Array(needed);
        for (let index = 0; index < lines.length; index += 1) {
            const line = lines[index].line;
            writeFlatInstance(glAxisInstances, index, {
                x: line.x,
                y: line.y,
                w: line.w,
                h: line.h,
                rgba: spec.tensionLineRgba,
            });
        }
        glAxisUploadedCount = lines.length;
        glAxisGeometryUploaded = false;
        return lines.length;
    }

    /**
     * 绘制键盘轴 GL 层。
     *
     * 流程：尺寸同步 → 清屏 → 先画几何（键体 / 刻度线，`sdfBox` program）→
     * 再画文字（字形 program，覆盖在几何之上）。
     *
     * 【已知的亚像素差异】文字位置与 Canvas2D 相差至多 **0.5 个设备像素**（纵向）。
     * 原因是图集槽位是整数像素对齐的：字形在槽内按整数设备像素光栅化，而
     * `middle` 基准给出的槽位顶部可能是分数设备像素，采样时无法落在半像素上。
     * 实测 9px / bold 9px（白键与 C 音名）**完全一致**，8px（黑键音名）与 10px
     * （刻度标签）各差 0.5 设备像素，肉眼不可见。这是图集方案的固有量化误差，
     * 不通过"按字号查表偏移"去修——那会把像素级的栅格巧合固化成规则。
     *
     * 特殊说明 1：视口原点恒为 (0, 0)——键盘与刻度的几何、文字都是轴列视口坐标
     * （`valueToY` 直接给出视口 y，x 从轴列左缘起算），与网格层同一约定。
     *
     * 特殊说明 2：两个 program 交替使用时必须各自重新设置绘制状态（混合 / VAO），
     * 因为 program 的 `render` 内部会绑定自己的 VAO。此处按"几何 → 文字"固定顺序，
     * 不交错，避免状态互相污染。
     */
    function drawGlKeyboard(): void {
        if (glAxisHandle === null) return;
        // 画布比绘图区高 `AXIS_TICK_LABEL_DESCENT_PX`：最下方刻度标签是
        // `middle` 基准、锚在绘图区下边缘上，需要这点高度才画得完整
        //（见该常量的说明）。刻度/键体的投影仍按 `viewportHeightPx` 计算，
        // 因此它们的屏幕位置逐像素不变。
        const target = glAxisHandle.resize(
            axisWidthPx,
            viewportHeightPx + AXIS_TICK_LABEL_DESCENT_PX,
            readDevicePixelRatio(),
        );
        glAxisHandle.clear();

        // ① 几何层（键体 / 刻度线）
        if (glAxisProgram !== null && glAxisUploadedCount > 0) {
            if (glAxisGeometryUploaded) {
                glAxisProgram.repaint(target, 0, 0);
            } else {
                glAxisProgram.render(glAxisInstances, glAxisUploadedCount, target, 0, 0);
                glAxisGeometryUploaded = true;
            }
        }

        // ② 文字层
        if (axisGlyphSurface !== null && glTextQuads.length > 0) {
            axisGlyphSurface.render(glTextQuads, target, 0, 0, glAxisHandle.gl);
        }
    }

    // ── 初始位置：采纳镜像的当前值 ───────────────────────────────────
    //
    // 【为什么必须采纳】创建宿主的是 effect，而「值域 → 竖向滚动条」与「时间轴同步」
    // 两个 layout effect 都排在它**之前**执行——它们已经往原生 scroller 写过目标
    // 位置，但那时的宿主还不存在（`hostRef.current` 仍为 null，`applyHorizontalScrollPosition`
    // 等入口退回直接写原生 scroller 那一支）。
    // 若内核仍从 0 起步，它的首帧镜像回写会把这些位置**覆盖掉**，表现为
    // 「钢琴键盘整体偏移一个八度（竖向回顶端）/ 横向跳回工程起点」——两者都曾在
    // 浏览器像素比对中实际出现。
    //
    // 因此这里把容器当前的两轴原生位置都收进内核。此刻值的来源有三，都应当采纳：
    // 上述 layout effect 写入的目标值、浏览器恢复的历史滚动位置、以及重挂载前内核
    // 自己镜像回写的值。
    {
        const nativeLeft = container.scrollLeft;
        if (Number.isFinite(nativeLeft) && nativeLeft > 0) {
            scroll.setScrollLeft(nativeLeft);
        }
        const nativeTop = container.scrollTop;
        if (Number.isFinite(nativeTop) && nativeTop > 0) {
            scroll.setScrollTop(nativeTop);
        }
    }

    // ── 帧循环 ──────────────────────────────────────────────────────
    /** thumb 几何去重 key（只有极少数组合需要写 DOM）。 */
    let lastHThumbKey = "";
    let lastVThumbKey = "";
    /** 上一次写入标尺内容层的平移量（NaN = 从未写入）。 */
    let lastRulerTranslateX = Number.NaN;
    /**
     * 播放头元素（标尺竖线 + 倒三角）的写入器。
     *
     * 【为什么不是两个 `lastX` 变量】去重键必须是「元素身份 + 位置」：只用位置会漏掉
     * "元素在播放头静止时被重建"，新元素停在静态位置（左缘）不动 —— 即用户报告的
     * "倒三角停在工程起始处"。详见 `createPlayheadElementWriter`。
     */
    const playheadWriter = createPlayheadElementWriter();
    /** 上一次量化提交给 React 的水平滚动位置（NaN = 从未提交）。 */
    let lastCommittedScrollLeft = Number.NaN;
    /** 上一次逐帧上报给面板的竖向位置（NaN = 从未上报）。 */
    let lastFrameScrollTop = Number.NaN;

    /**
     * 通知面板：水平位置由**用户手势**改变（绘制坐标）。
     *
     * 特殊说明：只在拖 thumb / 点轨道翻页这类宿主亲自解析的手势后调用，绝不在
     * 镜像回写或面板命令式写入后调用——详见 `onUserScrollLeft` 的说明。
     */
    function notifyUserScrollLeft(): void {
        onUserScrollLeft?.(scroll.get().scrollLeft - horizontalOffsetPx());
    }

    /**
     * 用户手势的视口提交：上报来源 + **同任务**绘制。
     *
     * 【为什么手势必须同任务绘制】面板的权威写入点（缩放落地、共享视口应用、值域
     * 平移/缩放）以及原生滚动事件路径都已改为同步提交（见 `paintNow`）。宿主自己解析
     * 的手势（拖 thumb、点轨道翻页）若仍走 `invalidate()` 的 rAF 合并，就只剩它在
     * 下一帧才动：同一屏里"内容 / 曲线 / 播放头"比指针慢一帧，而其他路径已经不慢。
     * 统一成本方法后，所有用户手势都是"写内核 → 同任务提交"。
     *
     * 特殊说明：程序化写入（面板的数据驱动 re-clamp、镜像回写、共享视口应用）不走
     * 这里——那些路径的绘制仍由 rAF 合并，避免把连续的数据更新变成逐次绘制。
     *
     * @param axis 手势作用的轴（"x" 还会上报共享视口的用户来源）。
     */
    function commitUserGesture(axis: "x" | "y"): void {
        if (axis === "x") notifyUserScrollLeft();
        loop.flush();
    }

    /**
     * 计算两条滚动条的几何（**绘制与命中的唯一几何来源**）。
     *
     * 【为什么必须是唯一来源】宿主有三处需要几何：每帧写 thumb 样式、thumb 拖拽的
     * 位移换算、轨道点击的翻页判定。若各自算一遍，口径（内容尺寸是否含偏移、位置用
     * 原生还是绘制坐标）迟早分叉，表现就是「画出来的 thumb 和能拖的范围不一致」。
     *
     * 口径（与旧实现的原生滚动条逐值对齐，见 `scrollbarSpec` 的入参说明）：
     * - 内容尺寸 = 滚动上限 + 视口尺寸（水平即原生 `scrollWidth` = 内容宽 + 视口宽）；
     * - 位置、上限都用**原生坐标**。`computeScrollbar` 的 thumb 起点是
     *   `位置 / 上限`，两者必须同域；上限是原生域（内容宽，不含偏移），位置若减去
     *   偏移就会让 thumb 在同步模式下永远走不到轨道末端（拖拽本身用的是增量，两域
     *   相减抵消，因此只有起点会错——正是"能拖到但画不对"这类难查的不一致）。
     *
     * @returns 两条轴的几何；不可滚动时 `scrollable` 为 false。
     */
    function scrollbarGeometries(): PianoRollScrollbarGeometries {
        const view = scroll.get();
        // 竖向值域：thumb 长度按「可见 span / 值域全长」的比例伸缩（原生滚动条
        // 同构），缩放到最小（span 覆盖全长）时几何报告不可滚动 → 宿主隐藏
        // thumb。滚动手感（scrollTop ↔ center 映射、滚轮步进）不受影响。
        const domain = data().valueDomain;
        return resolvePianoRollScrollbarGeometries({
            viewportWidthPx,
            viewportHeightPx,
            scrollLeftPx: view.scrollLeft,
            scrollTopPx: view.scrollTop,
            maxScrollLeftPx: scroll.maxScrollLeft(),
            maxScrollTopPx: scroll.maxScrollTop(),
            verticalValueDomain: domain,
        });
    }

    /**
     * 更新两条滚动条 thumb 的几何（值变化才写 DOM）。
     *
     * @param view 当前视口真值（仅用于去重判定，几何经 `scrollbarGeometries` 统一计算）。
     */
    function updateScrollbars(view: TimelineViewportState): void {
        void view;
        const geometries = scrollbarGeometries();

        const horizontal = geometries.horizontal;
        const horizontalKey = `${horizontal.scrollable ? 1 : 0}|${Math.round(
            horizontal.thumbLengthPx,
        )}|${Math.round(horizontal.thumbStartPx)}`;
        if (horizontalKey !== lastHThumbKey) {
            lastHThumbKey = horizontalKey;
            hScrollbarThumb.style.width = `${Math.max(0, horizontal.thumbLengthPx)}px`;
            hScrollbarThumb.style.transform = `translateX(${Math.max(
                0,
                horizontal.thumbStartPx,
            )}px)`;
            hScrollbarThumb.style.display = horizontal.scrollable ? "block" : "none";
            // 轨道交互随可滚动性启停：不可滚动时透明的轨道仍会拦截下方指针
            // 事件（与时间轴同一问题与修法，见 timelineKernelHost 的说明）。
            if (hScrollbarTrack) {
                hScrollbarTrack.style.pointerEvents = horizontal.scrollable ? "auto" : "none";
            }
        }

        const vertical = geometries.vertical;
        const verticalKey = `${vertical.scrollable ? 1 : 0}|${Math.round(
            vertical.thumbLengthPx,
        )}|${Math.round(vertical.thumbStartPx)}`;
        if (verticalKey !== lastVThumbKey) {
            lastVThumbKey = verticalKey;
            vScrollbarThumb.style.height = `${Math.max(0, vertical.thumbLengthPx)}px`;
            vScrollbarThumb.style.transform = `translateY(${Math.max(0, vertical.thumbStartPx)}px)`;
            vScrollbarThumb.style.display = vertical.scrollable ? "block" : "none";
            // 同水平条：不可滚动时轨道放行指针事件。
            if (vScrollbarTrack) {
                vScrollbarTrack.style.pointerEvents = vertical.scrollable ? "auto" : "none";
            }
        }
    }

    /**
     * 把视口写到需要跟随的 DOM（标尺内容层 / 背景网格）。
     *
     * 【为什么必须传绘制坐标，而不是内核视口值】
     * `view.scrollLeft` 是**原生坐标**；而标尺刻度、网格线、画布、波形全都按
     * **绘制坐标**（原生 − 同步偏移）布局。同一帧里 `currentAxis()`（投影）、
     * `onFrame`（面板绘制）与量化提交三处都做了这个减法，本函数曾是**唯一**漏掉的
     * 一处——于是标尺按绘制坐标平移、网格却按原生坐标绘制，两者整整差一个偏移量，
     * 只在开启「同步时间轴视图」（偏移非零）时可见。
     *
     * 实测（偏移 200、原生 0）：标尺内容坐标 0 落在屏幕 x **256**（与时间轴内容
     * 坐标 0 重合），网格内容坐标 0 落在屏幕 x **56**。用户报告为"标尺和底下网格线
     * 对不齐"。
     *
     * 特殊说明：面板 `applyScrollLayers` 写的是**同两个图层**（宿主模式下它经
     * `onFrame` 提交）。两者口径必须一致，否则"最后一次写入者获胜"——标尺由本函数
     * （去重后不再写）与面板各写一次，网格由 `BackgroundGrid` 按自身 key 去重、
     * 每次都采纳最后一次调用，口径不同就会出现"一个对一个错"。
     *
     * @param view 当前视口真值（原生坐标）。
     */
    /**
     * 把捕获带写进容器：**逐段**一个 div，池化复用。
     *
     * 【为什么要池化而不是每帧重建】这条路径在**每一帧提交**里都会跑（录制推进时带子
     * 必须跟着走）。每帧 `innerHTML = ""` + 重建会让 DOM 抖动、也让浏览器反复分配。
     * 池子只在段数变化时增删，稳定时只写 transform / width。
     *
     * 【为什么只写 transform】宽度与位移分开写（transform + width）与播放头线同一约定：
     * 位移走合成层，不触发重排。
     */
    function syncCaptureBands(
        container: HTMLElement,
        bands: readonly { readonly startSec: number; readonly endSec: number }[] | null,
        view: TimelineViewportState,
        drawingScrollLeft: number,
    ): void {
        const rects =
            bands === null || viewportWidthPx <= 0
                ? []
                : bands
                      .map((band) =>
                          captureBandGeometry({
                              startSec: band.startSec,
                              endSec: band.endSec,
                              pxPerSec: view.pxPerSec,
                              scrollLeftPx: drawingScrollLeft,
                              viewportWidthPx,
                              dpr: readDevicePixelRatio(),
                          }),
                      )
                      .filter((rect) => rect.visible);
        const children = container.children;
        while (children.length < rects.length) {
            const band = document.createElement("div");
            band.setAttribute("data-capture-band", "");
            band.style.cssText =
                "position:absolute;left:0;bottom:0;height:4px;background:var(--qt-danger-border);opacity:0.55;pointer-events:none;will-change:transform;";
            container.appendChild(band);
        }
        while (children.length > rects.length) {
            children[children.length - 1].remove();
        }
        for (let index = 0; index < rects.length; index += 1) {
            const element = children[index] as HTMLElement;
            const rect = rects[index];
            const transform = "translateX(" + rect.left + "px)";
            if (element.style.transform !== transform) element.style.transform = transform;
            const width = rect.width + "px";
            if (element.style.width !== width) element.style.width = width;
        }
    }

    function syncDom(view: TimelineViewportState): void {
        // 绘制坐标：与 currentAxis / onFrame / 量化提交同一口径（见上方说明）。
        const drawingScrollLeft = view.scrollLeft - horizontalOffsetPx();
        const ruler = sync?.rulerContent?.() ?? null;
        // 平移量吸附到设备像素（见 `rulerLayerTranslatePx`）：本内核的帧循环用的是
        // **未吸附**的 `scroll.get()`，若不在这里吸附，层原点的小数部分会让标尺里每
        // 一条 1 物理像素的竖线被抗锯齿 —— 系统缩放率 > 1 时粗细不一。
        const rulerTranslate = rulerLayerTranslatePx(drawingScrollLeft, readDevicePixelRatio());
        if (ruler != null && shouldWrite(rulerTranslate, lastRulerTranslateX)) {
            lastRulerTranslateX = rulerTranslate;
            ruler.style.transform = `translateX(${-rulerTranslate}px)`;
        }

        // 标尺播放头线：与 GL 播放头**同源同帧**（见 `rulerPlayheadLine` 的说明）。
        //
        // 吸附方式刻意与 GL 一致：先在**视口坐标**吸附，再换算回内容坐标。标尺线
        // 所在的层会被平移 `-drawingScrollLeft`（可能是小数），若改在内容坐标吸附，
        // 落点会与 GL 差最多一个设备像素；先吸附再回算则两条线逐设备像素重合。
        // 捕获带：与标尺/播放头**同源同帧**（见 `captureBand` 的说明）。
        //
        // 【为什么放在 syncDom 里】这个函数在**每一帧提交**都会跑（包括"只画叠加层"
        // 的播放帧），所以录制推进时带子也会跟着走，不需要额外的失效入口。
        const captureBands = sync?.captureBands?.() ?? null;
        if (captureBands !== null) {
            syncCaptureBands(
                captureBands,
                data().overlay?.captureBands ?? null,
                view,
                drawingScrollLeft,
            );
        }

        const playheadSec = data().overlay?.playheadSec;
        // 元素**现读**（见 `PianoRollKernelDomSync` 的说明）：标尺可能晚于宿主挂载。
        const rulerPlayheadLine = sync?.rulerPlayheadLine?.() ?? null;
        const rulerPlayheadHead = sync?.rulerPlayheadHead?.() ?? null;
        // 竖线与倒三角**任一存在**都要写：三角的写入绝不能挂在竖线的分支里
        // （竖线被去重跳过 / 元素缺失时，三角会一起失联）。
        if (
            (rulerPlayheadLine != null || rulerPlayheadHead != null) &&
            playheadSec != null &&
            Number.isFinite(playheadSec)
        ) {
            // 左缘取与 GL 主体播放头**同一个函数**（`playheadLineLeftPx`），且同为
            // **视口坐标** —— 标尺线现在位于内容平移层之外（见 `TimeRuler` 的说明），
            // 因此不再需要加回层平移，也不再受小数平移的抗锯齿影响。
            //
            // 轴由**本帧传入的 `view`** 构造，而不是再调一次 `currentAxis()`：后者会
            // 重新读一次 `scroll.get()`，多一次快照就多一个"与 GL 不同帧"的机会。
            const axis = createTimelineAxis({
                pxPerSec: view.pxPerSec,
                scrollLeftPx: drawingScrollLeft,
                viewportWidthPx,
                dpr: readDevicePixelRatio(),
            });
            const viewportX = playheadLineLeftPx(axis, playheadSec);
            // 各占一个槽位：一个元素被去重跳过不会牵连另一个。
            playheadWriter.writeLeft("rulerLine", rulerPlayheadLine, viewportX);
            playheadWriter.writeLeft("rulerHead", rulerPlayheadHead, viewportX);
        }
        // 网格层自带重绘节流（`BackgroundGrid` 内部判定），这里只需转交绘制坐标。
        const gridLayer = sync?.gridLayer?.() ?? null;
        if (gridLayer != null) {
            invokeGridRedrawHandler(gridLayer, drawingScrollLeft);
        }
    }

    /**
     * 构造当前投影（内容坐标 → 视口坐标的唯一来源）。
     *
     * 特殊说明：`scrollLeftPx` 必须是**绘制坐标**（原生值减去同步偏移）——投影的
     * 消费者（标尺 / 网格 / 画布 / 波形）画的都是绘制区。用原生值会让同步模式下
     * 整个参数编辑器内容偏一个偏移量，与时间轴网格错位（曾实际发生）。
     *
     * @returns 冻结的 axis。
     */
    function currentAxis(): TimelineAxis {
        const view = scroll.get();
        return createTimelineAxis({
            pxPerSec: view.pxPerSec,
            scrollLeftPx: view.scrollLeft - horizontalOffsetPx(),
            scrollTopPx: view.scrollTop,
            viewportWidthPx,
            dpr: readDevicePixelRatio(),
        });
    }

    /**
     * 帧提交：面板绘制 → GL 场景层 → 滚动条几何 → DOM 同步 → 量化提交。
     *
     * 特殊说明 1（GL 与 Canvas2D 的画序无关观感）：两个层是**兄弟画布**，靠 DOM
     * 层级叠放（GL 在下、Canvas2D 在上），因此先画谁不影响最终像素。
     *
     * 特殊说明 2（**为什么面板绘制必须排在曲线 GL 之前**）：曲线层的数据是面板在
     * `onFrame` → `applyScrollLayers` → `drawRef.current()` 里**就地写入**
     * `data().curves` 的（见 `buildCurveLayers`）。若先执行 `drawGlCurves()`，
     * 它读到的永远是**上一帧**的图层列表——首帧更是空数组，于是「刚打开时曲线
     * 完全不显示，直到发生一次滚动才出现」。这个顺序是有数据依赖的，不能调换。
     */
    function draw(): void {
        /*
         * 【阶段标签：`pianoroll.render`】整帧提交（面板 Canvas2D + 曲线 GL）此前
         * **完全没有埋点**。于是"主线程卡住了"只能被归因到它前面那个已经结束的
         * 阶段（2026-12-05 07:03 的 114 秒记录就报在 `midi.preview.rebuild` 上，
         * 而那次重建实测只有几毫秒）。
         *
         * 信标的顶层进入/退出都是无条件推送的，因此这一层标签的代价是每帧两条
         * 极小消息；它换来的是"下一份转储会直接说出是不是绘制卡住"。
         */
        withStage("pianoroll.render", drawInner);
    }

    function drawInner(): void {
        if (disposed) return;
        const view = scroll.get();

        // 竖向逐帧上报（见 `onScrollTopFrame` 说明）：面板据此**正向**刷新值域
        // 视口 ref，从而不再依赖原生 `scroll` 事件的反向回写（那是镜像回声的来源）。
        //
        // 【必须在 onFrame 之前】面板的绘制（曲线投影 / 命中测试 / `valueToY`）读的
        // 就是这些 ref。放在 `onFrame` 之后会让画面慢一帧，竖向拖动时表现为
        // 「内容追着指针走但永远差一点」——与我们要修的手感问题同源。
        // 与横向同一约定：只做赋值，不进 React。
        if (onScrollTopFrame !== undefined && view.scrollTop !== lastFrameScrollTop) {
            lastFrameScrollTop = view.scrollTop;
            onScrollTopFrame(view.scrollTop);
        }

        // 面板帧提交：写 DOM / Canvas2D，并**填充本帧的曲线图层描述符**。
        // 必须在曲线 GL 之前（见上方特殊说明 2）。
        //
        // 【即使本帧只画叠加层也要跑】`onFrame` 负责刷新本帧的图层描述符与
        // DOM/Canvas2D 侧内容；叠加层要用到 `data().overlay`，跳过它会让播放头
        // 读到上一帧的描述符。它本身不做曲线几何重建（那是 `drawGlCurves` 的事）。
        withStage("pianoroll.render.panel", () => onFrame?.(currentAxis()));

        // 【本帧只需叠加层？】`invalidatePlayhead()` 置位、`draw()` 读取后立即复位。
        // 播放头前进不改变曲线几何（几何是视口坐标，视口没动），因此这些图层可以
        // 整层跳过 —— GL 画布保留上一帧内容，与 timeline host 的 `invalidatePlayhead`
        // 同一机制。见接口处 `invalidatePlayhead` 的说明。
        //
        // 【完整失效必须赢过播放头的置位】播放期间共享视觉时钟每帧调用
        // `invalidatePlayhead()`，且它先于本循环的帧回调执行（时钟在 tick 末尾
        // 重新注册，见 `fullFramePending` 的注释）。单布尔的 `playheadOnlyFrame`
        // 后写者胜 —— 没有 `fullFramePending` 闩锁，帧间到达的完整失效会被时钟
        // 置位覆盖并随本帧消费，GL 各层在播放停止前一直显示旧内容。
        const playheadOnly = playheadOnlyFrame && !fullFramePending;
        playheadOnlyFrame = false;
        fullFramePending = false;

        // GL 几何重建：只在内容签名变化时做（滚动 / 播放不触发重建）。
        if (!playheadOnly && glProgram !== null) {
            const spec = data().grid;
            const signature = gridSignature(spec);
            if (signature !== lastGridSignature) {
                lastGridSignature = signature;
                rebuildGlGeometry(spec);
            }
            withStage("pianoroll.render.gl", () => drawGlScene());
        }

        // 键盘 / 数值轴 GL 层：与网格共用同一份 spec，但几何与画布独立。
        if (!playheadOnly && glAxisProgram !== null) {
            // dpr 变化（浏览器缩放 / 换显示器）必须整体重建字形图集：字形位图与
            // 物理像素一一对应，旧图集在新 dpr 下会被采样成模糊字形。图集换了，
            // 文字四边形的度量也随之改变，故作废键盘签名强制重走重建分支。
            const currentDpr = readDevicePixelRatio();
            if (currentDpr !== glyphAtlasDpr) {
                glyphAtlasDpr = currentDpr;
                mainGlyphSurface?.dispose();
                mainGlyphSurface = glHandle !== null ? createSurfaceFor(glHandle.gl) : null;
                axisGlyphSurface?.dispose();
                axisGlyphSurface = glAxisHandle !== null ? createSurfaceFor(glAxisHandle.gl) : null;
                glTextQuads = [];
                glBlockTextQuads = [];
                lastKeyboardSignature = "";
            }
            const spec = data().grid;
            const signature = keyboardSignature(spec);
            if (signature !== lastKeyboardSignature) {
                lastKeyboardSignature = signature;
                // pitch 走键盘几何，其余走数值轴刻度线；两者互斥。
                if (spec !== null && spec !== undefined && spec.kind === "pitch") {
                    rebuildKeyboardGeometry(spec);
                } else {
                    rebuildAxisMarkGeometry(spec);
                }
                // 文字只随几何一起重建（位置由几何决定，几何没变则文字也没变）。
                glTextQuads = axisGlyphSurface?.build(collectAxisTextRequests(spec)) ?? [];
            }
            drawGlKeyboard();
        }

        // 选区块层（**必须在曲线之前**）：它是曲线之下的半透明底色。见
        // `drawGlSelectionBand` 与 `PianoRollSelectionBandSpec` 的层序说明。
        if (!playheadOnly && glSelectionProgram !== null) {
            drawGlSelectionBand();
        }

        // 曲线层（阶段 3）：在网格之上、播放头之下。
        //
        // 【什么时候才重建几何】曲线的几何是**视口坐标**（`drawGlCurves` 里
        // `u_viewOrigin` 传 (0,0)），所以滚动 / 缩放确实会改变它 —— 但那两件事都会
        // 走 `invalidateFull()`（滚动订阅 / 尺寸 / dpr / 面板的 `invalidate()`）。
        // 播放头前进**不**改变视口，因此 `invalidatePlayhead()` 的那些帧整层跳过，
        // 画布保留上一帧的曲线内容。原实现无条件重建，等于每播放帧白做约 20 万
        // 顶点的投影 + 抽稀 + 顶点构建（约 3 MB 分配）。
        if (!playheadOnly && (glCurveProgram !== null || data().paramBlocks != null)) {
            // 块与曲线共用同一帧提交：块先画（作为曲线的底色），曲线最后压上。
            ensureBlockViewport();
            // 正确层序：块是曲线下的实心底色，曲线最后覆盖上缘。
            drawGlParamBlocks();
            withStage("pianoroll.render.gl", () => drawGlCurves());
        }

        // 动态叠加层（选区块 + 播放头）：每帧重建 + 绘制，但它清的是**空画布**，
        // 与曲线层无关——这正是播放帧不再重绘曲线的关键。
        if (glOverlayProgram !== null) {
            rebuildOverlayGeometry();
            drawGlOverlay();
        }

        withStage("pianoroll.render.dom", () => {
            updateScrollbars(view);
            syncDom(view);
        });

        // 逐帧回报：把真值交给面板去广播共享视口。无条件调用（不做步长判定）——
        // 广播侧自己带变化判定（≥0.5px 才写），而漏报会让时间轴停在旧位置上。
        // 见 `onScrollLeftFrame` 的说明。
        //
        // 【为什么减偏移】`scroll.get()` 是**原生坐标**；面板对外（含共享视口换算
        // `timelineViewportStateToNative`）一律用**绘制坐标**。开启同步时两者相差
        // 整个偏移，直接上报会把时间轴推到一个偏了偏移量的位置。
        if (onScrollLeftFrame !== undefined) {
            onScrollLeftFrame(view.scrollLeft - horizontalOffsetPx());
        }

        // 量化提交：标尺的刻度范围由 React 按视口计算，不同步就会出现「滚动后
        // 刻度消失」。按步长提交保证 React 不进滚动热路径。
        if (onScrollLeftCommit !== undefined) {
            if (shouldWrite(view.scrollLeft, lastCommittedScrollLeft, SCROLL_COMMIT_STEP_PX)) {
                lastCommittedScrollLeft = view.scrollLeft;
                onScrollLeftCommit(view.scrollLeft);
            }
        }
    }

    // ── 输入：自绘滚动条（拖 thumb / 点轨道翻页）──────────────────────
    //
    // 【为什么必须在阶段 1 就做】内核模式隐藏了原生滚动条（否则与自绘条重复显示）。
    // 隐藏后「拖滚动条」这个动作就没有载体了——不补上就是**功能退化**，而不是
    // 视觉差异。轨道点击同理（旧实现由浏览器翻页）。滚轮 / 键盘 / 中键在阶段 1
    // 仍走面板既有路径（Task 7 迁移），故此处只做这两种指针交互。
    let dragAxis: "x" | "y" | null = null;
    let dragStartPointer = 0;
    let dragStartScroll = 0;
    // 发起拖拽的指针 id：window 级 move/up 会收到**所有**指针的事件，
    // 拖拽途中落下的第二指针（掌压触摸等）不得驱动 / 终止本次拖拽。
    let dragPointerId: number | null = null;

    /**
     * 造一个 thumb 拖拽的按下处理器。
     *
     * 流程：记录起点（指针位置 + 当时的滚动位置）→ 指针移动时按位移比例换算增量。
     *
     * 特殊说明：位移换算走 `scrollDeltaFromThumbDrag`（thumb 行程 → 内容滚动空间的
     * 比例放大），与时间轴内核同一函数，保证两个面板拖拽手感一致。起点记录滚动值
     * 而不是每帧累加，避免换算误差累积导致「拖远了松开还在漂」。
     *
     * @param axis 轴别。
     * @returns 事件处理器。
     */
    function makeThumbPointerDown(axis: "x" | "y") {
        return (event: PointerEvent) => {
            // 数位笔 / 触摸不拖 thumb：8px 窄命中，画线起止误触即劫持滚动。
            if (isStylusLike(event)) return;
            event.preventDefault();
            // 阻止冒泡：轨道处理器据此判定「到达轨道的按下必然不在 thumb 上」，
            // 无需二次命中判定（与时间轴内核同一约定）。
            event.stopPropagation();
            dragAxis = axis;
            dragPointerId = event.pointerId;
            dragStartPointer = axis === "x" ? event.clientX : event.clientY;
            dragStartScroll = axis === "x" ? scroll.get().scrollLeft : scroll.get().scrollTop;
            (event.currentTarget as HTMLElement).setPointerCapture?.(event.pointerId);
        };
    }

    /**
     * 把 thumb 拖拽位移换算为滚动位置并提交。
     *
     * 特殊说明：水平轴的起点是**原生坐标**，因此拖拽增量直接加在原生位置上——
     * 偏移在两侧同时存在、相减抵消，无需在此换算。
     *
     * @param pointerDeltaPx 指针相对按下点的位移（CSS px）。
     */
    function applyThumbDrag(pointerDeltaPx: number): void {
        const geometries = scrollbarGeometries();
        if (dragAxis === "x") {
            scroll.setScrollLeft(
                dragStartScroll +
                    scrollDeltaFromThumbDrag(
                        pointerDeltaPx,
                        geometries.horizontal,
                        scroll.maxScrollLeft(),
                    ),
            );
            // 用户手势：拖 horizontal thumb 是真实意图，需通知面板同步共享视口；
            // 同时同任务提交（内容 / 曲线 / 播放头与指针同帧）。
            commitUserGesture("x");
            return;
        }
        scroll.setScrollTop(
            dragStartScroll +
                scrollDeltaFromThumbDrag(
                    pointerDeltaPx,
                    geometries.vertical,
                    scroll.maxScrollTop(),
                ),
        );
        commitUserGesture("y");
    }

    const onThumbPointerMove = (event: PointerEvent): void => {
        if (dragAxis === null) return;
        if (event.pointerId !== dragPointerId) return;
        applyThumbDrag((dragAxis === "x" ? event.clientX : event.clientY) - dragStartPointer);
    };
    const onThumbPointerUp = (event: PointerEvent): void => {
        if (dragAxis === null) return;
        if (event.pointerId !== dragPointerId) return;
        dragAxis = null;
        dragPointerId = null;
    };

    registerListener(hScrollbarThumb, "pointerdown", makeThumbPointerDown("x") as EventListener);
    registerListener(vScrollbarThumb, "pointerdown", makeThumbPointerDown("y") as EventListener);
    // 拖拽的移动 / 抬起挂在 **window** 上：指针移出 thumb（甚至移出窗口）后
    // 仍要跟随，只挂 thumb 会在移出瞬间丢掉拖拽。
    //
    // 特殊说明：`window` 经 `globalThis` 安全解析而不是裸引用——本模块要在无 DOM 的
    // node 环境单测（见同目录 `.test.ts`），裸引用会让导入期就抛 ReferenceError。
    const windowTarget = (globalThis as { window?: Window }).window;
    if (windowTarget !== undefined) {
        registerListener(windowTarget, "pointermove", onThumbPointerMove as EventListener);
        registerListener(windowTarget, "pointerup", onThumbPointerUp as EventListener);
        registerListener(windowTarget, "pointercancel", onThumbPointerUp as EventListener);
    }

    /**
     * 造一个「点击轨道翻页」的按下处理器。
     *
     * 语义与原生滚动条一致：点在 thumb **之前** 向该方向翻一页，**之后** 向后翻一页。
     * 翻页量 = 该轴视口尺寸（浏览器的轨道翻页按整屏走）。目标值可能越界，交给
     * `ScrollKernel` 钳制（与所有写入路径同一约定）。
     *
     * 特殊说明：几何与当前位置都必须是**原生坐标**口径（与 `scrollbarGeometries`
     * 同源），否则同步模式下判定用的 thumb 区间会整体偏移一个 offset，表现为
     * 「点轨道有时候没反应」。
     *
     * @param axis 轴别。
     * @returns 事件处理器。
     */
    function makeTrackPointerDown(axis: "x" | "y") {
        return (event: PointerEvent) => {
            // 数位笔 / 触摸不触发轨道翻页（与 thumb 同一防误触约定）。
            if (isStylusLike(event)) return;
            const track = event.currentTarget as HTMLElement;
            const trackRect = track.getBoundingClientRect();
            const view = scroll.get();
            const geometries = scrollbarGeometries();
            // 先算目标再决定是否吞事件：不可滚动（几何 scrollable=false）时
            // `scrollTargetFromTrackClick` 返回 null —— 此时**不能** preventDefault /
            // stopPropagation，否则轨道（透明、恒挂载）会在无可滚内容时依旧
            // 劫持贴边内容的按下事件（竖向缩到最小、thumb 隐藏后尤其实际）。
            if (axis === "x") {
                const target = scrollTargetFromTrackClick(
                    event.clientX - trackRect.left,
                    geometries.horizontal,
                    view.scrollLeft,
                    viewportWidthPx,
                );
                if (target === null) return;
                event.preventDefault();
                event.stopPropagation();
                scroll.setScrollLeft(target);
                // 用户手势：点轨道翻页同样需要同步共享视口 + 同任务提交。
                commitUserGesture("x");
                return;
            }
            const target = scrollTargetFromTrackClick(
                event.clientY - trackRect.top,
                geometries.vertical,
                view.scrollTop,
                viewportHeightPx,
            );
            if (target === null) return;
            event.preventDefault();
            event.stopPropagation();
            scroll.setScrollTop(target);
            commitUserGesture("y");
        };
    }

    if (hScrollbarTrack !== undefined) {
        registerListener(
            hScrollbarTrack,
            "pointerdown",
            makeTrackPointerDown("x") as EventListener,
        );
    }
    if (vScrollbarTrack !== undefined) {
        registerListener(
            vScrollbarTrack,
            "pointerdown",
            makeTrackPointerDown("y") as EventListener,
        );
    }

    // ── 输入：竖向键盘滚动 ───────────────────────────────────────────
    //
    // 【为什么必须收进内核】旧实现里 PageUp / PageDown / Home / End 是靠**浏览器
    // 的原生滚动**生效的。内核模式下原生 scroller 只是被动镜像，其 `scroll` 事件
    // 会被当作回声忽略（原生 scroller 只是镜像）——原生那次变化就没人采纳了，四个
    // 键会**彻底失效**。时间轴内核早已把键盘滚动收进宿主（见
    // `timelineKernelHost.onKeyDown`），本面板此前漏了这一条。
    //
    // 【为什么只处理竖向】横向的四个键在既有实现里本来就不生效（旧实现实测：
    // PageDown/End/Home 均不改变 `scrollLeft`，只有竖向变化），迁移不得顺手改变
    // 行为。横向键盘滚动是独立议题，不在本次范围。
    //
    // 特殊说明：监听挂在**容器**上而不是 window。容器带 `tabIndex`，是键盘焦点
    // 的宿主；挂 window 会把按键从其它面板抢过来。
    function onKeyDown(event: KeyboardEvent): void {
        const target = resolveKeyboardScrollTarget({
            key: event.key,
            scrollTopPx: scroll.get().scrollTop,
            viewportHeightPx,
            maxScrollTopPx: scroll.maxScrollTop(),
        });
        if (target === null) return;
        // 只有确实归本面板处理时才阻止默认：否则会连带吞掉浏览器的其它行为。
        event.preventDefault();
        scroll.setScrollTop(target);
    }
    registerListener(container, "keydown", onKeyDown as EventListener);

    /**
     * 完整失效：本帧要重绘**全部**图层。
     *
     * 【为什么所有内部订阅都走它】尺寸变化会重置 GL 画布（内容被清空）、dpr 变化
     * 会重建字形图集、滚动会改变曲线几何 —— 这些都必须走完整绘制，不能走
     * `invalidatePlayhead()` 的"只画叠加层"。把"清位"收敛到这一个入口，新增订阅
     * 时不会漏。
     */
    function invalidateFull(): void {
        // 【闩锁语义】置位 `fullFramePending` 而不只是清 `playheadOnlyFrame`：
        // 播放期间时钟 tick 可能在本调用之后、绘制之前再次置位 playhead-only，
        // 闩锁保证这次完整失效在 draw 里仍被判定为完整帧（见其声明处注释）。
        fullFramePending = true;
        playheadOnlyFrame = false;
        loop.invalidate();
    }

    const loop = createRenderLoop({
        draw,
        requestFrame: args.requestFrame,
        cancelFrame: args.cancelFrame,
    });
    loop.start();
    const unsubscribeScroll = scroll.subscribe(() => invalidateFull());
    // 倒序释放：先停循环，再断订阅（顺序对结果无影响，但先停循环可确保
    // 释放过程中不会再有帧回调写 DOM）。
    teardown.push(() => unsubscribeScroll());
    teardown.push(() => loop.stop());

    // 首帧：与旧实现一样在挂载后立即画出内容（不等用户交互）。
    invalidateFull();

    return {
        setScrollLeft(px) {
            if (disposed) return;
            // 外部按**绘制坐标**写入；内核持有原生坐标，故加回同步偏移。
            scroll.setScrollLeft(px + horizontalOffsetPx());
        },

        setScrollTop(px) {
            if (disposed) return;
            scroll.setScrollTop(px);
        },

        setViewport(next) {
            if (disposed) return;
            scroll.setViewport(
                next.scrollLeft === undefined
                    ? { pxPerSec: next.pxPerSec }
                    : {
                          pxPerSec: next.pxPerSec,
                          scrollLeft: next.scrollLeft + horizontalOffsetPx(),
                      },
            );
        },

        setPxPerSec(pxPerSec) {
            if (disposed) return;
            // 经 setViewport 原子提交：用**新** pxPerSec 算出的上限钳制滚动位置，
            // 避免「新缩放 + 旧上限」的中间态（与 setZoom 的注释同因）。阶段 1 的
            // 缩放锚点解析仍在面板（Task 7 迁移），故这里不传 anchorScreenX。
            scroll.setViewport({ pxPerSec });
        },

        getViewport() {
            const view = scroll.get();
            return {
                // 对外一律**绘制坐标**（与 `getAxis` 同一口径，也与旧实现
                // `timelineViewportNativeToState` 之后的值一致）。
                scrollLeft: view.scrollLeft - horizontalOffsetPx(),
                scrollTop: view.scrollTop,
                pxPerSec: view.pxPerSec,
                viewportWidth: viewportWidthPx,
                viewportHeight: viewportHeightPx,
            };
        },

        getAxis() {
            return currentAxis();
        },

        getValueCenter() {
            const view = scroll.get();
            const domain = data().valueDomain;
            return centerFromKernelScrollTop({
                min: domain.min,
                max: domain.max,
                span: domain.span,
                scrollTop: view.scrollTop,
            });
        },

        setValueCenter(center) {
            if (disposed) return;
            const domain = data().valueDomain;
            scroll.setScrollTop(
                kernelScrollTopFromCenter({
                    min: domain.min,
                    max: domain.max,
                    span: domain.span,
                    center,
                }),
            );
        },

        getScrollbarGeometries() {
            return scrollbarGeometries();
        },

        getParamBlockHitRects() {
            return blockHitRects;
        },

        reclamp() {
            if (disposed) return;
            scroll.reclamp();
        },

        getGlStatus() {
            return {
                active: glProgram !== null,
                failureReason: glFailureReason,
                keyboardInstanceCount: glAxisUploadedCount,
                gridSpec: data().grid ?? null,
                gridInstanceCount: glUploadedCount,
                paramBlockCount: glBlockUploadedCount,
                paramBlockSpecBlocks: data().paramBlocks?.blocks.length ?? 0,
                paramBlockSpec: data().paramBlocks ?? null,
                // 本帧实际用于几何的视口（**解析后**的值，不是快照）。
                //
                // 【为什么必须暴露解析结果】`gridSpec` 是面板写下的输入快照，
                // 而几何用的是从它 + 内核真值解析出的实时视口。两者在竖向缩放 /
                // 竖向滚动时会**分叉**，而分叉只体现在像素上、极难归因（曾出现
                // "缩放后留空白带"这类问题）。有了这一项，验证可以直接断言
                // "几何用的是实时 span"，不必从像素反推。
                liveView: liveGridView(data().grid),
            };
        },

        invalidate() {
            if (disposed) return;
            invalidateFull();
        },

        invalidatePlayhead() {
            if (disposed) return;
            // 卸载后无需自查：`dispose` 会 `loop.stop()`，其后的 `invalidate()`
            // 因 `running === false` 不再调度（与 timeline host 同一约定）。
            playheadOnlyFrame = true;
            loop.invalidate();
        },

        paintNow() {
            if (disposed) return;
            loop.flush();
        },

        dispose() {
            if (disposed) return;
            disposed = true;
            for (let i = teardown.length - 1; i >= 0; i -= 1) {
                teardown[i]();
            }
            teardown.length = 0;
            // GL 资源最后释放：program 持有 VAO / buffer / shader，漏掉会随
            // 反复挂载（StrictMode 双挂载 / HMR）累积并最终耗尽上下文。
            // 与上下文恢复共用同一份释放清单（`recreateGlResources` 的前置步骤）。
            disposeGlResources();
            glHandle = null;
            glAxisHandle = null;
            glOverlayHandle = null;
        },
    };
}
