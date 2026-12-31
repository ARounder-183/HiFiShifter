/**
 * PianoRoll 渲染模块 · Canvas2D 主画布层
 *
 * 【主要内容】
 * 负责参数编辑器主画布上的 Canvas2D 绘制：非音高参数的刻度线、选区块、曲线图层
 * （参考线 / Clip 源音高 / 副参数 / 原始与编辑曲线 / 选区高亮 / 剪贴板预览）、morph
 * 手柄与中央提示文字。
 *
 * 【作用】本模块是**残留的 Canvas2D 路径**：网格、钢琴键盘几何、轴文字、轴画布、
 * 播放头、曲线均已迁到 GL（各自的 `skip*` 入参在生产环境恒为 `true`）。本文件只
 * 保留尚未迁移、或作为无 GL 时回退的绘制。
 *
 * 【与其他模块的关系】
 * - 上游：`PianoRollPanel.drawRef.current`（唯一生产调用方）。
 * - 配色：`./colors`（与 GL 层共用同一份表，杜绝两种模式色值分叉）。
 * - 坐标：`../renderKernel/timelineAxis` 的 `secToViewportPx` 是**唯一**横向投影来源。
 *
 * @module render
 */

import { createDebugLogger } from "../../../utils/debugLog";
import type { ParamMorphOverlay, ParamName, ParamViewSegment, ValueViewport } from "./types";
import { paramWindowScope } from "./paramWindowKey";
import { resolveOrigState } from "./origCurveState";
import { projectLiveEdit } from "./strokeBuffer";
import type { LiveEditOverride } from "./strokeBuffer";
import type { ParamSelection } from "./paramSelection";
import { frameRangeEndCut, frameRangeStartCut, selectionToFrameRanges } from "./paramSelection";
import { clipboardPreviewSpans, type ParamClipboardData } from "./paramClipboardMapping";
import { normalizeCssColor, resolveClipPitchOverlayColor, resolvePianoRollColors } from "./colors";
import { clamp } from "../timeline";
import { clearCanvasPhysical, rasterize } from "../renderKernel/canvasRaster";
import {
    secToViewportPx,
    strokePx,
    viewportEndSec,
    viewportStartSec,
    type TimelineAxis,
} from "../renderKernel/timelineAxis";
import { wholeDevicePxLength } from "../../../utils/devicePixelLine";
import { AXIS_W, PITCH_MAX_MIDI, PITCH_MIN_MIDI } from "./constants";
import { framesToTime, isBlackKey, midiToLabel } from "./utils";
import { resolveSecondaryOverlayValues } from "./secondaryOverlaySelection";
import {
    isChildPitchOffsetCentsParam,
    isChildPitchOffsetDegreesParam,
    isChildFormantOffsetCentsParam,
} from "./childPitchOffsetParams";
import { formatAxisMarkLabel } from "./kernel/scene/axisMarkInstances";
import { projectClipPitchPoints } from "./kernel/scene/curvePoints";
import type { ClipPitchOverlay } from "./clipPitchOverlay";
import { resolveClipPitchOverlayVisual } from "./clipPitchOverlay";
import { isDynParam } from "./paramRanges";
import { isSameMainCanvasSignature, type MainCanvasSignature } from "./mainCanvasSignature";

// 调试开关缓存：drawCurveTimed 每帧会被调用多次（主曲线 / 编辑线 / 选区叠加 /
// 诊断输出统一走 debugLog.ts：开关探测节流、生产构建恒关闭，绘制热路径不再
// 各自维护一份 localStorage 缓存。
const pianoRollDebug = createDebugLogger("pianoRoll");

/**
 * 返回视觉上固定像素长度的虚线参数，避免随 dpr/缩放产生样式漂移。
 *
 * 【为什么导出】阶段 3 起 GL 曲线层也要画虚线，**必须**与 Canvas2D 路径取同一组
 * 数值（本函数按 dpr 量化，不同取值会让两种模式的虚线疏密不同）。导出而非复制，
 * 是为了让"两份实现分叉"在类型层面就不可能发生。
 *
 * @param baseDashPx 虚线段的目标视觉长度（CSS px）。
 * @param baseGapPx 空隙的目标视觉长度（CSS px）。
 * @returns `[dash, gap]`（CSS px，已按 dpr 量化到整设备像素）。
 */
export function getFixedDashPattern(baseDashPx: number, baseGapPx: number): number[] {
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const toAlignedCssPx = (v: number) => Math.max(1, Math.round(v * dpr) / dpr);
    return [toAlignedCssPx(baseDashPx), toAlignedCssPx(baseGapPx)];
}

/**
 * 虚线相位的起始偏移：曲线起点到**首个可见点**的前缀弧长（CSS px）。
 *
 * 【为什么需要它】Canvas2D 从不设置 `lineDashOffset` 时，虚线相位从子路径起点
 * 起算；而曲线的子路径起点是**首个可见采样点**，于是相位被钉在视口左缘 ——
 * 横向滚动时第一个可见点不断更换，虚线图案就会在屏幕上原地重排（用户看到的
 * 就是虚线在"蠕动"）。
 *
 * 【为什么逐点累加欧氏距离】相邻采样点的 Δx 由两点的内容坐标之差给出
 * （scrollLeft 相减抵消）、Δy 只依赖采样值，因此每段距离与滚动无关，前缀和
 * 滚动时恒定 —— 这正是"虚线跟着内容走"的根据。纵向走势也占弧长，所以不能
 * 只算水平距离；这与 GL 投影（`projectCurvePoints`）的相位口径逐段一致。
 *
 * @param args 与 `drawCurveTimed` 相同的时间/值参数（`valueToY` 已绑定参数与
 *            pitch 偏移）。
 * @returns 前缀弧长（CSS px，>= 0）；无可见点时为 0。
 */
export function arcLengthPrefixPx(args: {
    values: number[];
    startFrame: number;
    stride: number;
    framePeriodMs: number;
    axis: TimelineAxis;
    valueToY: (v: number) => number;
}): number {
    const { values, startFrame, stride, framePeriodMs, axis, valueToY } = args;
    if (values.length < 2) return 0;
    const fp = Math.max(1e-6, framePeriodMs);
    const step = Math.max(1, Math.floor(stride));
    const visibleStartSec = viewportStartSec(axis);
    const visibleEndSec = viewportEndSec(axis);

    let prefix = 0;
    let phaseComplete = false;
    let havePrev = false;
    let prevX = 0;
    let prevY = 0;
    for (let i = 0; i < values.length; i += 1) {
        const tSec = framesToTime(startFrame + i * step, fp);
        if (tSec > visibleEndSec) break;
        const x = secToViewportPx(axis, tSec);
        const y = valueToY(values[i] ?? 0);
        if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
        if (!phaseComplete) {
            if (havePrev) {
                prefix += Math.hypot(x - prevX, y - prevY);
            }
            if (tSec >= visibleStartSec) {
                phaseComplete = true;
            }
        }
        prevX = x;
        prevY = y;
        havePrev = true;
    }
    return phaseComplete ? prefix : 0;
}

/**
 * 主画布的内容签名缓存（阶段 2 Task 6）。
 *
 * 【为什么用模块级 WeakMap】缓存必须跨调用保持，但又不能阻止画布被回收：面板
 * 重建画布（参数切换、StrictMode 双挂载、窗口尺寸变化都可能换元素）时旧画布应
 * 当被 GC。WeakMap 以画布元素为键，正好满足这两点。
 *
 * 【为什么存数组而不是字符串】签名含对象 / 数组项（选区、曲线、morph 叠加…），
 * 必须**按引用**参与比较。此前缓存类型是 `string`，逼得调用方 `join("|")` 构造
 * 签名，而 `join` 会把每个对象串成字面量 `"[object Object]"`：两个完全不同的
 * 选区因此得到同一个签名，缓存命中后 `drawPianoRoll` 在清屏前就 return，旧选区
 * 框留在画布上不消失（缺陷 #4）。改存数组 + `Object.is` 逐项比较后，对象按引用
 * 区分，`null ↔ object` 与 `object ↔ object` 两种转换都能正确失效。
 */
const mainCanvasCache = new WeakMap<HTMLCanvasElement, MainCanvasSignature>();
/** 上次绘制时的 backing store 尺寸；尺寸变化即代表内容已被浏览器丢弃。 */
const mainCanvasBacking = new WeakMap<HTMLCanvasElement, { width: number; height: number }>();

/**
 * 为数值轴选择"好看"的刻度步长。
 *
 * 【为什么必须挡住 0 / 非有限值】`span = vMax - vMin` 为 0（参数全平、或初始
 * 视口尚未量化）时 `roughStep = 0` → `log10(0) = -Infinity` → `mag = 0` →
 * `normalized = NaN` → 返回 NaN。调用处的 `for (let m = ...; m <= ...; m += NaN)`
 * 会变成永不终止或永不进入的循环，整帧渲染卡死。返回一个有限的正步长即可，
 * 刻度标签由 `valueToY` 自然落在同一位置。
 */
function niceAxisStep(range: number, targetCount: number): number {
    if (!Number.isFinite(range) || !Number.isFinite(targetCount)) return 1;
    const safeRange = Math.max(1e-6, Math.abs(range));
    const safeCount = Math.max(1, Math.abs(targetCount));
    const roughStep = safeRange / safeCount;
    const mag = Math.pow(10, Math.floor(Math.log10(roughStep)));
    if (!Number.isFinite(mag) || mag <= 0) return 1;
    const normalized = roughStep / mag;
    let nice: number;
    if (normalized < 1.5) nice = 1;
    else if (normalized < 3.5) nice = 2;
    else if (normalized < 7.5) nice = 5;
    else nice = 10;
    return nice * mag;
}

/**
 * 格式化轴标记数值，避免浮点噪声。
 *
 * 实现委托给 GL 侧共用的 `formatAxisMarkLabel`：Canvas2D 与 GL 两条渲染路径
 * 必须产出**逐字一致**的标签（否则切换渲染后端时纵轴文字会变），因此此处
 * 只保留签名差异，不再复制格式化逻辑。
 */
function formatAxisMark(v: number, param?: ParamName): string {
    return formatAxisMarkLabel(v, param);
}

/**
 * 绘制一条参数曲线。
 *
 * 流程：按帧周期把帧号还原成工程时间 → 用统一投影换成视口 x → 逐点连线。
 *
 * 特殊规则：x 坐标**只允许**经 `secToViewportPx(axis, tSec)` 得到。此前这里走
 * 「先除后乘」的 `timeToPixel(t, scrollLeft/p, w/p, w)`，与其余图层的「先乘后减」
 * 在 IEEE754 下不等价，是曲线与网格/播放头错位的来源。二者的等价性由
 * `renderProjection.test.ts` 的 2 万组随机比对守护（相对误差 < 1e-9）。
 */
function drawCurveTimed(args: {
    ctx: CanvasRenderingContext2D;
    values: number[];
    param: ParamName;
    w: number;
    h: number;
    startFrame: number;
    stride: number;
    framePeriodMs: number;
    /** 统一投影：曲线与其它图层的唯一坐标来源。 */
    axis: TimelineAxis;
    valueToY: (param: ParamName, v: number, h: number) => number;
    /**
     * 虚线相位的起始偏移（CSS px）＝曲线起点到首个可见点的**前缀弧长**。
     *
     * 必须锚在**数据**上，否则 Canvas2D 会从不设 `lineDashOffset` 的默认值 0
     * 起算 —— 也就是"相位从首个可见点重启"，横向滚动时虚线在屏幕上原地重排
     * （"蠕动"）。逐采样点累加、与 GL 投影同一口径（见 `drawCurveTimed` 循环
     * 内的累加），不是简单的水平距离：纵向走势也占弧长。
     */
    dashPhasePx?: number;
}) {
    const { ctx, values, param, w, h, startFrame, stride, framePeriodMs, axis, valueToY } = args;

    if (values.length < 2) return;
    const fp = Math.max(1e-6, framePeriodMs);
    const step = Math.max(1, Math.floor(stride));
    // 可见区间只用于裁剪；必须由 axis 提供，禁止用 scrollLeft / pxPerSec 还原。
    const visibleStartSec = viewportStartSec(axis);
    const visibleDurSec = viewportEndSec(axis) - visibleStartSec;

    // DEBUG: 验证曲线时间参数（使用统一转换函数）
    const debugEnabled = pianoRollDebug.enabled;
    const curveStartSec = debugEnabled ? framesToTime(startFrame, fp) : 0;
    const curveEndSec = debugEnabled
        ? framesToTime(startFrame + (values.length - 1) * step, fp)
        : 0;
    const curveTotalDurSec = curveEndSec - curveStartSec;

    if (debugEnabled) {
        pianoRollDebug.log("[drawCurveTimed] Params:", {
            param,
            visibleStartSec,
            visibleDurSec,
            visibleEndSec: visibleStartSec + visibleDurSec,
            startFrame,
            stride: step,
            framePeriodMs: fp,
            valuesLength: values.length,
            firstValue: values[0],
            lastValue: values[values.length - 1],
            curveStartSec,
            curveEndSec,
            curveTotalDurSec,
            canvasWidth: w,
        });
    }

    let started = false;
    // 调试点跟踪用标量而非对象：每帧数千次迭代的循环里逐点分配对象
    // 是纯浪费，仅在 debugEnabled 时才进入日志输出。
    let firstFrame = -1;
    let firstTSec = 0;
    let firstX = 0;
    let lastFrame = 0;
    let lastTSec = 0;
    let lastX = 0;

    ctx.beginPath();
    let dashPhaseApplied = false;
    for (let i = 0; i < values.length; i += 1) {
        const frame = startFrame + i * step;
        const tSec = framesToTime(frame, fp);
        if (tSec > visibleStartSec + visibleDurSec) {
            break;
        }
        if (tSec < visibleStartSec) {
            started = false;
            continue;
        }
        const x = secToViewportPx(axis, tSec);

        if (firstFrame === -1) {
            firstFrame = frame;
            firstTSec = tSec;
            firstX = x;
        }
        lastFrame = frame;
        lastTSec = tSec;
        lastX = x;

        // pitch 曲线：MIDI 值 N 应绘制在 N 键中心（N 到 N+1 区间的中点），加 0.5 偏移
        const rawValue = values[i] ?? 0;
        const mappedValue = param === "pitch" ? rawValue + 0.5 : rawValue;
        const y = valueToY(param, mappedValue, h);
        if (!started) {
            // 首个可见点：把"被跳过的那一段前缀弧长"补进虚线相位，让 `mod`
            // 的零点始终落在曲线自身起点（数据锚点），而不是跟着视口左缘。
            // Canvas2D 的 `lineDashOffset = d` 与 GL 的 `mod(along + d)` 同义：
            // 相位都前移 d，因此这里用**正号**，与 GL 的 `u_dashPhase` 一致。
            if (!dashPhaseApplied && args.dashPhasePx !== undefined) {
                ctx.lineDashOffset = args.dashPhasePx;
                dashPhaseApplied = true;
            }
            ctx.moveTo(x, y);
            started = true;
        } else {
            ctx.lineTo(x, y);
        }
    }

    // DEBUG: Log first and last rendered points
    if (debugEnabled && firstFrame !== -1) {
        pianoRollDebug.log("[drawCurveTimed] Rendered points:", {
            param,
            firstPoint: {
                frame: firstFrame,
                tSec: firstTSec,
                x: firstX,
                // Verify conversion
                verifyTime: framesToTime(firstFrame, fp),
                verifyPixel: secToViewportPx(axis, firstTSec),
            },
            lastPoint: {
                frame: lastFrame,
                tSec: lastTSec,
                x: lastX,
                // Verify conversion
                verifyTime: framesToTime(lastFrame, fp),
                verifyPixel: secToViewportPx(axis, lastTSec),
            },
            pixelSpan: lastX - firstX,
            timeSpan: lastTSec - firstTSec,
            pxPerSec: (lastX - firstX) / (lastTSec - firstTSec),
        });
    }

    ctx.stroke();
}

function drawParamMorphOverlay(args: {
    ctx: CanvasRenderingContext2D;
    overlay: ParamMorphOverlay;
    editParam: ParamName;
    framePeriodMs: number;
    /** 统一投影：与曲线、网格、播放头同源。 */
    axis: TimelineAxis;
    h: number;
    valueToY: (param: ParamName, v: number, h: number) => number;
    isDark: boolean;
}) {
    const { ctx, overlay, editParam, framePeriodMs, axis, h, valueToY, isDark } = args;
    const fp = Math.max(1e-6, framePeriodMs);
    const points = overlay.points.slice().sort((a, b) => a.frame - b.frame);
    if (points.length !== 4) return;

    // 变形预览与参数线同向：深=浅色、浅=深色（虚线+半透明填充区分本体）。
    const lineColor = isDark ? "rgba(255, 255, 255, 0.9)" : "rgba(28, 32, 40, 0.9)";
    const fillColor = isDark ? "rgba(255, 255, 255, 0.20)" : "rgba(28, 32, 40, 0.16)";

    const toCanvasX = (frame: number) => {
        const sec = framesToTime(frame, fp);
        return secToViewportPx(axis, sec);
    };

    ctx.save();
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    for (let i = 0; i < points.length; i += 1) {
        const p = points[i];
        const mappedValue = editParam === "pitch" ? p.value + 0.5 : p.value;
        const x = toCanvasX(p.frame);
        const y = valueToY(editParam, mappedValue, h);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    for (const p of points) {
        const mappedValue = editParam === "pitch" ? p.value + 0.5 : p.value;
        const x = toCanvasX(p.frame);
        const y = valueToY(editParam, mappedValue, h);
        const radius = p.kind === "left" || p.kind === "right" ? 4 : 5;
        ctx.fillStyle = fillColor;
        ctx.strokeStyle = lineColor;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
    }
    ctx.restore();
}

export interface ReferencePitchOverlay {
    rootTrackId: string;
    strokeColor: string;
    highlighted: boolean;
    paramView: ParamViewSegment;
}

export function drawPianoRoll(args: {
    axisCanvas: HTMLCanvasElement | null;
    canvas: HTMLCanvasElement | null;
    viewSize: { w: number; h: number };
    editParam: ParamName;
    pitchView: ValueViewport;
    /** 每个参数 id 的视口（非音高参数用） */
    paramViews: Record<string, ValueViewport>;
    valueToY: (param: ParamName, v: number, h: number) => number;
    paramView: ParamViewSegment | null;
    secondaryParamViews: Partial<Record<ParamName, ParamViewSegment>>;
    secondaryParamIds: ParamName[];
    showSecondaryParam: boolean;
    overlayText?: string | null;
    /** 绘制中的 live 覆盖（绝对帧缓冲，按当前窗口投影，见 strokeBuffer）。 */
    liveEditOverride: LiveEditOverride | null;
    /** 多选区（有序、互不相交的帧区间列表；null = 无选区） */
    selection: ParamSelection | null;
    /**
     * 统一投影：本函数内**所有**时间↔像素换算的唯一来源。
     * 不再单独接收 pxPerSec / scrollLeft，避免图层各自执行 `t*p - s`。
     */
    axis: TimelineAxis;
    /** 每帧时长（毫秒）。仅用于帧↔秒换算（选区数据以帧为单位），不参与投影。 */
    framePeriodMs: number;
    playheadSec: number; // 播放头位置（秒）
    referencePitchOverlays?: ReferencePitchOverlay[];
    /** Clip 源音高参考线；pitch 模式下按 Clip 颜色渲染。 */
    clipPitchOverlays?: ClipPitchOverlay[];
    /** 是否为深色主题（默认 true） */
    isDark?: boolean;
    /** 剪贴板数据（按「剪贴板 → 目标选区」映射渲染虚线预览；断层处不画） */
    clipboardPreview?: ParamClipboardData | null;
    /** 形变控制线（每个选区段一条；null = 不显示） */
    paramMorphOverlays?: ParamMorphOverlay[] | null;
    // 【已删除的入参】随下方"已删除的 Canvas2D 音高网格分支"一并移除（它们在
    // 本函数里已无任何读者，留着只会让调用方以为"传了就有效"）：
    //   `skipGrid`（网格恒由 GL 绘制）、`projectScale` / `scaleSegments` /
    //   `scaleHighlightMode`（音阶高亮已迁到 GL 网格层）、`pitchSnapUnit` /
    //   `toolMode` / `snapToggleHeld`（吸附与工具态的可视化从未在本函数里实现过）。
    // 音阶高亮的新输入是 `PianoRollGridSpec.scaleNotes` / `scaleHighlightRgba`
    // （见 `PianoRollPanel.buildGridSpec`）。
    // 【合并说明】feature/tools 分支另加了 `paramMorphOverlay`（单数，配合其
    // 单区间选区）；本分支的选区已统一为多区间 `ParamSelection`，形变控制线随之
    // 为每段一条，故只保留复数形态 `paramMorphOverlays`，不并留单数副本
    // （两个入参并存会出现"传了单数却没画"的静默失效）。
    /** 自定义字体族，用于 canvas 文本渲染 */
    fontFamily?: string;
    /**
     * 跳过钢琴键盘的**几何**绘制（键底色 / 黑键渐变 / 分隔线），保留音名标签。
     *
     * 【为什么只跳几何、不跳整段】键盘的几何与标签在同一个 for 循环里交替产出，
     * 这里只按几何维度跳过，标签仍由本函数绘制（标签归 GL 的 glyph 管线之外的
     * 数值轴文字由 `skipAxisText` 单独控制）。
     */
    skipKeyboardGeometry?: boolean;
    /**
     * 跳过左侧轴的**全部文字与刻度线**（音名标签 / 数值轴刻度标签 / 刻度线）。
     *
     * 【为什么与 skipKeyboardGeometry 分开】键盘几何与音名标签在同一段代码里，
     * 但两者的绘制成本与归属不同，分开可以只跳其一而保留另一。
     *
     * 特殊说明：跳过音名后 pitch 分支不再画音名、非 pitch 分支不再画刻度线与标签；
     * 键体的几何跳过仍由 `skipKeyboardGeometry` 单独控制。
     */
    skipAxisText?: boolean;
    /**
     * 跳过**播放头**（已由 GL 叠加层绘制）。
     *
     * 【为什么不包含选区块】播放头在 Canvas2D 路径里是**最上层**（`render.ts` 的
     * 最后一个图层），放在曲线上方的独立叠加层里与之一致；而选区块在 Canvas2D 里
     * 位于**曲线之下**（先画选区、再画各条曲线）。若把选区块也放到上方叠加层，
     * 它的半透明填充与边框会**盖住曲线**——与迁移前的观感相反。
     *
     * 因此两者归属不同的画布：选区块留在本函数（主画布，曲线之前），
     * 播放头交给叠加层。这也解释了为什么本参数不叫 `skipOverlay`。
     */
    skipPlayhead?: boolean;
    /**
     * 跳过**曲线图层**（已由 GL 绘制）。
     *
     * 特殊说明：跳过的范围与 `PianoRollCurveLayer` 一一对应——参考线、Clip 源音高、
     * 副参数、原始 / 编辑曲线、选区高亮、剪贴板预览。`paramMorphOverlays`（morph 手柄，
     * 含 `arc`）**不**在曲线层内，仍由本函数绘制；它是编辑态叠加物而非曲线本身。
     *
     * 【与 `skipAxisCanvas` 等同一约定】生产调用方恒传 `true`（曲线只有 GL 一个
     * 绘制者），因此 GL 运行期失败时曲线无人绘制。详见设计文档 §2.4。
     */
    skipCurves?: boolean;
    /**
     * 跳过整张轴画布（含清屏）。
     *
     * 【为什么不只是"跳过绘制"】`clearCanvasPhysical` 会让整张画布失效、必须重绘
     * ——即使随后什么都不画，清屏本身已经产生了重绘开销。因此接管一层时必须连
     * **清屏**一起跳过，否则"让轴保持缓存"无从谈起。
     *
     * 特殊说明：轴画布上的全部内容（键体、渐变、分隔线、轴线、音名、刻度线、
     * 刻度标签）均已由 GL 轴层绘制，因此可以整张跳过。
     */
    skipAxisCanvas?: boolean;
    /**
     * 主画布的内容签名（阶段 2 Task 6 的静态层缓存）。
     *
     * 【作用】主画布上的内容（曲线、参考线、剪贴板预览、morph 叠加、
     * 中央提示文字）在**播放帧并不变化**——播放只动播放头，而播放头已由 GL 叠加层
     * 绘制。传入签名后，函数在签名未变时**跳过整张主画布的清屏与绘制**，从而让
     * 曲线层保持缓存；签名变化时才重绘。
     *
     * 特殊说明：音阶高亮**不在**主画布上（它已迁到 GL 网格层，见下方"已删除的
     * Canvas2D 音高网格分支"），因此它不是本签名的输入。
     *
     * 契约：调用方必须把"主画布绘制的全部输入"与视口（`w` / `h` / 滚动 / 缩放 /
     * dpr）都编进签名。**漏掉任何一项都会让该层停止更新**（表现为"改了参数但画面
     * 不动"），因此宁可多编一项也不要少编。
     *
     * 特殊说明（比较语义）：签名是一个**数组**，逐项按 `Object.is` 比较——
     * 原始值比数值，**对象 / 数组项按引用比较，绝不做字符串化**。此前签名是字符串
     * 并由调用方 `join("|")` 构造，`join` 会把每个对象 / 数组元素串成字面量
     * `"[object Object]"`，于是内容完全不同的两个选区产生同一个签名；缓存命中后
     * 本函数在清屏前就 return，**旧选区框留在画布上不消失、新框画不出来**——这就是
     * 用户报告的缺陷 #4。详见 `mainCanvasSignature.ts`。
     *
     * 特殊说明：`undefined` 表示不做缓存（每帧重绘）——保持既有行为，供未迁移的
     * 调用方与单测使用。
     */
    mainContentSignature?: MainCanvasSignature;
}) {
    const {
        axisCanvas,
        canvas,
        viewSize,
        editParam,
        pitchView,
        paramViews,
        valueToY,
        paramView,
        secondaryParamViews,
        secondaryParamIds,
        showSecondaryParam,
        overlayText,
        liveEditOverride,
        selection,
        axis,
        framePeriodMs,
        playheadSec,
        referencePitchOverlays,
        clipPitchOverlays,
        isDark = true,
        clipboardPreview,
        paramMorphOverlays,
        fontFamily,
        skipKeyboardGeometry = false,
        skipAxisText = false,
        skipPlayhead = false,
        skipCurves = false,
        skipAxisCanvas = false,
        mainContentSignature,
    } = args;

    const resolvedFontFamily = fontFamily || "sans-serif";

    // 主题颜色查找表（提取到 colors.ts：阶段 2 起 GL 层与 Canvas2D 层共用同一份配色）
    const colors = resolvePianoRollColors(isDark);

    // 网格线设备像素对齐：分数 DPR（125%/150%）下 1px CSS 线覆盖 1~2 物理像素，
    // 随落点相位粗细不一。hairline = 1 物理像素、strong = 2 物理像素。
    const dpr = window.devicePixelRatio || 1;
    const hairlineY = (cssY: number): number => (Math.round(cssY * dpr) + 0.5) / dpr;
    const hairlineW = 1 / dpr;
    const strongW = 2 / dpr;

    // Draw axis (left labels)
    // 【阶段 2】`skipAxisCanvas` 为真时**整段跳过（含清屏）**：GL 轴层已接管全部
    // 轴内容，而清屏本身就会让画布失效，只跳过绘制无法达到"保持缓存"的目的。
    if (axisCanvas && !skipAxisCanvas) {
        const ctx = axisCanvas.getContext("2d");
        if (ctx) {
            const h = viewSize.h;
            const w = AXIS_W;
            // 统一光栅化契约：与时间线画布、波形面共用同一套取整规则。
            const target = rasterize(axisCanvas, w, h, window.devicePixelRatio || 1);
            ctx.setTransform(target.dpr, 0, 0, target.dpr, 0, 0);
            // 全物理清屏：round 向上取整时 CSS 尺寸清屏会在底部遗留残影。
            clearCanvasPhysical(ctx, target);

            // 轴右缘分隔线：阶段 2 起由 GL 层绘制（作为键盘实例的**第一条**，
            // 保持"先画线、再被琴键盖住"的既有层序）。GL 接管时必须跳过，否则
            // 它会画在上层画布上、浮在琴键之上——实测浅色主题右缘出现一条 229 的
            // 竖线（Canvas2D 路径里它本被不透明琴键完全遮住）。
            if (!skipKeyboardGeometry) {
                ctx.strokeStyle = colors.axisBorder;
                ctx.beginPath();
                ctx.moveTo(w - 0.5, 0);
                ctx.lineTo(w - 0.5, h);
                ctx.stroke();
            }

            if (editParam === "pitch") {
                const absMin = PITCH_MIN_MIDI;
                const absMax = PITCH_MAX_MIDI;
                const view = pitchView;
                const span = clamp(view.span, 1e-6, absMax - absMin);
                const min = clamp(view.center - span / 2, absMin, absMax - span);
                const max = min + span;
                const startMidi = clamp(Math.floor(min), absMin, absMax);
                const endMidi = clamp(Math.ceil(max), absMin, absMax);
                for (let midi = startMidi; midi < endMidi; midi += 1) {
                    const y0 = valueToY("pitch", midi, h);
                    const y1 = valueToY("pitch", midi + 1, h);
                    const top = Math.min(y0, y1);
                    const bottom = Math.max(y0, y1);
                    const keyH = Math.max(1, bottom - top);

                    const black = isBlackKey(midi);
                    const pc = ((midi % 12) + 12) % 12;

                    // 白键 / 黑键底色 / 黑键渐变：阶段 2 起由 GL 层绘制，
                    // 此处仅在 GL 未接管时绘制（见 skipKeyboardGeometry 说明）。
                    if (!skipKeyboardGeometry) {
                        if (!black) {
                            ctx.fillStyle = colors.whiteKey;
                            ctx.fillRect(0, top, w, keyH);
                        }

                        // 黑键：深色覆盖，宽度 72%
                        if (black) {
                            ctx.fillStyle = colors.blackKey;
                            ctx.fillRect(0, top, w * 0.72, keyH);
                            // 黑键右侧渐变边缘
                            const grad = ctx.createLinearGradient(w * 0.62, 0, w * 0.72, 0);
                            grad.addColorStop(0, "rgba(0,0,0,0)");
                            grad.addColorStop(1, colors.blackKeyGradient);
                            ctx.fillStyle = grad;
                            ctx.fillRect(w * 0.62, top, w * 0.1, keyH);
                        }
                    }

                    // 所有琴键音名标注（高度足够时）。
                    // 阶段 2 Task 5：GL 接管轴文字后整段跳过（见 skipAxisText 说明）。
                    if (!skipAxisText && keyH >= 6) {
                        ctx.textBaseline = "middle";
                        const midY = top + keyH / 2;
                        if (!black) {
                            // 白键：C 音用蓝色加粗，其他用灰色
                            ctx.fillStyle = pc === 0 ? colors.cLabel : colors.whiteKeyLabel;
                            ctx.font =
                                pc === 0
                                    ? `bold 9px ${resolvedFontFamily}`
                                    : `9px ${resolvedFontFamily}`;
                            ctx.fillText(midiToLabel(midi), 4, midY);
                        } else {
                            // 黑键：在黑键宽度内裁剪绘制
                            ctx.save();
                            ctx.beginPath();
                            ctx.rect(0, top, w * 0.7, keyH);
                            ctx.clip();
                            ctx.fillStyle = colors.blackKeyLabel;
                            ctx.font = `8px ${resolvedFontFamily}`;
                            ctx.fillText(midiToLabel(midi), 3, midY);
                            ctx.restore();
                        }
                    }

                    // 分隔线：C 音用较深的线，其他用浅线（同上，GL 接管后跳过）
                    if (!skipKeyboardGeometry) {
                        ctx.strokeStyle = pc === 0 ? colors.cSeparator : colors.keySeparator;
                        ctx.lineWidth = pc === 0 ? 1 : 0.5;
                        ctx.beginPath();
                        ctx.moveTo(0, top + 0.5);
                        ctx.lineTo(w, top + 0.5);
                        ctx.stroke();
                        ctx.lineWidth = 1;
                    }
                }
            } else if (!skipAxisText) {
                // 非音高参数轴标签：对 child-pitch-offset 做特殊处理以配合横线（音分/度数）。
                // 阶段 2 Task 5：GL 接管轴文字与刻度线后整段跳过。
                const view = paramViews[editParam] ?? { center: 0.5, span: 1 };
                const span = Math.max(1e-6, view.span);
                const vMin = view.center - span / 2;
                const vMax = view.center + span / 2;
                ctx.fillStyle = colors.tensionLabel;
                ctx.font = `10px ${resolvedFontFamily}`;
                ctx.textBaseline = "middle";

                if (isChildPitchOffsetCentsParam(editParam)) {
                    // 候选步长（以音分为单位），从大到小
                    const range = vMax - vMin;
                    const candidates = [1200, 600, 300, 200, 100, 50, 25, 10, 5, 1];
                    let chosen = candidates[candidates.length - 1];
                    for (const c of candidates) {
                        const count = Math.ceil(range / c) + 1;
                        if (count >= 5 && count <= 12) {
                            chosen = c;
                            break;
                        }
                    }
                    // 退化：若跨度相对较大，回退到更粗的步长以避免过多刻度
                    const approxCount = range / chosen;
                    if (approxCount > 12) {
                        // 使用针对约 8 个刻度的 "好看" 步长作为回退，
                        // 并确保它比当前 chosen 更大；否则尝试下一个更大的候选值。
                        const niceStep = niceAxisStep(range, 8);
                        if (niceStep > chosen) {
                            chosen = niceStep;
                        } else {
                            const largerCandidate = candidates.find((c) => c > chosen);
                            if (largerCandidate !== undefined) {
                                chosen = largerCandidate;
                            }
                        }
                    }

                    const firstMark = Math.ceil(vMin / chosen) * chosen;
                    for (let m = firstMark; m <= vMax + chosen * 0.01; m += chosen) {
                        const y = valueToY(editParam, m, h);
                        const isStrong = Math.round(m) % 1200 === 0;
                        ctx.fillText(formatAxisMark(m, editParam), 6, y);
                        ctx.strokeStyle = isStrong ? colors.tensionLine : colors.tensionLine;
                        ctx.lineWidth = isStrong ? 1.25 : 1;
                        ctx.beginPath();
                        ctx.moveTo(0, y + 0.5);
                        ctx.lineTo(w, y + 0.5);
                        ctx.stroke();
                    }
                } else if (isChildFormantOffsetCentsParam(editParam)) {
                    // 共振峰差使用 cents 单位，强线每 600 cents。
                    const range = vMax - vMin;
                    const candidates = [1200, 600, 300, 200, 100, 50, 25, 10, 5, 1];
                    let chosen = candidates[candidates.length - 1];
                    for (const c of candidates) {
                        const count = Math.ceil(range / c) + 1;
                        if (count >= 5 && count <= 12) {
                            chosen = c;
                            break;
                        }
                    }
                    const firstMark = Math.ceil(vMin / chosen) * chosen;
                    for (let m = firstMark; m <= vMax + chosen * 0.01; m += chosen) {
                        const y = valueToY(editParam, m, h);
                        const isStrong = Math.round(m) % 600 === 0;
                        ctx.fillText(formatAxisMark(m, editParam), 6, y);
                        ctx.strokeStyle = colors.tensionLine;
                        ctx.lineWidth = isStrong ? 1.25 : 1;
                        ctx.beginPath();
                        ctx.moveTo(0, y + 0.5);
                        ctx.lineTo(w, y + 0.5);
                        ctx.stroke();
                    }
                } else if (isChildPitchOffsetDegreesParam(editParam)) {
                    // 度数使用内部 degree-step 单位，强线每 7 个单位
                    const candidates = [14, 7, 3, 1];
                    let chosen = candidates[candidates.length - 1];
                    for (const c of candidates) {
                        const count = Math.ceil((vMax - vMin) / c) + 1;
                        if (count >= 5 && count <= 12) {
                            chosen = c;
                            break;
                        }
                    }
                    const firstMark = Math.ceil(vMin / chosen) * chosen;
                    for (let m = firstMark; m <= vMax + chosen * 0.01; m += chosen) {
                        const y = valueToY(editParam, m, h);
                        const rounded = Math.round(m);
                        const isStrong = rounded % 7 === 0;
                        ctx.fillText(formatAxisMark(m, editParam), 6, y);
                        ctx.strokeStyle = isStrong ? colors.tensionLine : colors.tensionLine;
                        ctx.lineWidth = isStrong ? 1.25 : 1;
                        ctx.beginPath();
                        ctx.moveTo(0, y + 0.5);
                        ctx.lineTo(w, y + 0.5);
                        ctx.stroke();
                    }
                    // 确保 0 的刻度一定显示
                    const y0 = valueToY(editParam, 0, h);
                    ctx.fillText(formatAxisMark(0, editParam), 6, y0);
                } else if (isDynParam(editParam)) {
                    // 动态（倍率域）：步进候选与 GL 侧的 resolveAxisStep("level")
                    // 同一套；强线落在每个整数倍率（1.0 = 0 dB、2.0 = +6 dB…）。
                    // 【内核模式说明】本分支在 GL 接管后不可达（skipAxisCanvas
                    // 恒为 true），保留仅为维持"两条路径逐值等价"的测试基准与
                    // WebGL2 不可用时的最后参照。
                    const range = vMax - vMin;
                    const candidates = [1.0, 0.5, 0.25, 0.1, 0.05, 0.025, 0.01];
                    let chosen = candidates[candidates.length - 1];
                    for (const c of candidates) {
                        const count = Math.ceil(range / c) + 1;
                        if (count >= 5 && count <= 12) {
                            chosen = c;
                            break;
                        }
                    }
                    const firstMark = Math.ceil((vMin - 1e-9) / chosen) * chosen;
                    for (let m = firstMark; m <= vMax + chosen * 0.01; m += chosen) {
                        const y = valueToY(editParam, m, h);
                        // 强线：整倍率值（容差吸收步进累加的浮点残差），与 GL
                        // 侧 buildAxisMarkInstances 的 level 口径逐字一致。
                        const isStrong = Math.abs(m - Math.round(m)) < 1e-9;
                        ctx.fillText(formatAxisMark(m, editParam), 6, y);
                        ctx.strokeStyle = colors.tensionLine;
                        ctx.lineWidth = isStrong ? 1.25 : 1;
                        ctx.beginPath();
                        ctx.moveTo(0, y + 0.5);
                        ctx.lineTo(w, y + 0.5);
                        ctx.stroke();
                    }
                } else {
                    // 回退：使用常规的“nice”步长
                    const niceStep = niceAxisStep(span, 4);
                    const firstMark = Math.ceil(vMin / niceStep) * niceStep;
                    for (let m = firstMark; m <= vMax + niceStep * 0.01; m += niceStep) {
                        const y = valueToY(editParam, m, h);
                        ctx.fillText(formatAxisMark(m, editParam), 6, y);
                        ctx.strokeStyle = colors.tensionLine;
                        ctx.lineWidth = 1;
                        ctx.beginPath();
                        ctx.moveTo(0, y + 0.5);
                        ctx.lineTo(w, y + 0.5);
                        ctx.stroke();
                    }
                }
            }
        }
    }

    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // 【阶段 2 Task 6】主画布内容缓存：签名未变则整张跳过（含清屏）。
    // 缓存按**画布元素**登记（面板重建画布 / StrictMode 双挂载会换元素）。
    // 比较按 `Object.is` 逐项进行——对象 / 数组项比引用，绝不字符串化（见
    // `mainCanvasSignature.ts` 对缺陷 #4 的说明）。
    //
    // 【为什么还要比对 backing store 尺寸】dock 重挂 / WebGL 上下文丢失 / 画布
    // 尺寸重置都会清空 backing store，而**画布元素本身可能还是同一个**（WeakMap
    // 键不变）、内容签名也完全相同。只比签名就会在 return 处跳过清屏与重绘，
    // 主画布永久空白，直到下次滚动/缩放。尺寸为 0 也说明 backing store 尚未就绪。
    const backingReady =
        canvas.width > 0 &&
        canvas.height > 0 &&
        canvas.width === mainCanvasBacking.get(canvas)?.width &&
        canvas.height === mainCanvasBacking.get(canvas)?.height;
    if (mainContentSignature !== undefined && backingReady) {
        if (isSameMainCanvasSignature(mainContentSignature, mainCanvasCache.get(canvas))) return;
    }
    if (mainContentSignature !== undefined) {
        mainCanvasCache.set(canvas, mainContentSignature);
    }
    mainCanvasBacking.set(canvas, { width: canvas.width, height: canvas.height });

    const { w, h } = viewSize;
    // 统一光栅化契约：此前这里用 Math.floor，而波形面用 Math.round，两者在
    // 半像素 DPR 下会差一整个物理像素；现在全部收敛到 rasterize()。
    const target = rasterize(canvas, w, h, window.devicePixelRatio || 1);
    ctx.setTransform(target.dpr, 0, 0, target.dpr, 0, 0);
    // 全物理清屏：round 向上取整时 CSS 尺寸清屏会在底部遗留残影
    // （贴底曲线/网格/选区带/播放头的颜色永久残留在画布最底边）。
    clearCanvasPhysical(ctx, target);

    // 所有 x 坐标 = axis.secToViewportPx(sec)，与时间线侧同一实现。
    // 帧 → 秒的换算系数（选区/剪贴板预览数据以帧为单位；帧栅格是工程级常量，
    // 与 BPM 无关）。
    // 注意：不构造 pxPerFrame —— 像素投影一律走 axis，帧先转 sec 再投影。
    const frameToSec = Math.max(1e-6, framePeriodMs) / 1000;

    // Horizontal grid lines
    //
    // 【已删除：Canvas2D 音高网格分支】该分支原先写作
    // `if (!skipGrid && editParam === "pitch") { … }`，但生产调用方
    // （`PianoRollPanel`）**恒传 `skipGrid: true`**——网格的唯一绘制者是 GL 静态层。
    // 因此整段（连同其中的音阶高亮：单音阶与 Tempo Map 分段两条路径）在生产环境
    // **不可达**，是死代码。
    //
    // 【为什么高亮不在这里保留一份】音阶高亮的旧实现只存在于本分支内，而本分支
    // 恒被跳过——于是按钮改 Redux 状态、画面却什么都不画（缺陷 #6）。它已迁到 GL
    // 网格层（`buildPitchGridInstances` 的 `scaleNotes` / `scaleHighlightRgba`），
    // 与网格线同层同源；在此留一份 Canvas2D 副本只会制造"两个绘制者"的分叉，
    // 而那正是本文件反复警告的类别。
    //
    // 【分段音阶】Tempo Map 在不同时间段换音阶时，GL 侧**按段**绘制：面板把各段的
    // 时间范围与音级写进 `PianoRollGridSpec.scaleSegments`，宿主用实时轴投影成视口 x
    // 后交给 `buildPitchGridInstances`。本文件不参与，理由同上（单一绘制者）。
    //
    // 非音高参数的刻度线仍在此绘制（它们的网格线归 GL，但下面三个分支是
    // Canvas2D 侧保留的回退路径，见各 `skip*` 参数的说明）。
    if (isChildPitchOffsetCentsParam(editParam)) {
        const view = paramViews[editParam] ?? { center: 0, span: 1 };
        const span = Math.max(1e-6, view.span);
        const vMin = view.center - span / 2;
        const vMax = view.center + span / 2;
        const step = 100;
        const start = Math.ceil(vMin / step) * step;

        for (let v = start; v <= vMax + step * 0.01; v += step) {
            const isStrong = Math.round(v) % 1200 === 0;
            const y = isStrong
                ? Math.round(valueToY(editParam, v, h) * dpr) / dpr
                : hairlineY(valueToY(editParam, v, h));
            ctx.strokeStyle = isStrong
                ? isDark
                    ? "rgba(255,255,255,0.14)"
                    : "rgba(0,0,0,0.16)"
                : isDark
                  ? "rgba(255,255,255,0.07)"
                  : "rgba(0,0,0,0.08)";
            ctx.lineWidth = isStrong ? strongW : hairlineW;
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(w, y);
            ctx.stroke();
        }
    } else if (isChildPitchOffsetDegreesParam(editParam)) {
        const view = paramViews[editParam] ?? { center: 0, span: 1 };
        const span = Math.max(1e-6, view.span);
        const vMin = view.center - span / 2;
        const vMax = view.center + span / 2;
        const step = 1;
        const start = Math.ceil(vMin / step) * step;

        for (let v = start; v <= vMax + step * 0.01; v += step) {
            const rounded = Math.round(v);
            const isStrong = rounded % 7 === 0;
            const y = isStrong
                ? Math.round(valueToY(editParam, v, h) * dpr) / dpr
                : hairlineY(valueToY(editParam, v, h));
            ctx.strokeStyle = isStrong
                ? isDark
                    ? "rgba(255,255,255,0.14)"
                    : "rgba(0,0,0,0.16)"
                : isDark
                  ? "rgba(255,255,255,0.07)"
                  : "rgba(0,0,0,0.08)";
            ctx.lineWidth = isStrong ? strongW : hairlineW;
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(w, y);
            ctx.stroke();
        }
    } else if (isChildFormantOffsetCentsParam(editParam)) {
        const view = paramViews[editParam] ?? { center: 0, span: 1 };
        const span = Math.max(1e-6, view.span);
        const vMin = view.center - span / 2;
        const vMax = view.center + span / 2;
        const step = 50;
        const start = Math.ceil(vMin / step) * step;

        for (let v = start; v <= vMax + step * 0.01; v += step) {
            const rounded = Math.round(v);
            const isStrong = rounded % 600 === 0;
            const y = isStrong
                ? Math.round(valueToY(editParam, v, h) * dpr) / dpr
                : hairlineY(valueToY(editParam, v, h));
            ctx.strokeStyle = isStrong
                ? isDark
                    ? "rgba(255,255,255,0.14)"
                    : "rgba(0,0,0,0.16)"
                : isDark
                  ? "rgba(255,255,255,0.07)"
                  : "rgba(0,0,0,0.08)";
            ctx.lineWidth = isStrong ? strongW : hairlineW;
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(w, y);
            ctx.stroke();
        }
    }

    // Selection (time band)：**已迁到 GL 场景层**（见下方说明），此处不再绘制。
    //
    // 【为什么必须搬走（这是一个真实缺陷的根因）】层序契约是「选区在曲线**之下**」
    // ——本段原本就写在曲线段之前，正是这个契约的体现。但曲线已迁上 GL，主画布
    // 与 GL 场景画布是**两张兄弟画布**：GL 场景画布的 DOM 顺序在前，主画布在后，
    // 浏览器按"后画的在上"合成。于是留在主画布上的选区块（8% 蓝填充）实际盖在了
    // GL 曲线之上，未被选中的参数线也在选区内泛蓝（用户报告："未被选择的参数线的
    // 下半部分染上了跟已选参数线一样的蓝色"）。
    //
    // 现在选区块与曲线**在同一张 GL 画布上按正确顺序绘制**：宿主先发选区块实例、
    // 再画曲线（见 `drawGlSelectionBand`）。这样层序不再依赖 DOM 顺序，也就不可能
    // 再被图层迁移反转——把"两个绘制者的相对层序"消解成"一个绘制者内部的调用顺序"。
    //
    // 【已知并接受的限制（与其余 skip* 图层一致）】WebGL2 运行期失败时选区块无人
    // 绘制，与本文件中键盘 / 网格 / 播放头 / 曲线的既有约定相同（见设计文档 §2.4）。

    // 【阶段 3】曲线归 GL 时整段跳过（见 skipCurves 说明）。
    //
    // 【为什么删掉了 `pitchAnalysisPending` 早退】它原本位于主画布缓存 set
    // **之后**却让这一帧什么也不画：一旦将来有调用方传 true，缓存会记下
    // "已画过"的签名，签名不变时曲线永久不再出现。而唯一调用方从未传过它
    // （恒 undefined），是纯死分支；删除比把它挪到缓存前更彻底。
    if (
        !skipCurves &&
        editParam === "pitch" &&
        referencePitchOverlays &&
        referencePitchOverlays.length > 0
    ) {
        referencePitchOverlays.forEach((overlay) => {
            const values = resolveSecondaryOverlayValues({
                orig: overlay.paramView.orig,
                edit: overlay.paramView.edit,
            });
            if (values.length < 2) return;
            ctx.save();
            ctx.strokeStyle = overlay.strokeColor;
            ctx.lineWidth = overlay.highlighted ? 3.2 : 2.6;
            ctx.setLineDash([]);
            drawCurveTimed({
                ctx,
                values,
                param: "pitch",
                w,
                h,
                startFrame: overlay.paramView.startFrame,
                stride: overlay.paramView.stride,
                framePeriodMs: overlay.paramView.framePeriodMs,
                axis,
                valueToY,
            });
            ctx.restore();
        });
    }

    // Clip 源音高参考线：每个**连续有声段**单独绘制。段已经由 clipPitchOverlay
    // 切好（唯一理由是静音），禁止在这里再跨静音把前后点连起来；也禁止在这里
    // 按别的理由再切一刀 —— 每段都是一条独立折线，切开就是可见的洞。
    if (!skipCurves && editParam === "pitch" && clipPitchOverlays && clipPitchOverlays.length > 0) {
        for (const overlay of clipPitchOverlays) {
            const visual = resolveClipPitchOverlayVisual(overlay);
            for (const run of overlay.runs) {
                const values = overlay.midiCurve.slice(run.startIndex, run.endIndexExclusive);
                if (values.length < 2) continue;
                const points = projectClipPitchPoints({
                    values,
                    startFrame: overlay.startFrame,
                    frameCount: overlay.frameCount,
                    sampleStartIndex: run.startIndex,
                    framePeriodMs: overlay.framePeriodMs,
                    axis,
                    valueToY: (value) => valueToY("pitch", value, h),
                });
                if (points.length < 2) continue;
                ctx.save();
                ctx.strokeStyle = resolveClipPitchOverlayColor(overlay.colorIndex, isDark);
                ctx.lineWidth = visual.lineWidthPx;
                // 与 GL 侧同口径：色值 alpha 恒为 1，透明度只由 visual.alpha 决定。
                ctx.globalAlpha = visual.alpha;
                ctx.setLineDash(visual.dash === null ? [] : [...visual.dash]);
                ctx.beginPath();
                for (let index = 0; index < points.length; index += 1) {
                    const point = points[index];
                    if (index === 0) ctx.moveTo(point.x, point.y);
                    else ctx.lineTo(point.x, point.y);
                }
                ctx.stroke();
                ctx.restore();
            }
        }
    }

    // Curves
    // 副参数曲线（半透明、细线，绘制在主参数曲线下方。
    if (!skipCurves && showSecondaryParam && secondaryParamIds.length > 0) {
        // 副参数曲线调色板：按主题给两套（浅色主题加深加浓，否则在白底上发飘）；
        // 琥珀成员换成玫红 —— 琥珀是编辑包络线的专属色相，避免撞色。
        const secondaryPalette = isDark
            ? [
                  "rgba(100, 200, 255, 0.62)",
                  "rgba(255, 110, 197, 0.62)",
                  "rgba(160, 120, 255, 0.62)",
                  "rgba(90, 220, 160, 0.62)",
              ]
            : [
                  "rgba(2, 132, 199, 0.75)",
                  "rgba(214, 44, 140, 0.72)",
                  "rgba(124, 58, 237, 0.72)",
                  "rgba(22, 163, 116, 0.75)",
              ];
        secondaryParamIds.forEach((paramId, index) => {
            const secondaryParamView = secondaryParamViews[paramId];
            if (
                !secondaryParamView ||
                Math.max(secondaryParamView.orig.length, secondaryParamView.edit.length) < 2
            ) {
                return;
            }
            const secondaryValues = resolveSecondaryOverlayValues({
                orig: secondaryParamView.orig,
                edit: secondaryParamView.edit,
            });
            const secondaryColor =
                paramId === "pitch"
                    ? "rgba(100, 200, 255, 0.65)"
                    : secondaryPalette[index % secondaryPalette.length];
            ctx.save();
            ctx.strokeStyle = secondaryColor;
            ctx.lineWidth = 2;
            ctx.setLineDash([]);
            drawCurveTimed({
                ctx,
                values: secondaryValues,
                param: paramId,
                w,
                h,
                startFrame: secondaryParamView.startFrame,
                stride: secondaryParamView.stride,
                framePeriodMs: secondaryParamView.framePeriodMs,
                axis,
                valueToY,
            });
            ctx.restore();
        });
    }

    if (paramView) {
        const editValues =
            liveEditOverride !== null && liveEditOverride.scope === paramWindowScope(paramView.key)
                ? projectLiveEdit(liveEditOverride, paramView)
                : paramView.edit;

        // 原线三态：absent 不画、stale 降透明度、ready 照常（见 resolveOrigState）。
        const origState = resolveOrigState(paramView);
        if (!skipCurves && paramView.orig.length >= 2 && origState !== "absent") {
            // original (dashed)
            ctx.save();
            if (origState === "stale") ctx.globalAlpha = 0.45;
            ctx.strokeStyle = colors.origCurve;
            ctx.lineWidth = 1.8;
            ctx.setLineDash(getFixedDashPattern(6, 6));
            drawCurveTimed({
                ctx,
                values: paramView.orig,
                param: editParam,
                w,
                h,
                startFrame: paramView.startFrame,
                stride: paramView.stride,
                framePeriodMs: paramView.framePeriodMs,
                axis,
                valueToY,
                // 相位锚在数据上：滚动时虚线跟着内容走，不在屏幕上重排。
                dashPhasePx: arcLengthPrefixPx({
                    values: paramView.orig,
                    startFrame: paramView.startFrame,
                    stride: paramView.stride,
                    framePeriodMs: paramView.framePeriodMs,
                    axis,
                    valueToY: (v) => valueToY(editParam, editParam === "pitch" ? v + 0.5 : v, h),
                }),
            });
            ctx.restore();
        }

        if (!skipCurves && editValues.length >= 2) {
            // edited (solid)
            ctx.save();
            ctx.strokeStyle = colors.editCurve;
            ctx.lineWidth = 2.6;
            ctx.setLineDash([]);
            drawCurveTimed({
                ctx,
                values: editValues,
                param: editParam,
                w,
                h,
                startFrame: paramView.startFrame,
                stride: paramView.stride,
                framePeriodMs: paramView.framePeriodMs,
                axis,
                valueToY,
            });
            ctx.restore();
        }

        // 选区内曲线高亮：在每一段选区范围内用亮蓝色加粗重绘编辑曲线。
        // 多段用同一条路径（nonzero 填充规则取并集）一次 clip，避免逐段重绘整条曲线。
        if (!skipCurves && selection && selection.length > 0 && editValues.length >= 2) {
            ctx.save();
            ctx.beginPath();
            for (const range of selection) {
                // 边界取**切点**（两帧中间）：与 GL 的选区带同口径，见 paramSelection。
                const x0 = secToViewportPx(axis, frameRangeStartCut(range) * frameToSec);
                const x1 = secToViewportPx(axis, frameRangeEndCut(range) * frameToSec);
                ctx.rect(x0, 0, x1 - x0, h);
            }
            ctx.clip();

            ctx.strokeStyle = colors.selectionCurve;
            ctx.lineWidth = 3.6;
            ctx.setLineDash([]);
            drawCurveTimed({
                ctx,
                values: editValues,
                param: editParam,
                w,
                h,
                startFrame: paramView.startFrame,
                stride: paramView.stride,
                framePeriodMs: paramView.framePeriodMs,
                axis,
                valueToY,
            });
            ctx.restore();
        }

        // 剪贴板预览曲线：按「剪贴板 → 目标选区」映射逐段渲染半透明虚线。
        // 与粘贴共用 paramClipboardMapping 的唯一映射规则，因此断层处不会画线
        // （既不会压缩成连续曲线、也不会填平断层），预览即最终落盘结果。
        if (
            !skipCurves &&
            clipboardPreview &&
            selection &&
            selection.length > 0 &&
            clipboardPreview.param === editParam
        ) {
            const frameRanges = selectionToFrameRanges(selection);
            const spans = clipboardPreviewSpans({
                targetRanges: frameRanges,
                clipboard: clipboardPreview,
                targetFramePeriodMs: paramView.framePeriodMs,
            });
            if (spans.length > 0) {
                ctx.save();
                // 预览与选区高亮同用青蓝色相（虚线+降不透明度区分），
                // 不再占用琥珀色相 —— 琥珀属于编辑包络线本体。
                ctx.strokeStyle = isDark ? "rgba(100, 200, 255, 0.55)" : "rgba(0, 116, 200, 0.60)";
                ctx.lineWidth = 2;
                ctx.setLineDash(getFixedDashPattern(4, 4));
                for (const span of spans) {
                    const fp = Math.max(1e-6, span.framePeriodMs);
                    ctx.beginPath();
                    let started = false;
                    for (let i = 0; i < span.values.length; i++) {
                        const tSec = span.startSec + (i * fp) / 1000;
                        const x = secToViewportPx(axis, tSec);
                        const rawValue = span.values[i] ?? 0;
                        const mappedValue = editParam === "pitch" ? rawValue + 0.5 : rawValue;
                        const y = valueToY(editParam, mappedValue, h);
                        if (!started) {
                            ctx.moveTo(x, y);
                            started = true;
                        } else {
                            ctx.lineTo(x, y);
                        }
                    }
                    ctx.stroke();
                }
                ctx.restore();
            }
        }

        if (paramMorphOverlays && paramMorphOverlays.length > 0) {
            for (const overlay of paramMorphOverlays) {
                drawParamMorphOverlay({
                    ctx,
                    overlay,
                    editParam,
                    framePeriodMs: paramView.framePeriodMs,
                    axis,
                    h,
                    valueToY,
                    isDark,
                });
            }
        }
    }

    if (overlayText) {
        ctx.save();
        ctx.fillStyle = colors.overlayTextColor;
        ctx.font = `12px ${resolvedFontFamily}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(overlayText, w / 2, h * 0.88);
        ctx.restore();
    }

    // Playhead（统一用 sec 坐标系）
    //
    // 设备像素对齐（与 56238d45 网格修复同法，遵循 timelineAxis 强制约束 3
    // 「描边必须经 snapPx/strokePx 对齐」）：旧写法 `lineWidth=1 + x+0.5` 是
    // dpr=1 时代的整像素技巧 —— 分数 DPR（125%/150%）下 1 CSS px = 1.25/1.5
    // 物理像素，且 +0.5 不再对齐设备像素边界，播放头每帧重绘时覆盖的物理
    // 像素数随落点相位变化，就是画布版"播放时粗细不一"。
    // 修正：线宽取整物理像素；奇数物理像素宽的居中描边由 strokePx 补半个
    // 设备像素，使线体恰好覆盖整数个设备列。
    // 【阶段 2 Task 6】GL 叠加层接管后跳过（见 skipPlayhead 说明）。对齐逻辑已在
    // `pianoRollKernelHost.rebuildOverlayGeometry` 里逐字复刻，两者不可分叉。
    //
    // 特殊说明（颜色必须归一化）：`colors.playheadLine` 是指向 `--qt-playhead` 的
    // **CSS 变量**，而 Canvas2D 的 `strokeStyle` **不解析 `var(...)`**——赋一个非法
    // 值会被浏览器**静默忽略**、沿用上一次的描边色（不报错，表现为播放头串色）。
    // 本分支当前不可达（`skipPlayhead` 恒为 true），但一旦有人打开它就会踩到，
    // 因此这里显式过一遍 `normalizeCssColor`（与 GL 侧同一个归一化函数）。
    if (!skipPlayhead) {
        const phWidthPx = wholeDevicePxLength(1, axis.dpr);
        const phx = strokePx(axis, secToViewportPx(axis, playheadSec), phWidthPx);
        ctx.strokeStyle = normalizeCssColor(colors.playheadLine);
        ctx.lineWidth = phWidthPx;
        ctx.beginPath();
        ctx.moveTo(phx, 0);
        ctx.lineTo(phx, h);
        ctx.stroke();
    }
}
