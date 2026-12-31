/**
 * 参数编辑器内核 · 曲线采样点投影（纯函数）
 *
 * 【主要内容】
 * 把一条参数曲线的**采样值序列**投影为视口坐标点序列，复刻 `render.ts` 的
 * `drawCurveTimed` 循环语义：帧 → 秒 → 视口 x，以及值 → 视口 y（pitch 曲线带
 * `+0.5` 半音偏移）。
 *
 * 【作用】
 * 阶段 3 把曲线搬上 GL 后，几何构建需要"先得到点序列"这一步。把它抽成纯函数
 * 有两个好处：一是可在 node 环境完整单测（GL 与 Canvas2D 两条路径共用同一份投影，
 * 杜绝分叉）；二是让"只返回可见点"这个契约显式化——它直接决定虚线相位是否正确
 * （见下）。
 *
 * 【为什么必须只返回**可见**点（而不是整条曲线）】
 * 采样点数可能上万（实测最小缩放下视口覆盖 466 秒），每帧把整条曲线投影成
 * 顶点是纯粹的浪费；只投影可见段是性能契约，与虚线相位无关。
 *
 * 【虚线相位锚在**数据**上，不锚在视口上】
 * 返回值额外带一个 `dashPhasePx`：曲线起点到首个可见点的**真实弧长**（相邻
 * 采样点的欧氏距离之和，含纵向走势）。调用方把它作为弧长累加的初值，于是
 * `mod(along + phase, period)` 的零点始终落在曲线自身起点上 —— 横向滚动时
 * 相位与 `along` 同步变化、其和不变，虚线在屏幕上是"跟着内容移动"，而不是
 * 原地重排。
 *
 * 历史契约恰好相反：早期要求"弧长从索引 0（首个可见点）开始累加"，理由是
 * 与 Canvas2D 的 `lineDashOffset = 0` 对齐。那其实是把 Canvas2D 的缺陷当成了
 * 目标 —— 相位从视口左缘重启，滚动时虚线就会"蠕动"。现在 GL 路径按数据锚定，
 * Canvas2D 路径经 `lineDashOffset` 做同样的补偿，两条路径观感一致。
 *
 * 【与其他模块的关系】
 * - 上游：面板提供的曲线采样值 + `TimelineAxis` + `valueToY`。
 * - 下游：`renderKernel/gl/polylineGeometry`（点 → 三角形）。
 * - 独立性：纯函数，不依赖 DOM / WebGL / React。
 */

import {
    secToViewportPx,
    viewportEndSec,
    viewportStartSec,
    type TimelineAxis,
} from "../../../renderKernel/timelineAxis";
import { framesToTime } from "../../utils";

/** 投影参数（与 `drawCurveTimed` 的入参一一对应）。 */
export interface CurvePointsArgs {
    /** 采样值（pitch 为 MIDI，其余为参数内部值）。 */
    readonly values: readonly number[];
    /** 参数名（决定是否施加 pitch 的 `+0.5` 偏移）。 */
    readonly param: string;
    /** 首个采样值对应的帧号。 */
    readonly startFrame: number;
    /** 采样步长（帧）。 */
    readonly stride: number;
    /** 每帧时长（毫秒）。 */
    readonly framePeriodMs: number;
    /** 统一投影。 */
    readonly axis: TimelineAxis;
    /** 值 → 视口 y 的投影（宽度无关，由调用方按当前视口高绑定）。 */
    readonly valueToY: (value: number) => number;
    /** 视口高度（CSS px），仅用于把投影结果限制在合理范围（可省略）。 */
    readonly heightPx?: number;
    /**
     * 是否需要 `dashPhasePx`（只有虚线图层会用它）。
     *
     * 【为什么需要】相位要求扫描「曲线起点 → 首个可见点」的整段前缀；实线图层
     * 拿到这个值也没有任何消费者。最小缩放下窗口可有 6 万点，而可见区只占三分之一
     * —— 不传 `false` 时每个实线图层每帧都要白算几万次投影。缺省 `true` 保持
     * 既有调用方（含测试）的逐值行为。
     */
    readonly needsDashPhase?: boolean;
}

/** 一个视口坐标点。 */
export interface CurvePoint {
    readonly x: number;
    readonly y: number;
}

/**
 * 投影结果：可见点序列 + 虚线相位的起始弧长。
 *
 * 【为什么要把 `dashPhasePx` 一起返回】虚线相位必须锚在**数据**上（曲线的
 * 绝对起点），而不是锚在"当前第一个可见点"上 —— 后者会随滚动变化，于是
 * 横向滚动时虚线的线段看起来在"蠕动"（用户看到的就是这个现象）。
 *
 * 见 `projectCurvePoints` 文件头的历史说明：早期的契约"只返回可见点、弧长
 * 从 0 累加"刻意复刻了 Canvas2D 的 `lineDashOffset = 0` 行为，把"相位从视口
 * 左缘重启"当成了要对齐的目标。那其实是 Canvas2D 路径自身的缺陷，不该被
 * GL 路径继承。
 */
export interface CurvePointsResult {
    /** 可见点序列（视口坐标）。 */
    readonly points: CurvePoint[];
    /**
     * 曲线起点到**首个可见点**的弧长（CSS px，沿曲线真实长度计，含纵向
     * 走势）。用它作为虚线相位的初值：相邻两点的弧长只依赖它们各自的
     * 内容坐标（x 差与 scrollLeft 无关、y 差与滚动无关），因此**滚动时
     * 本值恒定**；缩放（pxPerSec）变化时会变，那是符合预期的（曲线在屏幕
     * 上的长度本身就变了）。
     *
     * 必须用弧长而不是水平距离：下游 `v_along` 是真实弧长（含纵向段），
     * 相位补偿若只算水平分量，陡峭曲线（如音高跳音）的相位误差会随滚动
     * 累积 —— 虚线照样蠕动。
     */
    readonly dashPhasePx: number;
}

/**
 * 把曲线采样值投影为**可见**点序列。
 *
 * 流程（与 `drawCurveTimed` 逐行等价）：
 * 1. 由 `axis` 取可见时间区间 `[start, end]`；
 * 2. 逐采样点算帧 → 秒；超过右缘即 **break**（采样点时间单调递增，无需继续）；
 *    早于左缘则 **跳过**（对应原实现的 `started = false; continue`）；
 * 3. 视口 x 一律经 `secToViewportPx`；
 * 4. y 经 `valueToY`，其中 pitch 参数先加 0.5（MIDI 值 N 画在 N 键中心）。
 *
 * 特殊说明 1：**返回值只含可见点**，索引 0 即"子路径起点"（见文件头）。
 *
 * 特殊说明 2：采样点数可能上万（实测可见约 1650 点），因此实现里不做任何逐点
 * 对象以外的分配；调用方若需要更高性能可复用输出数组（当前未做，属于过早优化）。
 *
 * 特殊说明 3：非有限值（NaN / Infinity）会被**跳过**而不是产出 NaN 点。设计上
 * 应不会出现，但一旦出现 NaN 会让整条折线的顶点缓冲失效（整层消失），
 * 因此这里按"安全侧"处理。
 *
 * @param args 投影参数。
 * @returns 可见点序列；无可见点或采样不足 2 点时为空数组。
 */
export function projectCurvePoints(args: CurvePointsArgs): CurvePointsResult {
    const { values, param, startFrame, stride, framePeriodMs, axis, valueToY } = args;
    if (values.length < 2) return { points: [], dashPhasePx: 0 };

    const fp = Math.max(1e-6, framePeriodMs);
    const step = Math.max(1, Math.floor(stride));
    const visibleStartSec = viewportStartSec(axis);
    const visibleEndSec = viewportEndSec(axis);
    const isPitch = param === "pitch";
    const needsDashPhase = args.needsDashPhase !== false;

    /** 采样下标 → 秒（只依赖采样栅格，与视口无关）。 */
    const frameToSec = (index: number): number => framesToTime(startFrame + index * step, fp);

    /*
     * 首个可见下标：`frameToSec` 关于下标严格单调，二分即可跳过整段窗口外前缀。
     * 旧实现从 0 开始逐点投影（只为给虚线算相位），最小缩放下每层每帧扫几万点。
     */
    let firstVisible = 0;
    if (frameToSec(0) < visibleStartSec) {
        let lo = 0;
        let hi = values.length; // 半开区间：第一个满足 tSec >= visibleStartSec 的下标
        while (lo < hi) {
            const mid = (lo + hi) >> 1;
            if (frameToSec(mid) < visibleStartSec) lo = mid + 1;
            else hi = mid;
        }
        firstVisible = lo;
    }

    /**
     * 相位 = 曲线起点到**首个可见点**的前缀弧长。
     *
     * 逐点累加：相邻采样点的距离 = hypot(Δx, Δy)，其中 Δx 由两点的内容坐标
     * 之差给出（scrollLeft 相减抵消）、Δy 只依赖采样值 —— 因此每段距离与滚动
     * 无关，前缀和（即本相位）滚动时恒定。这正是"虚线跟着内容走"的根据。
     *
     * 【为什么只累加到首个可见点为止】首个可见点之后的前缀由宿主的 `along`
     * 累加接管（`v_along + u_dashPhase` 恰好等于该点相对曲线起点的绝对弧长）。
     * 两段用同一套"相邻采样点欧氏距离"口径，缩放/滚动下连续一致。
     *
     * 【为什么只在需要时算】实线图层没有相位消费者（见 `needsDashPhase`）。
     */
    let dashPhasePx = 0;
    if (needsDashPhase) {
        let havePrev = false;
        let prevX = 0;
        let prevY = 0;
        for (let i = 0; i <= firstVisible && i < values.length; i += 1) {
            const tSec = frameToSec(i);
            const x = secToViewportPx(axis, tSec);
            const rawValue = values[i] ?? 0;
            const y = valueToY(isPitch ? rawValue + 0.5 : rawValue);
            if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
            if (havePrev) dashPhasePx += Math.hypot(x - prevX, y - prevY);
            prevX = x;
            prevY = y;
            havePrev = true;
        }
    }

    const out: CurvePoint[] = [];
    for (let i = firstVisible; i < values.length; i += 1) {
        const tSec = frameToSec(i);
        // 右缘之后：采样时间单调递增，直接结束（与 drawCurveTimed 的 break 一致）
        if (tSec > visibleEndSec) break;

        const x = secToViewportPx(axis, tSec);
        const rawValue = values[i] ?? 0;
        const y = valueToY(isPitch ? rawValue + 0.5 : rawValue);
        const finite = Number.isFinite(x) && Number.isFinite(y);

        // 左缘之前：不产出子路径（与 started=false; continue 一致）
        if (tSec >= visibleStartSec && finite) {
            out.push({ x, y });
        }
    }
    // 无可见点时相位无锚，按 0 返回（调用方本就不会绘制空序列）。
    return { points: out, dashPhasePx: out.length > 0 ? dashPhasePx : 0 };
}

/**
 * 剪贴板预览曲线的**专属**投影（它不走 `drawCurveTimed`）。
 *
 * 流程（与 `render.ts:1150-1170` 的循环逐行等价）：从**选区起点**开始，按
 * `framePeriodMs` 的**原始帧距**依次排列每个采样值，超过选区终点即停止。
 *
 * 【为什么不能复用 `projectCurvePoints`】两者的时间基准不同：
 * - 普通曲线：`framesToTime(startFrame + i * stride, fp)`，从**曲线自身起点**推算；
 * - 剪贴板预览：`selStartSec + i * cbFp / 1000`，从**选区起点**推算，且忽略
 *   `startFrame` / `stride`（数据是刚复制的片段，直接按原始帧距铺开）。
 * 混用会让预览曲线整体平移 `selStartSec − curveStartSec`，即"粘贴后曲线跳到别处"。
 *
 * 特殊说明：本函数**不做**视口裁剪（原实现也不做）——它依赖选区裁剪，
 * 而选区可能比视口窄。因此返回的点可能落在视口外，由 GL 侧统一裁剪。
 *
 * @param args 投影参数。
 * @returns 预览点序列（视口坐标）；采样不足 2 点或选区非法时为空数组。
 */
export function projectClipboardPreviewPoints(args: {
    readonly values: readonly number[];
    readonly param: string;
    readonly framePeriodMs: number;
    readonly selStartSec: number;
    readonly selEndSec: number;
    readonly axis: TimelineAxis;
    readonly valueToY: (value: number) => number;
}): CurvePoint[] {
    const { values, param, framePeriodMs, selStartSec, selEndSec, axis, valueToY } = args;
    if (values.length < 2) return [];
    if (!(selEndSec > selStartSec)) return [];
    const fp = Math.max(1e-6, framePeriodMs);
    const isPitch = param === "pitch";

    const out: CurvePoint[] = [];
    for (let i = 0; i < values.length; i += 1) {
        // 不缩放、不套用 stride：直接按原始帧间距排列（与原实现一致）
        const tSec = selStartSec + (i * fp) / 1000;
        if (tSec > selEndSec) break;
        const x = secToViewportPx(axis, tSec);
        const rawValue = values[i] ?? 0;
        const y = valueToY(isPitch ? rawValue + 0.5 : rawValue);
        if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
        out.push({ x, y });
    }
    return out;
}

/**
 * Clip 源音高参考线的单段投影。
 *
 * 【时间基准是工程帧，不是连续秒】曲线第 i 个采样对应工程帧
 * `startFrame + i`（`startFrame = round(clip.startSec·1000/fp)`）。这与
 * `pv.orig`（整条工程的一维帧数组）、参数块投影（`toFrame`）、选区帧区间
 * 是同一个坐标系；按 `curveStartSec + i·fp` 落笔会让每条 Clip 各偏一个
 * 亚帧相位（≤2.5 ms），放大到 0.5 s 视口时就是 8~9 px 的可见错位。
 *
 * 每一段只包含一段连续有声帧（无声帧由 clipPitchOverlay 提前切段），这里
 * 只负责把一段采样按原始帧距投影到视口。
 *
 * @param args 投影参数。
 * @returns 可见点序列；采样不足 2 点或非有限入参时为空数组。
 */
export function projectClipPitchPoints(args: {
    /** 当前段的有声 MIDI 值（已剔除无声帧）。 */
    readonly values: readonly number[];
    /** 曲线第 0 个采样所在的工程帧。 */
    readonly startFrame: number;
    /** 所属 Clip 的工程帧数（右边界，开区间）。 */
    readonly frameCount: number;
    /** 当前段第一个值在完整曲线中的下标。 */
    readonly sampleStartIndex?: number;
    /** WORLD 帧周期（毫秒）。 */
    readonly framePeriodMs: number;
    /** 统一投影。 */
    readonly axis: TimelineAxis;
    /** 值 → 视口 y 的投影。 */
    readonly valueToY: (value: number) => number;
}): CurvePoint[] {
    const {
        values,
        startFrame,
        frameCount,
        sampleStartIndex = 0,
        framePeriodMs,
        axis,
        valueToY,
    } = args;
    if (values.length < 2) return [];
    if (!Number.isFinite(startFrame) || !Number.isFinite(frameCount)) return [];
    const fp = Math.max(1e-6, framePeriodMs);
    const endFrame = startFrame + frameCount;
    const rightLimitPx = axis.viewportWidthPx + 10;
    const leftLimitPx = -10;
    const out: CurvePoint[] = [];
    for (let i = 0; i < values.length; i += 1) {
        const frame = startFrame + sampleStartIndex + i;
        // 超出 Clip 的工程帧区间即停：Clip 之外不属于这条曲线。
        if (frame >= endFrame) break;
        const midi = values[i];
        if (midi == null || !Number.isFinite(midi)) continue;
        // 段内不应出现无声帧；出现时立即停止，绝不跨过它连线。
        if (midi <= 0) break;
        const x = secToViewportPx(axis, framesToTime(frame, fp));
        if (x > rightLimitPx) break;
        if (x < leftLimitPx) continue;
        const y = valueToY(midi + 0.5);
        if (!Number.isFinite(y)) continue;
        out.push({ x, y });
    }
    return out;
}
