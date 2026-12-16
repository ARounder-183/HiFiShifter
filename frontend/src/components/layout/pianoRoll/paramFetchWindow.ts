import { timeToFrame } from "./utils";

/**
 * 参数曲线取数窗口：保证请求范围始终覆盖当前可见区，且**采样点数有上界**。
 *
 * 【为什么需要它】旧实现把 frameCount 固定钳到 200_000（5ms 帧周期 = 1000s），
 * 而请求窗口按“可见区 + 两侧各一屏”计算。宽视口 / 最小缩放时 3×visibleDur
 * 会超过 1000s，窗口右端落在可见区右端之前，后段曲线没有数据。初始滚动时
 * 窗口从 0 开始还能盖住；滚远之后就会看到“后边的参数线消失”。
 *
 * 【预算策略】不设固定的 200k 下限：普通视口仍按 3× 可见区取数，保持旧行为
 * 与 IPC 体积；只有可见区本身接近 / 超过 1M 帧时才把预算抬到可见区大小。
 * 因而“窗口覆盖可见区”永远优先于“窗口大小上限”。
 *
 * 【为什么还要 stride】覆盖可见区与「一次搬多少点」是两件事：缩放到最小时
 * 可见区可以是 320 000 帧（1600px @ 1px/s），逐帧取数就是每个参数 32 万个
 * float，三个参数 ≈ 1.3 M 个值加 JSON 文本 —— 全部在主线程上解析。
 * 因此**请求侧降采样**：基础窗口不变，采样步长按预算放大。后端本来就支持
 * `stride`（从 `start_frame` 起每隔 stride 帧取一个值），前端此前永远传 1。
 *
 * 【不变量】返回窗口必须满足：
 *   startFrame <= visibleStartFrame
 *   且 startFrame + (requestCount − 1) × stride >= visibleEndFrame
 *   且 requestCount <= MAX_PARAM_FRAMES
 */
const MAX_FRAME_BUDGET = 1_000_000;

/**
 * 单次 `get_param_frames` 的采样点数上限。
 *
 * 【为什么是 24 000】一条曲线每次回包要跨 IPC 传 `orig` 与 `edit` 两份数组；
 * 主参数 + 次参数 + 参考轨同时取数时，一次往返就是三份。现场实测整工程缩放
 * （108 条 / 332 s）下出站 **48 MB / 60 s（约 800 KB/s）**，WebView 主线程被
 * JSON 解析与 GL 几何重建压住，出现过 25.7 s 的 `ui.stall`（最后一次动作正是
 * `pianoroll.fetch`）。
 *
 * 24 000 个点在 1600 px 视口上是每像素 15 个 —— 屏幕上不可能分辨更多。真正
 * 需要逐帧精度的只有**编辑热点**（选区 / 播放头附近），那里窗口本身很小、
 * stride 自然是 1。
 */
export const MAX_PARAM_FRAMES = 24_000;

/**
 * 「基础帧数 + 采样点数上限」→ 采样步长与真实请求点数。
 *
 * 【为什么单独成一个函数】全仓有两处按预算降采样：参数编辑器的可见窗口
 * （本文件）与响度快照的整条工程（`useLoudnessCurves`）。两处的**上限**不同是
 * 合理的（视口与整工程的体积目标不同），但**算法**必须只有一份 —— 两份各写一遍
 * 时，一份用 `ceil` 一份用 `floor`、一份保底 1 一份不保底，症状是"某一条曲线
 * 偶尔少最后一帧"，没有任何报错。
 *
 * 不变量：`requestCount = ceil(frameCount / stride)` 且
 * `(requestCount − 1) × stride >= frameCount − 1`（最后一帧一定被采到）。
 */
export function planParamStride(
    frameCount: number,
    maxFrames: number,
): { readonly stride: number; readonly requestCount: number } {
    const frames = Math.max(1, Math.floor(Number.isFinite(frameCount) ? frameCount : 1));
    const cap = Math.max(1, Math.floor(Number.isFinite(maxFrames) ? maxFrames : 1));
    const stride = Math.max(1, Math.ceil(frames / cap));
    const requestCount = Math.max(1, Math.ceil(frames / stride));
    return { stride, requestCount };
}

export interface ParamFetchWindow {
    readonly startFrame: number;
    /** 基础帧数（覆盖可见区 + 两侧余量）。 */
    readonly frameCount: number;
    /** 采样步长（基础帧）：1 = 逐帧。 */
    readonly stride: number;
    /** 实际请求的采样点数 = ceil(frameCount / stride)。 */
    readonly requestCount: number;
}

export function resolveParamFetchWindow(args: {
    readonly visibleStartSec: number;
    readonly visibleEndSec: number;
    readonly framePeriodMs: number;
}): ParamFetchWindow {
    const fp = Math.max(1e-6, Number.isFinite(args.framePeriodMs) ? args.framePeriodMs : 5);
    const visibleStartSec = Number.isFinite(args.visibleStartSec)
        ? Math.max(0, args.visibleStartSec)
        : 0;
    const visibleEndSec = Number.isFinite(args.visibleEndSec)
        ? Math.max(visibleStartSec, args.visibleEndSec)
        : visibleStartSec;

    const visibleStartFrame = Math.max(0, timeToFrame(visibleStartSec, fp));
    const visibleEndFrame = Math.max(visibleStartFrame, timeToFrame(visibleEndSec, fp));
    const visibleFrames = visibleEndFrame - visibleStartFrame + 1;

    // 3 倍可见区：中间是可见区，两侧各留一屏余量，供滚动时复用。
    const desiredFrames = visibleFrames * 3;
    // 预算上限只在“可见区本身装得下”时生效；可见区超过 1M 帧时，
    // 必须让 frameCount 跟着可见区长大，否则覆盖不变量不成立。
    const frameCount = Math.max(
        visibleFrames,
        Math.min(desiredFrames, Math.max(MAX_FRAME_BUDGET, visibleFrames)),
    );

    // 把余量均分到两侧；start 被 0 钳住时余量全部落在右侧，仍然覆盖可见区。
    const marginBefore = Math.floor((frameCount - visibleFrames) / 2);
    const startFrame = Math.max(0, visibleStartFrame - marginBefore);

    /*
     * 步长取整到整数帧：后端按 `start + i × stride` 取样，非整数会让采样点
     * 落在两个帧之间，而回包里的 `start_frame` 只能表达整数。
     */
    const { stride, requestCount } = planParamStride(frameCount, MAX_PARAM_FRAMES);

    return { startFrame, frameCount, stride, requestCount };
}
