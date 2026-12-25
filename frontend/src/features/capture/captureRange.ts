/**
 * 捕获中的工程秒区间 —— 时间轴与参数编辑器**共用的唯一来源**。
 *
 * 【域】这里的所有帧号/秒数都是**工程内容帧域**：与最终 Clip 的 `start_sec`、
 * `length_sec` 同源。后端 `capture_status` 不再用 UI 播放头修正量改写它们
 * （VEGAS 的 `ui_playhead_offset` 只属于 `visualPlayheadBus` 的实时播放头）。前端
 * **不要**再减任何 offset；`visualPlayheadSec` 只允许延长最后一段的右缘，绝不参与
 * 带子起点。
 *
 * 【为什么它必须与"某一层组件"解耦】捕获范围在插件里是**主工作面**（参数编辑器）
 * 也要看到的信息，而两个面板可能不在同一时刻可见（并列标签页）。把这段换算藏在
 * 时间轴那一层里，参数编辑器就永远看不到它 —— 用户只开着参数编辑器时，捕获过程中
 * 界面上完全没有任何东西在动。
 *
 * 【为什么是派生函数而不是第二个 store】真值已经在 `captureStore` 里（`capture` 与
 * `span` 两组帧号）。再开一份状态就必须有第二个发布点，而两个发布点必然会有先后
 * 与遗漏 —— 表现为"时间轴上的带子在动、参数编辑器里的不动"。派生 + 订阅同一份快照
 * 在结构上排除了这种分叉。
 */
import { useSyncExternalStore } from "react";

import { frameToSec, type CaptureStatus } from "./captureApi";
import { POLL_MS, getCaptureSnapshot, subscribeCapture } from "./captureStore";
import { frontendLog } from "../../services/frontendLog";

export { subscribeCapture };

/** 一段已经录到的工程秒区间。 */
export interface CaptureBand {
    startSec: number;
    endSec: number;
}

/**
 * 捕获中的工程秒区间**列表**（`null` = 当前没有在捕获）。
 *
 * 【为什么是列表而不是一个区间】用户在捕获过程中可以把播放光标跳到任意位置再继续
 * 录。并集会把"录了 0..3 秒、跳到 30 秒、又录了 30..33 秒"画成一条 0..33 秒的连续
 * 带子 —— 中间 27 秒其实什么都没录到。带子必须逐段画。
 */
export interface CaptureBands {
    bands: CaptureBand[];
    /** 当前位置（工程秒）：捕获中唯一"在动"的东西。 */
    positionSec: number;
    /** 带右缘允许领先的最大秒数（由后端块长自适应）。 */
    leadSec: number;
}

/**
 * 捕获带右缘允许**领先**后端读数的最大秒数。
 *
 * 【为什么需要上界】视觉播放头自带 100 ms 外推；轮询到达时它会跳回真实值。留 3 倍
 * 余量既能让带子与光标重合，又不会在前向 seek 之后把带子画进空洞。
 */
export const MAX_LEAD_SEC = Math.max(0.3, (2.5 * POLL_MS) / 1000);

/**
 * 损坏载荷的防御：工程内容帧不可能是负数。夹到 0 只是最后一道显示安全网，
 * 不承担任何坐标修正 —— 正确性来自后端不再做第二次 offset 减法。
 */
function sanitizeProjectFrame(frame: number): number {
    if (Number.isFinite(frame) && frame >= 0) return frame;
    frontendLog("warn", "[capture] invalid project-domain frame clamped to 0", { frame });
    return 0;
}

/**
 * 从一次状态快照里取出捕获区间列表。
 *
 * 【为什么 `positionSec` 只延长**最后一段**】后端报的 `endFrame` 是"已封口段的右端"，
 * 而当前段的样本还在往里写 —— 只看 `endFrame` 会让带子在每个段边界上"停一下再跳"，
 * 看起来像卡住了。但把这个 `max` 应用到**每一段**就会让跳播之后所有历史段的右端都被
 * 拉到当前位置，等于又并成一整条 —— 那正是本函数要避免的错误。
 */
export function deriveCaptureBands(
    status: CaptureStatus | null,
    visualPlayheadSec?: number,
): CaptureBands | null {
    const capture = status?.capture ?? null;
    if (capture === null) return null;
    const rate = capture.sampleRate;
    if (!(rate > 0)) return null;

    // 旧载荷 / 空载荷兜底：没有列表时退回并集那一段。
    const source =
        Array.isArray(capture.runs) && capture.runs.length > 0
            ? capture.runs
            : [{ startFrame: capture.startFrame, endFrame: capture.endFrame }];

    const bands: CaptureBand[] = [];
    for (const run of source) {
        const startSec = frameToSec(sanitizeProjectFrame(run.startFrame), rate);
        const endSec = frameToSec(sanitizeProjectFrame(run.endFrame), rate);
        if (!(endSec > startSec)) continue;
        bands.push({ startSec, endSec });
    }
    bands.sort((a, b) => a.startSec - b.startSec);

    const positionSec = frameToSec(sanitizeProjectFrame(capture.positionFrame), rate);
    const blockFrames =
        typeof capture.blockFrames === "number" && capture.blockFrames > 0
            ? capture.blockFrames
            : 0;
    const leadSec = blockFrames > 0 ? Math.max(0.3, (4 * blockFrames) / rate) : MAX_LEAD_SEC;
    // 【空列表也要返回】此前 `bands.length === 0` 直接 `null`，于是录制刚起或 seek
    // 之后**连位置线一起消失** —— 用户以为捕获停了。位置线不依赖任何一段已经成立。
    if (bands.length === 0) return { bands, positionSec, leadSec };

    const last = bands[bands.length - 1];
    // 【右缘只能朝"刚录到的地方"延伸】此前无条件把最后一段拉到 `positionFrame`：
    // 前向 seek 之后 `positionFrame` 立刻跳到新位置，而那里**一个样本都没录**，
    // 带子于是横跨整个空洞。判据改成"位置落在最后一段的右缘附近"。
    const withinReach = positionSec >= last.endSec && positionSec <= last.endSec + leadSec;
    if (withinReach) last.endSec = positionSec;
    // 【视觉播放头只用来补齐轮询间隙】它比 `positionFrame` 新（60 Hz vs 5 Hz），
    // 但仍必须服从同一条"不许横跨空洞"的纪律，并且延伸量有上限：视觉值自带
    // 100 ms 外推，留 3 倍余量。
    // 【只在"真的在录"时跟随】`standby`（已武装、宿主还没播）与 `ready`（录完了）
    // 都不该让带子跟着光标长 —— 那会把"没在录"画成"在录"。
    // 【为什么不再要求 `hostPlaying`】"应用非实时事件 FX" / 非实时预览里宿主从不说
    // 自己在播（`kPlaying` 全程为 0），带子于是**永远不长** —— 用户看到的是"捕获
    // 光标在动、带子不动"。录制中就是录制中：带子该长。
    const following =
        status?.state === "recording" || status?.phase === "preview" || status?.phase === "offline";
    if (following && typeof visualPlayheadSec === "number" && Number.isFinite(visualPlayheadSec)) {
        const lead = Math.min(visualPlayheadSec, last.endSec + leadSec);
        if (lead > last.endSec) last.endSec = lead;
    }
    return { bands, positionSec: Math.max(positionSec, last.startSec), leadSec };
}

/**
 * 捕获期间需要并入可滚域的工程秒数。
 *
 * 与 deriveCaptureBands 的区别：带子回答“哪几段已经有素材”，这里回答
 * “滚动条至少要能到哪”。用户跳到 30s 继续录时，中间 27s 是空洞，但滚动
 * 仍然必须能到 30s，否则看不见当前捕获位置。
 */
export function captureScrollExtentSec(status: CaptureStatus | null): number {
    if (!status?.capture) return 0;
    const bands = deriveCaptureBands(status);
    if (!bands) return 0;
    // 不能只看最后一段：反向 seek 后可能出现“较早开始、但更晚结束”的段，
    // 按起点排序时它不是最后一段；可滚域必须覆盖所有段的最大右缘。
    let endSec = bands.positionSec;
    for (const band of bands.bands) {
        if (band.endSec > endSec) endSec = band.endSec;
    }
    return Math.max(0, endSec + bands.leadSec);
}

let extentCacheStatus: CaptureStatus | null | undefined;
let extentCacheProjectSec = Number.NaN;
let extentCacheValue = 0;

function getCaptureScrollExtentSnapshot(projectSec: number): number {
    const status = getCaptureSnapshot().status;
    if (status === extentCacheStatus && projectSec === extentCacheProjectSec) {
        return extentCacheValue;
    }
    extentCacheStatus = status;
    extentCacheProjectSec = projectSec;
    // 量化到整秒：5 Hz 的状态轮询只在跨过整秒时触发 React 重渲染，
    // 不让整个时间轴 / 参数编辑器跟着 200 ms 抖动。
    extentCacheValue = Math.max(projectSec, Math.ceil(captureScrollExtentSec(status)));
    return extentCacheValue;
}

/**
 * 非订阅读取：返回“当前可滚长度”（至少是 projectSec）。
 *
 * 事件监听器（缩放 / 聚焦光标）不在 React 渲染期，不能调用 hook；它们需要与
 * 视口同一份实时值，否则捕获中滚动上限仍停在旧工程末端。
 */
export function resolveCaptureScrollExtentSec(projectSec: number): number {
    return getCaptureScrollExtentSnapshot(projectSec);
}

/**
 * 订阅“捕获实时可滚长度”。没有捕获时返回 projectSec 本身。
 *
 * 【为什么不用 useCaptureBands】它会随 5 Hz 轮询返回新对象，订阅方
 * （时间轴 / 参数编辑器）会每 200 ms 整棵重渲染。这里用 useSyncExternalStore
 * + 整秒量化缓存：只有跨过整秒才换快照。
 */
export function useCaptureScrollExtent(projectSec: number): number {
    return useSyncExternalStore(
        subscribeCapture,
        () => resolveCaptureScrollExtentSec(projectSec),
        () => projectSec,
    );
}

/**
 * 按快照身份缓存上一次的派生结果。
 *
 * 【为什么必须有】`useSyncExternalStore` 的 `getSnapshot` 必须**返回稳定引用**：
 * 每次调用都新建一个对象会让 React 认为"值一直在变"，于是无限重渲染（控制台会报
 * "The result of getSnapshot should be cached"）。派生本身是纯函数，用快照的引用
 * 做缓存键即可 —— 快照没换，区间就一定没变。
 */
let cachedStatus: CaptureStatus | null | undefined;
let cachedBands: CaptureBands | null = null;

function snapshotBands(): CaptureBands | null {
    const status = getCaptureSnapshot().status;
    if (status !== cachedStatus) {
        cachedStatus = status;
        cachedBands = deriveCaptureBands(status);
    }
    return cachedBands;
}

/**
 * 读一次当前区间列表（**不订阅**）。
 *
 * 【为什么需要非订阅读法】参数编辑器的带子由内核在**帧提交**里画：它只需要"这一帧
 * 的最新值"。若走 `useCaptureBands`，录制推进时整个面板会以十几 Hz 重渲染 ——
 * 为了画几条 4px 的带子重渲染一棵含 WebGL 宿主的树，代价荒谬。
 */
export function getCaptureBands(): CaptureBands | null {
    return snapshotBands();
}

/**
 * 用**视觉播放头**把最后一段的右缘补到"此刻"。
 *
 * 【为什么参数编辑器必须走这一条】它按帧提交绘制，拿不到"React 渲染期"的任何值，
 * 只能读非订阅快照。而快照是 **5 Hz** 的：只按它画，带子每 200 ms 往前跳一格 ——
 * 用户说的"一顿一顿"就是它。时间轴那条带子早就接了视觉播放头，参数编辑器这条
 * 一直没接，于是同一个量在两个面板上走成两种节奏。
 */
export function captureBandsAt(
    status: CaptureStatus | null,
    visualPlayheadSec: number | null,
): CaptureBands | null {
    return deriveCaptureBands(status, visualPlayheadSec ?? undefined);
}

/** `captureBandsAt` 的免参数版：自己取当前快照（参数编辑器的逐帧路径用）。 */
export function getCaptureBandsAt(visualPlayheadSec: number | null): CaptureBands | null {
    return captureBandsAt(getCaptureSnapshot().status, visualPlayheadSec);
}

/** 订阅捕获区间。两个面板都调用它，因此看到的必然是同一份。 */
export function useCaptureBands(): CaptureBands | null {
    return useSyncExternalStore(subscribeCapture, snapshotBands, () => null);
}
