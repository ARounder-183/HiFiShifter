/**
 * 捕获中的工程秒区间 —— 时间轴与参数编辑器**共用的唯一来源**。
 *
 * 【域】这里的所有帧号/秒数都是**工程内容帧域**：与最终 Clip 的 `start_sec`、
 * `length_sec` 同源。后端 `capture_status` 的几何不再用 UI 播放头修正量改写它们
 * （VEGAS 的 `ui_playhead_offset` 只属于 `visualPlayheadBus` 的实时播放头）。
 *
 * 【三个量，三个用途 —— 别再合成一个】
 *   * **内容写头** `contentHeadSec`：已经写进素材的最右端（`positionFrame`）。它是带子
 *     右缘的**上限**，不是右缘本身 —— VEGAS 的渲染缓存让写头领先宿主自己的 UI 光标
 *     0.43–0.67 s，拿它当光标画，带子就停在光标右侧（90d 之后的现场）。
 *   * **呈现前沿** `frontierSec`：宿主 UI 光标在工程帧域的位置。后端 `uiPlayheadFrame`
 *     是 5 Hz 基线，前端的 `visualPlayheadSec` 是 60 Hz 精修（与光标线同源）。
 *     带子右缘 = `min(内容写头, 呈现前沿)`。
 *   * **喂入位**：宿主喂到哪，只用于记账，不参与这里的任何几何。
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
import { getCaptureSnapshot, subscribeCapture } from "./captureStore";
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
    /**
     * **内容写头**（content write head，工程秒）：已经写进素材的最右端。
     *
     * 带子右缘的硬上限，也是「可滚域」的基准（见 `captureScrollExtentSec`）。
     * 它**不是**光标：与 `frontierSec` 的差就是宿主的光标修正量。
     */
    contentHeadSec: number;
    /**
     * **呈现前沿**（presented frontier，工程秒）：宿主 UI 光标在工程帧域的位置，
     * 已封顶在内容写头。带子的右缘就是它。
     */
    frontierSec: number;
    /**
     * 这一刻是否仍在「在录」的代次里（`state === "recording"` 或非实时预览）。
     *
     * 【为什么带上它】逐帧写者的单调闸（见 `gateCaptureBands`）只在同一代次内生效：
     * 离开 recording 之后带子不该被上一帧的右缘钉住。
     */
    recording: boolean;
}

/**
 * 损坏载荷的防御：工程内容帧不可能是负数。夹到 0 只是最后一道显示安全网，
 * 不承担任何坐标修正 —— 正确性来自后端不再做第二次 offset 减法。
 */
function sanitizeProjectFrame(frame: number): number {
    if (Number.isFinite(frame) && frame >= 0) return frame;
    frontendLog("warn", "[capture] invalid project-domain frame clamped to 0", { frame });
    return 0;
}

/** 旧载荷缺 `uiPlayheadFrame` 的告警只打一次（逐帧派生，不能每帧一条）。 */
let warnedMissingUiPlayheadFrame = false;

/** 仅测试：让「缺 uiPlayheadFrame」的告警重新可用。 */
export function resetCaptureRangeWarningsForTests(): void {
    warnedMissingUiPlayheadFrame = false;
}

function warnMissingUiPlayheadFrame(): void {
    if (warnedMissingUiPlayheadFrame) return;
    warnedMissingUiPlayheadFrame = true;
    frontendLog(
        "warn",
        "[capture] capture status has no uiPlayheadFrame; falling back to the content write head",
    );
}

/**
 * 从一次状态快照里取出捕获区间列表。
 *
 * 【规则（写进注释，别再长回去）】
 *   1. **只裁当前段**：覆盖 `contentHeadSec` 的那一段（通常它的右端就是写头）。已封口
 *      的段保持 `runs` 的完整覆盖；否则一次向后 seek 会把历史带子整条吞掉。
 *   2. **不裁左缘**：`startSec` 逐字来自 `runs`（90d 的成果）。
 *   3. 前沿可以超过内容写头 → 用写头封顶（写头是真正的上限）。
 *   4. 旧载荷没有 `uiPlayheadFrame` → 退回内容写头（= 旧行为），并告警一次。
 *   5. **没有 `withinReach` / `leadSec` / `MAX_LEAD_SEC`**：右缘不再是「写头 ± 领先量」
 *      的猜测，而是 `min(写头, 呈现前沿)`。
 *   6. 纯函数：`visualPlayheadSec` 仍是可选参数。
 *
 * 【为什么 `frontierSec` 取 `max(基线, 视觉)`】视觉播放头是 60 Hz 精修（与光标线同源），
 * 但暂停 / 非实时预览时它不走；5 Hz 的 `uiPlayheadFrame` 是始终在场的基线。取两者
 * 的较大值 → 视觉值领先时逐帧跟上，视觉值缺席 / 落后时由基线兜底。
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

    // 内容写头：已经写进素材的最右端。**上限**，不是右缘。
    const contentHeadSec = frameToSec(sanitizeProjectFrame(capture.positionFrame), rate);

    // 呈现前沿的 5 Hz 基线：宿主 UI 光标在工程帧域的位置（后端已换算好）。
    let baselineSec = contentHeadSec;
    if (typeof capture.uiPlayheadFrame === "number" && Number.isFinite(capture.uiPlayheadFrame)) {
        baselineSec = frameToSec(sanitizeProjectFrame(capture.uiPlayheadFrame), rate);
    } else {
        warnMissingUiPlayheadFrame();
    }

    const visualSec =
        typeof visualPlayheadSec === "number" && Number.isFinite(visualPlayheadSec)
            ? visualPlayheadSec
            : baselineSec;
    // 呈现前沿：视觉值（60 Hz）领先时跟它，否则由基线兜底；永远不越过内容写头。
    const frontierSec = Math.min(contentHeadSec, Math.max(baselineSec, visualSec));

    // 当前段 = 覆盖内容写头的那一段。**只裁它**：已封口的段保持完整覆盖。
    // 容差 1 帧：写头与段右缘来自同一次 `Recorder` 读数，但浮点换算可能差一个 ULP。
    const active = bands.findIndex(
        (band) =>
            band.startSec <= contentHeadSec + 1 / rate && contentHeadSec <= band.endSec + 1 / rate,
    );
    if (active >= 0) {
        const band = bands[active];
        band.endSec = Math.min(contentHeadSec, Math.max(band.startSec, frontierSec));
        if (!(band.endSec > band.startSec)) bands.splice(active, 1);
    }

    const recording =
        status?.state === "recording" || status?.phase === "preview" || status?.phase === "offline";
    return { bands, contentHeadSec, frontierSec, recording };
}

/**
 * 逐帧写者的**呈现前沿单调闸**。
 *
 * 【为什么需要】`frontierSec = max(5 Hz 基线, 60 Hz 视觉播放头)`。视觉时钟在停播 / 纠偏
 * 时会硬复位到采样值，那一瞬的前沿会比上一帧小几毫秒 —— 带子跟着回退就是肉眼可见的
 * 抖动。写者记住已经呈现过的右缘，只在**捕获代次**改变时清零：
 *   * 没有捕获（`deriveCaptureBands` 返回 null）；
 *   * 内容写头回退（真 seek / 重新捕获）；
 *   * 最左段起点变化（换了一次捕获）；
 *   * `recording` 变假（暂停 / 停录 —— 不该再被上一帧的右缘钉住）。
 *
 * 【为什么在写者侧】它是跨帧的状态；`deriveCaptureBands` 是纯函数，不能有记忆。
 */
export interface CaptureBandFrontierGate {
    presentedEndSec: number | null;
    contentHeadSec: number | null;
    firstStartSec: number | null;
    bandCount: number;
    recording: boolean;
}

/** 新建一个单调闸（每个逐帧写者 / 内核宿主各持一份）。 */
export function createCaptureBandFrontierGate(): CaptureBandFrontierGate {
    return {
        presentedEndSec: null,
        contentHeadSec: null,
        firstStartSec: null,
        bandCount: 0,
        recording: false,
    };
}

/** 按代次规则过闸：同一代次内右缘只增不减；代次改变时接受回退。 */
export function gateCaptureBands(
    gate: CaptureBandFrontierGate,
    bands: CaptureBands | null,
): CaptureBands | null {
    if (bands === null) {
        gate.presentedEndSec = null;
        gate.contentHeadSec = null;
        gate.firstStartSec = null;
        gate.bandCount = 0;
        gate.recording = false;
        return null;
    }
    const firstStartSec = bands.bands.length > 0 ? bands.bands[0].startSec : null;
    const sameGeneration =
        gate.recording &&
        bands.recording &&
        gate.contentHeadSec !== null &&
        gate.contentHeadSec <= bands.contentHeadSec &&
        gate.firstStartSec === firstStartSec &&
        gate.bandCount === bands.bands.length;
    if (!sameGeneration) gate.presentedEndSec = null;
    gate.contentHeadSec = bands.contentHeadSec;
    gate.firstStartSec = firstStartSec;
    gate.bandCount = bands.bands.length;
    gate.recording = bands.recording;

    const last = bands.bands[bands.bands.length - 1];
    if (
        last !== undefined &&
        gate.presentedEndSec !== null &&
        last.endSec < gate.presentedEndSec &&
        // 只抬**被前沿裁过**的那一段（它的右缘正是 frontier）。段数变了（上面的代次
        // 判定）或前沿没裁到它时不动 —— 否则一次向后 seek 会把上一段也拉长。
        last.endSec === bands.frontierSec
    ) {
        // 内容写头永远是硬上限。
        last.endSec = Math.min(bands.contentHeadSec, gate.presentedEndSec);
        // 前沿线（时间轴用它画）与带子右缘必须同值：闸把它抬上去时前沿也跟着抬。
        bands.frontierSec = Math.max(bands.frontierSec, last.endSec);
    }
    gate.presentedEndSec = last?.endSec ?? null;
    return bands;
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
    const derived = deriveCaptureBands(status);
    if (!derived) return 0;
    // 内容写头（positionFrame）就是「录到哪」的最右端；再并上各段的右缘，
    // 不额外加任何「领先量」（旧的 leadSec 已删除）。
    let endSec = derived.contentHeadSec;
    for (const band of derived.bands) {
        if (band.endSec > endSec) endSec = band.endSec;
    }
    return Math.max(0, endSec);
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
 * 用**视觉播放头**把当前段的右缘补到"此刻"。
 *
 * 【为什么参数编辑器必须走这一条】它按帧提交绘制，拿不到"React 渲染期"的任何值，
 * 只能读非订阅快照。而快照是 **5 Hz** 的：只按它画，带子每 200 ms 往前跳一格 ——
 * 用户说的"一顿一顿"就是它。两个面板都走同一个派生（时间轴内核的逐帧写者也调它）。
 */
export function captureBandsAt(
    status: CaptureStatus | null,
    visualPlayheadSec: number | null,
): CaptureBands | null {
    return deriveCaptureBands(status, visualPlayheadSec ?? undefined);
}

/** `captureBandsAt` 的免参数版：自己取当前快照（逐帧路径用）。 */
export function getCaptureBandsAt(visualPlayheadSec: number | null): CaptureBands | null {
    return captureBandsAt(getCaptureSnapshot().status, visualPlayheadSec);
}
