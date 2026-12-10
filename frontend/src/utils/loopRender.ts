/**
 * Loop（循环源）渲染共享工具
 *
 * Loop 语义（对齐 REAPER / VEGAS 的 item LOOP）：
 *   - 音频 Clip（含由音频转换来的音高参考块）：回绕发生在**整个原始媒体
 *     文件**上（floor_mod 映射，D = 媒体总时长），与后端引擎 / 离线渲染
 *     一致 —— 波形按"头部进入段 + 整文件重复段"分片渲染，回绕节点位于
 *     头部段结束处及此后每个整文件周期边界；
 *   - 纯音高参考块（Pitch Reference，无源媒体）：与普通媒体 Clip 完全
 *     一致 —— 回绕周期 D = **音符内容的最大结束时间**（整个内容），
 *     窗口之外为静音；
 *   - 循环周期（时间线时间）= 周期源秒 / |playbackRate|；
 *   - 回绕节点在 clip 局部时间 t = k·周期（k = 1, 2, …）处绘制
 *     "倒三角"标记；恰好在 clip 起点 / 终点的回绕点不绘制。
 *
 * 周期解析逻辑见 `features/midiEditor/pitchCurve.ts` 的
 * `resolveLoopCycleDescriptor`（原在 `MidiPitchTrackCanvas` 中，该组件随内核
 * 改造成为孤儿后已删除，数学搬进前者）——有源媒体 → D；无源媒体 → 窗口跨度，
 * 与音频波形画布的推导保持一致。
 *
 * 【合并说明】feature/tools 分支另有一份 `timelinePitchLineRenderer.ts` 携带
 * 同名数学（那是它把音高线迁到独立 sticky 层时的产物）。两条实现**只能留一条**：
 * 本分支的音高线由细节层（`timelineCanvasRenderer`）绘制，故保留
 * `midiPitchCurve.ts`，那一份已随该分支的组件一并删除。
 */

import { resolveClipConsumption } from "../features/timeline/clipConsumption";
import { loopMarkerRows } from "../components/layout/timeline/loopMarkerGeometry.ts";
import { floorMod } from "./floorMod";

/**
 * floor_mod（欧几里得模）：结果始终落在 [0, n)。
 *
 * 引擎的回绕数学是 floor_mod —— 锚点可为负 / 超界，渲染端必须用同一
 * 归一化方式（而不是 clamp），否则存储在域外的锚点会让波形相位与
 * 实际播放错位。
 */
export function modEuclid(a: number, n: number): number {
    return floorMod(a, n);
}

/**
 * 非 Loop 正放 Clip 的**派生源终点**（REAPER 派生窗口模型）：
 * se' = source_start + length×rate。
 *
 * Clip 的消费区间为 [source_start, se')，落在媒体 [0, D) 之外的部分是静音
 * （右缘延伸的尾部静音 / REAPER 左延伸的前导静音）。存储的 sourceEndSec 在
 * 循环开关切换、历史工程等场景下可能与长度脱钩 —— 渲染端必须使用派生值，
 * 否则陈旧窗口会把"需要有音频的地方"冻结成空白。Loop（回绕锚点）与倒放
 * （反向锚点）保持原字段。
 */
export function resolveSourceEndSec(clip: {
    loopEnabled: boolean;
    reversed: boolean;
    sourceStartSec: number;
    playbackRate: number;
    lengthSec: number;
    sourceEndSec: number;
}): number {
    return resolvePlaybackWindowSec(clip).winEndSec;
}

/**
 * 非 Loop Clip 的**实际消费窗口**（源域秒，方向无关的统一模型，与后端
 * clip_playback_window_sec 逐字段一致）：
 *
 *   正放 win = [sourceStart, sourceStart + length×rate)
 *   倒放 win = [sourceEnd − length×rate, sourceEnd)
 *
 * 消费方向：正放自 win 起点升、倒放自 win 终点降；win 落在媒体
 * [0, D) 之外的部分渲染静音 —— 倒放 `sourceEnd > D` 是前导静音、窗口
 * 下探 <0 是尾部静音。倒放的 `sourceStart` 只是历史/编辑字段，**不参与**
 * 消费数学 —— 波形取窗、边界标记、音高曲线必须全部使用本函数，否则
 * 编辑器写入的域外锚点会让波形与音频错位（该有声处被画成空白）。
 *
 * Loop（回绕锚点语义）不适用本模型 —— 返回原始存储窗口（调用方须自行
 * 走瓦片回绕逻辑）。
 */
export function resolvePlaybackWindowSec(clip: {
    loopEnabled: boolean;
    reversed: boolean;
    sourceStartSec: number;
    playbackRate: number;
    lengthSec: number;
    sourceEndSec: number;
}): { winStartSec: number; winEndSec: number } {
    const consumption = resolveClipConsumption({
        startSec: 0,
        lengthSec: clip.lengthSec,
        sourceStartSec: clip.sourceStartSec,
        sourceEndSec: clip.sourceEndSec,
        playbackRate: clip.playbackRate,
        reversed: clip.reversed,
        loopEnabled: clip.loopEnabled,
    });
    /*
     * Loop 的**存储**窗口是锚点相位，不参与"消费区间"的推导 —— 与
     * clip_playback_window_sec 一样原样返回。其余模式的一遍跨度就是消费窗口。
     */
    return clip.loopEnabled
        ? {
              winStartSec: consumption.storedWindowStartSec,
              winEndSec: consumption.storedWindowEndSec,
          }
        : { winStartSec: consumption.passStartSec, winEndSec: consumption.passEndSec };
}

/**
 * Loop（循环源）回绕描述 —— 与后端 clip_loop_cycle_span_sec /
 * place_note_occurrence_frames 的锚点数学逐帧一致。
 */
export interface LoopCycleDescriptor {
    /** 回绕周期 D（源域秒）：音频 clip = 整个媒体文件时长；纯 MIDI clip = 窗口跨度。 */
    cycleSec: number;
    /** 正放锚点（原始 sourceStartSec，可为负，floor_mod 环绕）。 */
    fwdAnchorSec: number;
    /**
     * 倒放锚点末端：周期来自媒体时长时 clamp 到 D；周期退化为窗口跨度时
     * 保持原始 sourceEndSec（与后端 place_note_occurrence_in_loop 一致 ——
     * 否则 slip 窗口 [2,7] 的跨度 clamp 会把倒放相位错误平移 ss=2s）。
     */
    revAnchorEndSec: number;
    /**
     * 周期是否来自真实媒体时长：
     * - true：坐标是**文件域**，首个回绕点在 headDur = 进入段耗尽处；
     * - false（纯 MIDI 窗口跨度）：坐标是**窗口相对域**，入口即窗口起点，
     *   首个回绕点在一个完整窗口周期之后。
     */
    cycleFromMedia: boolean;
}

/**
 * 解析 Loop 回绕描述。
 *
 * 关键语义：所有可发声内容（带源媒体的 clip、以及纯音高参考块）的实际
 * 声音/音高按**整个内容** floor_mod 回绕（与 WaveformTrackCanvas / 后端
 * 引擎一致），音高曲线与回绕标记必须使用同一周期，否则相位错位；
 * contentDurationSec 为 null（连音符内容都无法确定）时退化为窗口跨度。
 *
 * @param args.loopEnabled 是否开启循环源。
 * @param args.contentDurationSec 内容时长（秒）：`resolveClipContentDurationSec`
 *        的结果；null = 退化。
 * @param args.sourceStartSec 存储的源起点（可为负）。
 * @param args.sourceEndSec 存储的源终点（可为负 / 超界）。
 * @returns 回绕描述；未开启循环或周期非正时为 null（调用方走非循环路径）。
 */
export function resolveLoopCycleDescriptor(args: {
    loopEnabled: boolean;
    /** 内容时长（秒）：resolveClipContentDurationSec 的结果；null = 退化。 */
    contentDurationSec: number | null;
    sourceStartSec: number;
    sourceEndSec: number;
}): LoopCycleDescriptor | null {
    if (!args.loopEnabled) return null;
    /*
     * 周期与锚点只有一份实现（`features/timeline/clipConsumption`）。这里不推导，
     * 只把"这一份 take 怎么被消费"的结论翻译成曲线要的形状 —— 曲线、波形、卷帘
     * 与引擎因此不可能各说一个周期。
     */
    const consumption = resolveClipConsumption({
        startSec: 0,
        lengthSec: 0,
        sourceStartSec: args.sourceStartSec,
        sourceEndSec: args.sourceEndSec,
        playbackRate: 1,
        reversed: false,
        loopEnabled: true,
        loopPeriodSec: null,
        contentLengthSec: args.contentDurationSec,
    });
    if (!(consumption.cycleSec > 1e-9)) return null;
    return {
        cycleSec: consumption.cycleSec,
        fwdAnchorSec: consumption.forwardAnchorSec,
        // 与后端 place_note_occurrence_in_loop / trim_and_resample_midi 同约定：
        // 倒放锚点只 clamp 到媒体时长上界、**不做 max(0)** —— 负 source_end
        // （slip/左延伸可达）由消费端的 modEuclid（floor_mod）统一环绕；
        // 此处若钳到 0 会让曲线/标记与音频出现恒定相位差。
        revAnchorEndSec: consumption.reverseAnchorSec,
        cycleFromMedia: consumption.cycleFromContent,
    };
}

/**
 * 解析 Loop 回绕使用的**媒体总时长**（秒）。
 *
 * 统一取值顺序：`durationFrames / sourceSampleRate`（精确）优先，
 * `durationSec`（可能被量化/舍入）兜底 —— 与后端
 * clip_source_media_duration_sec 及 piano-roll / MIDI 画布保持一致，
 * 避免不同消费端对同一文件推导出不同的回绕周期。
 */
export function resolveLoopMediaDurationSec(args: {
    durationFrames?: number | null;
    sourceSampleRate?: number | null;
    durationSec?: number | null;
}): number {
    if (args.durationFrames && args.sourceSampleRate && args.sourceSampleRate > 0) {
        const d = args.durationFrames / args.sourceSampleRate;
        if (Number.isFinite(d) && d > 0) return d;
    }
    const fallback = Number(args.durationSec ?? 0);
    return Number.isFinite(fallback) && fallback > 0 ? fallback : 0;
}

/**
 * Clip 的**内容时长**（秒）：循环/边界逻辑的周期 D。
 *
 * - 有源媒体的 Clip（含由音频转换来的音高参考块）：源媒体总时长；
 * - 纯音高参考块（Pitch Reference，无源媒体）：与后端
 *   clip_source_media_duration_sec 完全同一取值链
 *   （durationFrames/sourceSampleRate → durationSec → 音符内容最大结束时间）
 *   —— Loop 回绕整个内容，窗口之外为静音；
 * - 两者都无法确定时返回 null（调用方自行退化，如窗口跨度）。
 */
export function resolveClipContentDurationSec(clip: {
    sourcePath?: string | null;
    midiNoteData?: ReadonlyArray<{ endSec: number }> | null;
    midiTakeNoteData?: ReadonlyArray<{ endSec: number }> | null;
    midiTakeLengthSec?: number | null;
    durationFrames?: number | null;
    sourceSampleRate?: number | null;
    durationSec?: number | null;
}): number | null {
    if (clip.sourcePath) {
        const d = resolveLoopMediaDurationSec({
            durationFrames: clip.durationFrames,
            sourceSampleRate: clip.sourceSampleRate,
            durationSec: clip.durationSec,
        });
        return d > 1e-9 ? d : null;
    }
    // 无源媒体（纯 MIDI / 音高参考块）：与后端 clip_source_media_duration_sec
    // 保持**同一取值链**。MIDI 内容长度是权威回绕周期；旧 durationSec 可能是
    // 宿主 item 长度，不能抢先。之后才退回音频元数据/音符最大结束时间。
    if (!clip.sourcePath) {
        if (
            Number.isFinite(Number(clip.midiTakeLengthSec)) &&
            Number(clip.midiTakeLengthSec) > 1e-9
        ) {
            return Number(clip.midiTakeLengthSec);
        }
    }
    const metadataDur = resolveLoopMediaDurationSec({
        durationFrames: clip.durationFrames,
        sourceSampleRate: clip.sourceSampleRate,
        durationSec: clip.durationSec,
    });
    if (metadataDur > 1e-9) return metadataDur;
    const notes = clip.midiTakeNoteData ?? clip.midiNoteData;
    if (notes && notes.length > 0) {
        let maxEnd = 0;
        for (const n of notes) {
            const end = Number(n.endSec);
            if (Number.isFinite(end) && end > maxEnd) maxEnd = end;
        }
        return maxEnd > 1e-9 ? maxEnd : null;
    }
    return null;
}

/**
 * 在波形渲染区域内绘制回绕节点的"倒三角"标记。
 *
 * 坐标系：x 使用调用方当前的画布坐标（内容绝对或视口局部均可，由调用方
 * 保证与曲线同一坐标系）；y 从波形区顶部开始（调用方需自行 translate 到
 * 波形区顶部），x 单位为 CSS 像素。
 *
 * 当前唯一调用方是细节层 `timeline/runtime/timelineCanvasRenderer.ts`
 * （配合 `features/midiEditor/pitchCurve.ts` 求出的标记位置）：它已把画布
 * 平移到内容绝对坐标，并把原点再平移到 clip body 左上角后调用本函数。
 *
 * @param ctx          Canvas 2D 上下文
 * @param markers      每个标记的水平位置（canvas 本地 CSS 像素）
 * @param displayH     波形区高度（CSS 像素）
 * @param color        标记颜色
 */
export function drawLoopMarkers(
    ctx: CanvasRenderingContext2D,
    markers: number[],
    displayH: number,
    color: string,
): void {
    if (markers.length === 0) return;
    /*
     * 与 WebGL 波形面**同一份**扫描线几何（`loopMarkerRows`）：Canvas 把每行
     * 填成 1 个设备像素高的矩形。此前这里画的是路径三角形，两条斜边在低 DPR
     * 下有抗锯齿，而波形面是设备行实心扫描 —— 同一条 Clip 上音频 lane 与 MIDI
     * lane 的三角看起来像两种标记。行几何共享之后，尺寸、半宽、贴边裁剪与
     * 行高只有一处定义。
     */
    const dpr =
        typeof window !== "undefined" && window.devicePixelRatio > 0 ? window.devicePixelRatio : 1;
    ctx.save();
    ctx.fillStyle = color;
    for (const x of markers) {
        for (const row of loopMarkerRows({ xPx: x, topPx: 0, heightPx: displayH, dpr })) {
            ctx.fillRect(row.x0, row.y - 0.5 / dpr, row.x1 - row.x0, 1 / dpr);
        }
    }
    ctx.restore();
}
