/**
 * 片段时间域的唯一翻译层（不变量 I15）。
 *
 * # 为什么必须只有一个窗口
 *
 * 编辑器的 x 轴是 **take 源域秒**；时间轴上的片段是 **工程域秒**。两者之间隔着
 * 起播偏移、播放速率、倒放、Loop 与裁剪。旧实现把 `clip.lengthSec` 直接塞进
 * 需要源域边界的消费者，并且前端正放分支读可能已经陈旧的 `sourceEndSec` ——
 * 边界线、越界阴影、fitLength、zoomToFit、鬼影裁切因此各自说一套。
 *
 * 本模块逐行镜像后端 `state/model.rs::clip_playback_window_sec`：
 *
 * - 正放：`[sourceStart, sourceStart + length × rate)`
 * - 倒放：`[sourceEnd − length × rate, sourceEnd)`
 * - Loop：存储的 `[sourceStart, sourceEnd)`
 *
 * 编辑器仍用**绝对源域秒**，不改成片段局部秒：音符、tempo map、标尺、播放头、
 * 控制器点与鬼影因此都不需要重映射；只有"边界 / 越界 / 裁切 / 适配"这些本来
 * 就不属于音符坐标的消费者读这个窗口。
 */

/** 解析窗口所需的片段字段（结构上兼容 `ClipInfo`，便于纯函数单测）。 */
export interface MidiItemWindowInput {
    readonly startSec: number;
    readonly lengthSec: number;
    readonly sourceStartSec: number;
    readonly sourceEndSec: number;
    readonly playbackRate: number;
    readonly reversed: boolean;
    readonly loopEnabled: boolean;
    readonly loopPeriodSec?: number | null;
}

/** 一个片段在源域 / 工程域里的完整窗口。 */
export interface MidiItemWindow {
    readonly projectStartSec: number;
    readonly projectLengthSec: number;
    readonly sourceStartSec: number;
    readonly sourceEndSec: number;
    readonly sourceSpanSec: number;
    readonly playbackRate: number;
    readonly reversed: boolean;
    readonly loopEnabled: boolean;
    readonly loopPeriodSec: number | null;
}

const EPS = 1e-9;

function safeRate(value: number): number {
    return Number.isFinite(value) && value > 1e-6 ? Math.max(0.1, Math.min(10, value)) : 1;
}

function safeLength(value: number): number {
    return Number.isFinite(value) ? Math.max(0, value) : 0;
}

/** 解析片段的源窗口。正放分支**不读** `sourceEndSec`（它是存储字段，可能陈旧）。 */
export function resolveMidiItemWindow(input: MidiItemWindowInput): MidiItemWindow {
    const rate = safeRate(input.playbackRate);
    const length = safeLength(input.lengthSec);
    const span = length * rate;
    let sourceStart: number;
    let sourceEnd: number;
    if (input.loopEnabled) {
        sourceStart = Number.isFinite(input.sourceStartSec) ? input.sourceStartSec : 0;
        sourceEnd = Number.isFinite(input.sourceEndSec) ? input.sourceEndSec : sourceStart;
    } else if (input.reversed) {
        sourceEnd = Number.isFinite(input.sourceEndSec) ? input.sourceEndSec : 0;
        sourceStart = sourceEnd - span;
    } else {
        sourceStart = Number.isFinite(input.sourceStartSec) ? input.sourceStartSec : 0;
        sourceEnd = sourceStart + span;
    }
    return {
        projectStartSec: Math.max(0, Number.isFinite(input.startSec) ? input.startSec : 0),
        projectLengthSec: length,
        sourceStartSec: sourceStart,
        sourceEndSec: sourceEnd,
        sourceSpanSec: Math.max(0, sourceEnd - sourceStart),
        playbackRate: rate,
        reversed: Boolean(input.reversed),
        loopEnabled: Boolean(input.loopEnabled),
        loopPeriodSec:
            input.loopPeriodSec != null &&
            Number.isFinite(input.loopPeriodSec) &&
            input.loopPeriodSec > 0
                ? input.loopPeriodSec
                : null,
    };
}

/**
 * 同一个窗口、换一个工程长度（拖动末端手柄的草稿）。
 *
 * 【为什么必须走这里】拖动时"视觉末端"是源域的，而提交值是工程长度。让每个
 * 消费者自己算 `sourceStart + length × rate` 就等于把 Rust 的窗口公式复制到
 * 三处 —— 反向 / 循环片段上必然有一处漏掉分支。
 */
export function withWindowLength(window: MidiItemWindow, lengthSec: number): MidiItemWindow {
    return resolveMidiItemWindow({
        startSec: window.projectStartSec,
        lengthSec,
        sourceStartSec: window.sourceStartSec,
        sourceEndSec: window.sourceEndSec,
        playbackRate: window.playbackRate,
        reversed: window.reversed,
        loopEnabled: window.loopEnabled,
        loopPeriodSec: window.loopPeriodSec,
    });
}

/** 从 `ClipInfo` 形状解析窗口（所有组件只走这一条，不自己拼字段）。 */
export function resolveMidiClipWindow(clip: MidiItemWindowInput): MidiItemWindow {
    return resolveMidiItemWindow(clip);
}

/** 草稿窗口：源域与工程域同起点、无速率、无倒放、无 Loop。 */
export function resolveMidiDraftWindow(lengthSec: number): MidiItemWindow {
    const length = safeLength(lengthSec);
    return {
        projectStartSec: 0,
        projectLengthSec: length,
        sourceStartSec: 0,
        sourceEndSec: length,
        sourceSpanSec: length,
        playbackRate: 1,
        reversed: false,
        loopEnabled: false,
        loopPeriodSec: null,
    };
}

/** 源域秒 → 工程域秒；源位置落在窗口左侧时返回 null（无法表达工程位置）。 */
export function sourceToProject(window: MidiItemWindow, sourceSec: number): number | null {
    if (!Number.isFinite(sourceSec)) return null;
    if (window.sourceSpanSec <= EPS) return null;
    let offset = window.reversed
        ? window.sourceEndSec - sourceSec
        : sourceSec - window.sourceStartSec;
    if (offset < -EPS) return null;
    if (window.loopEnabled) {
        const cycle = Math.max(
            1e-6,
            Math.min(window.sourceSpanSec, window.loopPeriodSec ?? window.sourceSpanSec),
        );
        offset = ((offset % cycle) + cycle) % cycle;
    }
    return window.projectStartSec + offset / window.playbackRate;
}

/** 工程域秒 → 源域秒（`sourceToProject` 的逆）。 */
export function projectToSource(window: MidiItemWindow, projectSec: number): number | null {
    if (!Number.isFinite(projectSec)) return null;
    const local = projectSec - window.projectStartSec;
    if (local < -EPS || local > window.projectLengthSec + EPS) return null;
    if (window.sourceSpanSec <= EPS) return null;
    if (window.loopEnabled) {
        const cycle = Math.max(
            1e-6,
            Math.min(window.sourceSpanSec, window.loopPeriodSec ?? window.sourceSpanSec),
        );
        const offset = ((local % cycle) + cycle) % cycle;
        return window.reversed
            ? window.sourceEndSec - offset * window.playbackRate
            : window.sourceStartSec + offset * window.playbackRate;
    }
    const offset = local * window.playbackRate;
    return window.reversed ? window.sourceEndSec - offset : window.sourceStartSec + offset;
}

/** 音符是否落在窗口之外（只回答事实；界外音符不删除、不改写）。 */
export function isSourceBeyondWindow(
    note: { readonly startSec: number; readonly endSec: number },
    window: MidiItemWindow,
    eps = 1e-6,
): { readonly start: boolean; readonly end: boolean } {
    return {
        start: note.startSec < window.sourceStartSec - eps,
        end: note.endSec > window.sourceEndSec + eps,
    };
}

/** 窗口在工程域的结束位置（时间轴 / 信息对话框用）。 */
export function windowProjectEndSec(window: MidiItemWindow): number {
    return window.projectStartSec + window.projectLengthSec;
}
