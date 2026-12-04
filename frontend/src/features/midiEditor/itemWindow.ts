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

/**
 * 片段**末端**在源域的位置 —— 末端只有这一个数（不变量 I23）。
 *
 * # 为什么必须是一个函数
 *
 * "片段到哪儿结束"今天有**四个**互不相干的答案：边界层画 `sourceEndSec`、
 * 末端手柄把锚点放 `sourceEndSec`、消费窗口用 `[sourceStart, sourceEnd]`、
 * 收口到内容用 `maxEnd - sourceStart`。前三个在**正放非 Loop** 上恰好一致，
 * 在**倒放**上全部反了边（工程末端对应的是窗口左缘），在 **Loop** 上全部无意义
 * （`sourceEndSec` 只是一个存储锚点，与工程长度无关）。
 *
 * # 三种模式
 *
 * | 模式 | 末端 | 与 `sourceEndSec` 的关系 |
 * |---|---|---|
 * | 正放非 Loop | `ss + L × rate` | 相等 |
 * | 倒放 | `se − L × rate` | 等于 `sourceStartSec` |
 * | Loop | `ss + L × rate` | **无关**（`se` 是循环周期锚点） |
 *
 * @param window 片段窗口。
 * @returns 工程末端对应的源域秒。
 */
export function midiItemEndSourceSec(window: MidiItemWindow): number {
    const span = window.projectLengthSec * window.playbackRate;
    return window.reversed ? window.sourceEndSec - span : window.sourceStartSec + span;
}

/**
 * 这个窗口**真正消费**的源域区间（越界遮罩用它）。
 *
 * - 正放 / Loop：起点固定，末端随长度走。Loop 的长度超出周期时区间会越过存储的
 *   `sourceEndSec` —— 那正是"循环第二圈"所在的位置，越界判定必须按它来，
 *   否则第二圈的音符会被画成"在片段之外"。
 * - 倒放：整窗 `[ss, se]` 都被消费，工程末端在左缘。
 *
 * @param window 片段窗口。
 * @returns 源域消费区间（`startSec <= endSec`）。
 */
export function consumedSourceInterval(window: MidiItemWindow): {
    readonly startSec: number;
    readonly endSec: number;
} {
    return window.reversed
        ? { startSec: window.sourceStartSec, endSec: window.sourceEndSec }
        : {
              startSec: window.sourceStartSec,
              endSec: Math.max(window.sourceStartSec, midiItemEndSourceSec(window)),
          };
}

/**
 * Loop 片段的**循环周期**（源域秒）。
 *
 * 宿主没给 `loopPeriodSec` 时按整个存储窗口推断；两者都不超过窗口跨度。
 * 【为什么是一个函数】这个 `Math.max(1e-6, Math.min(span, period))` 在
 * `sourceToProject` 与 `projectToSource` 里各写过一遍，收口到内容的
 * 公式还要用第三次 —— 抄三遍就一定会有一处漏掉 `Math.max`。
 *
 * @param window 片段窗口。
 * @returns 周期（秒），恒 > 0。
 */
export function midiLoopCycleSec(window: MidiItemWindow): number {
    const span = Math.max(0, window.sourceSpanSec);
    return Math.max(1e-6, Math.min(span, window.loopPeriodSec ?? span));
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
        const cycle = midiLoopCycleSec(window);
        offset = ((offset % cycle) + cycle) % cycle;
    }
    return window.projectStartSec + offset / window.playbackRate;
}

/**
 * 源域位置 → 工程域位置，**钳制到片段两端**。
 *
 * # 与 `sourceToProject` 的分工
 *
 * - `sourceToProject`：回答"这个源位置**在不在**片段的工程范围里"，可以返回
 *   `null`，也可以返回范围之外的值。鬼影用它 —— 一个 Loop 邻居的第 2 圈音符
 *   确实落在第 2 圈的工程位置上。
 * - 本函数：回答"点在片段外面时该跳到哪儿"。它**永远**有答案，而且答案永远在
 *   `[projectStart, projectStart + projectLength]` 之内。
 *
 * # 为什么 Loop 不回绕
 *
 * 回绕是**播放**的语义（播到末端回到起点），不是**定位**的语义。旧实现把偏移
 * 折进一个周期，于是点击第 3 圈会把播放头送回第 1 圈 —— 用户明明指着一个位置，
 * 播放头跳到别处。
 *
 * 不回绕同时也是"第几圈"的正解：Loop 片段的工程长度 = 圈数 × 周期，所以源域
 * 偏移与工程域偏移成**线性**关系，点击第 k 圈的位置自然落在第 k 圈的工程位置。
 *
 * # 为什么钳的是源域而不是工程域
 *
 * 倒放片段的源→工程映射是**递减**的：源越小，工程越大。先算工程位置再钳会让
 * "窗口之前"与"窗口之后"都落到同一个端点。按源域两端钳，两个方向各自落在
 * 正确的那一端。
 *
 * @param window 片段窗口。
 * @param sourceSec 源域秒（非有限值按窗口起点处理）。
 * @returns 工程域秒，恒在片段范围内。
 */
export function sourceToProjectClamped(window: MidiItemWindow, sourceSec: number): number {
    const min = window.projectStartSec;
    const max = window.projectStartSec + window.projectLengthSec;
    if (!Number.isFinite(sourceSec)) return min;
    if (window.sourceSpanSec <= EPS) return min;
    /*
     * 源域的两端：起点固定，另一端随方向取。
     *
     * - 正放 / Loop：末端是 `midiItemEndSourceSec`（随长度走）；
     * - 倒放：可点的源域上界是存储窗口的**右缘**（工程末端在左缘，映射后
     *   自然落在 `projectStart + length`）。
     */
    const highSec = window.reversed ? window.sourceEndSec : midiItemEndSourceSec(window);
    const clamped = Math.min(highSec, Math.max(window.sourceStartSec, sourceSec));
    const offset = window.reversed
        ? window.sourceEndSec - clamped
        : clamped - window.sourceStartSec;
    const project = min + Math.max(0, offset) / window.playbackRate;
    return Math.min(max, Math.max(min, project));
}

/** 工程域秒 → 源域秒（`sourceToProject` 的逆）。 */
export function projectToSource(window: MidiItemWindow, projectSec: number): number | null {
    if (!Number.isFinite(projectSec)) return null;
    const local = projectSec - window.projectStartSec;
    if (local < -EPS || local > window.projectLengthSec + EPS) return null;
    if (window.sourceSpanSec <= EPS) return null;
    if (window.loopEnabled) {
        /*
         * 【先乘 rate 再取模】`local` 是**工程域**秒，`cycle` 是**源域**秒。
         * 旧实现直接对 `local` 取模，等于把"工程域的周期"当成"源域的周期" ——
         * rate ≠ 1 时两个域的周期差一个倍数，逆映射因此不成立（点击定位与播放头
         * 各偏一段，且偏移随片段位置线性增大）。
         *
         * 正解与 `sourceToProject` 严格互逆：源域偏移 = 工程域偏移 × rate。
         */
        const cycle = midiLoopCycleSec(window);
        const offset = (((local * window.playbackRate) % cycle) + cycle) % cycle;
        return window.reversed ? window.sourceEndSec - offset : window.sourceStartSec + offset;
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
