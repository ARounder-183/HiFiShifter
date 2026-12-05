/**
 * **循环试听**的排程（F-10）。
 *
 * # 它解决什么
 *
 * 编辑一条 Loop 片段时，能听到的永远是「播一遍」：传输从头播到尾，而**接缝**
 * （最后一枚音符的尾巴撞上第一枚音符的起音）恰恰是循环里最容易出错的地方 ——
 * 尾音被切断、第一枚被吃掉半个、或者内容根本不该跨过边界。
 *
 * 本模块把「一个周期里应该发生什么」算成一条**有序事件表**，再由
 * useMidiLoopAudition 按时序喂给试听控制器，无限重复直到停止。
 *
 * # 为什么事件在**周期相对**时间轴上
 *
 * 试听不经过工程时钟（没有播放头、没有 transport）：它的零点就是「现在」。
 * 用周期相对秒之后，同一个周期可以被重复播放任意多次，而不需要每次重新算一遍。
 *
 * # 为什么跨边界的音符**被切在边界上**
 *
 * Loop 片段的音频按周期回绕：一枚跨过边界的音符在听感上会「断」在接缝处，然后在
 * 下一圈从头再响一次。试听若让它自然延长，用户听到的就是一个**假的**接缝 ——
 * 而接缝正是这个功能存在的理由。
 */
import type { MidiNote } from "./types";
import { isChannelAudible } from "./channelIdentity";

/** 一条试听事件（时间相对周期起点）。 */
export interface LoopAuditionEvent {
    /** 相对周期起点的秒数。 */
    readonly atSec: number;
    readonly kind: "on" | "off";
    readonly note: number;
    readonly velocity: number;
    readonly channel: number;
}

/** 一枚音符被切进周期后的结果（周期相对）。 */
export interface LoopAuditionSpan {
    readonly startSec: number;
    readonly endSec: number;
    readonly note: number;
    readonly velocity: number;
    readonly channel: number;
}

/**
 * 把音符裁进 [regionStartSec, regionStartSec + cycleSec) 并换成周期相对坐标。
 *
 * @returns 落在周期里的音符（含被两端切过的）；空数组 = 这一圈没有可听内容。
 */
export function clipNotesToCycle(args: {
    readonly notes: readonly MidiNote[];
    readonly regionStartSec: number;
    readonly cycleSec: number;
    /** 可见通道掩码：被隐藏的通道**不试听**（与「看不见」同形）。 */
    readonly visibleChannels?: number;
    /** 可听通道掩码（试听设置）。 */
    readonly audibleChannels?: number;
}): readonly LoopAuditionSpan[] {
    const cycle = Math.max(1e-6, args.cycleSec);
    const start = args.regionStartSec;
    const out: LoopAuditionSpan[] = [];
    for (const note of args.notes) {
        if (note.muted) continue;
        if (args.visibleChannels != null && !isChannelAudible(args.visibleChannels, note.channel)) {
            continue;
        }
        if (args.audibleChannels != null && !isChannelAudible(args.audibleChannels, note.channel)) {
            continue;
        }
        const begin = Math.max(note.startSec, start);
        const end = Math.min(note.endSec, start + cycle);
        // 完全在周期之外、或被边界切成零宽：不发声。
        if (end - begin <= 1e-6) continue;
        out.push({
            startSec: begin - start,
            endSec: end - start,
            note: note.note,
            velocity: note.velocity,
            channel: note.channel,
        });
    }
    return out;
}

/**
 * 一个周期的完整事件表（on / off 成对，按时间升序）。
 *
 * 【同一时刻先 off 再 on】同一音高的两枚音符在接缝处相接时，先关后开才是「两枚
 * 音符」，先开后关会把前一枚直接抹掉（试听控制器按音高去重）。
 */
export function planLoopAudition(args: {
    readonly notes: readonly MidiNote[];
    readonly regionStartSec: number;
    readonly cycleSec: number;
    readonly visibleChannels?: number;
    readonly audibleChannels?: number;
}): readonly LoopAuditionEvent[] {
    const spans = clipNotesToCycle(args);
    const events: LoopAuditionEvent[] = [];
    for (const span of spans) {
        events.push({
            atSec: span.startSec,
            kind: "on",
            note: span.note,
            velocity: span.velocity,
            channel: span.channel,
        });
        events.push({
            atSec: span.endSec,
            kind: "off",
            note: span.note,
            velocity: span.velocity,
            channel: span.channel,
        });
    }
    events.sort((a, b) => {
        if (a.atSec !== b.atSec) return a.atSec - b.atSec;
        // 同一时刻：off 在前（见上）。
        if (a.kind !== b.kind) return a.kind === "off" ? -1 : 1;
        return a.note - b.note;
    });
    return events;
}
