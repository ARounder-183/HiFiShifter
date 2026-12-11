import { clampControllerValue } from "../../../features/midiEditor/clamps";
/**
 * 控制器行的**编辑原语**（纯函数，node 可测）。
 *
 * # 为什么单独成文件
 *
 * "画一笔 CC"看起来是一次手势，实际是四件事：命中哪些点、替换哪一段、把值夹到
 * 合法域、写回前排序去重。把这四件事写进组件，就没有任何办法在不渲染 DOM 的
 * 情况下验证"只碰匹配的 kind + channel" —— 而那正是最容易丢用户数据的地方
 * （一次 CC 编辑把旁边的弯音或 sysex 顺手删掉）。
 *
 * # 四条不变量（每条都有单测）
 *
 * 1. **只碰匹配的 kind + channel**：其它事件原样保留，顺序也保留；
 * 2. **同 (time, kind, channel, controller) 只留最后一个**（后画的覆盖先画的）；
 * 3. **时间夹在 `[0, lengthSec]`**，值夹在各自值域（CC 0..127 / PB -8192..8191）；
 * 4. **纯函数**：不读 DOM、不读时钟、不产生随机数。
 */
import type { MidiExpressionEvent, MidiExpressionKind } from "../../../features/midiEditor/types";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";

/** 表情源：弯音，或某一个控制器号。 */
export type MidiExpressionSource =
    | { readonly kind: "pitch_bend" }
    | { readonly kind: "control_change"; readonly controller: number };

/** 表里的一个可编辑点。`index` 是原表下标（-1 = 还没写回的新点）。 */
export interface MidiExpressionPoint {
    readonly index: number;
    readonly timeSec: number;
    readonly value: number;
}

/** 源的稳定字符串键（缓存 / 日志 / data 属性用；**不是**行的身份）。 */
export function expressionSourceKey(source: MidiExpressionSource): string {
    return source.kind === "pitch_bend" ? "pitch_bend" : "cc:" + String(source.controller);
}

/** 该源的值域（PB 是 14-bit 有符号，其余是 7-bit）。 */
export function expressionValueRange(source: MidiExpressionSource): {
    readonly min: number;
    readonly max: number;
} {
    return source.kind === "pitch_bend" ? { min: -8192, max: 8191 } : { min: 0, max: 127 };
}

/**
 * 把控制器事件的时间吸到网格上。
 *
 * 【为什么吸附必须发生在**编辑**这一层】只在绘制时吸附等于"看起来对格、写进去不对格"：
 * 用户下次打开时点又跑到格子之间。DAW 的通行语义是"落点即网格"。
 *
 * 【为什么不用写死的 Shift】免吸附是用户配置的修饰键（`modifier.noteNoSnap`），
 * 由调用方判定后作为 `noSnap` 传进来。写死 Shift 会让改绑之后的用户以为吸附坏了。
 *
 * @param args.timeSec 原始时间（源域秒）。
 * @param args.grid 音乐网格（I18）。
 * @param args.snapEnabled 吸附总开关。
 * @param args.noSnap 用户此刻按住"免吸附"。
 * @param args.lengthSec 上界（片段长度）；结果被夹在 `[0, lengthSec]`。
 */
export function snapExpressionTime(args: {
    readonly timeSec: number;
    readonly grid: MidiMusicalGrid;
    readonly snapEnabled: boolean;
    readonly noSnap: boolean;
    readonly lengthSec: number;
}): number {
    const length = Number.isFinite(args.lengthSec) ? Math.max(0, args.lengthSec) : 0;
    const raw = Number.isFinite(args.timeSec) ? args.timeSec : 0;
    const clamped = Math.max(0, Math.min(length, raw));
    if (!args.snapEnabled || args.noSnap) return clamped;
    return Math.max(0, Math.min(length, args.grid.snapSec(clamped)));
}

/** 事件是否属于这个源（不看通道）。 */
function matchesSource(kind: MidiExpressionKind, source: MidiExpressionSource): boolean {
    if (source.kind === "pitch_bend") return kind.type === "pitch_bend";
    return kind.type === "control_change" && kind.controller === source.controller;
}

/** 事件的通道（所有带通道的种类都有这个字段）。 */
function kindChannel(kind: MidiExpressionKind): number | null {
    return "channel" in kind ? kind.channel : null;
}

/** 事件的当前值（只有可编辑的两类有"值"）。 */
function kindValue(kind: MidiExpressionKind): number | null {
    if (kind.type === "pitch_bend") return kind.value;
    if (kind.type === "control_change") return kind.value;
    return null;
}

/** 表里与 source 同类同通道的事件（升序下标）。 */
export function matchingPoints(
    events: readonly MidiExpressionEvent[],
    source: MidiExpressionSource,
    channel: number | null,
): MidiExpressionPoint[] {
    const out: MidiExpressionPoint[] = [];
    events.forEach((event, index) => {
        if (!matchesSource(event.kind, source)) return;
        if (channel != null && kindChannel(event.kind) !== channel) return;
        const value = kindValue(event.kind);
        if (value == null) return;
        out.push({ index, timeSec: event.timeSec, value });
    });
    return out;
}

/** 用源 + 通道造一条事件（写回时唯一构造点）。 */
function makeEvent(
    source: MidiExpressionSource,
    channel: number,
    timeSec: number,
    value: number,
): MidiExpressionEvent {
    const range = expressionValueRange(source);
    const clamped = Math.max(range.min, Math.min(range.max, Math.round(value)));
    if (source.kind === "pitch_bend") {
        return { timeSec, kind: { type: "pitch_bend", channel, value: clamped } };
    }
    return {
        timeSec,
        kind: {
            type: "control_change",
            channel,
            controller: source.controller,
            value: clamped,
        },
    };
}

/** 时间的去重键：1µs 精度足够，且不会因为浮点尾数把同一个点算成两个。 */
function timeKey(timeSec: number): number {
    return Math.round(timeSec * 1_000_000);
}

/**
 * 自由画：把 `[t0, t1]` 区间内的同类事件替换成 samples（其它事件不动）。
 *
 * 【为什么是"替换区间"而不是"追加"】画笔来回移动时，同一段时间会被反复经过；
 * 追加会让事件表指数增长，而且旧点会与新点同时存在（画面出现锯齿）。DAW 的
 * 通行语义是"这一笔覆盖这一段"。
 */
export function applyStroke(args: {
    readonly events: readonly MidiExpressionEvent[];
    readonly source: MidiExpressionSource;
    readonly channel: number;
    readonly samples: readonly { readonly timeSec: number; readonly value: number }[];
}): MidiExpressionEvent[] {
    if (args.samples.length === 0) return [...args.events];
    const times = args.samples.map((sample) => sample.timeSec);
    const from = Math.min(...times);
    const to = Math.max(...times);
    const kept = args.events.filter((event) => {
        if (!matchesSource(event.kind, args.source)) return true;
        if (kindChannel(event.kind) !== args.channel) return true;
        return event.timeSec < from - 1e-9 || event.timeSec > to + 1e-9;
    });
    // 同 x 覆盖：后画的覆盖先画的（Map 的写入顺序保证最后一次生效）。
    const byTime = new Map<number, { timeSec: number; value: number }>();
    for (const sample of args.samples) {
        byTime.set(timeKey(sample.timeSec), sample);
    }
    const added = [...byTime.values()]
        .sort((a, b) => a.timeSec - b.timeSec)
        .map((sample) => makeEvent(args.source, args.channel, sample.timeSec, sample.value));
    return normalizeExpression([...kept, ...added]);
}

/** 移动一个点（改时间 + 值，夹在 `[0, length]` 与值域内）。 */
export function movePoint(args: {
    readonly events: readonly MidiExpressionEvent[];
    readonly index: number;
    readonly timeSec: number;
    readonly value: number;
    readonly lengthSec: number;
}): MidiExpressionEvent[] {
    const event = args.events[args.index];
    if (!event) return [...args.events];
    const length = Number.isFinite(args.lengthSec) ? Math.max(0, args.lengthSec) : 0;
    const timeSec = Math.max(0, Math.min(length, args.timeSec));
    const next: MidiExpressionEvent[] = [...args.events];
    if (event.kind.type === "pitch_bend") {
        next[args.index] = {
            timeSec,
            kind: {
                ...event.kind,
                value: Math.max(-8192, Math.min(8191, Math.round(args.value))),
            },
        };
        return next;
    }
    if (event.kind.type === "control_change") {
        next[args.index] = {
            timeSec,
            kind: {
                ...event.kind,
                value: clampControllerValue(args.value),
            },
        };
        return next;
    }
    return next;
}

/**
 * 某一刻的曲线值（悬停读数用）。
 *
 * 【为什么两种源取值方式不同】
 * - **CC 是阶梯**：值一直保持到下一个点，所以答案是"最后一个 `timeSec <= sec` 的点"；
 * - **弯音是折线**：DAW 在两点之间线性插值，答案是相邻两点的线性插值。
 *
 * 旧读数统一取"最后一个点"，于是弯音在两点之间显示的永远是左边那个点的值 ——
 * 用户看到的数字与屏幕上的斜线对不上。
 *
 * @returns 该源在该刻的值；没有可参考的点时为 `null`。
 */
export function expressionValueAt(args: {
    readonly events: readonly MidiExpressionEvent[];
    readonly source: MidiExpressionSource;
    readonly channel: number | null;
    readonly sec: number;
}): number | null {
    const { channel, events, sec, source } = args;
    if (!Number.isFinite(sec)) return null;
    let previous: MidiExpressionPoint | null = null;
    let next: MidiExpressionPoint | null = null;
    for (let index = 0; index < events.length; index += 1) {
        const event = events[index]!;
        if (!matchesSource(event.kind, source)) continue;
        if (channel != null && kindChannel(event.kind) !== channel) continue;
        const value = kindValue(event.kind);
        if (value == null) continue;
        if (event.timeSec <= sec) {
            // 同一时刻多点：最后一个赢（与 normalizeExpression 的去重口径一致）。
            if (previous == null || event.timeSec >= previous.timeSec) {
                previous = { index, timeSec: event.timeSec, value };
            }
            continue;
        }
        if (next == null || event.timeSec < next.timeSec) {
            next = { index, timeSec: event.timeSec, value };
        }
    }
    if (source.kind !== "pitch_bend") return previous ? previous.value : null;
    if (previous && next) {
        const span = next.timeSec - previous.timeSec;
        if (!(span > 1e-9)) return previous.value;
        const ratio = (sec - previous.timeSec) / span;
        return previous.value + (next.value - previous.value) * ratio;
    }
    if (previous) return previous.value;
    return next ? next.value : null;
}

/** 删除一批点（去重、忽略越界下标）。 */
export function removePoints(args: {
    readonly events: readonly MidiExpressionEvent[];
    readonly indices: readonly number[];
}): MidiExpressionEvent[] {
    const drop = new Set<number>();
    for (const index of args.indices) {
        if (Number.isInteger(index) && index >= 0 && index < args.events.length) drop.add(index);
    }
    if (drop.size === 0) return [...args.events];
    return args.events.filter((_event, index) => !drop.has(index));
}

/** 去重键：同 (time, kind, channel, controller/key) 视为同一个点。 */
function pointKey(event: MidiExpressionEvent, unique: number): string {
    const kind = event.kind;
    const time = timeKey(event.timeSec);
    switch (kind.type) {
        case "control_change":
            return time + "|cc|" + kind.channel + "|" + kind.controller;
        case "pitch_bend":
            return time + "|pb|" + kind.channel;
        case "program_change":
            return time + "|pc|" + kind.channel;
        case "channel_aftertouch":
            return time + "|cat|" + kind.channel;
        case "poly_aftertouch":
            return time + "|pat|" + kind.channel + "|" + kind.key;
        // 【为什么 sysex / meta 不参与去重】同一时刻的两条系统消息是**两条**消息，
        // 合并其中一条就是丢事件。用序号让它们永远唯一。
        case "sys_ex":
            return time + "|sysex|" + unique;
        case "meta":
            return time + "|meta|" + kind.kind + "|" + unique;
        // 【未知 message 同 sysex / meta】去重就是丢事件；序号让它们永远唯一。
        case "raw":
            return time + "|raw|" + unique;
    }
}

/**
 * 同 x 去重 + 时间排序（写回前必做）。
 *
 * 【为什么保留"最后一个"】画笔在同一 x 上反复经过时，用户最后看到的那一笔才是
 * 他要的；保留第一个会让画面与结果不一致。
 */
export function normalizeExpression(events: readonly MidiExpressionEvent[]): MidiExpressionEvent[] {
    const seen = new Map<string, MidiExpressionEvent>();
    events.forEach((event, index) => {
        seen.set(pointKey(event, index), event);
    });
    return [...seen.values()].sort((a, b) => a.timeSec - b.timeSec);
}
