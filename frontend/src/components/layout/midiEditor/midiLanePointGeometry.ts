/**
 * 控制器点的**身份与几何**：选中的是哪个点、指针落在哪个点。
 *
 * # 为什么单独一份
 *
 * 这两件事都是**纯函数**（表格 + 命中），而它们的读者有两个：手势处理器（指针 →
 * 落点）与状态层（事件表变了，重新找到"同一个点"）。放在 hook 文件末尾时，两个
 * 读者都得先 import 那个一千行的 hook。
 */
import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import { snapExpressionTime, type MidiExpressionSource } from "./midiExpressionEdit";
import { midiLaneValueAtY } from "./midiLaneModel";
import { xToSec, type MidiViewport } from "./midiViewport";

/**
 * 选中的控制器点：**带身份**，不只是下标。
 *
 * 见 `rememberLanePoint` 与事件表变化时的那段 effect。
 */
export interface LanePointSelectionRecord {
    readonly laneId: string;
    readonly source: MidiExpressionSource;
    readonly channel: number | null;
    readonly index: number;
    readonly timeSec: number;
    readonly value: number;
}

/** 事件是否属于这条曲线（不看通道）。 */
export function matchesLaneSource(
    event: MidiExpressionEvent,
    source: MidiExpressionSource,
): boolean {
    if (source.kind === "pitch_bend") return event.kind.type === "pitch_bend";
    return event.kind.type === "control_change" && event.kind.controller === source.controller;
}

/** 事件的可编辑值（只有弯音与 CC 有）。 */
export function laneEventValue(event: MidiExpressionEvent): number | null {
    if (event.kind.type === "pitch_bend" || event.kind.type === "control_change") {
        return event.kind.value;
    }
    return null;
}

/** 事件的通道（所有带通道的种类都有这个字段）。 */
export function laneEventChannel(event: MidiExpressionEvent): number | null {
    return "channel" in event.kind ? event.kind.channel : null;
}

/**
 * 在新事件表里重新找到"同一个点"（同源、同通道、同时间、同值）。
 *
 * @returns 找到时的记录（下标已更新）；找不到返回 `null`。
 */
export function resolvePointSelection(
    events: readonly MidiExpressionEvent[],
    record: LanePointSelectionRecord,
): LanePointSelectionRecord | null {
    for (let index = 0; index < events.length; index += 1) {
        const event = events[index]!;
        if (!matchesLaneSource(event, record.source)) continue;
        if (record.channel != null && laneEventChannel(event) !== record.channel) continue;
        if (Math.abs(event.timeSec - record.timeSec) > 1e-9) continue;
        const value = laneEventValue(event);
        if (value == null || Math.abs(value - record.value) > 1e-9) continue;
        return index === record.index ? record : { ...record, index };
    }
    return null;
}

/** 指针 → 这一行的落点（时间已吸附、值已夹到值域）。 */
export function expressionPointOf(
    source: MidiExpressionSource,
    canvas: HTMLCanvasElement,
    event: { clientX: number; clientY: number },
    options: {
        readonly grid: MidiMusicalGrid;
        readonly maxTimeSec: number;
        readonly snapEnabled: boolean;
        readonly noSnap: boolean;
        readonly readViewport: () => MidiViewport;
    },
): {
    readonly x: number;
    readonly y: number;
    readonly heightPx: number;
    readonly timeSec: number;
    readonly value: number;
    /** 与画布尺寸一致的视口（命中测试必须用它，否则横向比例会与绘制差一截）。 */
    readonly view: MidiViewport;
} {
    const rect = canvas.getBoundingClientRect();
    const view = {
        ...options.readViewport(),
        viewportWidthPx: Math.max(1, Math.round(rect.width)),
        viewportHeightPx: Math.max(1, Math.round(rect.height)),
    };
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    return {
        x,
        y,
        heightPx: Math.max(1, Math.round(rect.height)),
        timeSec: snapExpressionTime({
            timeSec: xToSec(view, x),
            grid: options.grid,
            snapEnabled: options.snapEnabled,
            noSnap: options.noSnap,
            lengthSec: options.maxTimeSec,
        }),
        value: midiLaneValueAtY(source, y, rect.height),
        view,
    };
}
