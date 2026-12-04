/**
 * 标尺顶部的**时间范围**拖动（M-02）。
 *
 * # 为什么是"标尺顶部 6px"而不是"标尺任意位置拖"
 *
 * 标尺的其余部分已经绑定**连续拖动 seek**（见 `midiRulerSeek`）：按住拖 = 播放头
 * 跟着走。把范围拖动也挂在整条标尺上，两者必然互相抢。顶部 6px 是一条**专用**
 * 手势带 —— 它同时是范围自身的视觉（band）所在的位置，用户看到什么就能拖什么。
 *
 * # 为什么松手才改选区
 *
 * 拖动期间每帧都在改范围（画布要跟手），但选区只在松手时变一次：选区一变，菜单
 * 可用态、检查器、状态片全部要重渲，逐帧做等于把面板拖成幻灯片。
 */
import React from "react";

import type { MidiNote } from "../../../features/midiEditor/types";
import {
    clearMidiTimeRange,
    normalizeMidiTimeRange,
    resolveTimeRangeSelection,
    setMidiTimeRange,
} from "../../../features/midiEditor/timeRange";
import { indicesOfHandles, type MidiNoteHandle } from "./midiNoteIdentity";
import type { MidiReadoutApi } from "./useMidiReadout";
import { xToSec, type MidiViewport } from "./midiViewport";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";

export interface MidiEditorTimeRangeApi {
    /** 在范围带上按下：开始一次范围拖动。 */
    onTimeRangePointerDown(event: React.PointerEvent<HTMLDivElement>): void;
}

export function useMidiEditorTimeRange(args: {
    /** 绑定键（`clipId|takeId`）：换片段即清范围。 */
    readonly bindingKey: string;
    readonly readViewport: () => MidiViewport;
    readonly baseNotes: () => readonly MidiNote[];
    readonly selectionRef: React.RefObject<ReadonlySet<MidiNoteHandle>>;
    readonly selectAgainst: (
        table: readonly MidiNote[],
        indices: readonly number[],
        intentional: boolean,
    ) => void;
    readonly requestFrame: () => void;
    /** 手势读数层：拖动期间在标尺上显示起止时间（C-5）。 */
    readonly readout: MidiReadoutApi;
    /** 起止秒 → 读数行。i18n 留在调用方（这里不该知道分隔符长什么样）。 */
    readonly describeRange: (startSec: number, endSec: number) => readonly string[];
}): MidiEditorTimeRangeApi {
    const {
        baseNotes,
        bindingKey,
        describeRange,
        readout,
        readViewport,
        requestFrame,
        selectAgainst,
        selectionRef,
    } = args;

    // 换片段 = 清范围（范围是内容坐标，换一条内容后它没有意义）。
    React.useEffect(() => {
        clearMidiTimeRange();
        requestFrame();
    }, [bindingKey, requestFrame]);

    const onTimeRangePointerDown = React.useCallback(
        (event: React.PointerEvent<HTMLDivElement>) => {
            if (event.button !== 0) return;
            // 不 preventDefault 的话，浏览器会把焦点搬到容器上（与标尺 seek 同一条）。
            event.preventDefault();
            event.stopPropagation();

            const band = event.currentTarget;
            /** 指针 → **内容**秒（源域；标尺与卷帘同一个投影）。 */
            const secAt = (clientX: number): number => {
                const rect = band.getBoundingClientRect();
                return xToSec(readViewport(), clientX - rect.left);
            };

            const startSec = secAt(event.clientX);
            let lastSec = startSec;
            let moved = false;

            /*
             * 拖动中的视觉：带子自己变成实心范围色（CSS 按这个属性选规则），
             * 并在标尺上显示起止时间。
             *
             * 【为什么用 DOM 属性而不是 React 状态】拖动是逐帧的；把它抬进 state 会让
             * 整个面板以指针频率重渲染（与"松手才改选区"是同一条理由）。
             */
            band.dataset.hsMidiTimeRangeDragging = "1";
            readout.setGestureActive(true);

            const write = (clientX: number, clientY: number) => {
                lastSec = secAt(clientX);
                // 静默：拖动中的每一帧只改值，画布由 requestFrame 跟手。
                setMidiTimeRange(normalizeMidiTimeRange(startSec, lastSec), { silent: true });
                readout.showPointer({ clientX, clientY }, describeRange(startSec, lastSec));
            };

            const onMove = (moveEvent: MouseEvent) => {
                moved = true;
                write(moveEvent.clientX, moveEvent.clientY);
                requestFrame();
            };

            let disposed = false;
            const finish = (commit: boolean) => {
                if (disposed) return;
                disposed = true;
                unsubscribeAbort();
                window.removeEventListener("mousemove", onMove, true);
                window.removeEventListener("mouseup", onUp, true);
                delete band.dataset.hsMidiTimeRangeDragging;
                readout.hidePointer();
                readout.setGestureActive(false);

                const range = commit && moved ? normalizeMidiTimeRange(startSec, lastSec) : null;
                if (range === null) {
                    // 一次点击（没有拖动）= 清除范围：这是"取消"的唯一自然手势。
                    clearMidiTimeRange();
                    requestFrame();
                    return;
                }
                // 通知一次：状态片 / 菜单可用态据此更新。
                setMidiTimeRange(range);
                /*
                 * 选区 = 范围内的音符 **∩** 原选区。
                 *
                 * 【为什么有选区时要取交集】范围是"缩小作用域"的手势：用户先框选
                 * 了一批音符，再在标尺上划一段，意思显然是"这些里面落在这段的"。
                 * 反过来（直接替换）会把他刚才的选择悄悄扩大。
                 */
                const table = baseNotes();
                const next = resolveTimeRangeSelection({
                    notes: table,
                    range,
                    previousIndices: indicesOfHandles(table, selectionRef.current),
                });
                selectAgainst(table, next, true);
                requestFrame();
            };

            const onUp = () => finish(true);
            const unsubscribeAbort = registerDragAbort(() => finish(false));

            window.addEventListener("mousemove", onMove, true);
            window.addEventListener("mouseup", onUp, true);
        },
        [
            baseNotes,
            describeRange,
            readViewport,
            readout,
            requestFrame,
            selectAgainst,
            selectionRef,
        ],
    );

    return { onTimeRangePointerDown };
}
