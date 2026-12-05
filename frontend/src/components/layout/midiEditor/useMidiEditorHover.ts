/**
 * 卷帘的**悬停层**：一个下标、一个读数、一条重算路径。
 *
 * # 为什么悬停不进 React
 *
 * 悬停不该引起重渲染（120Hz 触控板会拖垮整块面板），但用户必须看得见"指针到底
 * 落在哪一枚上"—— 画布从 ref 读下标，变了才重画。
 *
 * # 为什么下标与读数必须一起写
 *
 * 分两条路径写就会出现"描边还在、读数没了"（或反过来）。所有路径（命中 / 空白 /
 * 离开 / 手势）都落到 `applyHoverIndex` 与 `readout` 的**同一对**调用上。
 *
 * # 为什么滚动后要重算
 *
 * 指针没动、内容动了：滚动 / 缩放之后同一个客户端坐标指向另一枚音符。这里订阅
 * 重绘通道，用**最后指针位置**重算一次 —— 与参数编辑器"格式化变化后立即重算"
 * 同一条。
 */

import React from "react";

import type { MidiNote } from "../../../features/midiEditor/types";
import type { MessageKey } from "../../../i18n/messages";
import type { MidiViewport } from "./midiViewport";
import type { MidiReadoutApi } from "./useMidiReadout";
import { hitNote } from "./midiHitTest";
import type { MidiItemWindow } from "../../../features/midiEditor/itemWindow";
import {
    isOutsidePlayedWindow,
    resolvePlayedWindow,
} from "../../../features/midiEditor/playedWindow";
import { midiNoteHoverLines } from "./midiNoteHover";
import { MIDI_NO_HOVER, resolveMidiHoverIndex } from "./midiHoverState";
import { isMenuDismissOpen, subscribeMenuDismiss } from "../../../ui/menuDismissStack";

export interface MidiEditorHoverApi {
    /** 最近一次悬停指针的客户端坐标（滚动 / 缩放后用它重算读数）。 */
    readonly lastHoverRef: React.RefObject<{ clientX: number; clientY: number } | null>;
    /** 清空悬停：下标、最后指针、读数三件事一起做。 */
    clearHover(): void;
    /** 按客户端坐标重算悬停（命中 / 空白 / 手势结束共用）。 */
    showNoteHoverAt(clientX: number, clientY: number): void;
    /** 指针在空白处：清下标但**保留**最后指针（滚动后仍要能重算）。 */
    clearHoverKeepPointer(clientX: number, clientY: number): void;
    /** 当前悬停音符的下标（-1 = 没有）。 */
    readHoverIndex(): number;
}

export interface MidiEditorHoverArgs {
    /** 手势期间真正在画的那一份（`draft ?? baseNotes`）。 */
    readonly liveNotes: () => readonly MidiNote[];
    /** 悬停下标的**唯一**写入口。 */
    readonly applyHoverIndex: (next: number) => void;
    /** 读回悬停下标（画布用）。 */
    readonly readHoverIndex: () => number;
    readonly readout: MidiReadoutApi;
    readonly scrollerRef: React.RefObject<HTMLDivElement | null>;
    readonly readViewport: () => MidiViewport;
    /** 片段窗口（越界判定用；源域，见 I15）。 */
    readonly itemWindow: MidiItemWindow;
    readonly readoutPosition: (sec: number) => string;
    readonly readoutDuration: (sec: number) => string;
    readonly subscribePaint: (listener: () => void) => () => void;
    /** 手势进行中（此时悬停被压制）。 */
    readonly isGestureActive: () => boolean;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
    /** 可见通道掩码：被隐藏的音符不该有悬停读数（它根本不在屏幕上）。 */
    readonly visibleChannels: number;
}

export function useMidiEditorHover(args: MidiEditorHoverArgs): MidiEditorHoverApi {
    const {
        applyHoverIndex,
        isGestureActive,
        itemWindow,
        liveNotes,
        readHoverIndex,
        readout,
        readoutDuration,
        readoutPosition,
        readViewport,
        scrollerRef,
        subscribePaint,
        t,
        tVars,
        visibleChannels,
    } = args;

    /** 最近一次悬停指针的客户端坐标（滚动 / 缩放后用它重算读数）。 */
    const lastHoverRef = React.useRef<{ clientX: number; clientY: number } | null>(null);

    const clearHover = React.useCallback(() => {
        lastHoverRef.current = null;
        applyHoverIndex(MIDI_NO_HOVER);
        readout.hideHover();
    }, [applyHoverIndex, readout]);

    const showNoteHoverAt = React.useCallback(
        (clientX: number, clientY: number) => {
            if (isMenuDismissOpen()) {
                clearHover();
                return;
            }
            lastHoverRef.current = { clientX, clientY };
            const rect = scrollerRef.current?.getBoundingClientRect();
            if (!rect) return;
            const view = readViewport();
            const x = clientX - rect.left;
            const y = clientY - rect.top;
            const base = liveNotes();
            const inside =
                x >= 0 && y >= 0 && x <= view.viewportWidthPx && y <= view.viewportHeightPx;
            const hit = inside
                ? hitNote({
                      notes: base,
                      v: view,
                      xPx: x,
                      yPx: y,
                      edgeBandPx: 5,
                      channelMask: visibleChannels,
                  })
                : null;
            applyHoverIndex(
                resolveMidiHoverIndex({
                    hitIndex: hit ? hit.index : null,
                    noteCount: base.length,
                    gestureActive: isGestureActive(),
                }),
            );
            const note = hit ? base[hit.index] : undefined;
            if (!note) {
                readout.hideHover();
                return;
            }
            /*
             * 「会被这条片段播放吗」走**唯一一份**规则（`isOutsidePlayedWindow`，读
             * 取用窗口）：它同时回答「起点在前」与「终点在后」。旧实现把两条不等式
             * 写在这里，而画布用另一套边界 —— 与夹取/绘制各写一份就必然分叉。
             *
             * 【为什么只在这里问，不在画布上画】越过窗口的音符仍然属于这份 take，
             * 仍然可以编辑；把它画成「区外」是在用一条**放置**语义否定**内容**。
             */
            const beyond = isOutsidePlayedWindow(note, resolvePlayedWindow(itemWindow));
            const lines = midiNoteHoverLines({
                note,
                formatPosition: readoutPosition,
                formatDuration: readoutDuration,
                t,
                tVars,
                beyondClip: beyond.start || beyond.end,
            });
            readout.showHover({ clientX, clientY }, [lines.line1, lines.line2]);
        },
        [
            applyHoverIndex,
            clearHover,
            isGestureActive,
            itemWindow,
            liveNotes,
            readout,
            readoutDuration,
            readoutPosition,
            readViewport,
            scrollerRef,
            t,
            tVars,
            visibleChannels,
        ],
    );

    const clearHoverKeepPointer = React.useCallback(
        (clientX: number, clientY: number) => {
            /*
             * 【空白分支也必须清下标】只隐藏读数是不够的：画布仍会按上一次的
             * hoverIndex 画描边，用户看到的是"鼠标移开了、音符还亮着"。
             * 这里保留最后指针（滚动后要按它重算），但下标必须归 -1。
             */
            lastHoverRef.current = { clientX, clientY };
            applyHoverIndex(MIDI_NO_HOVER);
            readout.hideHover();
        },
        [applyHoverIndex, readout],
    );

    /*
     * 菜单是悬停的模态边界：打开时立即清掉下标与读数；关闭后等下一次
     * pointermove 才恢复，不主动恢复。
     */
    React.useEffect(
        () =>
            subscribeMenuDismiss(() => {
                if (isMenuDismissOpen()) clearHover();
            }),
        [clearHover],
    );

    /*
     * 滚动 / 缩放时指针没动、内容动了：用**最后指针位置**重算一次悬停读数。
     */
    React.useEffect(
        () =>
            subscribePaint(() => {
                if (isGestureActive()) return;
                const last = lastHoverRef.current;
                if (last) showNoteHoverAt(last.clientX, last.clientY);
            }),
        [isGestureActive, showNoteHoverAt, subscribePaint],
    );

    return {
        lastHoverRef,
        clearHover,
        showNoteHoverAt,
        clearHoverKeepPointer,
        readHoverIndex,
    };
}
