/**
 * 试听（audition）：**界面反馈**，不是工程监听。
 *
 * # 为什么它永远不会进导出
 *
 * 试听走前端 WebAudio（`utils/PianoKeySound`，与参数编辑器琴键同一实现），
 * 因此天然不会进入 mixdown / 导出 / 渲染缓存 / 插件 Offline。这不是"我们注意
 * 没有接错线"，而是"根本没有那条线可接"。
 *
 * # 为什么每块面板一个控制器
 *
 * 两个 MIDI 面板可以各自绑定不同 take，设置也就不同。引擎（`pianoKeySound`）
 * 本身是进程级共享的 WebAudio；状态与策略是每面板一份。
 *
 * # 为什么设置读的是"草稿优先"的那一份
 *
 * 用户刚在对话框里关掉试听，下一次点击就该是静音，而不是等一次 IPC 回读。
 */

import React from "react";

import type { MidiNote, MidiPreviewSettings } from "../../../features/midiEditor/types";
import {
    MidiAuditionController,
    type MidiAuditionSettings,
} from "../../../features/midiEditor/audition";

export interface MidiAuditionApi {
    /** 控制器本身（面板把它交给工具条做"试听中"指示）。 */
    readonly audition: MidiAuditionController;
    /** 起一个短音（先停掉所有在响的）。 */
    startAudition(midi: number, velocity: number, channel?: number | null): void;
    /** 停掉所有在响的。 */
    stopAudition(): void;
    /** 绘制试听：越过 4px、草稿出现时发一个短音。 */
    auditionDrawNote(note: MidiNote): void;
}

export function useMidiAudition(args: {
    /** 草稿优先的试听设置（`previewDraft ?? snapshot.data.preview`）。 */
    readonly preview: MidiPreviewSettings | null;
    /** 绘制时是否试听（设置里的一个开关）。 */
    readonly auditionWhileDrawing: boolean;
}): MidiAuditionApi {
    const { auditionWhileDrawing, preview } = args;

    /**
     * 每块面板一个试听控制器。
     *
     * 【为什么不是模块级单例】两个 MIDI 面板可以各自绑定不同 take，设置也就不同。
     */
    const auditionRef = React.useRef<MidiAuditionController | null>(null);
    if (auditionRef.current == null) auditionRef.current = new MidiAuditionController();
    const audition = auditionRef.current;

    const stopAudition = React.useCallback(() => audition.stopAll(), [audition]);
    const startAudition = React.useCallback(
        (midi: number, velocity: number, channel: number | null = null) => {
            audition.stopAll();
            audition.start(midi, velocity, channel);
        },
        [audition],
    );

    /**
     * 绘制试听。
     *
     * 【为什么只在这里调一次】绘制期间音高由按下时的锚点锁定，草稿每帧只改终点；
     * 重复 start 会让每一帧都重新起振。手势收尾统一 stopAll（见 finishGesture）。
     */
    const auditionDrawNote = React.useCallback(
        (note: MidiNote) => {
            if (!auditionWhileDrawing) return;
            startAudition(note.note, note.velocity, note.channel);
        },
        [auditionWhileDrawing, startAudition],
    );

    const auditionSettings = React.useMemo<MidiAuditionSettings | null>(() => {
        if (!preview) return null;
        return {
            enabled: preview.enabled,
            gainDb: preview.gainDb,
            timbre: preview.timbre,
            polyphony: preview.polyphony,
            channels: preview.channels,
        };
    }, [preview]);
    React.useEffect(() => {
        if (!auditionSettings) return;
        audition.setSettings(auditionSettings);
    }, [audition, auditionSettings]);

    // 窗口失焦 / 卸载：不能留下一个一直响的音。
    React.useEffect(() => {
        const onBlur = () => audition.stopAll();
        window.addEventListener("blur", onBlur);
        return () => window.removeEventListener("blur", onBlur);
    }, [audition]);
    React.useEffect(() => stopAudition, [stopAudition]);

    return { audition, startAudition, stopAudition, auditionDrawNote };
}
