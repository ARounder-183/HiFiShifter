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
    /**
     * 拖动试听：主音符的**音高变了**才发一个短音（同一音高不重复起振）。
     *
     * `null` = 手势结束/取消，清掉去重状态（下一次拖动从零开始）。
     */
    auditionDragNote(note: MidiNote | null): void;
}

export function useMidiAudition(args: {
    /** 草稿优先的试听设置（`previewDraft ?? snapshot.data.preview`）。 */
    readonly preview: MidiPreviewSettings | null;
    /**
     * **试听总开关**（设置项）。
     *
     * 【为什么不再读 preview.enabled】那个字段是**监听**（时间轴播放时响不响）。
     * 用它当试听开关的后果是：为了听清音频轨而关掉监听之后，点音符一声不响 ——
     * 用户以为编辑器坏了。两条语义两条开关（见 MidiEditorSettings.auditionEnabled）。
     */
    readonly enabled: boolean;
    /**
     * **编辑时试听**（设置里的一个开关）。
     *
     * 【为什么只有一个】画与拖是同一个动作的两个粒度，它们回答同一个问题 ——
     * "我改内容的时候要不要听见它"。两个开关的后果是"一半有声音"的编辑器，
     * 而界面上没有任何东西解释为什么（见 `MidiEditorSettings.auditionWhileEditing`）。
     */
    readonly auditionWhileEditing: boolean;
    /**
     * 音高来源片段：把「被点的音符」映射成**那一刻实际发声的派生音高**。
     *
     * 【为什么必须有】来源片段响的不是这些音符，而是压平后的那条线。点一枚音符
     * 却听到它的名义音高，等于对用户撒谎 —— 而且他会据此判断自己改错了音。
     */
    readonly resolvePitch?: (note: MidiNote) => number;
}): MidiAuditionApi {
    const { auditionWhileEditing, enabled, preview, resolvePitch } = args;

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
    const pitchOf = React.useCallback(
        (note: MidiNote) => (resolvePitch ? resolvePitch(note) : note.note),
        [resolvePitch],
    );

    const auditionDrawNote = React.useCallback(
        (note: MidiNote) => {
            if (!auditionWhileEditing) return;
            startAudition(pitchOf(note), note.velocity, note.channel);
        },
        [auditionWhileEditing, pitchOf, startAudition],
    );

    /**
     * 拖动试听的去重与节流状态。
     *
     * 【为什么需要节流】`pointermove` 在 120Hz 触控板上就是每秒 120 次；换音高时
     * "停旧发新"每次都是一次振荡器重建。60ms 是"听起来连续、又不会糊成一片"的折中。
     */
    const dragAuditionRef = React.useRef<{ pitch: number; at: number } | null>(null);

    const auditionDragNote = React.useCallback(
        (note: MidiNote | null) => {
            if (note == null) {
                dragAuditionRef.current = null;
                return;
            }
            if (!auditionWhileEditing) return;
            const pitch = Math.round(pitchOf(note));
            const now = typeof performance !== "undefined" ? performance.now() : Date.now();
            const previous = dragAuditionRef.current;
            // 同一音高：不重复起振（拖动时每帧都会走到这里）。
            if (previous && previous.pitch === pitch) return;
            if (previous && now - previous.at < 60) {
                // 节流窗口内换了音高：记住新音高，但先不发。
                dragAuditionRef.current = { pitch: previous.pitch, at: previous.at };
                return;
            }
            dragAuditionRef.current = { pitch, at: now };
            startAudition(pitch, note.velocity, note.channel);
        },
        [auditionWhileEditing, pitchOf, startAudition],
    );

    const auditionSettings = React.useMemo<MidiAuditionSettings | null>(() => {
        if (!preview) return null;
        return {
            // 试听只认**自己的**开关；监听（preview.enabled）与它无关。
            enabled,
            gainDb: preview.gainDb,
            timbre: preview.timbre,
            polyphony: preview.polyphony,
            channels: preview.channels,
        };
    }, [enabled, preview]);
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

    return { audition, startAudition, stopAudition, auditionDrawNote, auditionDragNote };
}
