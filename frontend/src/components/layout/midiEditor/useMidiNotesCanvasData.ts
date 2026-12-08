/**
 * 音符画布的**数据袋子**：把面板上的十几个读数收成一份 `MidiNotesCanvasData`。
 *
 * # 为什么单独一份
 *
 * 画布只问"这一枚是什么颜色 / 选中没有 / 参不参与派生"，而这些问题分别来自主题、
 * 选区、快照与设置。把这层映射放在卷帘的 DOM 结构里，读布局的人要先跳过六十行
 * "哪个设置映射到哪个字段"。
 */
import React from "react";

import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";
import { noteColorFor, noteLengthLabel } from "../../../features/midiEditor/noteColor";
import type { MidiEditorColors } from "./midiEditorColors";
import type { MidiNotesCanvasData } from "./MidiEditorNotesCanvas";
import type { MidiRollModel } from "./midiModelFacades";
import type { MidiEditorSettings } from "../../../features/midiEditor/settings";
import type { TimeFormatContext } from "../timeline/timeFormat";
import type { MidiSnapGuide } from "./midiSnapLatch";

export function useMidiNotesCanvasData(args: {
    readonly roll: MidiRollModel;
    readonly colors: MidiEditorColors;
    readonly fontFamily: string;
    readonly isDark: boolean;
    readonly midiSettings: MidiEditorSettings;
    readonly snapGuideRef: React.RefObject<MidiSnapGuide | null>;
    readonly timeContext: TimeFormatContext;
}): {
    readonly channelPaint: (channel: number) => ReturnType<typeof midiChannelPaint>;
    readonly canvasData: MidiNotesCanvasData;
} {
    const { colors, fontFamily, isDark, midiSettings, roll, snapGuideRef, timeContext } = args;
    // 画布的三个读数住在卷帘门面里；摊平成同名的局部量，下面的数据袋子才读得懂。
    const { ghostNotes, readDisplayNotes, readSelectionPreview } = roll;
    /** 通道身份色（主题相关）：画布与着色模式共用**同一个**函数。 */
    const channelPaint = React.useCallback(
        (channel: number) => midiChannelPaint(channel, isDark ? "dark" : "light"),
        [isDark],
    );

    const canvasData: MidiNotesCanvasData = React.useMemo(
        () => ({
            // 【唯一入口】draft ?? pending.after ?? confirmed —— 见 readDisplayNotes。
            readNotes: readDisplayNotes,
            readSelectionPreview,
            readSelected: roll.readSelected,
            fontFamily,
            ghostNotes,
            // 【草稿优先】连点两个通道时，第二次点击必须在**同一次提交**里看到效果，
            // 不能等一次 IPC 回读（否则第二次点击像是没反应）。
            audibleChannels: roll.preview?.channels ?? 0xffff,
            colors,
            showGhosts: midiSettings.showGhosts,
            readSnapGuide: () => snapGuideRef.current,
            channelPaint,
            /*
             * 着色模式（F-06）：三种模式各自回答一个问题，判定在 `noteColorFor`。
             * 画布只问"这一枚是什么颜色"，因此切模式不需要画布知道有几种模式。
             */
            noteColor: (note) =>
                noteColorFor({
                    mode: midiSettings.noteColorMode,
                    note,
                    channelPaint,
                    theme: isDark ? "dark" : "light",
                }),
            /*
             * 时值标签（F-05）：关掉时返回空串 —— 画布据此**不写**，而不是写一个
             * 空标签占位。BPM 用编辑器自己的（take 的速度），否则时值会在导入的
             * MIDI 上整体错一档。
             */
            formatNoteLength: midiSettings.showNoteLength
                ? (lengthSec: number) => noteLengthLabel(lengthSec, timeContext.bpm)
                : () => "",
            quantizePreview: roll.quantizePreview,
            takeDiff: roll.takeDiff,
            showChannelBadge: midiSettings.showChannelBadge,
            readHoverIndex: roll.readHoverIndex,
            scaleSegments: roll.scaleBands,
            readPitchSource: roll.readPitchSource,
            visibleChannels: midiSettings.visibleChannels,
        }),
        [
            colors,
            channelPaint,
            fontFamily,
            midiSettings.noteColorMode,
            midiSettings.showNoteLength,
            timeContext.bpm,
            ghostNotes,
            isDark,
            midiSettings.showChannelBadge,
            midiSettings.showGhosts,
            roll.quantizePreview,
            roll.takeDiff,
            readDisplayNotes,
            readSelectionPreview,
            roll.readHoverIndex,
            roll.readSelected,
            roll.readPitchSource,
            midiSettings.visibleChannels,
            roll.scaleBands,
            snapGuideRef,
            roll.preview?.channels,
        ],
    );

    return { channelPaint, canvasData };
}
