/**
 * 控制器行的**外观状态**：哪一条、是否展开、多高。
 *
 * # 为什么高度不是"一个数字"
 *
 * 用户把控制器行拖到很矮时，意图是"折叠它"，不是"留一条 12px 的缝"。而折叠之后
 * 再往上拖，意图是"回到刚才那样高"，不是"从 12px 开始涨"。因此这里有三条语义：
 *
 * 1. 展开时拖到 `collapseBelow` 以下 ⇒ 折叠，并记住刚才的高度；
 * 2. 折叠时向上拖 ≥ 8px ⇒ 恢复，高度回到上次记住的值；
 * 3. 其余情况按钳制后的值写入设置。
 *
 * 记住的高度**只活在内存里**：它是"刚才多高"，不是偏好。落盘会让"我这次临时
 * 折叠一下"变成永久的默认高度。
 */

import React from "react";

import { MIDI_LANE_HEIGHT, type MidiEditorSettings } from "../../../features/midiEditor/settings";

export interface MidiLaneChrome {
    readonly lane: MidiEditorSettings["lane"];
    readonly laneVisible: boolean;
    readonly laneHeightPx: number;
    /** 提交一次控制器行高度（拖拽松手 / 键盘 / 双击复位共用）。 */
    commitLaneHeight(px: number): void;
    /** 双击手柄：回到默认高度并展开。 */
    resetLaneHeight(): void;
}

export function useMidiLaneChrome(args: {
    readonly midiSettings: MidiEditorSettings;
    readonly patchMidiSettings: (patch: Partial<MidiEditorSettings>) => void;
}): MidiLaneChrome {
    const { midiSettings, patchMidiSettings } = args;

    /** 折叠前的高度（只在内存里；不落盘 —— 它是"刚才多高"，不是偏好）。 */
    const lastExpandedLaneHeightRef = React.useRef<number>(MIDI_LANE_HEIGHT.default);

    const commitLaneHeight = React.useCallback(
        (px: number) => {
            const next = Number.isFinite(px) ? Math.round(px) : MIDI_LANE_HEIGHT.default;
            if (!midiSettings.laneVisible) {
                if (next < 8) return;
                patchMidiSettings({
                    laneVisible: true,
                    laneHeightPx: Math.max(
                        MIDI_LANE_HEIGHT.min,
                        Math.min(MIDI_LANE_HEIGHT.max, lastExpandedLaneHeightRef.current),
                    ),
                });
                return;
            }
            if (next < MIDI_LANE_HEIGHT.collapseBelow) {
                lastExpandedLaneHeightRef.current = Math.max(
                    MIDI_LANE_HEIGHT.min,
                    midiSettings.laneHeightPx,
                );
                patchMidiSettings({ laneVisible: false });
                return;
            }
            patchMidiSettings({
                laneVisible: true,
                laneHeightPx: Math.max(MIDI_LANE_HEIGHT.min, Math.min(MIDI_LANE_HEIGHT.max, next)),
            });
        },
        [midiSettings.laneHeightPx, midiSettings.laneVisible, patchMidiSettings],
    );

    const resetLaneHeight = React.useCallback(() => {
        patchMidiSettings({
            laneVisible: true,
            laneHeightPx: MIDI_LANE_HEIGHT.default,
        });
    }, [patchMidiSettings]);

    return {
        lane: midiSettings.lane,
        laneVisible: midiSettings.laneVisible,
        laneHeightPx: midiSettings.laneHeightPx,
        commitLaneHeight,
        resetLaneHeight,
    };
}
