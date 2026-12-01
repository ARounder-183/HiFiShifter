import React from "react";
import { pianoRollInteractionViewportBus } from "./pianoRollInteractionViewportBus";
import { buildMidiNoteOccurrences } from "../timeline/runtime/midiNoteGeometry";
import { resolveRootTrackId } from "../../../features/session/trackUtils";
import type { ClipInfo, TrackInfo } from "../../../features/session/sessionTypes";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";
import { useAppTheme } from "../../../theme/AppThemeProvider";

interface Props {
    clips: readonly ClipInfo[];
    tracks: readonly TrackInfo[];
    rootTrackId: string | null;
    enabled: boolean;
    focusedClipId: string | null;
}

/** 参数编辑器只读 MIDI 音符层：画在波形之上、曲线之下，永不接管指针。 */
export function MidiNoteOverlay({ clips, tracks, rootTrackId, enabled, focusedClipId }: Props) {
    const { mode } = useAppTheme();
    const isDark = mode === "dark";
    const view = React.useSyncExternalStore(
        pianoRollInteractionViewportBus.subscribe,
        pianoRollInteractionViewportBus.get,
        pianoRollInteractionViewportBus.get,
    );
    if (!enabled || view.param !== "pitch") return null;
    const span = Math.max(1e-6, Math.min(127, view.valueSpan));
    const min = Math.min(Math.max(view.valueCenter - span / 2, 0), 127 - span);
    const rowHeight = view.viewportHeightPx / span;
    const rootOf = (trackId: string) => resolveRootTrackId([...tracks], trackId);
    const visible = clips.filter((clip) => {
        if (clip.muted) return false;
        if (!clip.midiTakeNoteData || clip.midiTakeNoteData.length === 0) return false;
        if (rootTrackId && rootOf(clip.trackId) !== rootTrackId && clip.id !== focusedClipId)
            return false;
        const endX = (clip.startSec + clip.lengthSec) * view.pxPerSec - view.scrollLeftPx;
        const startX = clip.startSec * view.pxPerSec - view.scrollLeftPx;
        return endX >= 0 && startX <= view.viewportWidthPx;
    });
    const elements: React.ReactNode[] = [];
    for (const clip of visible) {
        const occurrences = buildMidiNoteOccurrences({
            notes: clip.midiTakeNoteData ?? [],
            clipLengthSec: clip.lengthSec,
            playbackRate: clip.playbackRate,
            reversed: clip.reversed,
            loopEnabled: clip.loopEnabled,
            sourceStartSec: clip.sourceStartSec,
            sourceEndSec: clip.sourceEndSec,
            loopCycle: clip.loopPeriodSec
                ? {
                      cycleSec: clip.loopPeriodSec,
                      fwdAnchorSec: clip.sourceStartSec,
                      revAnchorEndSec: clip.sourceEndSec,
                  }
                : null,
            maxOccurrences: 4000,
        });
        for (let index = 0; index < occurrences.length; index += 1) {
            const occurrence = occurrences[index]!;
            const x = (clip.startSec + occurrence.startSec) * view.pxPerSec - view.scrollLeftPx;
            const width = Math.max(1, (occurrence.endSec - occurrence.startSec) * view.pxPerSec);
            const y = (1 - (occurrence.note + 0.5 - min) / span) * view.viewportHeightPx;
            if (y < -rowHeight || y > view.viewportHeightPx + rowHeight) continue;
            const focused = clip.id === focusedClipId;
            elements.push(
                <div
                    key={`${clip.id}:${index}`}
                    className="pointer-events-none absolute rounded-[2px]"
                    style={{
                        left: x,
                        top: y - rowHeight * 0.38,
                        width,
                        height: Math.max(2, rowHeight * 0.62),
                        // 与 MIDI 音符编辑器同一个身份调色板：同一枚音符在两个
                        // 面板里必须是同一种颜色，否则用户会以为是两份数据。
                        background: midiChannelPaint(occurrence.channel, isDark ? "dark" : "light")
                            .fill,
                        opacity: occurrence.muted ? 0.08 : focused ? 0.22 : 0.15,
                    }}
                />,
            );
        }
    }
    return (
        <div className="pointer-events-none absolute inset-0" data-hs-midi-note-overlay>
            {elements}
        </div>
    );
}
