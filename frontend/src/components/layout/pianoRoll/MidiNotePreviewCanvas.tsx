/**
 * 参数编辑器的只读 MIDI 音符层（canvas）。
 *
 * 几何全部来自 `buildMidiClipPreview`（与时间轴同一份窗口解析与
 * blocks/grid/profile 降级），横向投影走 TimelineAxis，纵向走钢琴轴。
 * 视口变化订阅 `subscribePaint`，与主曲线在同一帧提交，不再慢一个微任务。
 */
import React from "react";

import { resolveRootTrackId } from "../../../features/session/trackUtils";
import type { ClipInfo, TrackInfo } from "../../../features/session/sessionTypes";
import {
    midiChannelMutedFill,
    midiChannelPaint,
} from "../../../features/midiEditor/channelIdentity";
import { buildMidiClipPreview } from "../../../features/midiEditor/clipPreview";
import { resolveMidiPreviewIdentity } from "../../../features/midiEditor/previewIdentity";
import {
    createTimelineAxis,
    durationToWidthPx,
    secToViewportPx,
} from "../renderKernel/timelineAxis";
import { deviceSpan } from "../../../utils/devicePixelRect";
import { useAppTheme } from "../../../theme/AppThemeProvider";
import { pianoRollInteractionViewportBus } from "./pianoRollInteractionViewportBus";

interface Props {
    readonly clips: readonly ClipInfo[];
    readonly tracks: readonly TrackInfo[];
    readonly rootTrackId: string | null;
    readonly enabled: boolean;
    readonly focusedClipId: string | null;
}

/** 参数编辑器只读 MIDI 音符层：画在波形之上、曲线之下，永不接管指针。 */
export function MidiNotePreviewCanvas({
    clips,
    tracks,
    rootTrackId,
    enabled,
    focusedClipId,
}: Props) {
    const { mode } = useAppTheme();
    const isDark = mode === "dark";
    const canvasRef = React.useRef<HTMLCanvasElement | null>(null);

    const draw = React.useCallback(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const view = pianoRollInteractionViewportBus.get();
        const width = Math.max(1, Math.round(view.viewportWidthPx));
        const height = Math.max(1, Math.round(view.viewportHeightPx));
        const dpr = window.devicePixelRatio || view.dpr || 1;
        if (
            canvas.width !== Math.round(width * dpr) ||
            canvas.height !== Math.round(height * dpr)
        ) {
            canvas.width = Math.round(width * dpr);
            canvas.height = Math.round(height * dpr);
        }
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, width, height);
        if (!enabled || view.param !== "pitch") return;

        const span = Math.max(1e-6, Math.min(127, view.valueSpan));
        const min = Math.min(Math.max(view.valueCenter - span / 2, 0), 127 - span);
        const max = min + span;
        const rowHeight = height / span;
        const axis = createTimelineAxis({
            pxPerSec: view.pxPerSec,
            scrollLeftPx: view.scrollLeftPx,
            viewportWidthPx: width,
            dpr,
        });
        const theme = isDark ? "dark" : "light";
        const mutedFill = midiChannelMutedFill(theme);
        const rootOf = (trackId: string) => resolveRootTrackId([...tracks], trackId);
        for (const clip of clips) {
            if (clip.muted) continue;
            if (resolveMidiPreviewIdentity(clip).kind !== "midiNotes") continue;
            const notes = clip.midiTakeNoteData;
            if (!notes || notes.length === 0) continue;
            if (rootTrackId && rootOf(clip.trackId) !== rootTrackId && clip.id !== focusedClipId) {
                continue;
            }
            const clipLeftPx = secToViewportPx(axis, clip.startSec);
            const clipWidthPx = durationToWidthPx(axis, clip.lengthSec);
            if (clipLeftPx + clipWidthPx < 0 || clipLeftPx > width) continue;
            const preview = buildMidiClipPreview({
                clip,
                notes,
                widthPx: clipWidthPx,
                heightPx: height,
                axis,
                pitchRange: { min, max },
                rowHeightPx: rowHeight,
            });
            const focused = clip.id === focusedClipId;
            const baseAlpha = focused ? 0.3 : 0.22;
            if (preview.mode === "grid") {
                for (const run of preview.runs) {
                    const spanX = deviceSpan(clipLeftPx + run.leftPx, run.widthPx, dpr);
                    const spanY = deviceSpan(run.topPx, run.heightPx, dpr);
                    const paint = midiChannelPaint(run.channel, theme, "preview");
                    ctx.globalAlpha = baseAlpha * (run.muted ? 0.28 : 0.72);
                    ctx.fillStyle = run.muted ? mutedFill : paint.fill;
                    ctx.fillRect(spanX.left, spanY.left, spanX.width, spanY.width);
                }
                continue;
            }
            if (preview.mode === "profile") {
                for (const column of preview.columns) {
                    const spanX = deviceSpan(clipLeftPx + column.leftPx, column.widthPx, dpr);
                    const band = deviceSpan(column.topPx, column.heightPx, dpr);
                    const center = deviceSpan(column.centerPx, 1, dpr);
                    const paint = midiChannelPaint(column.channel, theme, "preview");
                    ctx.globalAlpha = baseAlpha * (column.muted ? 0.16 : 0.42);
                    ctx.fillStyle = column.muted ? mutedFill : paint.fill;
                    ctx.fillRect(spanX.left, band.left, spanX.width, band.width);
                    ctx.globalAlpha = baseAlpha * (column.muted ? 0.28 : 0.9);
                    ctx.fillRect(spanX.left, center.left, spanX.width, center.width);
                }
                continue;
            }
            for (const block of preview.blocks) {
                const paint = midiChannelPaint(block.channel, theme, "preview");
                ctx.globalAlpha = block.muted ? baseAlpha * 0.28 : baseAlpha;
                ctx.fillStyle = block.muted ? mutedFill : paint.fill;
                const spanX = deviceSpan(clipLeftPx + block.leftPx, block.widthPx, dpr);
                const spanY = deviceSpan(block.topPx, block.heightPx, dpr);
                ctx.fillRect(spanX.left, spanY.left, spanX.width, spanY.width);
            }
        }
        ctx.globalAlpha = 1;
    }, [clips, enabled, focusedClipId, isDark, rootTrackId, tracks]);

    React.useLayoutEffect(() => {
        draw();
        return pianoRollInteractionViewportBus.subscribePaint(draw);
    }, [draw]);

    return (
        <canvas
            ref={canvasRef}
            className="pointer-events-none absolute inset-0"
            data-hs-midi-note-preview
            aria-hidden
        />
    );
}
