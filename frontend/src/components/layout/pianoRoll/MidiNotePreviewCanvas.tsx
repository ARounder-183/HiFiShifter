/**
 * 参数编辑器的只读 MIDI 音符层（**canvas**）。
 *
 * # 为什么不是 DOM
 *
 * 旧实现每枚音符一个绝对定位的 `<div>`，上限 4000 个。参数编辑器在缩放 / 平移时
 * 每帧都会重排这些 div —— 4000 次布局，而它们只是**背景信息**。canvas 一帧只画
 * 一次，且与时间轴共用 `planMidiNotePreview` 的几何，于是"同一枚音符在两个面板
 * 里长什么样"变成同一个函数的结果，而不是两套常量。
 *
 * # 三条必须保留的契约
 *
 * 1. **门控不变**：`showMidiNotesInParamEditor && editParam === "pitch"`；
 * 2. **永不接管指针**：`pointer-events-none`（这一层是参考，不是编辑目标）；
 * 3. **跟随视口**：订阅 `pianoRollInteractionViewportBus`，在回调里**直接重绘**，
 *    不进 React 渲染路径（缩放时每帧一次重渲染是旧实现真正的成本）。
 *
 * # 只画 `midiNotes` 身份
 *
 * 一条当音高来源的片段在参数编辑器里由 `clipPitchOverlay` 的虚线表达（"它产生
 * 什么音高"）；再叠一层音符块只会把那条线埋掉。见 `previewIdentity`（I28）。
 */
import React from "react";

import { resolveRootTrackId } from "../../../features/session/trackUtils";
import type { ClipInfo, TrackInfo } from "../../../features/session/sessionTypes";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";
import { planMidiNotePreview } from "../../../features/midiEditor/midiNotePreview";
import { resolveMidiPreviewIdentity } from "../../../features/midiEditor/previewIdentity";
import { useAppTheme } from "../../../theme/AppThemeProvider";
import { buildMidiNoteOccurrences } from "../timeline/runtime/midiNoteGeometry";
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
        const dpr = window.devicePixelRatio || 1;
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
        const rowHeight = height / span;
        const theme = isDark ? "dark" : "light";
        const rootOf = (trackId: string) => resolveRootTrackId([...tracks], trackId);
        for (const clip of clips) {
            if (clip.muted) continue;
            if (resolveMidiPreviewIdentity(clip).kind !== "midiNotes") continue;
            const notes = clip.midiTakeNoteData;
            if (!notes || notes.length === 0) continue;
            if (rootTrackId && rootOf(clip.trackId) !== rootTrackId && clip.id !== focusedClipId) {
                continue;
            }
            const clipLeftPx = clip.startSec * view.pxPerSec - view.scrollLeftPx;
            const clipWidthPx = Math.max(1, clip.lengthSec * view.pxPerSec);
            if (clipLeftPx + clipWidthPx < 0 || clipLeftPx > width) continue;
            const occurrences = buildMidiNoteOccurrences({
                notes,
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
                maxOccurrences: Math.max(2000, Math.ceil(clipWidthPx * 4)),
            });
            if (occurrences.length === 0) continue;
            const preview = planMidiNotePreview({
                occurrences,
                widthPx: clipWidthPx,
                heightPx: height,
                pitchRange: { min, max: min + span },
                pxPerSec: view.pxPerSec,
                rowHeightPx: rowHeight,
            });
            const focused = clip.id === focusedClipId;
            /*
             * 与 MIDI 音符编辑器同一个身份调色板（同一枚音符在两个面板里必须是
             * 同一种颜色，否则用户会以为是两份数据）。alpha 也与时间轴同一套
             * 语义：正常 0.22 / 焦点 0.30 / 静音音符 0.08 —— 这一层是**背景**，
             * 不能盖过曲线与选区。
             */
            ctx.globalAlpha = focused ? 0.3 : 0.22;
            if (preview.mode === "density") {
                for (const column of preview.columns) {
                    const paint =
                        column.channel == null ? null : midiChannelPaint(column.channel, theme);
                    ctx.globalAlpha = (focused ? 0.3 : 0.22) * (0.4 + 0.6 * column.density);
                    ctx.fillStyle = paint?.fill ?? midiChannelPaint(0, theme).fill;
                    ctx.fillRect(
                        clipLeftPx + column.leftPx,
                        column.topPx,
                        Math.max(1, column.widthPx),
                        Math.max(1.5, column.heightPx),
                    );
                }
                continue;
            }
            for (const block of preview.blocks) {
                const paint = midiChannelPaint(block.channel, theme);
                ctx.globalAlpha = block.muted ? 0.08 : focused ? 0.3 : 0.22;
                ctx.fillStyle = paint.fill;
                ctx.fillRect(
                    clipLeftPx + block.leftPx,
                    block.topPx,
                    Math.max(1, block.widthPx),
                    Math.max(2, block.heightPx),
                );
            }
        }
        ctx.globalAlpha = 1;
    }, [clips, enabled, focusedClipId, isDark, rootTrackId, tracks]);

    // 视口变化 → 直接重绘（不进 React 渲染路径）。
    React.useEffect(() => {
        draw();
        return pianoRollInteractionViewportBus.subscribe(draw);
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
