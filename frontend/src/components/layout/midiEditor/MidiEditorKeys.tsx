/**
 * 左列琴键（与参数编辑器**同一套几何**）。
 *
 * # 为什么不再自绘一套
 *
 * 旧实现是 48px 宽、黑键 `#14171c` / 白键 `#d9dde5` 的硬编码色，与参数编辑器的
 * 56px 轴、跟随主题的琴键完全不像同一个应用。这里改用
 * `buildKeyboardInstances`（参数编辑器 GL 轴用的同一个纯函数）产出矩形实例，
 * 再用 Canvas2D 画出来 —— 几何逐像素同构，配色来自 `resolvePianoRollColors`。
 */

import React from "react";

import { AXIS_W } from "../pianoRoll/constants";
import { buildKeyboardInstances } from "../pianoRoll/kernel/scene/keyboardInstances";
import { normalizeCssColor, resolvePianoRollColors } from "../pianoRoll/colors";
import { parseRgbaColor } from "../timeline/runtime/timelineClipGlRenderer";
import { readDevicePixelRatio } from "../../../utils/devicePixelLine";
import { isBlackKey, noteName } from "../../../features/midiEditor/types";
import { visiblePitchBounds, yOfPitch, type MidiViewport } from "./midiViewport";

/** 白键上的音名标签：只标 C，与参数编辑器一致（避免每行都挤一个名字）。 */
const LABEL_PITCHES = [0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120];

export function MidiEditorKeys({
    isDark,
    readViewport,
    subscribePaint,
}: {
    isDark: boolean;
    readViewport: () => MidiViewport;
    subscribePaint: (listener: () => void) => () => void;
}) {
    const canvasRef = React.useRef<HTMLCanvasElement | null>(null);
    const colors = React.useMemo(() => resolvePianoRollColors(isDark), [isDark]);

    const paint = React.useCallback(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        const rect = canvas.getBoundingClientRect();
        const width = Math.max(1, Math.round(rect.width));
        const height = Math.max(1, Math.round(rect.height));
        const dpr = readDevicePixelRatio();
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

        const view = readViewport();
        const bounds = visiblePitchBounds(view);
        const local: MidiViewport = { ...view, viewportHeightPx: height };
        const instances = buildKeyboardInstances({
            view: {
                center: (bounds.low + bounds.high) / 2,
                span: Math.max(1, bounds.high - bounds.low),
            },
            absMin: 0,
            absMax: 127,
            heightPx: height,
            axisWidthPx: width,
            dpr,
            // 与参数编辑器同一投影语义：valueToY(p) 是音高 p 所在行的**上缘**。
            valueToY: (midi) => yOfPitch(local, midi),
            isBlackKey,
            whiteKeyRgba: parseRgbaColor(normalizeCssColor(colors.whiteKey)),
            blackKeyRgba: parseRgbaColor(normalizeCssColor(colors.blackKey)),
            blackKeyGradientRgba: parseRgbaColor(normalizeCssColor(colors.blackKeyGradient)),
            cSeparatorRgba: parseRgbaColor(normalizeCssColor(colors.cSeparator)),
            keySeparatorRgba: parseRgbaColor(normalizeCssColor(colors.keySeparator)),
            axisBorderRgba: parseRgbaColor(normalizeCssColor(colors.axisBorder)),
        });
        for (const item of instances) {
            ctx.fillStyle =
                "rgba(" +
                String(item.rgba[0]) +
                "," +
                String(item.rgba[1]) +
                "," +
                String(item.rgba[2]) +
                "," +
                String(item.rgba[3]) +
                ")";
            ctx.fillRect(item.x, item.y, item.w, item.h);
        }

        // C 音名标签（黑键上不写，与参数编辑器一致）。
        if (view.rowHeightPx >= 10) {
            ctx.font = "10px system-ui, sans-serif";
            ctx.textBaseline = "middle";
            ctx.textAlign = "right";
            ctx.fillStyle = normalizeCssColor(colors.cLabel);
            for (const pitch of LABEL_PITCHES) {
                const top = yOfPitch(local, pitch + 1);
                const bottom = yOfPitch(local, pitch);
                if (bottom < 0 || top > height) continue;
                ctx.fillText(noteName(pitch), width - 4, (top + bottom) / 2);
            }
        }
    }, [colors, readViewport]);

    React.useLayoutEffect(() => {
        paint();
    });
    React.useEffect(() => subscribePaint(paint), [paint, subscribePaint]);

    return (
        <canvas
            ref={canvasRef}
            data-hs-midi-keys
            className="absolute inset-0 h-full w-full"
            style={{ width: AXIS_W, height: "100%" }}
            aria-hidden
        />
    );
}
