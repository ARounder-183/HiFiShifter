/**
 * 音符画布：网格之上、播放头之下的**全部内容层**。
 *
 * # 层序（从下到上，与设计文档 §6.9 一致）
 *
 * 1. 黑键行背景带（复刻钢琴黑白交替）
 * 2. 鬼影音符（同片段的其他 take）
 * 3. 消费窗口遮罩（片段源窗口之外压暗）
 * 4. 音符（通道条纹 + 状态描边）
 * 5. 框选矩形 / 吸附提示线
 *
 * 【这里曾经有"参考波形"层】MIDI 片段的 `sourcePath` 恒为空（`create_midi_clip` 与
 * `read_midi_take` 都不设它），于是那一层从来没有画出过任何东西 —— 它只是让
 * 每块 MIDI 画布都挂着一个读不存在的波形的 effect。要"对着音频排 MIDI"是另一个
 * 功能（需要一个真正的音频参考源），不在音符编辑器的边界内。
 *
 * 播放头**不在这里**：它由 `MidiPlayheadOverlay` 单独一层逐帧绘制（见该模块头注）。
 * 画在一起意味着播放时每帧重画 1000 个音符；画在这里还会让 `ctx.strokeStyle`
 * 拿到 `var(--qt-playhead)`（Canvas2D 不解析 CSS 变量，赋值被静默忽略）。
 *
 * 网格由 `BackgroundGrid`（SVG）画在本画布**下面**，因此这里不画竖线 ——
 * 网格与标尺必须同源，画两遍必然分叉。
 *
 * # 为什么尺寸来自画布自己
 *
 * `getBoundingClientRect()` 量的是**这块画布**，不是父容器。旧实现的
 * `view.height = size.h - 72` 把力度 lane 的高度从画布高度里减掉，而 CSS 仍按
 * `size.h` 拉伸，于是纵向被放大约 16–25%，命中判定却按未缩放坐标解释指针 ——
 * 这就是"左键选择有偏移"的全部来源。这里画布画多大就是多大（`k ≡ 1`）。
 *
 * # 为什么绘制由订阅驱动而不是 React 渲染驱动
 *
 * 滚动、缩放、拖动都只改 ref。React 重渲染只发生在"选区 / 工具 / 快照"变化时，
 * 因此拖动 1000 个音符里的 3 个不会重渲染整棵面板。
 */

import React from "react";

import { readDevicePixelRatio } from "../../../utils/devicePixelLine";
import { frontendLog } from "../../../services/frontendLog";
import { noteName } from "../../../features/midiEditor/types";
import { CANVAS_TEXT_SIZE_PX, canvasFont, ellipsizeCanvasText } from "../shared/canvasText";
import type { MidiNote } from "../../../features/midiEditor/types";
import type { MidiEditorColors } from "./midiEditorColors";
import type { MidiSnapGuide } from "./midiSnapLatch";
import {
    noteRect,
    rowTopAtPitch,
    secToX,
    visiblePitchBounds,
    type MidiViewport,
} from "./midiViewport";

export interface MidiNotesCanvasData {
    readonly readNotes: () => readonly MidiNote[];
    /**
     * 选中音符的**下标**（升序集合）。
     *
     * 【为什么是下标，不是身份键】画布本来就按下标循环；让它自己去拼身份字符串，
     * 就必然出现「状态里存一种键、绘制里查另一种键」的分叉 —— 那正是选中态从来
     * 没有上过屏的原因。身份（handle）在模型里换成下标，画布只查 O(1) 的集合。
     */
    readonly readSelected: () => ReadonlySet<number>;
    /**
     * 框选**预览**命中的下标（手势期间）。非空时以它为准。
     *
     * 【为什么是下标集合】手势期间不能 `setSelection`（每个 pointermove 一次全树
     * 重渲染），但用户必须看见"框到的音符已经高亮"。下标是命中循环本来就算出来的
     * 东西，转成 key 只会多一次字符串分配。
     */
    readonly readSelectionPreview: () => ReadonlySet<number> | null;
    readonly ghostNotes: readonly MidiNote[];
    /** 试听通道掩码：bit i 置位 = 通道 i 可听（不可听音符整体降 alpha）。 */
    readonly audibleChannels: number;
    readonly colors: MidiEditorColors;
    /**
     * 用户选择的字体族（`useAppTheme().fontFamily`）。
     *
     * 【为什么由调用方注入】画布不读主题 hook：主题一变整块面板重渲染，而画布只
     * 需要"这一次用哪个字体"。注入之后"用户换字体、MIDI 跟着换"是一条数据流。
     */
    readonly fontFamily: string;
    readonly showGhosts: boolean;
    readonly consumeWindow: { readonly startSec: number; readonly endSec: number } | null;
    /**
     * 框选：**内容坐标**。
     *
     * 【为什么不是像素】锚点属于内容：滚动只改变它的屏幕投影。旧实现存视口坐标，
     * 于是“拖到边缘自动滚屏”时锚点留在屏幕上不动，框看起来不跟时间轴走。
     */
    readonly readMarquee: () => {
        readonly anchor: { readonly sec: number; readonly pitch: number };
        readonly current: { readonly sec: number; readonly pitch: number };
    } | null;
    readonly readSnapGuide: () => MidiSnapGuide | null;
    /** 当前音阶的音级（空数组 = 不高亮）。 */
    readonly scaleNotes: readonly number[];
    /**
     * 通道身份色（16 色身份调色板，跟随主题）。
     *
     * 【为什么由调用方注入】调色板依赖 isDark（两套主题同色相、只差明度），
     * 而"当前是哪套主题"是面板的知识。注入之后画布只消费，不自己判断主题 ——
     * 也就不可能出现"画布按深色取色、面板按浅色渲染"的分叉。
     */
    readonly channelColor: (channel: number) => string;
}

/** 音符左缘通道条纹宽度（CSS px）。 */
const CHANNEL_STRIPE_PX = 2;

/** 不可听通道的判定（掩码为 0xFFFF 时全部可听）。 */
function channelAudible(mask: number, channel: number): boolean {
    if (!Number.isFinite(mask)) return true;
    if (mask === 0xffff) return true;
    return (mask & (1 << (Math.round(channel) & 15))) !== 0;
}

export function MidiEditorNotesCanvas({
    data,
    readViewport,
    subscribePaint,
    onPointerDown,
    onPointerMove,
    onPointerLeave,
    onDoubleClick,
    onContextMenu,
}: {
    data: MidiNotesCanvasData;
    readViewport: () => MidiViewport;
    subscribePaint: (listener: () => void) => () => void;
    onPointerDown: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerMove: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerLeave: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onDoubleClick: (event: React.MouseEvent<HTMLCanvasElement>) => void;
    onContextMenu: (event: React.MouseEvent<HTMLCanvasElement>) => void;
}) {
    const canvasRef = React.useRef<HTMLCanvasElement | null>(null);
    const dataRef = React.useRef(data);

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

        const view: MidiViewport = {
            ...readViewport(),
            viewportWidthPx: width,
            viewportHeightPx: height,
        };
        const d = dataRef.current;
        const colors = d.colors;

        // ── 1. 黑键行背景带 ────────────────────────────────────────
        const bounds = visiblePitchBounds(view);
        ctx.fillStyle = colors.blackKeyRowBand;
        for (let pitch = bounds.low; pitch <= bounds.high; pitch += 1) {
            const isBlack = [1, 3, 6, 8, 10].includes(((pitch % 12) + 12) % 12);
            if (!isBlack) continue;
            const top = rowTopAtPitch(view, pitch);
            if (top > height || top + view.rowHeightPx < 0) continue;
            ctx.fillRect(0, top, width, view.rowHeightPx);
        }

        /*
         * ── 1b. 音阶行高亮 ───────────────────────────────────────
         *
         * 与参数编辑器**同一个**音级集合（`scaleNotes` 由模型从工程音阶解析）。
         * 只画属于当前音阶的音高行，压在黑键带之上、音符之下 —— 它是背景信息，
         * 不该盖住任何可交互对象。
         */
        if (d.scaleNotes.length > 0) {
            const pitchClasses = new Set(d.scaleNotes.map((value) => ((value % 12) + 12) % 12));
            ctx.fillStyle = colors.scaleRowBand;
            for (let pitch = bounds.low; pitch <= bounds.high; pitch += 1) {
                if (!pitchClasses.has(((pitch % 12) + 12) % 12)) continue;
                const top = rowTopAtPitch(view, pitch);
                if (top > height || top + view.rowHeightPx < 0) continue;
                ctx.fillRect(0, top, width, view.rowHeightPx);
            }
        }

        // ── 2. 鬼影音符 ───────────────────────────────────────────
        if (d.showGhosts) {
            ctx.globalAlpha = colors.ghostAlpha;
            ctx.fillStyle = colors.noteFill;
            for (const note of d.ghostNotes) {
                const box = noteRect(view, note);
                if (box.left > width || box.left + box.width < 0) continue;
                ctx.fillRect(box.left, box.top, box.width, box.height);
            }
            ctx.globalAlpha = 1;
        }

        // ── 3. 消费窗口遮罩 ───────────────────────────────────────
        if (d.consumeWindow) {
            const startX = secToX(view, d.consumeWindow.startSec);
            const endX = secToX(view, d.consumeWindow.endSec);
            ctx.fillStyle = colors.consumeMask;
            if (startX > 0) ctx.fillRect(0, 0, Math.min(startX, width), height);
            if (endX < width) ctx.fillRect(Math.max(0, endX), 0, width - Math.max(0, endX), height);
        }

        // ── 4. 音符 ───────────────────────────────────────────────
        const notes = d.readNotes();
        const preview = d.readSelectionPreview();
        // 框选预览（手势期间的下标集合）优先；否则读模型算好的选中下标。
        const selectedIndices = preview ?? d.readSelected();
        const minHeight = Math.max(1, view.rowHeightPx - 1);
        for (let index = 0; index < notes.length; index += 1) {
            const note = notes[index]!;
            const box = noteRect(view, note);
            if (box.left > width || box.left + box.width < 0) continue;
            if (box.top > height || box.top + box.height < 0) continue;
            const selected = selectedIndices.has(index);
            const audible = channelAudible(d.audibleChannels, note.channel);
            ctx.globalAlpha = audible ? 1 : colors.noteInaudibleAlpha;
            ctx.fillStyle = note.muted
                ? colors.noteMutedFill
                : selected
                  ? colors.noteSelectedFill
                  : colors.noteFill;
            ctx.fillRect(box.left, box.top, box.width, box.height);

            /*
             * 通道身份条纹（2px，贴在音符左缘）。
             *
             * 【为什么用身份调色板而不是边框色】旧实现拿 noteBorder 当条纹色 ——
             * 那条颜色是"描边"（深色主题下几乎是黑的），于是 16 个通道看起来
             * 一模一样。通道是第四位的身份信息，必须能一眼区分，而 16 色身份调色板
             * （resolveMidiChannelColor）正是为此存在的。
             */
            if (box.width >= 4 && minHeight >= 3) {
                ctx.fillStyle = note.muted ? colors.noteMutedFill : d.channelColor(note.channel);
                ctx.globalAlpha = audible ? 0.9 : colors.noteInaudibleAlpha;
                ctx.fillRect(box.left, box.top, CHANNEL_STRIPE_PX, box.height);
            }

            // 静音：斜线（与时间轴的静音片段同一语义）
            if (note.muted) {
                ctx.globalAlpha = 0.55;
                ctx.strokeStyle = colors.noteBorder;
                ctx.lineWidth = 1;
                ctx.save();
                ctx.beginPath();
                ctx.rect(box.left, box.top, box.width, box.height);
                ctx.clip();
                ctx.beginPath();
                for (let offset = -box.height; offset < box.width; offset += 6) {
                    ctx.moveTo(box.left + offset, box.top + box.height);
                    ctx.lineTo(box.left + offset + box.height, box.top);
                }
                ctx.stroke();
                ctx.restore();
            }

            if (selected) {
                ctx.globalAlpha = 1;
                ctx.strokeStyle = colors.noteSelectedBorder;
                ctx.lineWidth = 1;
                ctx.strokeRect(
                    box.left + 0.5,
                    box.top + 0.5,
                    Math.max(1, box.width - 1),
                    Math.max(1, box.height - 1),
                );
            }
            ctx.globalAlpha = 1;
        }

        // 高缩放时给音符写音名（行高够大才有意义）
        if (view.rowHeightPx >= 18) {
            ctx.font = canvasFont(d.fontFamily, CANVAS_TEXT_SIZE_PX);
            ctx.textBaseline = "middle";
            ctx.textAlign = "left";
            ctx.globalAlpha = 0.85;
            for (let index = 0; index < notes.length; index += 1) {
                const note = notes[index]!;
                const box = noteRect(view, note);
                if (box.left > width || box.left + box.width < 0) continue;
                if (box.width < 28) continue;
                const selected = selectedIndices.has(index);
                ctx.fillStyle = selected ? colors.noteTextOnSelected : colors.noteTextOnFill;
                // 先量宽再画：超宽用省略号，而不是让文字压到下一个音符上。
                const label = ellipsizeCanvasText(
                    noteName(note.note),
                    box.width - 10,
                    d.fontFamily,
                );
                if (!label) continue;
                ctx.fillText(label, box.left + 5, box.top + box.height / 2);
            }
            ctx.globalAlpha = 1;
        }

        // ── 5. 框选与吸附线 ───────────────────────────────────────
        const marquee = d.readMarquee();
        if (marquee) {
            // 内容坐标 → 视口投影。滚动 / 缩放后框会跟着内容伸/缩，而不是留在屏幕上。
            const x0 = secToX(view, marquee.anchor.sec);
            const x1 = secToX(view, marquee.current.sec);
            const y0 = rowTopAtPitch(view, marquee.anchor.pitch);
            const y1 = rowTopAtPitch(view, marquee.current.pitch);
            const left = Math.min(x0, x1);
            const top = Math.min(y0, y1);
            const w = Math.abs(x1 - x0);
            const h = Math.abs(y1 - y0);
            ctx.fillStyle = colors.selectionBand;
            ctx.fillRect(left, top, w, h);
            ctx.strokeStyle = colors.selectionBorder;
            ctx.lineWidth = 1;
            ctx.strokeRect(left + 0.5, top + 0.5, Math.max(1, w - 1), Math.max(1, h - 1));
        }
        const guide = d.readSnapGuide();
        if (guide) {
            const drawGuide = (sec: number, color: string) => {
                const x = Math.round(secToX(view, sec)) + 0.5;
                ctx.strokeStyle = color;
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(x, 0);
                ctx.lineTo(x, height);
                ctx.stroke();
                // 顶部 3px 小三角：锁定的那条更暗，实时的那条更亮。
                ctx.fillStyle = color;
                ctx.beginPath();
                ctx.moveTo(x - 3, 0);
                ctx.lineTo(x + 3, 0);
                ctx.lineTo(x, 4);
                ctx.closePath();
                ctx.fill();
            };
            if (guide.startSec != null) drawGuide(guide.startSec, colors.snapGuideLocked);
            if (guide.endSec != null) drawGuide(guide.endSec, colors.snapGuide);
        }

        // 不变式断言：画布 CSS 高度必须等于绘制高度（k ≡ 1）。
        //
        // 【为什么这里必须留一条运行期检查】k ≠ 1 正是旧实现"左键选择偏移"的根因，
        // 而它只在真实布局里才暴露 —— 单元测试量的是投影函数，量不到浏览器给出的
        // 画布矩形。一旦某次重构又把"减去 lane 高度"之类的算式塞回绘制路径，这条
        // 日志会在第一次绘制就点名两个数字，而不是等用户报"点不准"。
        //
        // 走 frontendLog 而不是 console：全仓唯一日志出口，按用户档位过滤、
        // 60s 去重（每帧调用也只留一条），并且会进文件日志。
        if (Math.abs(rect.height - view.viewportHeightPx) > 1) {
            frontendLog("error", "MIDI 画布尺寸与绘制高度不一致（k != 1）", {
                canvasHeight: rect.height,
                drawHeight: view.viewportHeightPx,
            });
        }
    }, [readViewport]);

    /*
     * 每次提交后重绘。
     *
     * 【为什么不在这里上报尺寸】画布的 CSS 尺寸由视口尺寸决定，视口尺寸又来自
     * 量测 —— 量画布是循环定义（初值 0 ⇒ 画布 0 ⇒ 报回 1×1 ⇒ 永远 1×1，卷帘一片
     * 空白）。尺子是**滚动容器**，由 `useMidiEditorViewport` 统一量；
     * 尺寸变化会经 `subscribePaint` 的 `notify()` 回到这里重绘。
     */
    /*
     * 【赋值与绘制必须在同一个 layout effect 里】
     *
     * React 的提交顺序是 layout effects → 浏览器绘制 → passive effects。把
     * `dataRef.current = data` 放进 `useEffect`（passive），而把 `paint()` 放进
     * `useLayoutEffect`，就等于让画布永远读**上一次**提交的 `data` —— 选中态、
     * 主题、鬼影、可听通道都要等下一次视口重绘才上屏。
     *
     * 注意：`paint` 的依赖仍然是 `[readViewport]`（它必须稳定，因为 paint 是
     * `subscribePaint` 的订阅者）。画布要的是「每次提交后画一次」，不是「data 变了才画」。
     */
    React.useLayoutEffect(() => {
        dataRef.current = data;
        paint();
    });
    React.useEffect(() => subscribePaint(paint), [paint, subscribePaint]);

    return (
        <canvas
            ref={canvasRef}
            data-hs-midi-canvas
            className="absolute inset-0 h-full w-full"
            style={{ touchAction: "none" }}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerLeave={onPointerLeave}
            onDoubleClick={onDoubleClick}
            onContextMenu={onContextMenu}
        />
    );
}
