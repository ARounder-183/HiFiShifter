/**
 * 参数编辑器的只读 MIDI 音符层（canvas）。
 *
 * 几何全部来自 `buildMidiClipPreview`（与时间轴同一份窗口解析与
 * blocks/grid/profile 降级）。**投影只有一个来源**：`drawPianoRollFrame` 每帧发布
 * 的 `PianoRollRenderViewport` —— 横向轴是主画布用的那一个对象，纵向值域是主画布
 * 绘制曲线时用的那一个值域。本文件不读任何手势总线，也不自己构造轴。
 *
 * 【为什么这条边界必须写死】旧实现读 `pianoRollInteractionViewportBus`，而写 ref
 * 的路径不止一条（竖向逐帧回写只写 ref、不发布），于是每一帧竖向滚动都让背景层
 * 落后一帧；缩放路径若不经 `onFrame`，总线里的 `pxPerSec` 会停在旧值，偏移量随
 * 片段位置线性增大。用户报告"水平与竖直都在偏"即此。见 `panel/renderViewport.ts`。
 */
import React from "react";

import { computeTrackAudibility } from "../../../features/session/trackAudibility";
import type { ClipInfo, TrackInfo } from "../../../features/session/sessionTypes";
import {
    midiChannelMutedFill,
    midiChannelPaint,
} from "../../../features/midiEditor/channelIdentity";
import {
    buildMidiClipPreview,
    buildMidiSourceLine,
} from "../../../features/midiEditor/clipPreview";
import { resolveMidiPreviewIdentity } from "../../../features/midiEditor/previewIdentity";
import { MIDI_PREVIEW_ALPHA } from "../../../features/midiEditor/midiPreviewAlpha";
import { durationToWidthPx, secToViewportPx } from "../renderKernel/timelineAxis";
import { deviceSpan } from "../../../utils/devicePixelRect";
import { useAppTheme } from "../../../theme/AppThemeProvider";
import { readRenderViewport, subscribeRenderViewport } from "./panel/renderViewport";
import { resolvePianoRollSurfaceFrame } from "../../../features/midiEditor/projection/surfaceFrame";
import { frontendLog } from "../../../services/frontendLog";

/**
 * 可见片段预算。
 *
 * 【为什么需要】参数编辑器现在映射**工程里的全部 MIDI 片段**。一个 500 条 MIDI
 * 片段的工程若每条都做完整的 `buildMidiClipPreview`（含 profile / grid 降级），
 * 单帧成本会超过一帧预算。超过这个数时按「焦点 → 其余按轨道 / 起点顺序」降级，
 * 并记一次遥测 —— 焦点片段**永远**在，绝不被预算挤掉。
 */
const MAX_PARAM_MIDI_CLIPS = 256;

interface Props {
    readonly clips: readonly ClipInfo[];
    readonly tracks: readonly TrackInfo[];
    readonly enabled: boolean;
    readonly focusedClipId: string | null;
    /**
     * 可见通道掩码（bit i = 通道 i）。缺省 = 全部可见。
     *
     * 【为什么要传进来】参数编辑器里藏起来的通道，背景层也不该画（N-01）：
     * 否则「我把弦乐藏了」之后，画面上仍有它们的音符块，而点不到、选不中 ——
     * 用户会以为界面坏了。过滤发生在 buildMidiNoteOccurrences 最前面，
     * 因此密度统计与可见内容用同一套口径。
     */
    readonly visibleChannels?: number;
}

/** 参数编辑器只读 MIDI 音符层：画在波形之上、曲线之下，永不接管指针。 */
let lastCanvasSizeWarnAt = 0;

export function MidiNotePreviewCanvas({
    clips,
    tracks,
    enabled,
    focusedClipId,
    visibleChannels = 0xffff,
}: Props) {
    const { mode } = useAppTheme();
    const isDark = mode === "dark";
    const canvasRef = React.useRef<HTMLCanvasElement | null>(null);

    /**
     * 与视口无关的绘制顺序（轨道顺序 → 起点，焦点最后）与轨道可听性。
     *
     * 此前每次 `draw`（滚动 / 缩放 / 每帧发布）都重建 trackIndex、两次 filter、
     * 一次 sort 与两份 order 数组 —— 500 条片段的工程每帧白做一次 O(n log n)。
     * 这些输入只随 clips / tracks / 焦点变化，提到 memo 后滚动热路径零分配。
     */
    const orderedClips = React.useMemo(() => {
        const trackIndex = new Map<string, number>();
        for (let index = 0; index < tracks.length; index += 1) {
            trackIndex.set(tracks[index]!.id, index);
        }
        const ordered = clips
            .filter((clip) => !clip.muted)
            .filter((clip) => (clip.midiTakeNoteData?.length ?? 0) > 0)
            .sort(
                (a, b) =>
                    (trackIndex.get(a.trackId) ?? 0) - (trackIndex.get(b.trackId) ?? 0) ||
                    a.startSec - b.startSec,
            );
        return [
            ...ordered.filter((clip) => clip.id !== focusedClipId),
            ...ordered.filter((clip) => clip.id === focusedClipId),
        ];
    }, [clips, focusedClipId, tracks]);
    const trackAudibility = React.useMemo(() => computeTrackAudibility(tracks), [tracks]);

    const draw = React.useCallback(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;
        // 唯一投影：主画布这一帧用的那一份（见文件头）。
        const view = readRenderViewport();
        const frame = view.surfaceFrame;
        if (!frame) return;
        const rect = canvas.getBoundingClientRect();
        /*
         * 容器尚未布局（1×1 或 0 宽高）时**不要**绘制：此时任何 surface 都只能
         * 按 1 px 建，画完立刻被下一次 resize 覆盖 —— 而旧实现会为这一帧记一条
         * "canvas-size-mismatch" WARN，用户在正常打开面板时先看到一条故障。
         * 跳过是正确行为：布局完成后 ResizeObserver 会再调一次 draw。
         */
        if (rect.width < 8 || rect.height < 8) return;
        /*
         * 主画布还没发布第一帧时，`surfaceFrame` 还是模块初始化的 1×1 占位
         * （`renderViewport.ts` 的 EMPTY_INPUT）。此时面板已经拿到布局尺寸，
         * 按设备像素比一比必然"不匹配"——2026-12-16 11:43:45 那条
         * rectWidth 824 × frameWidth 1 的 WARN 就是它，不是协商失败。
         * 等主画布发布后再判（同一渲染循环的下一帧）。
         */
        if (frame.widthPx <= 1 && frame.heightPx <= 1) return;
        /*
         * 运行期不变量：画布 CSS 尺寸必须等于发布尺寸。
         *
         * 【为什么按**设备像素**比，而不是按 CSS 像素比】布局给出的是小数：
         * 229.5 与 230 在 CSS 像素上差 0.5，而它们落到画布上是**同一个**整数
         * ——`Math.round(229.5 * dpr)` 与 `Math.round(230 * dpr)` 相等。按 CSS
         * 像素比会把这种亚像素取整差报成"k ≠ 1"，于是每次打开面板先来一条
         * 遥测，而实际上什么都没错。画布真正需要相等的那个量就是设备像素宽高
         * （见下面的 `canvas.width`），所以只比它。
         */
        const rectWidth = rect.width > 0 ? rect.width : frame.widthPx;
        const rectHeight = rect.height > 0 ? rect.height : frame.heightPx;
        const dprNow = window.devicePixelRatio || frame.dpr || 1;
        const rectDeviceWidth = Math.round(rectWidth * dprNow);
        const rectDeviceHeight = Math.round(rectHeight * dprNow);
        const sizeMismatch =
            rectDeviceWidth !== Math.round(frame.widthPx * dprNow) ||
            rectDeviceHeight !== Math.round(frame.heightPx * dprNow);
        if (sizeMismatch) {
            // 同一形状每 10 秒最多一条：协商期间的每一帧都报一次会把日志刷满，
            // 而"差多少"在一轮协商里是同一个数值。
            const now = Date.now();
            if (now - lastCanvasSizeWarnAt >= 10_000) {
                lastCanvasSizeWarnAt = now;
                frontendLog("warn", "midi.preview.canvas-size-mismatch", {
                    rectWidth,
                    rectHeight,
                    frameWidth: frame.widthPx,
                    frameHeight: frame.heightPx,
                    // 设备像素是判据，也一并记下：只给 CSS 像素时读的人还得
                    // 自己乘一次 dpr 才知道"到底差几像素"。
                    rectDeviceWidth,
                    rectDeviceHeight,
                    dpr: dprNow,
                });
            }
        }
        const surface = sizeMismatch
            ? resolvePianoRollSurfaceFrame({
                  axis: frame.axis,
                  pitchAxis: {
                      mode: "absolute",
                      valueCenter: view.valueCenter,
                      valueSpan: view.valueSpan,
                  },
                  // 用**取整后**的 CSS 尺寸重新投影：把小数带进去会让这一份
                  // surface 自己又和画布差半像素，于是下一帧再判一次不匹配。
                  widthPx: Math.max(1, Math.round(rectWidth)),
                  heightPx: Math.max(1, Math.round(rectHeight)),
                  dpr: dprNow,
              })
            : frame;
        const width = Math.max(1, surface.widthPx);
        const height = Math.max(1, surface.heightPx);
        const dpr = surface.dpr;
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

        /*
         * 音高轴：**参数**交给预览层，夹取由 `pitchLattice` 与 `pitchValueToY`
         * 共用同一份实现完成。
         *
         * 【为什么不再自己算 `min / max / rowHeight`】旧实现在这里用
         * `valueCenter / valueSpan` 算一遍，主画布用 `pitchViewRef` 算另一遍 ——
         * 两者只在"夹取完全一致"时相等，那是一条**约定**，不是同一性（D-18）。
         * 一个字段两种来源，就是"投影偏了"最常见的形态。
         */
        const span = Math.max(1e-6, Math.min(127, view.valueSpan));
        // 轴直接取主画布那一份（同一个冻结对象），不再自行构造。
        const axis = surface.axis;
        const theme = isDark ? "dark" : "light";
        const mutedFill = midiChannelMutedFill(theme);
        /*
         * 轨道可听性（N-03）。
         *
         * 【为什么背景层要管轨道静音 / 独奏】它画的是"这一轨会响什么"。轨道静音后
         * 声音没了而音符块照旧全亮，用户会以为静音没生效；反过来，别的轨道在独奏
         * 时，被独奏压下去的那些轨道的音符仍然亮着，会让人分不清"现在听到的是谁"。
         *
         * 结论只有两种用途：可听 = 正常浓度；不可听 = 与"音符自身静音"同一种弱化
         * （看得见、但一眼知道它不出声）。判定规则与后端逐字一致，见
         * `features/session/trackAudibility`。
         */
        const audibility = trackAudibility;
        /*
         * **项目级 MIDI 地图**：画工程里**所有** MIDI 片段。
         *
         * 【为什么不再是"只看焦点"】用户打开参数编辑器看的是整段编曲的 MIDI 轮廓，
         * 不是当前一条片段的孤立轮廓。旧实现按 `focusedClipId` + root track 过滤，
         * 于是"只有被选中的那一条有音符块"—— 用户以为自己丢了内容。
         *
         * 现在：焦点片段只提高**浓度**，不再排除任何片段；绘制顺序按「轨道顺序 →
         * 起点」，焦点片段最后画（因此永远在最上层）。顺序的派生在 `orderedClips`
         * 的 memo 里，滚动热路径不再重算。
         */
        const drawOrder = orderedClips;
        /*
         * 视口裁剪 + 预算。
         *
         * 【顺序为什么不能反】先裁剪再预算：屏幕外的片段本来就不该占预算。
         * 预算超限时焦点片段被强制保留（见 `MAX_PARAM_MIDI_CLIPS`）。
         */
        const visible: ClipInfo[] = [];
        const geometry = new Map<string, { leftPx: number; width: number }>();
        for (const clip of drawOrder) {
            const clipLeftPx = secToViewportPx(axis, clip.startSec);
            const clipWidthPx = durationToWidthPx(axis, clip.lengthSec);
            if (clipLeftPx + clipWidthPx < 0 || clipLeftPx > width) continue;
            visible.push(clip);
            geometry.set(clip.id, { leftPx: clipLeftPx, width: clipWidthPx });
        }
        let budgeted = visible;
        if (visible.length > MAX_PARAM_MIDI_CLIPS) {
            const focused = visible.find((clip) => clip.id === focusedClipId) ?? null;
            const rest = visible
                .filter((clip) => clip.id !== focusedClipId)
                .slice(0, MAX_PARAM_MIDI_CLIPS - (focused ? 1 : 0));
            budgeted = focused ? [...rest, focused] : rest;
            frontendLog("warn", "midi.preview.clip-budget", {
                visible: visible.length,
                drawn: budgeted.length,
                limit: MAX_PARAM_MIDI_CLIPS,
            });
        }
        for (const clip of budgeted) {
            const identity = resolveMidiPreviewIdentity(clip);
            const notes = clip.midiTakeNoteData;
            if (!notes || notes.length === 0) continue;
            const place = geometry.get(clip.id);
            if (!place) continue;
            const clipLeftPx = place.leftPx;
            /*
             * 音高来源：画**派生参考线**（M-15）。
             *
             * 【为什么不是音符块】来源片段在时间轴上也不画音符块 —— 它响的是
             * `derivePitchRow` 的结果。参数编辑器若把原始音符块画出来，用户会以为
             * "派生没生效"；画派生线，才与耳朵听到的是同一条东西。
             *
             * 2px 虚线 + 通道色：虚线是"这是推导出来的、不是可编辑的音符"的视觉
             * 语言（与时间轴的实线区分），通道色让多通道来源的每一段仍能分辨。
             */
            if (identity.kind === "midiPitchSource") {
                const segments = buildMidiSourceLine({
                    clip,
                    notes,
                    options: identity.options,
                    pxPerSec: axis.pxPerSec,
                    valueCenter: view.valueCenter,
                    valueSpan: span,
                    heightPx: height,
                    visibleChannels,
                });
                if (segments.length === 0) continue;
                const focusedSource = clip.id === focusedClipId;
                const sourceAlpha = focusedSource
                    ? MIDI_PREVIEW_ALPHA.paramFocused
                    : MIDI_PREVIEW_ALPHA.paramNeighbour;
                ctx.save();
                ctx.lineWidth = 2;
                ctx.setLineDash([4, 3]);
                ctx.lineCap = "butt";
                for (const segment of segments) {
                    const paint = midiChannelPaint(segment.channel, theme, "preview");
                    ctx.globalAlpha = sourceAlpha * MIDI_PREVIEW_ALPHA.profileLine;
                    ctx.strokeStyle = paint.fill;
                    const y = Math.round(segment.centerPx) + 0.5;
                    ctx.beginPath();
                    ctx.moveTo(clipLeftPx + segment.leftPx, y);
                    ctx.lineTo(clipLeftPx + segment.leftPx + segment.widthPx, y);
                    ctx.stroke();
                }
                ctx.restore();
                ctx.globalAlpha = 1;
                continue;
            }
            if (identity.kind !== "midiNotes") continue;
            const preview = buildMidiClipPreview({
                clip,
                notes,
                axis,
                heightPx: height,
                clipLeftPx,
                viewportWidthPx: width,
                // 绝对轴：与主画布的钢琴键**同一函数、同一入参**。
                pitchAxis: {
                    mode: "absolute",
                    valueCenter: view.valueCenter,
                    valueSpan: view.valueSpan,
                },
                // 主画布这一帧的格栅对象；预览层**绝不**重建。
                pitchLattice: surface.pitchLattice,
                dpr,
                surface: "param",
                visibleChannels,
            });
            const focused = clip.id === focusedClipId;
            const baseAlpha = focused
                ? MIDI_PREVIEW_ALPHA.paramFocused
                : MIDI_PREVIEW_ALPHA.paramNeighbour;
            // 轨道不可听（静音 / 被别人的独奏压下去）= 整条片段按"静音"画。
            const silentTrack = audibility.get(clip.trackId)?.audible === false;
            if (preview.mode === "grid") {
                for (const run of preview.runs) {
                    const spanX = deviceSpan(clipLeftPx + run.leftPx, run.widthPx, dpr);
                    const spanY = deviceSpan(run.topPx, run.heightPx, dpr);
                    const paint = midiChannelPaint(run.channel, theme, "preview");
                    const dim = silentTrack || run.muted;
                    ctx.globalAlpha =
                        baseAlpha * (dim ? MIDI_PREVIEW_ALPHA.muted : MIDI_PREVIEW_ALPHA.run);
                    ctx.fillStyle = dim ? mutedFill : paint.fill;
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
                    const dim = silentTrack || column.muted;
                    ctx.globalAlpha =
                        baseAlpha *
                        (dim ? MIDI_PREVIEW_ALPHA.muted : MIDI_PREVIEW_ALPHA.profileBand);
                    ctx.fillStyle = dim ? mutedFill : paint.fill;
                    ctx.fillRect(spanX.left, band.left, spanX.width, band.width);
                    ctx.globalAlpha =
                        baseAlpha *
                        (dim ? MIDI_PREVIEW_ALPHA.muted : MIDI_PREVIEW_ALPHA.profileLine);
                    ctx.fillRect(spanX.left, center.left, spanX.width, center.width);
                }
                continue;
            }
            for (const block of preview.blocks) {
                const paint = midiChannelPaint(block.channel, theme, "preview");
                const dim = silentTrack || block.muted;
                ctx.globalAlpha = dim ? baseAlpha * MIDI_PREVIEW_ALPHA.muted : baseAlpha;
                ctx.fillStyle = dim ? mutedFill : paint.fill;
                const spanX = deviceSpan(clipLeftPx + block.leftPx, block.widthPx, dpr);
                const spanY = deviceSpan(block.topPx, block.heightPx, dpr);
                ctx.fillRect(spanX.left, spanY.left, spanX.width, spanY.width);
            }
        }
        ctx.globalAlpha = 1;
    }, [enabled, focusedClipId, isDark, orderedClips, trackAudibility, visibleChannels]);

    React.useLayoutEffect(() => {
        draw();
        return subscribeRenderViewport(draw);
    }, [draw]);

    /*
     * `h-full w-full` 不是装饰：canvas 是 replaced element，绝对定位 +
     * inset-0 在 width/height 为 auto 时取**固有尺寸**（width/height 属性），
     * 不会自动撑满父级。漏掉这两个类会让布局尺寸被“上一次 canvas.width”
     * 反向放大，越画越大（分形），音符层最终整块消失。
     */
    return (
        <canvas
            ref={canvasRef}
            className="pointer-events-none absolute inset-0 h-full w-full"
            data-hs-midi-note-preview
            aria-hidden
        />
    );
}
