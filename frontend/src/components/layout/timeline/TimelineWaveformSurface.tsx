import React from "react";

import { useAppSelector } from "../../../app/hooks";
import type { ClipInfo, TrackInfo } from "../../../features/session/sessionTypes";
import { useAppTheme } from "../../../theme/AppThemeProvider";
import { getWaveformColors } from "../../../theme/waveformColors";
import { timelineViewportBus } from "../../../utils/timelineViewportBus";
import { WaveformSurface } from "../../../waveform/WaveformSurface";
import type { WaveformSceneClip, WaveformSceneRow } from "../../../waveform/sceneBuilder";
import { CLIP_BODY_PADDING_Y, CLIP_HEADER_HEIGHT } from "./constants";
import { compareClipLayerOrder, computeLeadingOverlapSecByClipId } from "./trackOverlap";
import { clipToSceneClip, expandClipToTakeSceneClips } from "./takeLanes";

/**
 * 时间线轨道波形面适配层。
 *
 * 【主要内容】把轨道 / clip 数据组装成波形面所需的 `WaveformSceneRow[]`（含
 * 多 Take 展开），并把时间线的坐标投影交给共享的 `WaveformSurface`。
 *
 * 【作用】时间线侧与波形渲染器之间的唯一适配点：负责「轨道行 → 波形行」的
 * 竖直布局与多 Take lane 投影，其余一律下沉到 `WaveformSurface`。
 *
 * 【与其他模块的关系】
 * - 上游：`kernel/TimelineKernelView` 传入轨道窗口与 `TimelineAxis`（内核模式下
 *   本组件是波形层的唯一挂载点，旧 `TimelineSurface` 已随旧渲染路径删除）。
 * - 横向：多 Take 的 lane 几何复用 `takeLanes.ts`，与 DOM 命中区同源；
 *   时间↔像素换算全部由 axis 提供，本文件不做任何乘法。
 * - 横向：clip 左侧前导重叠由 `trackOverlap.ts` 计算，供重叠区等权混合。
 * - 下游：`waveform/WaveformSurface`。
 */

export const TimelineWaveformSurface = React.memo(function TimelineWaveformSurface(props: {
    tracks: readonly TrackInfo[];
    /** 窗口首行的绝对轨道索引：行 topPx 使用内容绝对坐标，
     * 竖直滚动时由总线 scrollTopPx 统一平移（与 DOM 内容层同帧提交）。 */
    startTrackIndex: number;
    clipsByTrackId: Readonly<Record<string, readonly ClipInfo[]>>;
    rowHeight: number;
    widthPx: number;
    heightPx: number;
    /** 统一坐标投影：视口起点与缩放的唯一来源。 */
    axis: import("../renderKernel/timelineAxis.js").TimelineAxis;
    /**
     * 视口来源：缺省为时间轴总线（旧实现）。
     *
     * 渲染内核接管轨道区后，它有自己的视口真值源；传入内核的适配器即可让波形
     * 与内核同帧跟随，无需让内核重写波形的几何 / 峰值管线。
     */
    viewportSource?: {
        getAxis(): import("../renderKernel/timelineAxis.js").TimelineAxis;
        register(
            layer: {
                name: string;
                paint: (axis: import("../renderKernel/timelineAxis.js").TimelineAxis) => void;
            },
            order: number,
        ): () => void;
    };
    /** 调用方承诺本轨道窗口已含数据模型的最后一行（透传给
     * `WaveformSurface`，解锁竖直复用的底边判定让位，见
     * `geometryCache.canReuseGeometry`）。 */
    rowsEndAtContentBottom?: boolean;
}) {
    const { mode } = useAppTheme();
    // 与内核 clip 面（host 的 buildSparseClipRenderModel 参数）同一份持久化设置：
    // 开关切换即重建场景。
    const showAllTakes = useAppSelector((state) => state.session.showAllTakes);
    const color = React.useMemo(() => getWaveformColors(mode, "timeline").stroke, [mode]);
    const rows = React.useMemo<WaveformSceneRow[]>(
        () =>
            props.tracks.map((track, index) => {
                const clips = props.clipsByTrackId[track.id] ?? [];
                const waveformHeightPx = Math.max(
                    1,
                    props.rowHeight - CLIP_BODY_PADDING_Y - CLIP_HEADER_HEIGHT,
                );
                // 多 Take clip 展开为每个**音频** Take 一条波形 lane；lane
                // 布局本身覆盖全部 Take（含 MIDI），MIDI lane 的音符预览由
                // 画布细节层画在同一几何上。空间不足或开关关闭时回退为单
                // active-take 投影（与 DOM 命中区同套 takeLanes 数学）。
                const sceneClips: WaveformSceneClip[] = [];
                for (const clip of clips.slice().sort(compareClipLayerOrder)) {
                    const laneClips = expandClipToTakeSceneClips(
                        clip,
                        showAllTakes,
                        waveformHeightPx,
                    );
                    if (laneClips) {
                        sceneClips.push(...laneClips);
                        continue;
                    }
                    const base = clipToSceneClip(clip);
                    if (base) sceneClips.push(base);
                }
                return {
                    topPx: (props.startTrackIndex + index) * props.rowHeight,
                    waveformTopPx: CLIP_HEADER_HEIGHT,
                    waveformHeightPx,
                    clips: sceneClips,
                    // 直接传本轨的 clip 列表：`computeLeadingOverlapSecByClipId`
                    // 内部已自行拷贝（它需要排序），此处再拷一次纯属浪费。
                    leadingOverlapSecByClipId: computeLeadingOverlapSecByClipId(clips),
                };
            }),
        [props.clipsByTrackId, props.rowHeight, props.startTrackIndex, props.tracks, showAllTakes],
    );

    return (
        <WaveformSurface
            rows={rows}
            heightPx={props.heightPx}
            axis={props.axis}
            viewportTopPx={props.startTrackIndex * props.rowHeight}
            color={color}
            viewportSource={props.viewportSource ?? timelineViewportBus}
            /* 时间轴的 rows **不做水平窗口化**：`clipsByTrackId` 由
               `TimelineKernelView` 按「每条可见轨道的全部 clip」构建（见其
               `waveformClipsByTrackId`），与水平位置无关。因此视口平移到任何
               位置，所需的 clip 都已在 rows 里，几何可以只做 uniform 平移
               （`repaint()`）而不重建 —— 这正是「大量波形下拖动时间轴不卡顿」
               的关键。⚠ 若上游将来改成按时间窗裁剪 rows，这里必须改回缺省
               （false），否则波形会缺内容；判定细节见 `geometryCache`。 */
            rowsCoverViewport
            rowsEndAtContentBottom={props.rowsEndAtContentBottom === true}
        />
    );
});
