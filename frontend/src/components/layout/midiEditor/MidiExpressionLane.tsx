/**
 * 控制器行（可写）：一条 lane 只画一个源（弯音，或某一个 CC 号）。
 *
 * # 手势（与卷帘同一条纪律：没有工具模式）
 *
 * | 区域 | 输入 | 动作 |
 * |---|---|---|
 * | 空白 | 左键拖 | 自由画：每 2 CSS px 一个采样，同 x 覆盖 |
 * | 点（±6px） | 左键拖 | 移动该点（时间 + 值）；Shift = 只改值 |
 * | 点/空白 | Alt+左键拖 | 擦除经过的点 |
 * | 点 | 双击 | 删除该点 |
 *
 * # 为什么读的是**函数**而不是数组
 *
 * 拖动期间事件表在 `expressionDraftRef` 里变，面板不重渲染（手势期间不碰 React
 * 是整块面板的硬约束）。传数组会让 lane 永远画 confirmed —— 用户拖点时曲线不动。
 *
 * # 只读
 *
 * 只由**往返能力位**决定（见 `ExpressionRoundTrip`）：含 sys_ex / meta 的 take
 * 写回会丢事件，因此这里不接手势，标签显示锁与原因。
 */
import React from "react";

import { horizontalHairlineGeometry } from "../../../utils/devicePixelLine";
import { deviceSpan } from "../../../utils/devicePixelRect";
import { useCanvasLayer, type CanvasFrame } from "../shared/canvasLayer";
import type { MidiExpressionEvent, MidiNote } from "../../../features/midiEditor/types";
import type { MidiEditorColors } from "./midiEditorColors";
import { secToX, type MidiViewport } from "./midiViewport";
import { matchingPoints, type MidiExpressionSource } from "./midiExpressionEdit";
import { midiLaneReferenceValues, midiLaneValueToY } from "./midiLaneModel";
import { drawLaneGrid, drawLaneSelectionBands } from "./midiLaneChrome";
import { drawLaneScale, laneSurface } from "./laneSurface";
import type { TimelineTick } from "../timeline/runtime/buildTimelineTicks";

export function MidiExpressionLane({
    readNotes,
    readSelected,
    ticks,
    readEvents,
    source,
    channel,
    colors,
    fontFamily,
    readViewport,
    subscribePaint,
    readOnly = false,
    onPointerDown,
    onPointerMove,
    onPointerLeave,
    onDoubleClick,
    onContextMenu,
}: {
    /** 与卷帘同一份刻度（见 midiLaneChrome.drawLaneGrid）。 */
    ticks: readonly TimelineTick[];
    /** 事件表**读取函数**（draft 优先，见头注）。 */
    readEvents: () => readonly MidiExpressionEvent[];
    /**
     * 音符表与**有效选中下标**（与卷帘 / 力度行同一份）。
     *
     * 【为什么要读音符】控制器行只画事件点，看不出"这些点属于哪几枚音符"。
     * 选择带把选中音符的时间区间铺在背景上，框选期间实时跟着变。
     */
    readNotes: () => readonly MidiNote[];
    readSelected: () => ReadonlySet<number>;
    source: MidiExpressionSource;
    /** 显示过滤：null = 所有通道。 */
    channel: number | null;
    colors: MidiEditorColors;
    /** 用户选择的字体族（刻度文字与卷帘同一份）。 */
    fontFamily: string;
    readViewport: () => MidiViewport;
    subscribePaint: (listener: () => void) => () => void;
    readOnly?: boolean;
    onPointerDown?: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerMove?: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerLeave?: () => void;
    onDoubleClick?: (event: React.MouseEvent<HTMLCanvasElement>) => void;
    /** 右键：打开项目自己的菜单（不拦会落到 WebView 的默认菜单上）。 */
    onContextMenu?: (event: React.MouseEvent<HTMLCanvasElement>) => void;
}) {
    const paint = React.useCallback(
        (frame: CanvasFrame) => {
            const { ctx, width, height, dpr } = frame;
            const d = { ticks, readEvents, readNotes, readSelected, source, channel, colors, fontFamily };
            const view: MidiViewport = {
                ...readViewport(),
                viewportWidthPx: width,
                viewportHeightPx: height,
            };

            ctx.fillStyle = d.colors.laneBackground;
            ctx.fillRect(0, 0, width, height);

            // 选择带：选中音符的时间区间（框选期间实时更新）。
            drawLaneSelectionBands(ctx, {
                notes: d.readNotes(),
                selected: d.readSelected(),
                view,
                heightPx: height,
                color: d.colors.laneSelectionBand,
            });

            // 与卷帘同一份刻度、同一套设备像素落笔（见 drawLaneGrid）。
            drawLaneGrid(ctx, {
                ticks: d.ticks,
                scrollLeftPx: view.scrollLeftPx,
                widthPx: width,
                heightPx: height,
                dpr,
                color: d.colors.laneGrid,
            });

            /*
             * 参考线：CC 是 0 / 64 / 127；PB 是满量程两条 + 中线（0）。
             *
             * 【设备像素】与力度行、卷帘网格同一条落笔契约（见 horizontalHairlineGeometry）。
             */
            ctx.fillStyle = d.colors.laneGrid;
            for (const value of midiLaneReferenceValues(d.source)) {
                const geometry = horizontalHairlineGeometry(
                    midiLaneValueToY(d.source, value, height),
                    1,
                    dpr,
                );
                ctx.fillRect(0, geometry.top, width, geometry.height);
            }

            // 值刻度：与柱子同一帧、同一投影（见 laneSurface 头注）。
            drawLaneScale(
                ctx,
                laneSurface({ widthPx: width, heightPx: height, source: d.source }),
                { color: d.colors.laneScaleText, fontFamily: d.fontFamily },
            );

            const points = matchingPoints(d.readEvents(), d.source, d.channel)
                .map((point) => ({
                    x: secToX(view, point.timeSec),
                    y: midiLaneValueToY(d.source, point.value, height),
                }))
                // 表可能未排序（刚插入的点在末尾）：画线前按时间排。
                .sort((a, b) => a.x - b.x);
            if (points.length === 0) return;

            /*
             * CC 是**阶梯**（值一直保持到下一个点），弯音是**折线**（DAW 里两点之间
             * 线性插值）。画法不同不是审美：阶梯画成折线会让"值什么时候变"读错。
             */
            ctx.strokeStyle = d.colors.expressionLine;
            ctx.lineWidth = 1 / dpr;
            ctx.beginPath();
            if (d.source.kind === "pitch_bend") {
                let started = false;
                for (const point of points) {
                    if (point.x < 0) {
                        // 起点在视口左侧：从边界外接进来，曲线不会凭空断掉。
                        ctx.moveTo(point.x, point.y);
                        started = true;
                        continue;
                    }
                    if (point.x > width) break;
                    if (!started) {
                        ctx.moveTo(point.x, point.y);
                        started = true;
                    } else {
                        ctx.lineTo(point.x, point.y);
                    }
                }
            } else {
                let previous: { x: number; y: number } | null = null;
                for (const point of points) {
                    if (previous) {
                        if (previous.x >= 0 && point.x <= width) {
                            ctx.lineTo(point.x, previous.y);
                            ctx.lineTo(point.x, point.y);
                        }
                    } else {
                        ctx.moveTo(Math.max(0, point.x), point.y);
                    }
                    previous = point;
                }
            }
            ctx.stroke();

            // 点：1 物理像素见方的小方点（与力度柱同一种"像素级"记号，不用圆点）。
            // 位置吸附到设备列 —— 否则 dpr=1.5 时点会落在半格上，看起来一会儿大一会儿小。
            ctx.fillStyle = d.colors.expressionPoint;
            for (const point of points) {
                if (point.x < 0 || point.x > width) continue;
                const x = deviceSpan(point.x, 1, dpr);
                const y = horizontalHairlineGeometry(point.y, 1, dpr);
                ctx.fillRect(x.left, y.top, x.width, y.height);
            }
        },
        [
            channel,
            colors,
            fontFamily,
            readEvents,
            readNotes,
            readSelected,
            readViewport,
            source,
            ticks,
        ],
    );

    /** 内容层：每次提交都画（见 `canvasLayer` 头注）。 */
    const { canvasRef } = useCanvasLayer({ data: null, paint, subscribe: subscribePaint });

    return (
        <canvas
            ref={canvasRef}
            data-hs-midi-expression-lane
            className="absolute inset-0 h-full w-full"
            style={{ touchAction: "none" }}
            onPointerDown={readOnly ? undefined : onPointerDown}
            onPointerMove={onPointerMove}
            onPointerLeave={onPointerLeave}
            onDoubleClick={readOnly ? undefined : onDoubleClick}
            onContextMenu={onContextMenu}
            aria-hidden
        />
    );
}
