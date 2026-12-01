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

import {
    deviceColumnLeftPx,
    horizontalHairlineGeometry,
    readDevicePixelRatio,
} from "../../../utils/devicePixelLine";
import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import type { MidiEditorColors } from "./midiEditorColors";
import { secToX, type MidiViewport } from "./midiViewport";
import { matchingPoints, type MidiExpressionSource } from "./midiExpressionEdit";
import { expressionLaneValueY } from "./midiExpressionLayout";
import { drawLaneGrid } from "./midiLaneChrome";
import type { TimelineTick } from "../timeline/runtime/buildTimelineTicks";

export function MidiExpressionLane({
    ticks,
    readEvents,
    source,
    channel,
    colors,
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
    source: MidiExpressionSource;
    /** 显示过滤：null = 所有通道。 */
    channel: number | null;
    colors: MidiEditorColors;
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
    const canvasRef = React.useRef<HTMLCanvasElement | null>(null);
    const dataRef = React.useRef({ ticks, readEvents, source, channel, colors });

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

        const d = dataRef.current;
        const view: MidiViewport = {
            ...readViewport(),
            viewportWidthPx: width,
            viewportHeightPx: height,
        };

        ctx.fillStyle = d.colors.laneBackground;
        ctx.fillRect(0, 0, width, height);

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
        const guides = d.source.kind === "pitch_bend" ? [-8192, 0, 8191] : [0, 64, 127];
        for (const value of guides) {
            const geometry = horizontalHairlineGeometry(
                expressionLaneValueY(d.source, value, height),
                1,
                dpr,
            );
            ctx.fillRect(0, geometry.top, width, geometry.height);
        }

        const points = matchingPoints(d.readEvents(), d.source, d.channel)
            .map((point) => ({
                x: secToX(view, point.timeSec),
                y: expressionLaneValueY(d.source, point.value, height),
            }))
            // 表可能未排序（刚插入的点在末尾）：画线前按时间排。
            .sort((a, b) => a.x - b.x);
        if (points.length === 0) return;

        /*
         * CC 是**阶梯**（值一直保持到下一个点），弯音是**折线**（DAW 里两点之间
         * 线性插值）。画法不同不是审美：阶梯画成折线会让"值什么时候变"读错。
         */
        ctx.strokeStyle = d.colors.expressionLine;
        ctx.lineWidth = 1.5;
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
        const pointSize = 1 / dpr;
        for (const point of points) {
            if (point.x < 0 || point.x > width) continue;
            ctx.fillRect(
                deviceColumnLeftPx(point.x, dpr, 1),
                horizontalHairlineGeometry(point.y, 1, dpr).top,
                pointSize,
                pointSize,
            );
        }
    }, [readViewport]);

    /*
     * 【赋值与绘制必须在同一个 layout effect 里】见 MidiEditorNotesCanvas 的说明：
     * passive effect 里的赋值晚于 layout effect 里的绘制，画布永远读上一次提交。
     */
    React.useLayoutEffect(() => {
        dataRef.current = { ticks, readEvents, source, channel, colors };
        paint();
    });
    React.useEffect(() => subscribePaint(paint), [paint, subscribePaint]);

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
