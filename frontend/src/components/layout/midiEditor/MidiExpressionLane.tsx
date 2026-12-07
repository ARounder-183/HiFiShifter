/**
 * 控制器行的**绘图区**（可写）：一条 lane 只画一个源（弯音，或某一个 CC 号）。
 *
 * 值刻度不在这里：它画在同一条行带左侧的值轴列里（见 `laneAxis`）。
 *
 * # 手势（与卷帘音符**同一套语法**）
 *
 * | 输入 | 空白 | 已有点 |
 * |---|---|---|
 * | 左键单击 | 定位播放头 | 选中该点 |
 * | 左键拖动 | 自由画（每 2px 一个采样） | 移动该点 |
 * | Ctrl + 拖点 | — | 只改值（时间锁在原处） |
 * | 双击 | 插入一个点 | 删除该点 |
 * | Alt + 点击 / 拖动 | 擦除经过的点 | 删除该点 |
 * | 右键 | 行菜单 | 先选中，再开菜单 |
 * | 键盘 | — | Delete / ←→ / ↑↓ / Home / End / Enter / Esc |
 *
 * 【为什么单击空白不再造点】卷帘音符的语法已经是"空白单击 = 定位、拖动 = 画"。
 * 控制器行沿用同一套，用户不需要记第二套规则；单点创建走"双击空白"。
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
import { canvasFont } from "../shared/canvasText";
import type { MidiExpressionEvent } from "../../../features/midiEditor/types";
import type { MidiEditorColors } from "./midiEditorColors";
import type { MidiViewport } from "./midiViewport";
import type { MidiExpressionSource } from "./midiExpressionEdit";
import { midiLaneReferenceValues, midiLaneValueToY } from "./midiLaneModel";
import { laneExpressionProjection } from "./midiExpressionProjection";
import { drawLaneGrid } from "./midiLaneChrome";
import type { TimelineTick } from "../timeline/runtime/buildTimelineTicks";

/**
 * 控制器点的边长（CSS px）。
 *
 * 【为什么从 1 物理像素改成 3 CSS px】1 物理像素在 dpr 1.25 的屏幕上几乎是不可见的
 * 一个亚像素点，而它是**唯一的抓取目标**。3px 与力度柱的 3px 同一条语言，命中容差
 * 另有 7px，两者分工明确：看得见的是 3px，抓得住的是 7px。
 */
export const MIDI_EXPRESSION_POINT_PX = 3;

/**
 * 悬停 / 选中时的光晕边长（CSS px）。
 *
 * 光晕比点大一圈，因此它**包住**点而不是盖住它：值仍然由点的位置编码，
 * 光晕只回答"指针在这里"或"这个点被选中了"。
 */
export const MIDI_EXPRESSION_POINT_HALO_PX = 7;

/** 一个居中的方块（设备像素对齐）。 */
function centeredSquare(
    centerX: number,
    centerY: number,
    sizePx: number,
    dpr: number,
): {
    readonly left: number;
    readonly top: number;
    readonly width: number;
    readonly height: number;
} {
    const horizontal = deviceSpan(centerX - sizePx / 2, sizePx, dpr);
    const vertical = horizontalHairlineGeometry(centerY - sizePx / 2, sizePx, dpr);
    return {
        left: horizontal.left,
        top: vertical.top,
        width: horizontal.width,
        height: vertical.height,
    };
}

export function MidiExpressionLane({
    ticks,
    readEvents,
    source,
    channel,
    colors,
    readViewport,
    subscribePaint,
    readOnly = false,
    readSelectedPointIndex,
    readHoverPointIndex,
    onPointerDown,
    onPointerMove,
    onPointerLeave,
    onDoubleClick,
    onContextMenu,
    onKeyDown,
    ariaLabel,
    emptyHint,
    fontFamily,
}: {
    /** 与卷帘同一份刻度（见 midiLaneChrome.drawLaneGrid）。 */
    ticks: readonly TimelineTick[];
    /** 事件表**读取函数**（draft 优先，见头注）。 */
    readEvents: () => readonly MidiExpressionEvent[];
    source: MidiExpressionSource;
    /** 写入通道（控制器行永远是具体通道，见 MidiLaneSpec.channel）。 */
    channel: number | null;
    colors: MidiEditorColors;
    readViewport: () => MidiViewport;
    subscribePaint: (listener: () => void) => () => void;
    readOnly?: boolean;
    /** 选中的点（原表下标）；null = 没有选中。 */
    readSelectedPointIndex?: () => number | null;
    /** 悬停的点（原表下标）；null = 指针不在点上。 */
    readHoverPointIndex?: () => number | null;
    onPointerDown?: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerMove?: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    onPointerLeave?: () => void;
    onDoubleClick?: (event: React.MouseEvent<HTMLCanvasElement>) => void;
    /** 右键：打开项目自己的菜单（不拦会落到 WebView 的默认菜单上）。 */
    onContextMenu?: (event: React.MouseEvent<HTMLCanvasElement>) => void;
    /** 键盘：控制器行是可编辑的一等表面（见头注的键表）。 */
    onKeyDown?: (event: React.KeyboardEvent<HTMLCanvasElement>) => void;
    /** 无障碍名（五语系，由行带传入 —— 组件自己不该拼文案）。 */
    ariaLabel?: string;
    /** 空行提示（手势语法）；空行时画在绘图区里，有内容就消失。 */
    emptyHint?: string;
    /** 与卷帘同一份字体（提示文字与值轴刻度同源）。 */
    fontFamily?: string;
}) {
    const paint = React.useCallback(
        (frame: CanvasFrame) => {
            const { ctx, width, height, dpr } = frame;
            const d = { ticks, readEvents, source, channel, colors };
            const view: MidiViewport = {
                ...readViewport(),
                viewportWidthPx: width,
                viewportHeightPx: height,
            };

            ctx.fillStyle = d.colors.laneBackground;
            ctx.fillRect(0, 0, width, height);

            /*
             * 【控制器行不做任何选择高亮】事件点不属于某枚音符 —— "哪些点属于选中
             * 音符"本身不是一个可定义的问题（一个 CC 点可以跨越十枚音符）。上一轮
             * 用"整行高的半透明带"近似回答它，结果是盖住网格、还答错。
             */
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

            /*
             * 【只投影可见区间】一条 5000 点的 CC 曲线整表 `map + sort` 是每帧
             * O(n log n)。投影按"事件表引用 + 视口"缓存，窗口里通常只有几十个点。
             * 左侧额外带一个引导点（见 midiExpressionProjection）。
             */
            const projection = laneExpressionProjection({
                events: d.readEvents(),
                source: d.source,
                channel: d.channel,
                view,
                heightPx: height,
                dpr,
            });
            const points = projection.points;
            if (points.length === 0) {
                /*
                 * 空行提示：**手势语法**只在"这一行还是空的、而且能写"时出现。
                 *
                 * 【为什么不是 tooltip】一句话的说明书不该挂在控件上（G-NO-PROSE-
                 * TOOLTIP）：用户读 tooltip 的时机是"我不知道这个按钮是什么"，
                 * 而他需要知道"这块空白能怎么操作"的时机是"这一行什么都没有"。
                 * 那正是这一行被画出来的时刻；一旦有内容它就消失，不再干扰。
                 */
                if (!readOnly && emptyHint) {
                    ctx.fillStyle = d.colors.laneScaleText;
                    ctx.globalAlpha = 0.55;
                    // 字体只有一个出口（见 shared/canvasText 头注）。
                    ctx.font = canvasFont(fontFamily ?? "");
                    ctx.textBaseline = "middle";
                    ctx.fillText(emptyHint, 8, height / 2);
                    ctx.globalAlpha = 1;
                }
                return;
            }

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

            /*
             * 点：3 CSS px 的方块（与力度柱同一种"像素级"记号，不用圆点）。
             *
             * 位置吸附到设备列 —— 否则 dpr=1.5 时点会落在半格上，看起来一会儿大一会儿小。
             * 悬停 / 选中画在**外面**：值由点的位置编码，光晕只回答"指针在哪 / 选中了谁"。
             */
            const hoverIndex = readHoverPointIndex ? readHoverPointIndex() : null;
            const selectedIndex = readSelectedPointIndex ? readSelectedPointIndex() : null;
            for (const point of points) {
                if (point.x < 0 || point.x > width) continue;
                const halo = centeredSquare(point.x, point.y, MIDI_EXPRESSION_POINT_HALO_PX, dpr);
                if (selectedIndex === point.index) {
                    ctx.fillStyle = d.colors.expressionPointSelected;
                    ctx.fillRect(halo.left, halo.top, halo.width, halo.height);
                } else if (hoverIndex === point.index) {
                    ctx.fillStyle = d.colors.expressionPointHover;
                    ctx.fillRect(halo.left, halo.top, halo.width, halo.height);
                }
                const dot = centeredSquare(point.x, point.y, MIDI_EXPRESSION_POINT_PX, dpr);
                ctx.fillStyle = d.colors.expressionPoint;
                ctx.fillRect(dot.left, dot.top, dot.width, dot.height);
            }
        },
        [
            channel,
            colors,
            emptyHint,
            fontFamily,
            readEvents,
            readHoverPointIndex,
            readOnly,
            readSelectedPointIndex,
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
            /*
             * 【键盘可达】控制器行是一块可编辑的表面：Tab 进来之后 Delete / 方向键 /
             * Enter / Esc 都能用。只读时 tabIndex = -1（没有可做的事，不该占 Tab 序）。
             * 焦点环由 `[data-hs-midi-expression-lane]:focus-visible` 给出。
             */
            tabIndex={readOnly ? -1 : 0}
            role="application"
            aria-label={readOnly ? undefined : ariaLabel}
            aria-readonly={readOnly || undefined}
            onKeyDown={readOnly ? undefined : onKeyDown}
            onPointerDown={readOnly ? undefined : onPointerDown}
            onPointerMove={onPointerMove}
            onPointerLeave={onPointerLeave}
            onDoubleClick={readOnly ? undefined : onDoubleClick}
            onContextMenu={onContextMenu}
        />
    );
}
