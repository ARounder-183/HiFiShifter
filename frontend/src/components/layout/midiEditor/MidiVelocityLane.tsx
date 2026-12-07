/**
 * 力度 lane（可写）。
 *
 * 柱子的 x 来自 `midiVelocityLayout.velocityBarRects`（与命中测试**同一份**几何），
 * 因此横向滚动、缩放、改变行高都不会让柱子与音符错位；同起点的和弦按 1px 扇开，
 * 超过四枚并成一根聚合柱。柱宽 3px 是刻意的：再宽会在密集和弦上糊成一片。
 *
 * 拖动改力度由面板模型处理（窗口级手势），本组件只负责画与"按下"。
 */

import React from "react";

import { horizontalHairlineGeometry } from "../../../utils/devicePixelLine";
import { deviceSpan } from "../../../utils/devicePixelRect";
import { useCanvasLayer, type CanvasFrame } from "../shared/canvasLayer";
import type { MidiNote } from "../../../features/midiEditor/types";
import type { MidiEditorColors } from "./midiEditorColors";
import type { MidiViewport } from "./midiViewport";
import { velocityBarRects } from "./midiVelocityLayout";
import { velocityValueToY } from "./midiLaneGeometry";
import { drawLaneGrid, drawLaneSelectionBands } from "./midiLaneChrome";
import { drawLaneScale, laneSurface } from "./laneSurface";
import type { TimelineTick } from "../timeline/runtime/buildTimelineTicks";

export function MidiVelocityLane({
    ticks,
    readNotes,
    readSelected,
    colors,
    fontFamily,
    readViewport,
    subscribePaint,
    onPointerDown,
    onPointerMove,
    onPointerLeave,
    onDoubleClick,
    onContextMenu,
}: {
    /** 与卷帘同一份刻度（见 midiLaneChrome.drawLaneGrid）。 */
    ticks: readonly TimelineTick[];
    /**
     * 音符表**读取函数**（不是数组）。
     *
     * 【为什么是函数】力度拖动期间音符在 `draftRef` 里变，而面板**不重渲染**
     * （那是"手势期间不碰 React"的全部意义）。传数组会让 lane 永远画 confirmed，
     * 用户拖力度时柱子不动。画布与 lane 读同一个 `displayNotes` 入口。
     */
    readNotes: () => readonly MidiNote[];
    /** 选中音符的下标集合（与画布同一份，见 MidiNotesCanvasData.readSelected）。 */
    readSelected: () => ReadonlySet<number>;
    colors: MidiEditorColors;
    /** 用户选择的字体族（刻度文字与卷帘同一份）。 */
    fontFamily: string;
    readViewport: () => MidiViewport;
    subscribePaint: (listener: () => void) => () => void;
    onPointerDown: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    /** 悬停：光标在柱子上是 ns-resize（上下拖动改力度），并给出该柱的力度读数。 */
    onPointerMove: (event: React.PointerEvent<HTMLCanvasElement>) => void;
    /** 离开：读数必须跟着消失（否则它会停在最后那个位置上）。 */
    onPointerLeave?: () => void;
    /**
     * 双击一根柱子 = 打开"固定力度"对话框（D-15）。
     *
     * 【为什么与控制器行同一条手势语言】控制器点双击是"删掉它"，力度柱双击不能删
     * （删的是音符，不是力度）—— 但它同样应该是"就地改这一个值"，而不是逼用户
     * 先选中、再走菜单、再输入。对话框预填该柱的力度，一次提交。
     */
    onDoubleClick?: (event: React.MouseEvent<HTMLCanvasElement>) => void;
    /** 右键：打开项目自己的菜单（不拦会落到 WebView 的默认菜单上）。 */
    onContextMenu?: (event: React.MouseEvent<HTMLCanvasElement>) => void;
}) {
    const paint = React.useCallback(
        (frame: CanvasFrame) => {
            const { ctx, width, height, dpr } = frame;
            const d = { ticks, readNotes, readSelected, colors, fontFamily };
            const selected = d.readSelected();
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

            const yFor = (velocity: number) => velocityValueToY(velocity, height);

            /*
             * 参考线：127 / 64 / 0 三档，只画横线不写数字（数字在读数气泡里）。
             *
             * 【为什么走 horizontalHairlineGeometry】`Math.round(y) + 0.5` 是"CSS 像素
             * 半格"的写法：dpr=1.5 时它落在 1.5 个物理像素上，线宽被抗锯齿摊成两行灰 ——
             * 与网格竖线（严格 1 物理像素）粗细不一致。这里与卷帘共用同一套落笔。
             */
            ctx.fillStyle = d.colors.laneGrid;
            for (const value of [127, 64, 0]) {
                const geometry = horizontalHairlineGeometry(yFor(value), 1, dpr);
                ctx.fillRect(0, geometry.top, width, geometry.height);
            }

            /*
             * 值刻度：画在网格之后、柱子之前（见 laneSurface 头注）。
             *
             * 【为什么在这里而不是左列 DOM】它必须与柱子**同一帧、同一投影**：
             * 拖动行高时 React 不参与，只有画布在重绘 —— 刻度留在 DOM 里就会
             * 全程停在旧位置，松手才跳过去。
             */
            drawLaneScale(ctx, laneSurface({ widthPx: width, heightPx: height, source: { kind: "velocity" } }), {
                color: d.colors.laneScaleText,
                fontFamily: d.fontFamily,
            });

            const notes = d.readNotes();
            /*
             * 选择带：选中音符的时间区间，画在柱子**之下**。
             *
             * 它读的是同一个 `readSelected`（框选期间 = 有效选择），因此用户在
             * 框选过程中就能看到"这些柱子属于会留下的那几枚音符"。
             */
            drawLaneSelectionBands(ctx, {
                notes,
                selected,
                view,
                heightPx: height,
                color: d.colors.laneSelectionBand,
            });

            for (const bar of velocityBarRects(notes, view, dpr)) {
                if (bar.x < -bar.width || bar.x > width) continue;
                /*
                 * 【为什么柱高取组内**最大**力度】聚合柱代表多枚音符，画平均高度会让它
                 * 看起来像"另一个值"；取最大值（最矮的那根柱的顶端）保证"柱子里至少有
                 * 一枚音符的力度"这个事实成立。单柱柱就是它自己的力度。
                 */
                let velocity = 0;
                let muted = true;
                let isSelected = false;
                for (const index of bar.indices) {
                    const note = notes[index]!;
                    velocity = Math.max(velocity, note.velocity);
                    if (!note.muted) muted = false;
                    if (selected.has(index)) isSelected = true;
                }
                const top = yFor(velocity);
                const bottom = yFor(0);
                ctx.fillStyle = muted
                    ? d.colors.noteMutedFill
                    : isSelected
                      ? d.colors.velocityBarSelected
                      : d.colors.velocityBar;
                /*
                 * 柱子的左缘与宽度都按**设备像素**取整：只 `Math.round(x)` 是取整到
                 * CSS 像素，dpr=1.5 时柱缘落在半格上，同一排柱子粗细不一。
                 */
                const span = deviceSpan(bar.x, bar.width, dpr);
                ctx.fillRect(span.left, top, span.width, Math.max(1, bottom - top));
            }
        },
        [colors, fontFamily, readNotes, readSelected, readViewport, ticks],
    );

    /** 内容层：每次提交都画（见 `canvasLayer` 头注）。 */
    const { canvasRef } = useCanvasLayer({ data: null, paint, subscribe: subscribePaint });

    return (
        <canvas
            ref={canvasRef}
            data-hs-midi-velocity-lane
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
