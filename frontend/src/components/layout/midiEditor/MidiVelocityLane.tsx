/**
 * 力度 lane 的**绘图区**。
 *
 * 值刻度不在这里：它画在同一条行带左侧的值轴列里（见 `laneAxis`）。这块画布只画
 * 网格、参考线与柱子 —— 一句话，只画**数据**。
 *
 * 柱子的 x 来自 `midiVelocityLayout.velocityBarRects`（与命中测试**同一份**几何），
 * 因此横向滚动、缩放、改变行高都不会让柱子与音符错位；同起点的和弦按 1px 扇开，
 * 超过四枚并成一根聚合柱。柱宽 3px 是刻意的：再宽会在密集和弦上糊成一片。
 *
 * 拖动改力度由面板模型处理（窗口级手势），本组件只负责画与"按下"。
 *
 * # 只读
 *
 * 与控制器行**同一形状**（`MidiExpressionLane` 的 `readOnly`）：只读时丢掉
 * `onPointerDown` / `onDoubleClick`，保留 `onPointerMove` —— **只读 = 不能改，
 * 不是不能看**（悬停读数仍然要给）。只读的判据在行层（`laneReadonlyFor`），
 * 不在这块画布：两个绘图区必须用同一条判据。
 */

import React from "react";

import { horizontalHairlineGeometry } from "../../../utils/devicePixelLine";
import { deviceSpan } from "../../../utils/devicePixelRect";
import { useCanvasLayer, type CanvasFrame } from "../shared/canvasLayer";
import type { MidiNote } from "../../../features/midiEditor/types";
import type { MidiEditorColors } from "./midiEditorColors";
import type { MidiViewport } from "./midiViewport";
import { velocityBarValue } from "./midiVelocityLayout";
import { laneVelocityBars } from "./midiLaneProjection";
import { velocityValueToY } from "./midiLaneGeometry";
import { laneReferenceLines } from "./laneAxis";
import { drawLaneGrid } from "./midiLaneChrome";
import type { TimelineTick } from "../timeline/runtime/buildTimelineTicks";

export function MidiVelocityLane({
    ticks,
    readNotes,
    readSelected,
    colors,
    readViewport,
    subscribePaint,
    readOnly = false,
    onPointerDown,
    onPointerMove,
    onPointerLeave,
    onDoubleClick,
    onContextMenu,
    onKeyDown,
    ariaLabel,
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
    readViewport: () => MidiViewport;
    subscribePaint: (listener: () => void) => () => void;
    /** 只读（见头注）：丢掉写入入口，保留悬停读数。 */
    readOnly?: boolean;
    onPointerDown?: (event: React.PointerEvent<HTMLCanvasElement>) => void;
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
    /**
     * 键盘路径（与控制器行**同一份契约**，见 I126）。
     *
     * 【为什么必须补齐】同一个行栈里，控制器行可 Tab、可 ←→↑↓ / Home / End / Enter，
     * 而力度行 —— 最常用的那一条 —— 只能用鼠标。它在视觉上完全是一块可编辑的表面，
     * 键盘用户却连焦点都进不来（实测 `tabIndex = -1`、`role` 与 `aria-label` 皆空）。
     */
    onKeyDown?: (event: React.KeyboardEvent<HTMLCanvasElement>) => void;
    /** 无障碍名称（"力度行"之类）。只读时也要给：它仍然是一个可读的表面。 */
    ariaLabel?: string;
}) {
    const paint = React.useCallback(
        (frame: CanvasFrame) => {
            const { ctx, width, height, dpr } = frame;
            const d = { ticks, readNotes, readSelected, colors };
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
            for (const line of laneReferenceLines({ kind: "velocity" }, height)) {
                const geometry = horizontalHairlineGeometry(line.yPx, 1, dpr);
                ctx.fillRect(0, geometry.top, width, geometry.height);
            }

            const notes = d.readNotes();
            /*
             * 【这里曾经有一条整行高的"选择带"】它把选中音符的时间区间铺成一块
             * 半透明矩形。而柱子本身已经按 `velocityBarSelected` 上色了 ——
             * 同一件事画了两遍，其中一遍（那块带）盖住网格、也不区分是哪一根柱。
             *
             * 选择只改变**被选对象本身**的样式，不铺背景：这是"选择"这一概念的
             * 唯一表达，也是它为什么一眼就看得懂。
             */
            // 与命中测试**同一份**几何（见 midiLaneProjection）：一帧算一次。
            for (const bar of laneVelocityBars({ notes, view, dpr })) {
                if (bar.x < -bar.width || bar.x > width) continue;
                let muted = true;
                let isSelected = false;
                for (const index of bar.indices) {
                    const note = notes[index]!;
                    if (!note.muted) muted = false;
                    if (selected.has(index)) isSelected = true;
                }
                /*
                 * 柱高 = `velocityBarValue`（单柱是它自己，聚合柱是组内**最大**）。
                 * 这个数与命中、双击预填是**同一个函数** —— 三处各算一遍的话，
                 * 聚合柱迟早会画出 100、命中按 40（见该函数的头注）。
                 */
                const top = yFor(velocityBarValue(notes, bar));
                const bottom = yFor(0);
                ctx.fillStyle = muted
                    ? d.colors.noteMutedFill
                    : isSelected
                      ? d.colors.velocityBarSelected
                      : d.colors.velocityBar;
                /*
                 * `bar.x` / `bar.width` **已经是**设备像素几何（`velocityBarRects` 用
                 * `deviceSpan` 算好，命中读的也是同一份），这里再落一次笔是幂等的 ——
                 * 保留它是为了让"面积一律经 `deviceSpan` 落笔"这条规则只有一种写法。
                 *
                 * 【为什么不能只 `Math.round(x)`】那是取整到 CSS 像素：dpr=1.5 时柱缘
                 * 落在半格上，同一排柱子粗细不一；而命中按 3 CSS px 算，右缘会系统性
                 * 差 0.33px。
                 */
                const span = deviceSpan(bar.x, bar.width, dpr);
                ctx.fillRect(span.left, top, span.width, Math.max(1, bottom - top));
            }
        },
        [colors, readNotes, readSelected, readViewport, ticks],
    );

    /** 内容层：每次提交都画（见 `canvasLayer` 头注）。 */
    const { canvasRef } = useCanvasLayer({ data: null, paint, subscribe: subscribePaint });

    return (
        /*
         * 与 `MidiExpressionLane` 逐条同构：只读时 `tabIndex = -1`（没有可做的事，
         * 不该占 Tab 序）、不接 `onKeyDown`（不能让它抢走全局快捷键），但**保留**
         * `aria-label` 与 `aria-readonly` —— 只读 = 不能改，不是不能看。
         */
        <canvas
            ref={canvasRef}
            data-hs-midi-velocity-lane
            className="absolute inset-0 h-full w-full"
            style={{ touchAction: "none" }}
            tabIndex={readOnly ? -1 : 0}
            role="application"
            aria-label={ariaLabel}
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
