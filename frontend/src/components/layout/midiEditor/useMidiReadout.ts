/**
 * MIDI 编辑器的**读数层**：四类读数共用一个开关、一套定位数学、一份样式。
 *
 * # 为什么要单独一层
 *
 * 参数编辑器早就有这一层（`usePianoRollAxisInteractions` + `EditorArea` 的两个气泡），
 * MIDI 这边此前只有一条手写气泡：`node.textContent` + `translate(x+16, y+16)`，
 * 文案是 `raw.endSec.toFixed(3) + "s"`，而且**完全不看**「弹出展示参数」开关。
 * 于是同一个功能在两个面板里有两种行为 —— 用户报告的第 5 条。
 *
 * # 四类读数
 *
 * | 形态 | 触发 | 内容 |
 * |---|---|---|
 * | A 琴键 | 指针在左列琴键上移动 | 音名（`E4`） |
 * | B 音符手势 | 移动 / 拉伸 / 绘制 | 位置（项目时间格式）+ 音高或时长 |
 * | C 力度 | 力度 lane 悬停 / 拖动 | `力度 87` |
 * | D 控制器 | 控制器 lane 悬停 | `CC 11：64` / `弯音 +2048` |
 *
 * # 两条性能约束（与参数编辑器同一条）
 *
 * 1. **指针读数不进 React state**：手势期间每个 pointermove 都 setState 会把整块面板
 *    （三千行模型 + 上百条 SVG path + 三块 canvas）重新协调一次。这里走"命令式节点 +
 *    共享样式类"：位置用 `pointerOverlayStyle` 算出的 `transform` 直接写节点，文本用
 *    `textContent`；一帧最多一次（rAF 合帧），容器 rect 也在那一帧里快照。
 * 2. **轴列读数走 React state**：指针在 56px 宽的列里移动，频率低，而且它要在
 *    `pointerleave` 时可靠消失 —— 那是 React 擅长、命令式节点容易漏的那一半。
 *
 * # 开关
 *
 * 总开关是会话里的「弹出展示参数」（`session.showParamValuePopup`，与参数编辑器同一个）。
 * 关掉时四类读数**全部**不出现，包括拖动中的 —— 此前 MIDI 的拖动读数无条件显示。
 */
import React from "react";

import { pointerOverlayStyle } from "../pointerOverlayStyle";

/** 轴列读数的锚点（指针在左轴上的位置 + 该列的 rect 快照）。 */
export interface MidiAxisReadoutState {
    readonly text: string;
    /** 气泡左缘的客户端 x（= 轴列右缘，因此气泡贴在列边、向右展开）。 */
    readonly clientX: number;
    readonly clientY: number;
    readonly rectLeft: number;
    readonly rectTop: number;
}

export interface MidiReadoutApi {
    /** 「弹出展示参数」是否打开。 */
    readonly enabled: boolean;
    /** 指针气泡的节点（由 `MidiReadout` 挂载；命令式写入）。 */
    readonly pointerRef: React.RefObject<HTMLDivElement | null>;
    /**
     * 显示指针读数（一帧一次）。
     *
     * @param anchor 指针的**客户端**坐标（不是画布坐标：气泡在面板坐标系里）。
     * @param lines 一到两行；第二行通常是音高或时长。
     */
    showPointer(anchor: { clientX: number; clientY: number }, lines: readonly string[]): void;
    hidePointer(): void;
    /** 当前轴列读数（`null` = 不显示）。 */
    readonly axis: MidiAxisReadoutState | null;
    /** 显示轴列读数：`column` 是左轴列的宿主元素（量它的 rect）。 */
    showAxis(column: HTMLElement | null, clientY: number, text: string): void;
    hideAxis(): void;
}

export interface MidiReadoutArgs {
    /** 「弹出展示参数」开关。 */
    readonly enabled: boolean;
    /** 气泡所在容器的 rect（面板根节点；指针与轴列读数都用它换算）。 */
    readonly getContainerRect: () => DOMRect | null;
}

/**
 * 读数层。返回值给面板模型用（手势写指针读数、琴键写轴列读数），
 * 节点本身由 `MidiReadout` 渲染。
 */
export function useMidiReadout({ enabled, getContainerRect }: MidiReadoutArgs): MidiReadoutApi {
    const pointerRef = React.useRef<HTMLDivElement | null>(null);
    const [axis, setAxis] = React.useState<MidiAxisReadoutState | null>(null);
    const pendingRef = React.useRef<{
        anchor: { clientX: number; clientY: number };
        lines: readonly string[];
    } | null>(null);
    const frameRef = React.useRef<number | null>(null);
    const enabledRef = React.useRef(enabled);
    enabledRef.current = enabled;

    const hidePointerNode = React.useCallback(() => {
        const node = pointerRef.current;
        if (node) node.style.display = "none";
    }, []);

    const flush = React.useCallback(() => {
        frameRef.current = null;
        const pending = pendingRef.current;
        pendingRef.current = null;
        const node = pointerRef.current;
        if (!node) return;
        if (!pending || pending.lines.length === 0 || !enabledRef.current) {
            node.style.display = "none";
            return;
        }
        const rect = getContainerRect();
        if (!rect) return;
        // 文本先写：`pointerOverlayStyle` 只做纯算术，两者都在同一帧里完成。
        node.textContent = pending.lines.join("\n");
        const style = pointerOverlayStyle(pending.anchor, rect);
        node.style.transform = style.transform;
        node.style.display = "block";
    }, [getContainerRect]);

    const showPointer = React.useCallback(
        (anchor: { clientX: number; clientY: number }, lines: readonly string[]) => {
            if (!enabledRef.current) return;
            pendingRef.current = { anchor, lines };
            if (frameRef.current != null) return;
            frameRef.current = requestAnimationFrame(flush);
        },
        [flush],
    );

    const hidePointer = React.useCallback(() => {
        pendingRef.current = null;
        if (frameRef.current != null) {
            cancelAnimationFrame(frameRef.current);
            frameRef.current = null;
        }
        hidePointerNode();
    }, [hidePointerNode]);

    const showAxis = React.useCallback(
        (column: HTMLElement | null, clientY: number, text: string) => {
            if (!enabledRef.current || !column || text.length === 0) {
                setAxis(null);
                return;
            }
            const columnRect = column.getBoundingClientRect();
            /*
             * 【两个 rect，各管一件事】气泡的 offset parent 是**面板根节点**（指针气泡与
             * 轴列气泡共用一个坐标系），因此定位基准必须取根节点的 rect；而锚点的 x
             * 取**轴列的右缘** —— 气泡于是贴着列边向右展开，不会盖在琴键上。
             *
             * 只用列 rect 当基准会整体偏高一个工具条的高度（32px）：列从工具条下方开始。
             */
            const container = getContainerRect();
            if (!container) {
                setAxis(null);
                return;
            }
            setAxis({
                text,
                clientX: columnRect.right,
                clientY,
                rectLeft: container.left,
                rectTop: container.top,
            });
        },
        [getContainerRect],
    );
    const hideAxis = React.useCallback(() => setAxis(null), []);

    // 开关关掉：两类读数都必须立刻消失（包括正在拖动的那一个）。
    React.useEffect(() => {
        if (enabled) return;
        pendingRef.current = null;
        if (frameRef.current != null) {
            cancelAnimationFrame(frameRef.current);
            frameRef.current = null;
        }
        hidePointerNode();
        setAxis(null);
    }, [enabled, hidePointerNode]);

    React.useEffect(
        () => () => {
            if (frameRef.current != null) cancelAnimationFrame(frameRef.current);
            frameRef.current = null;
            pendingRef.current = null;
        },
        [],
    );

    // 【为什么 memo】返回值进组件的 effect 依赖（琴键的悬停监听）。每次渲染都换一个
    // 新对象会让那些 effect 反复退订/重订 —— 而它们监听的是一次手势的完整生命周期。
    return React.useMemo<MidiReadoutApi>(
        () => ({ enabled, pointerRef, showPointer, hidePointer, axis, showAxis, hideAxis }),
        [axis, enabled, hideAxis, hidePointer, showAxis, showPointer],
    );
}
