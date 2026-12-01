/**
 * MIDI 编辑器的**读数层**：五类读数共用一个开关、一套定位数学、一份样式。
 *
 * # 为什么必须全命令式
 *
 * 这一层此前只对"指针气泡"做到了命令式，**轴列气泡仍是 useState**。而消费方
 * （琴键列）的悬停 effect 依赖整个 `readout` 对象：`showAxis` → `setState` →
 * 返回值 memo 变 → effect 依赖变 → cleanup 调 `hideAxis()` → 气泡只存在一帧。
 * 用户报告的"悬停琴键时读数闪一下就没"就是这条自我拆台的环。
 *
 * 更糟的是：`axis` 住在面板模型里，指针每移动一次就让整块面板（三千行模型 +
 * 三块 canvas + 上百条 SVG path）重新协调一次。
 *
 * 现在这一层**零 `useState`**：两个常驻节点由 `MidiReadout` 挂载，此后 React
 * 永不参与它们的内容。指针事件只写 ref，rAF 合帧后直接写 `textContent` /
 * `transform` / `display`。
 *
 * # 三类读数
 *
 * | 形态 | 触发 | 节点 |
 * |---|---|---|
 * | 手势 | 移动 / 拉伸 / 绘制 / 力度 / 控制器拖动 | pointer（最高优先级） |
 * | 悬停 | 音符 / 力度柱 / 控制器点 | pointer（手势期间被压制） |
 * | 轴列 | 指针在左列琴键上移动 | axis（位置互斥） |
 *
 * # 开关
 *
 * 总开关是会话里的「弹出展示参数」（`session.showParamValuePopup`，与参数编辑器
 * 同一个）。关掉时全部读数立刻消失（在 effect 里做一次，不在渲染期）。
 */
import React from "react";

import { readoutTransform, type ReadoutAnchor } from "../shared/readoutOverlay";

/** 指针读数的一行（`pointer` 节点用 `pre-line` 渲染多行）。 */
interface MidiPointerReadout {
    readonly kind: "gesture" | "hover";
    readonly anchor: { readonly clientX: number; readonly clientY: number };
    readonly lines: readonly string[];
}

/**
 * 轴列读数。
 *
 * 【为什么锚点是**指针坐标**而不是列右缘】参数编辑器的轴列气泡从指针 X 起跳；
 * MIDI 若从列右缘起跳，两个面板并排时就是两条不同的竖线。鼠标路径必须与参数
 * 编辑器逐字一致；只有键盘路径（没有真实指针）才合成一个列右缘的锚点。
 */
interface MidiAxisReadout extends ReadoutAnchor {
    readonly text: string;
}

export interface MidiReadoutApi {
    /** 「弹出展示参数」是否打开。 */
    readonly enabled: boolean;
    /** 指针气泡节点（由 `MidiReadout` 挂载；命令式写入）。 */
    readonly pointerRef: React.RefObject<HTMLDivElement | null>;
    /** 轴列气泡节点（由 `MidiReadout` 挂载；命令式写入）。 */
    readonly axisRef: React.RefObject<HTMLDivElement | null>;

    /** 显示手势读数（最高优先级）。 */
    showPointer(anchor: { clientX: number; clientY: number }, lines: readonly string[]): void;
    hidePointer(): void;
    /** 显示悬停读数（手势期间被压制）。 */
    showHover(anchor: { clientX: number; clientY: number }, lines: readonly string[]): void;
    hideHover(): void;
    /**
     * 显示轴列读数。
     *
     * @param anchor 指针的客户端坐标（键盘路径由调用方合成列右缘锚点）。
     * @param text 读数文本（音名 / 列标题）。
     */
    showAxis(anchor: ReadoutAnchor, text: string): void;
    hideAxis(): void;
    /** 手势开始 / 结束：只切优先级，不重排节点。 */
    setGestureActive(active: boolean): void;
}

export interface MidiReadoutArgs {
    /** 「弹出展示参数」开关。 */
    readonly enabled: boolean;
    /** 气泡所在容器的 rect（面板根节点；两个气泡共用同一个坐标系）。 */
    readonly getContainerRect: () => DOMRect | null;
}

/**
 * 读数层。返回值给面板模型用（手势写指针读数、琴键写轴列读数），
 * 节点本身由 `MidiReadout` 渲染。
 */
export function useMidiReadout({ enabled, getContainerRect }: MidiReadoutArgs): MidiReadoutApi {
    const pointerRef = React.useRef<HTMLDivElement | null>(null);
    const axisRef = React.useRef<HTMLDivElement | null>(null);
    const pointerPendingRef = React.useRef<MidiPointerReadout | null>(null);
    const axisPendingRef = React.useRef<MidiAxisReadout | null>(null);
    const gestureActiveRef = React.useRef(false);
    /** 最近一次真正上屏的读数类型（用于让 hideHover 不误伤手势读数）。 */
    const lastShownKindRef = React.useRef<"gesture" | "hover" | null>(null);
    const frameRef = React.useRef<number | null>(null);
    const enabledRef = React.useRef(enabled);
    enabledRef.current = enabled;

    const hideNode = React.useCallback((node: HTMLDivElement | null) => {
        if (node) node.style.display = "none";
    }, []);

    const flush = React.useCallback(() => {
        frameRef.current = null;
        const pointer = pointerPendingRef.current;
        const axis = axisPendingRef.current;
        pointerPendingRef.current = null;
        axisPendingRef.current = null;

        const pointerNode = pointerRef.current;
        const axisNode = axisRef.current;
        if (!enabledRef.current) {
            hideNode(pointerNode);
            hideNode(axisNode);
            lastShownKindRef.current = null;
            return;
        }
        const rect = getContainerRect();

        // ── 指针气泡 ────────────────────────────────────────────────
        const suppressed = pointer != null && pointer.kind === "hover" && gestureActiveRef.current;
        if (pointerNode) {
            if (!rect || pointer == null || suppressed || pointer.lines.length === 0) {
                pointerNode.style.display = "none";
                lastShownKindRef.current = null;
            } else {
                pointerNode.textContent = pointer.lines.join("\n");
                pointerNode.style.transform = readoutTransform(pointer.anchor, rect).transform;
                pointerNode.style.display = "block";
                lastShownKindRef.current = pointer.kind;
            }
        }

        // ── 轴列气泡 ────────────────────────────────────────────────
        if (axisNode) {
            if (!rect || axis == null || axis.text.length === 0) {
                axisNode.style.display = "none";
            } else {
                axisNode.textContent = axis.text;
                axisNode.style.transform = readoutTransform(axis, rect).transform;
                axisNode.style.display = "block";
            }
        }
    }, [getContainerRect, hideNode]);

    const schedule = React.useCallback(() => {
        if (frameRef.current != null) return;
        frameRef.current = requestAnimationFrame(flush);
    }, [flush]);

    const showPointer = React.useCallback(
        (anchor: { clientX: number; clientY: number }, lines: readonly string[]) => {
            if (!enabledRef.current) return;
            pointerPendingRef.current = { kind: "gesture", anchor, lines };
            schedule();
        },
        [schedule],
    );

    const showHover = React.useCallback(
        (anchor: { clientX: number; clientY: number }, lines: readonly string[]) => {
            if (!enabledRef.current || gestureActiveRef.current) return;
            pointerPendingRef.current = { kind: "hover", anchor, lines };
            schedule();
        },
        [schedule],
    );

    const hidePointer = React.useCallback(() => {
        pointerPendingRef.current = null;
        lastShownKindRef.current = null;
        hideNode(pointerRef.current);
    }, [hideNode]);

    const hideHover = React.useCallback(() => {
        if (pointerPendingRef.current?.kind === "hover") pointerPendingRef.current = null;
        // 【只隐藏悬停读数】手势读数由手势层自己收尾；离开画布 / lane 的
        // pointerleave 在手势期间本来就不该把正在拖的那条读数抹掉。
        if (lastShownKindRef.current !== "hover") return;
        lastShownKindRef.current = null;
        hideNode(pointerRef.current);
    }, [hideNode]);

    const showAxis = React.useCallback(
        (anchor: ReadoutAnchor, text: string) => {
            if (!enabledRef.current || text.length === 0) {
                axisPendingRef.current = null;
                hideNode(axisRef.current);
                return;
            }
            axisPendingRef.current = {
                text,
                clientX: anchor.clientX,
                clientY: anchor.clientY,
            };
            schedule();
        },
        [hideNode, schedule],
    );

    const hideAxis = React.useCallback(() => {
        axisPendingRef.current = null;
        hideNode(axisRef.current);
    }, [hideNode]);

    const setGestureActive = React.useCallback((active: boolean) => {
        gestureActiveRef.current = active;
        if (active && pointerPendingRef.current?.kind === "hover") {
            pointerPendingRef.current = null;
        }
    }, []);

    // 开关关掉：两类读数都必须立刻消失（包括正在拖动的那一个）。
    React.useEffect(() => {
        if (enabled) return;
        pointerPendingRef.current = null;
        axisPendingRef.current = null;
        if (frameRef.current != null) {
            cancelAnimationFrame(frameRef.current);
            frameRef.current = null;
        }
        hideNode(pointerRef.current);
        hideNode(axisRef.current);
    }, [enabled, hideNode]);

    React.useEffect(
        () => () => {
            if (frameRef.current != null) cancelAnimationFrame(frameRef.current);
            frameRef.current = null;
            pointerPendingRef.current = null;
            axisPendingRef.current = null;
        },
        [],
    );

    // 【为什么 memo】返回值进组件的 effect 依赖（琴键的悬停监听）。每次渲染都换
    // 新对象会让那些 effect 反复退订/重订 —— 而它们监听的是一次手势的完整生命周期。
    // 现在依赖里**没有**任何随指针变化的字段，这个环从结构上不可能再出现。
    return React.useMemo<MidiReadoutApi>(
        () => ({
            enabled,
            pointerRef,
            axisRef,
            showPointer,
            hidePointer,
            showHover,
            hideHover,
            showAxis,
            hideAxis,
            setGestureActive,
        }),
        [
            enabled,
            hideAxis,
            hideHover,
            hidePointer,
            setGestureActive,
            showAxis,
            showHover,
            showPointer,
        ],
    );
}
