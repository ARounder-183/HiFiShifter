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
 * # 三类读数与一个持有者
 *
 * | 形态 | 触发 | 节点 |
 * |---|---|---|
 * | 手势 | 移动 / 拉伸 / 绘制 / 力度 / 控制器拖动 | pointer（最高优先级） |
 * | 悬停 | 音符 / 力度柱 / 控制器点 | pointer（手势期间被压制） |
 * | 轴列 | 指针在左列琴键上移动 | axis（位置互斥） |
 *
 * "谁现在持有气泡"只有**一个**事实（`ownerRef`），每条请求在
 * `MIDI_READOUT_OWNER_TABLE` 里查一格。优先级不再是三处散落的 `if`：
 * 见 `midiReadoutOwner.ts` 头注与 `midiReadoutOwner.test.ts` 的 24 格断言。
 *
 * # 开关
 *
 * 总开关是会话里的「弹出展示参数」（`session.showParamValuePopup`，与参数编辑器
 * 同一个）。关掉时全部读数立刻消失（在 effect 里做一次，不在渲染期）。
 */
import React from "react";

import { isMenuDismissOpen, subscribeMenuDismiss } from "../../../ui/menuDismissStack";

import { readoutTransform, type ReadoutAnchor } from "../shared/readoutOverlay";
import {
    decideMidiReadoutOwner,
    readoutNodeHiddenBy,
    type MidiReadoutOwner,
    type MidiReadoutRequest,
} from "./midiReadoutOwner";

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
    /**
     * 手势开始 / 结束：只切持有者，**不动节点内容**。
     *
     * 开始的那一刻，屏上那枚悬停读数被原地移交成手势读数（不藏、不重排）；
     * 结束之后持有者回到 `none`，节点由收口里的 `hidePointer` 藏掉。
     */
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
    /** 谁现在持有气泡（**唯一**的优先级事实，见 midiReadoutOwner）。 */
    const ownerRef = React.useRef<MidiReadoutOwner>("none");
    const frameRef = React.useRef<number | null>(null);
    const enabledRef = React.useRef(enabled);
    enabledRef.current = enabled;

    const hideNode = React.useCallback((node: HTMLDivElement | null) => {
        if (!node) return;
        node.style.display = "none";
        // 隐藏后清空文本：即使某条路径误把节点重新显示，也不会露出上一枚音符。
        node.textContent = "";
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
            ownerRef.current = "none";
            return;
        }
        const rect = getContainerRect();

        // ── 指针气泡 ────────────────────────────────────────────────
        // 压制已经由持有者表决定（手势期间 showHover 根本没被采纳），
        // 这里不再需要第二条 suppressed 判据。
        if (pointerNode) {
            if (!rect || pointer == null || pointer.lines.length === 0) {
                hideNode(pointerNode);
            } else {
                pointerNode.textContent = pointer.lines.join("\n");
                pointerNode.style.transform = readoutTransform(pointer.anchor, rect).transform;
                pointerNode.style.display = "block";
            }
        }

        // ── 轴列气泡 ────────────────────────────────────────────────
        if (axisNode) {
            if (!rect || axis == null || axis.text.length === 0) {
                hideNode(axisNode);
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

    /**
     * 走一遍持有者表。
     *
     * @returns `true` = 采纳（调用方写 pending / 藏节点）；`false` = 忽略。
     */
    const adopt = React.useCallback(
        (request: MidiReadoutRequest): boolean => {
            const next = decideMidiReadoutOwner(ownerRef.current, request);
            if (next == null) return false;
            ownerRef.current = next;
            const node = readoutNodeHiddenBy(request);
            if (node === "pointer") hideNode(pointerRef.current);
            if (node === "axis") hideNode(axisRef.current);
            return true;
        },
        [hideNode],
    );

    /*
     * 【三个写入口统一在**入口**判"有没有弹层"】
     *
     * 读数有三个写入者（卷帘悬停、琴键轴列、力度柱 / 控制器点悬停），而"弹层打开时
     * 不许写"此前只由**背板**保证：菜单有背板，`AppSelect` 没有 —— 于是下拉打开时
     * 划过画布，下面那枚音符照样报读数。背板是 DOM 的事实，不是语义的事实。
     *
     * 判据放在这里而不是每个写入者身上：新增第四个写入者时它自动继承，漏写不可能。
     */
    const showPointer = React.useCallback(
        (anchor: { clientX: number; clientY: number }, lines: readonly string[]) => {
            if (!enabledRef.current) return;
            if (isMenuDismissOpen()) return;
            if (!adopt("showGesture")) return;
            pointerPendingRef.current = { kind: "gesture", anchor, lines };
            schedule();
        },
        [adopt, schedule],
    );

    const showHover = React.useCallback(
        (anchor: { clientX: number; clientY: number }, lines: readonly string[]) => {
            if (!enabledRef.current) return;
            if (isMenuDismissOpen()) return;
            if (!adopt("showHover")) return;
            pointerPendingRef.current = { kind: "hover", anchor, lines };
            schedule();
        },
        [adopt, schedule],
    );

    const hidePointer = React.useCallback(() => {
        // 忽略的那一格不存在（任何持有者都允许藏指针气泡），但保留判据形状：
        // 将来若引入"锁定的读数"，只改表、不改这里。
        if (!adopt("hidePointer")) return;
        pointerPendingRef.current = null;
    }, [adopt]);

    const hideHover = React.useCallback(() => {
        const hoverPending = pointerPendingRef.current?.kind === "hover";
        if (!adopt("hideHover")) {
            // 被忽略（手势读数在屏上）：仍未上屏的悬停读数必须丢掉，否则它会在
            // 手势读数之后偷偷补一帧。
            if (hoverPending) pointerPendingRef.current = null;
            return;
        }
        if (hoverPending) pointerPendingRef.current = null;
    }, [adopt]);

    const showAxis = React.useCallback(
        (anchor: ReadoutAnchor, text: string) => {
            if (isMenuDismissOpen()) {
                axisPendingRef.current = null;
                hideNode(axisRef.current);
                return;
            }
            if (!enabledRef.current || text.length === 0) {
                axisPendingRef.current = null;
                hideNode(axisRef.current);
                return;
            }
            if (!adopt("showAxis")) return;
            axisPendingRef.current = {
                text,
                clientX: anchor.clientX,
                clientY: anchor.clientY,
            };
            schedule();
        },
        [adopt, hideNode, schedule],
    );

    const hideAxis = React.useCallback(() => {
        if (!adopt("hideAxis")) return;
        axisPendingRef.current = null;
    }, [adopt]);

    const setGestureActive = React.useCallback((active: boolean) => {
        if (active) {
            /*
             * 【按下不藏气泡，只移交持有者】屏上那枚悬停读数描述的**正是**指针下
             * 这一枚东西（音符 / 力度柱 / 控制器点），而手势读数要到第一次移动才
             * 产生。按下就藏 ⇒ 用户看到"按住鼠标读数消失、一动又回来"。
             *
             * 移交之后：内容与位置原样留在屏上，第一次 showPointer 把它换成手势
             * 读数；没有读数的手势由收口显式 hidePointer（见
             * midiGestureShowsReadout —— 擦除 / 右键 / 空白按下）。
             *
             * 还没上屏的那一条同样要**跟着改姓**：它马上就会 flush，若仍是 hover，
             * 紧随其后的 hideHover 会把它丢掉，用户看到的还是"按下就空"。
             */
            const pending = pointerPendingRef.current;
            if (pending?.kind === "hover") {
                pointerPendingRef.current = { ...pending, kind: "gesture" };
            }
            ownerRef.current = "gesture";
            return;
        }
        ownerRef.current = "none";
    }, []);

    /*
     * 菜单打开 = 读数立即清空。背板已经阻断背景 pointermove；这一条是第二道
     * 保证：打开瞬间尚未被擦掉的节点、以及 rAF 里还没 flush 的 pending 都清掉。
     */
    React.useEffect(
        () =>
            subscribeMenuDismiss(() => {
                if (!isMenuDismissOpen()) return;
                pointerPendingRef.current = null;
                axisPendingRef.current = null;
                ownerRef.current = "none";
                if (frameRef.current != null) {
                    cancelAnimationFrame(frameRef.current);
                    frameRef.current = null;
                }
                hideNode(pointerRef.current);
                hideNode(axisRef.current);
            }),
        [hideNode],
    );

    // 开关关掉：两类读数都必须立刻消失（包括正在拖动的那一个）。
    React.useEffect(() => {
        if (enabled) return;
        pointerPendingRef.current = null;
        axisPendingRef.current = null;
        ownerRef.current = "none";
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
