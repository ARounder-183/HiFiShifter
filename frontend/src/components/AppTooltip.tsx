import {
    useEffect,
    useLayoutEffect,
    useRef,
    useState,
    type PropsWithChildren,
    type ReactNode,
} from "react";

/**
 * 富内容注册事件：任意模块可以把某个元素的信息浮标设为 ReactNode
 * （如内联曲线图标）。AppTooltipProvider 监听此事件维护注册表。
 */
export const HS_TOOLTIP_CONTENT_EVENT = "hs-tooltip-content";

/**
 * 气泡元素的稳定 id：显示期间挂在触发元素的 `aria-describedby` 上。
 *
 * 【为什么必须有这层关联】本仓三个目录禁用原生 `title` 改走 data-tooltip 通道，
 * 若不补 aria 关联，全部悬停帮助（含"为什么禁用"的说明）对屏幕阅读器完全
 * 不可见 —— 比保留原生 title 是纯倒退。
 */
const TOOLTIP_BUBBLE_ID = "hs-tooltip-bubble";
import { createPortal } from "react-dom";

import { shouldSuppressHoverSideEffects } from "../utils/penInput";
import { clampTooltipPosition, type AppTooltipPosition } from "./appTooltipPosition";
import { isMenuDismissOpen } from "../ui/menuDismissStack";

export type { AppTooltipPosition } from "./appTooltipPosition";

/** 气泡内容：纯文本，或含内联 SVG 图标等 ReactNode。 */
export type AppTooltipContent = string | ReactNode | null;

/** 内容可渲染判定：null / 空字符串不显示气泡。 */
function isRenderable(content: AppTooltipContent): boolean {
    if (content == null) return false;
    if (typeof content === "string") return content.length > 0;
    return true;
}

let contentSeq = 0;

/** 给 ReactNode 内容一个稳定的显示键，避免气泡频繁重建。 */
function nodeDisplayKey(): string {
    contentSeq += 1;
    return `__hs_tooltip_node_${contentSeq}`;
}

export function AppTooltipBubble({
    text,
    position,
}: {
    text: AppTooltipContent;
    position: AppTooltipPosition | null;
}) {
    const bubbleRef = useRef<HTMLDivElement | null>(null);
    /**
     * 测量 → 夹紧 → 落位（绘制前完成，用户看不到中间态）。
     *
     * 【为什么必须先回到中性位置再量】曾经初始样式直接写成
     * `left: 光标 x + 14`：光标贴近右缘时这个位置**已经在视口之外**，浏览器便按
     * 剩余空间（≈0）给气泡排版 —— 内容被压成窄柱（实测 38px 宽 / 970px 高）并自动
     * 折行；随后 `clampTooltipPosition` 量到的 `offsetWidth` 已经是**被压过**的宽度，
     * 于是"夹紧"退化成"原地不动"。用户看到的正是"不移动、只折行"。
     *
     * 因此每次测量都先把气泡放回 `left: 0; top: 0`（此时视口整宽可用）量出**自然
     * 尺寸**，再据此算出夹紧后的位置并显示。`visibility: hidden` 保证中间态不可见；
     * 因为气泡是 `position: fixed`，中性位置不会影响页面布局或滚动条。
     */
    useLayoutEffect(() => {
        const el = bubbleRef.current;
        if (!el || !position) return;
        el.style.visibility = "hidden";
        el.style.left = "0px";
        el.style.top = "0px";
        const naturalWidth = el.offsetWidth;
        const naturalHeight = el.offsetHeight;
        const clamped = clampTooltipPosition(position, naturalWidth, naturalHeight);
        el.style.left = `${clamped.x}px`;
        el.style.top = `${clamped.y}px`;
        el.style.visibility = "visible";
    });
    if (!position || !isRenderable(text)) return null;

    return createPortal(
        <div
            ref={bubbleRef}
            id={TOOLTIP_BUBBLE_ID}
            className="app-tooltip"
            role="tooltip"
            style={{
                // 初始落点交给 layout effect（见上）：中性位置起步，量完再夹紧。
                left: 0,
                top: 0,
                visibility: "hidden",
            }}
        >
            {text}
        </div>,
        document.body,
    );
}

export function AppTooltipProvider({
    children,
    isSuppressedExternal,
}: PropsWithChildren & {
    /** 外部抑制查询（如淡变上下文菜单打开时隐藏信息浮标）。 */
    isSuppressedExternal?: () => boolean;
}) {
    const [tooltip, setTooltip] = useState<{
        text: AppTooltipContent;
        /** ReactNode 内容的稳定键（字符串内容恒为 undefined）。 */
        nodeKey?: string;
        position: AppTooltipPosition;
    } | null>(null);
    // 外部抑制 getter 以 ref 桥接进常驻 effect，闭包变化不重启监听。
    const suppressGetterRef = useRef(isSuppressedExternal);

    suppressGetterRef.current = isSuppressedExternal;

    useEffect(() => {
        let currentElement: Element | null = null;
        let lastEvent: PointerEvent | null = null;
        // 外部抑制查询：① props getter（淡变菜单打开）；② 任意菜单/弹层
        // 正打开。两类标记：
        // - data-hs-floating-menu：时间轴浮动菜单（挂载即打开）；
        // - Radix popper wrapper：DropdownMenu/Select/Popover 打开期间
        //   才存在（ActionBar/PianoRoll 等处的 data-hs-context-menu 是
        //   **常驻**容器标记，不能用作“菜单已打开”判据 —— 那会永久
        //   抑制所有 tooltip）。
        // 选择器查询仅在指针事件与 DOM 变更回调里执行。
        const hasOpenContextMenu = (): boolean => {
            if (suppressGetterRef.current?.() === true) return true;
            if (isMenuDismissOpen()) return true;
            return (
                document.querySelector(
                    "[data-hs-floating-menu], [data-radix-popper-content-wrapper]",
                ) != null
            );
        };
        // ── 手势钉住（pin）语义 ─────────────────────────────────────
        // 拖拽淡化包络等细粒度控件时，指针会在一串相邻小命中块之间移动，
        // 块与块的间隙下方是没有 data-tooltip 的元素；旧逻辑因此"隐藏→
        // 显示→再定位"反复横跳（用户看到的闪烁/乱动）。现在：在带
        // tooltip 的元素上按下即进入钉住模式——气泡位置冻结在按下点，
        // 直到 pointerup/cancel；期间忽略 pointerover/out 的切换，
        // 文本仍随源元素属性变化实时刷新（MutationObserver 路径）。
        let pinned = false;
        /** 最近一次气泡显示所用的原始位置（渲染时再统一夹紧）。 */
        let lastShownPosition: AppTooltipPosition | null = null;
        /** 当前挂着 aria-describedby 的触发元素（见 TOOLTIP_BUBBLE_ID 的说明）。 */
        let described: HTMLElement | null = null;
        const describe = (element: Element | null) => {
            const target = element instanceof HTMLElement ? element : null;
            if (described === target) return;
            if (described) described.removeAttribute("aria-describedby");
            described = target;
            if (target) target.setAttribute("aria-describedby", TOOLTIP_BUBBLE_ID);
        };
        const hideTooltip = () => {
            describe(null);
            setTooltip(null);
        };
        // ReactNode 内容注册表：元素 → {content, key}。设置方通过全局事件
        // 写入；Provider 在悬停/钉住刷新时优先取用富内容。
        const customContentByElement = new Map<
            Element,
            { content: AppTooltipContent; key: string }
        >();

        function customContentRegister(
            element: Element,
            content: AppTooltipContent,
        ): string | null {
            if (!isRenderable(content)) {
                customContentByElement.delete(element);
                return null;
            }
            const existing = customContentByElement.get(element);
            if (existing && existing.content === content) return existing.key;
            const key = nodeDisplayKey();
            customContentByElement.set(element, { content, key });
            return key;
        }

        const onCustomContent = (event: Event) => {
            const detail = (event as CustomEvent).detail as {
                element: Element;
                content: AppTooltipContent;
            } | null;
            if (!detail || !customContentRegister(detail.element, detail.content)) return;
            if (currentElement === detail.element) refreshCurrentTooltip();
        };

        const resolveContent = (
            element: Element | null,
        ): { content: AppTooltipContent; nodeKey?: string } => {
            if (!element) return { content: "" };
            const cached = customContentByElement.get(element);
            if (cached) return { content: cached.content, nodeKey: cached.key };
            return { content: element.getAttribute("data-tooltip") || "" };
        };

        const onPointerDown = (event: PointerEvent) => {
            // 右键即将弹出（或已弹出）上下文菜单：绝不钉住浮标；
            // 若气泡正在显示，此刻立即清除 —— 用户右键的第一反馈就是浮标消失。
            if (event.button !== 0 || hasOpenMenuNow()) {
                pinned = false;
                lastShownPosition = null;
                currentElement = null;
                hideTooltip();
                return;
            }
            const target = event.target instanceof Element ? event.target : null;
            const element = target?.closest?.("[data-tooltip]") ?? null;
            const attr = element?.getAttribute("data-tooltip") || "";
            if (element && (attr || customContentByElement.has(element))) {
                // 钉住：保持气泡当前显示位置——按下不应让气泡跳到按下点。
                pinned = true;
                currentElement = element;
                const kept = lastShownPosition ?? {
                    x: event.clientX,
                    y: event.clientY,
                };
                const cached = customContentByElement.get(element);
                setTooltip(
                    cached
                        ? { text: cached.content, nodeKey: cached.key, position: kept }
                        : { text: attr, position: kept },
                );
            } else {
                // 按在其他地方：结束钉住（后续 pointerover 照常工作）。
                pinned = false;
            }
        };
        const onGestureEnd = (event: PointerEvent) => {
            pinned = false;
            // 松开瞬间把气泡回到指针当前位置（否则冻结在按下位置，
            // 直到用户再次移动鼠标才更新）。
            if (currentElement) {
                setTooltip((prev) =>
                    prev
                        ? {
                              ...prev,
                              position: { x: event.clientX, y: event.clientY },
                          }
                        : prev,
                );
                lastShownPosition = { x: event.clientX, y: event.clientY };
            }
        };

        const showAt = (
            content: AppTooltipContent,
            nodeKey: string | undefined,
            position: AppTooltipPosition,
        ) => {
            describe(currentElement);
            lastShownPosition = position;
            setTooltip((prev) =>
                prev &&
                prev.nodeKey === nodeKey &&
                typeof content === "string" &&
                typeof prev.text === "string" &&
                prev.text === content &&
                // 位置也参与去重：文本未变但鼠标移动时必须跟随更新位置，
                // 否则气泡会停在首次悬停的位置（hover 跟随语义）。
                prev.position.x === position.x &&
                prev.position.y === position.y
                    ? prev
                    : { text: content, nodeKey, position },
            );
        };

        const updateFromEvent = (event: PointerEvent) => {
            lastEvent = event;
            if (pinned) return;
            const target = event.target instanceof Element ? event.target : null;
            // 富内容元素可能没有 data-tooltip 属性 —— 容器带 data-hs-rich-tooltip 标记。
            const element = target?.closest?.("[data-tooltip], [data-hs-rich-tooltip]") ?? null;

            if (element !== currentElement) {
                currentElement = element;
                if (!element) {
                    hideTooltip();
                    return;
                }
            }
            if (!element) return;

            if (hasOpenContextMenu()) {
                hideTooltip();
                currentElement = null;
                return;
            }
            const { content, nodeKey } = resolveContent(element);
            if (!isRenderable(content)) {
                hideTooltip();
                return;
            }
            showAt(content, nodeKey, { x: event.clientX, y: event.clientY });
        };

        const refreshCurrentTooltip = () => {
            if (!currentElement) return;
            const { content, nodeKey } = resolveContent(currentElement);
            if (!isRenderable(content)) {
                hideTooltip();
                return;
            }
            setTooltip((prev) =>
                prev && prev.nodeKey === nodeKey && prev.text === content && nodeKey != null
                    ? prev
                    : {
                          text: content,
                          nodeKey,
                          position: lastEvent
                              ? { x: lastEvent.clientX, y: lastEvent.clientY }
                              : (prev?.position ?? { x: 0, y: 0 }),
                      },
            );
        };

        const onPointerOut = (event: PointerEvent) => {
            if (pinned) return;
            const target = event.target instanceof Element ? event.target : null;
            const relatedTarget =
                event.relatedTarget instanceof Element ? event.relatedTarget : null;
            if (
                target?.closest?.("[data-tooltip], [data-hs-rich-tooltip]") &&
                !relatedTarget?.closest?.("[data-tooltip], [data-hs-rich-tooltip]")
            ) {
                currentElement = null;
                hideTooltip();
            }
        };

        // 除 click（可能被业务 stopPropagation 拦截）外，用 MutationObserver
        // 监听 data-tooltip 属性变化：拖拽中 Redux 更新 → React 重渲染同元素
        // 的属性（长度/曲率数值实时变化）→ 气泡文本即时刷新，位置不重摆。
        const clearForMenu = () => {
            pinned = false;
            lastShownPosition = null;
            currentElement = null;
            hideTooltip();
        };
        const hasOpenMenuNow = () =>
            suppressGetterRef.current?.() === true ||
            isMenuDismissOpen() ||
            document.querySelector(
                "[data-hs-floating-menu], [data-radix-popper-content-wrapper]",
            ) != null;

        const tooltipObserver = new MutationObserver((mutations) => {
            // 【剪枝必须排在菜单早退之前】被跳过的那一批 removedNodes 不会再来
            // 第二次（发布方从不撤销注册），元素与 ReactNode 就成了永久孤儿 ——
            // 而"菜单打开着"恰好是编辑密度最高的时刻。先回收，再处理浮标自身。
            for (const mutation of mutations) {
                if (mutation.type === "childList" && mutation.removedNodes.length > 0) {
                    // 富内容注册表的剪枝：发布方只负责"发布"，不负责"撤销"——
                    // 元素从 DOM 移除（如删除带旗标的 tempo 点）后，注册表里的
                    // Element 键与 ReactNode 内容就成了强引用的孤儿，持续累积。
                    // 观察器恰好已经看着整棵树，这里顺带回收。
                    // 【 isConnected 而非"被移除即删"】同一帧内的"摘下再挂回"
                    // （reparent）在回调触发时已重新连上，不能误删其注册内容。
                    for (const node of mutation.removedNodes) {
                        if (!(node instanceof Element) || node.isConnected) continue;
                        customContentByElement.delete(node);
                        for (const child of node.querySelectorAll("[data-hs-rich-tooltip]")) {
                            customContentByElement.delete(child);
                        }
                    }
                }
            }
            // 菜单挂载/卸载属于结构变化 —— 浮标必须【立即】消失，
            // 不能等下一次指针移动才触发 updateFromEvent 清理。
            if (currentElement && hasOpenMenuNow()) {
                clearForMenu();
                return;
            }
            for (const mutation of mutations) {
                if (
                    mutation.type === "attributes" &&
                    mutation.attributeName === "data-tooltip" &&
                    mutation.target === currentElement
                ) {
                    refreshCurrentTooltip();
                    break;
                }
            }
        });
        tooltipObserver.observe(document.body, {
            attributes: true,
            attributeFilter: ["data-tooltip"],
            childList: true,
            subtree: true,
        });

        const onPointerOver = (event: PointerEvent) => {
            /*
             * 笔 / 触摸不弹浮标。
             *
             * 【为什么】数位笔在**笔尖未接触**时就以 100Hz+ 上报 pointerover /
             * pointermove（见 `penInput.ts:11-14`），若照鼠标处理，用户还没打算
             * 操作，浮标就已经在一串元素上乱跳；触摸同理，手指划过屏幕不是"悬停"。
             * 判定收在 `penInput.ts` 一处，与其余悬停副作用同口径 —— 合成事件
             * （pointerType 缺失）仍走鼠标路径，既有测试不受影响。
             */
            if (shouldSuppressHoverSideEffects(event)) {
                if (!pinned && currentElement) {
                    currentElement = null;
                    hideTooltip();
                }
                return;
            }
            updateFromEvent(event);
        };

        const onPointerMove = (event: PointerEvent) => {
            lastEvent = event;
            if (!currentElement) return;
            if (hasOpenContextMenu()) {
                pinned = false;
                lastShownPosition = null;
                hideTooltip();
                currentElement = null;
                return;
            }
            const { content, nodeKey } = resolveContent(currentElement);
            if (pinned) {
                // 钉住（拖拽）模式：内容仍取自钉住的元素，位置跟随指针——
                // 拖拽中气泡不再冻结在按下位置。
                if (!isRenderable(content)) return;
                showAt(content, nodeKey, { x: event.clientX, y: event.clientY });
                return;
            }
            if (!isRenderable(content)) {
                hideTooltip();
                return;
            }
            showAt(content, nodeKey, { x: event.clientX, y: event.clientY });
        };

        window.addEventListener(HS_TOOLTIP_CONTENT_EVENT, onCustomContent);
        document.addEventListener("pointerdown", onPointerDown);
        document.addEventListener("pointerup", onGestureEnd);
        document.addEventListener("pointercancel", onGestureEnd);
        document.addEventListener("pointerover", onPointerOver);
        document.addEventListener("pointermove", onPointerMove);
        document.addEventListener("pointerout", onPointerOut);
        return () => {
            tooltipObserver.disconnect();
            window.removeEventListener(HS_TOOLTIP_CONTENT_EVENT, onCustomContent);
            document.removeEventListener("pointerdown", onPointerDown);
            document.removeEventListener("pointerup", onGestureEnd);
            document.removeEventListener("pointercancel", onGestureEnd);
            document.removeEventListener("pointerover", onPointerOver);
            document.removeEventListener("pointermove", onPointerMove);
            document.removeEventListener("pointerout", onPointerOut);
            describe(null);
        };
    }, []);

    return (
        <>
            {children}
            <AppTooltipBubble text={tooltip?.text ?? ""} position={tooltip?.position ?? null} />
        </>
    );
}
