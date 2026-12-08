/**
 * 标尺上的**内容长度手柄**：take 的内容长度（循环周期）的第二个写入口。
 *
 * # 为什么标尺上必须有一条线
 *
 * 工具条字段回答"内容长度是多少"，但用户在画音符时想的是"**这里**就是结尾"。
 * DAW 的惯例是标尺上一条可拖的竖线（REAPER 的 item end、Logic 的 loop end），
 * 拖它就是改内容长度 —— 不用离开画布、不用开对话框。
 *
 * # 为什么这条线不参与 React 渲染循环
 *
 * 它的横坐标 = `secToX(viewport, takeLengthSec)`，而视口每帧都在变（滚动、缩放、
 * 滚轮）。走 React 就意味着每次滚动都重渲染整块面板（工具条、菜单、对话框全在
 * 树上）。这里改成与自绘滚动条同一条做法：**布局阶段写一次 + 内核每帧同步**，
 * 只写 `transform`，不碰 React。
 *
 * # 为什么拖动只写 ref
 *
 * 内容长度拖动是**一个撤销单元**：拖动中只改本文件的显示状态并重画手柄，松手
 * 才调用唯一的写路径 `commitTakeLength`。这与音符拖拽、框选、行高拖动是同一条
 * 纪律（手势期间不触发 React 重渲染、一个手势一个撤销单元）。
 *
 * # 为什么显示值是三层（`takeLengthDisplay`）
 *
 * 这条线是**位置连续**的：它晚一帧更新，用户看到的就是"闪回"。而松手到回执之间
 * 那一段长多少不由我们决定（IPC 往返）。因此屏幕上必须有一个"我刚放下的那个值"
 * —— 那就是第三层。细节与状态机见 `features/midiEditor/takeLengthDisplay`。
 */
import React from "react";

import type { AppMenuItemSpec } from "../../../ui/Menu";
import {
    MIDI_TAKE_LENGTH,
    contentEndSec as contentEndOf,
} from "../../../features/midiEditor/takeLength";
import {
    abandonTakeLengthDisplay,
    beginTakeLengthDrag,
    beginTakeLengthPending,
    endTakeLengthDrag,
    moveTakeLengthDrag,
    settleTakeLengthDisplay,
    takeLengthDisplayValue,
    type TakeLengthDisplay,
    EMPTY_TAKE_LENGTH_DISPLAY,
} from "../../../features/midiEditor/takeLengthDisplay";
import { MidiContextMenu } from "./MidiContextMenu";
import { buildTakeLengthMenu } from "./takeLengthMenu";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import { secToX, xToSec } from "./midiViewport";
import type { MidiRollModel } from "./midiModelFacades";

/** 手柄命中带宽度（CSS px）。比线宽得多：1px 的线在 4K 上几乎点不到。 */
const GRIP_WIDTH_PX = 9;

export function MidiTakeLengthHandle({
    roll,
    rulerHeightPx,
}: {
    roll: MidiRollModel;
    /** 标尺高度：抓手要盖满整条标尺，三角才落在它的顶边。 */
    rulerHeightPx: number;
}) {
    const { viewportApi, takeLengthSec, commitTakeLength, readPlayheadSourceSec } = roll;
    const { t } = roll;
    const kernel = viewportApi.kernel;

    /**
     * 显示值的三层状态（`drag → pending → committed`）。
     *
     * 【为什么是一个 ref 而不是 state】拖动每帧都要改它，而每帧一次 React 更新
     * 就是每帧一次全树重渲染。它是**屏幕事实**，与 `draftRef` 在音符手势里承担
     * 的是同一个角色。
     */
    const displayRef = React.useRef<TakeLengthDisplay>(EMPTY_TAKE_LENGTH_DISPLAY);
    const liveLengthRef = React.useRef(takeLengthSec);
    liveLengthRef.current = takeLengthSec;

    const lineRef = React.useRef<HTMLDivElement | null>(null);
    const gripRef = React.useRef<HTMLDivElement | null>(null);
    /** 右键菜单的视口坐标（null = 关着）。 */
    const [menuAt, setMenuAt] = React.useState<{ x: number; y: number } | null>(null);

    /** 当前要显示的长度：拖动 → 待回执 → 事实（见 `takeLengthDisplay`）。 */
    const readLength = React.useCallback(
        () => takeLengthDisplayValue(displayRef.current, liveLengthRef.current),
        [],
    );

    /**
     * 读屏的读数。
     *
     * 【为什么走 ref】`roll` 是门面对象，每次渲染都是新的 —— 把它写进 `sync` 的
     * 依赖会让"订阅视口"的 effect 每次渲染重跑一次。读数只需要**此刻**的实现。
     */
    const readoutDurationRef = React.useRef(roll.readoutDuration);
    readoutDurationRef.current = roll.readoutDuration;

    /**
     * 把线 / 抓手移到当前长度处。
     *
     * 【为什么两个元素都要动】线是标尺顶到卷帘底的整条竖线，抓手只是标尺里的
     * 命中带；它们必须逐像素重合，否则用户会看到"抓手上有个尖、线在别处"。
     */
    const sync = React.useCallback(() => {
        const view = kernel.read();
        const length = readLength();
        const x = secToX(view, length);
        const visible = x >= -GRIP_WIDTH_PX && x <= view.viewportWidthPx + GRIP_WIDTH_PX;
        const transform = `translate3d(${x}px, 0, 0)`;
        for (const element of [lineRef.current, gripRef.current]) {
            if (!element) continue;
            element.style.transform = transform;
            element.style.visibility = visible ? "visible" : "hidden";
        }
        /*
         * 【拖动期间也要同步 aria】`aria-valuenow` 是 React 渲染出来的，而拖动只改
         * 显示状态、不重渲染 —— 读屏用户会一直听到**按下那一刻**的旧值，直到松手。
         * 这条写在唯一的同步点上：线在哪，读出来的数就在哪。
         */
        const grip = gripRef.current;
        if (grip) {
            grip.setAttribute("aria-valuenow", String(length));
            grip.setAttribute("aria-valuetext", readoutDurationRef.current(length));
        }
    }, [kernel, readLength]);

    React.useEffect(() => {
        /*
         * 回执到了（`takeLengthSec` 变了）：清掉"待回执"层。
         *
         * 【为什么放在这里而不是 `commitTakeLength` 的回调里】宿主也可能在别处改
         * 内容长度（撤销、原生插件、另一条路径），而那时同样不能有一条"待回执"的线
         * 挡在前面。这里是**所有** `takeLengthSec` 变化的唯一收口。
         */
        displayRef.current = settleTakeLengthDisplay(displayRef.current);
        sync();
        return kernel.subscribe(sync);
    }, [kernel, sync, takeLengthSec]);

    /**
     * 提交一次内容长度（拖动松手 / 键盘 / 右键菜单都走它）。
     *
     * 【为什么先立 pending 再发 IPC】与 `beginCommit` 同一条纪律：屏幕必须**先于**
     * 回执存在。反过来（先发 IPC、等它改了再同步）就是 E-01 那条闪回。
     *
     * @param pending 已经算好的待回执显示。拖动松手路径把它从 `endTakeLengthDrag`
     *                的返回值直接交过来，避免把同一条转移算两遍。
     */
    const applyLength = React.useCallback(
        (value: number, pending: TakeLengthDisplay = beginTakeLengthPending(value)) => {
            displayRef.current = pending;
            sync();
            void (async () => {
                const written = await commitTakeLength(value);
                if (written) return;
                /*
                 * 没写（无变化 / 只弹了夹取提示 / 被拒）：屏幕必须立刻回到事实，
                 * 否则这条线会停在一个不存在的数上。
                 *
                 * 【为什么先比对象身份】方向键连按（或拖动中又按了键）会在上一次回执
                 * 到达之前就立起**新的** pending。旧回执若无条件清空，就会把新立的
                 * 那一层一起抹掉 —— 线当场跳回事实，然后等新回执再跳过去。只有
                 * "这一笔立起的仍是当前那一层"时才允许清。
                 */
                if (displayRef.current !== pending) return;
                displayRef.current = abandonTakeLengthDisplay(displayRef.current);
                sync();
            })();
        },
        [commitTakeLength, sync],
    );

    /** 选中音符的末端（shared 菜单的"设为选中末端"落点）。 */
    const selectedEndSec = React.useMemo(() => {
        let end = 0;
        for (const note of roll.selectedNotes) {
            if (Number.isFinite(note.endSec) && note.endSec > end) end = note.endSec;
        }
        return end > 0 ? end : null;
    }, [roll.selectedNotes]);

    const writable = roll.itemTarget.writable;

    /** 悬停 / 拖动时把那条竖线提亮（见 line 的 opacity 说明）。 */
    const setLineActive = React.useCallback((active: boolean) => {
        const line = lineRef.current;
        if (line) line.style.opacity = active ? "0.9" : "0.45";
    }, []);

    /**
     * 活动拖拽的清理函数。
     *
     * 监听器只在 `finish`（pointerup/cancel/blur）里移除；如果面板在拖动中
     * 卸载，`finish` 永远不会跑，window 监听器和 gestureFocusGuard 的 abort
     * 回调会残留，之后甚至可能对已卸载组件提交长度。
     */
    const dragCleanupRef = React.useRef<(() => void) | null>(null);
    React.useEffect(
        () => () => {
            dragCleanupRef.current?.();
            dragCleanupRef.current = null;
        },
        [],
    );

    /**
     * 拖动：起点冻结"指针 → 长度"的换算，移动只改草稿。
     *
     * 【为什么按 pxPerSec 反算而不是按 delta 累加】按 delta 累加会把缩放变化
     * （拖动中滚轮缩放）累积成误差；按指针位置反算，线永远在指针下。
     */
    const onPointerDown = React.useCallback(
        (event: React.PointerEvent<HTMLDivElement>) => {
            if (!writable || event.button !== 0) return;
            event.preventDefault();
            event.stopPropagation();
            const rect = (
                event.currentTarget.parentElement ?? event.currentTarget
            ).getBoundingClientRect();
            displayRef.current = beginTakeLengthDrag(displayRef.current, liveLengthRef.current);
            let finished = false;
            /*
             * 失焦收尾：用户在拖动中 Alt+Tab 切走并在窗口外松手时，WebView2 不会
             * 把 pointerup 送回来 —— 不接这条，线会冻在拖到一半的位置，而且切回
             * 后单纯移动鼠标就继续拖（见 `utils/gestureFocusGuard`）。
             */
            const unregister = registerDragAbort(() => finish(null));
            const move = (pointerEvent: PointerEvent) => {
                /*
                 * 每帧现读视口：拖动中滚轮缩放 / 横向滚动都会改 pxPerSec 与
                 * scrollLeft，用按下那一刻的快照换算会让线离开指针。
                 */
                const view = kernel.read();
                const x = pointerEvent.clientX - rect.left;
                displayRef.current = moveTakeLengthDrag(displayRef.current, xToSec(view, x));
                sync();
            };
            const finish = (pointerEvent: PointerEvent | null) => {
                if (finished) return;
                finished = true;
                dragCleanupRef.current?.();
                dragCleanupRef.current = null;
                setLineActive(false);
                /*
                 * 【为什么 Esc / 失焦不提交】拖动是一个撤销单元，而"取消"必须真的
                 * 什么都不写：松手才提交，取消只恢复显示。
                 */
                if (!pointerEvent) {
                    displayRef.current = abandonTakeLengthDisplay(displayRef.current);
                    sync();
                    return;
                }
                const released = endTakeLengthDrag(displayRef.current, liveLengthRef.current);
                if (released.commit == null) {
                    // 按下没动：不提交，线留在原地（它本来就在那儿）。
                    displayRef.current = released.display;
                    sync();
                    return;
                }
                applyLength(released.commit, released.display);
            };
            const up = (pointerEvent: PointerEvent) => finish(pointerEvent);
            const cancel = () => finish(null);
            const cleanup = () => {
                unregister();
                window.removeEventListener("pointermove", move);
                window.removeEventListener("pointerup", up);
                window.removeEventListener("pointercancel", cancel);
            };
            dragCleanupRef.current = cleanup;
            window.addEventListener("pointermove", move);
            window.addEventListener("pointerup", up);
            window.addEventListener("pointercancel", cancel);
        },
        [applyLength, kernel, setLineActive, sync, writable],
    );

    /**
     * 键盘：左右按网格步进（细调 = 10ms），Home = 内容末端。
     *
     * 【为什么没有 End】"跳到最右边"需要一个**用户定义过的**最右边。它曾经是
     * 画布末端（内容 + 1 小节）—— 一个用户从未设置、而且随工程里别的片段变化的
     * 派生的数。按 End 再松手，内容长度立刻被 `resolveTakeLength` 抬回内容末端，
     * 于是"什么都没发生"。宁可没有这个键，也不给一个指向幻影数的键。
     */
    const onKeyDown = React.useCallback(
        (event: React.KeyboardEvent<HTMLDivElement>) => {
            if (!writable) return;
            /*
             * 细调修饰键走键位表（`modifier.noteFineAdjust`），不写死 Shift：
             * 用户改绑之后这里必须跟着变（见 midiEditorChrome 的裸修饰键门禁）。
             */
            const fine = roll.isFineAdjustEvent(event.nativeEvent);
            /*
             * 【步长取**落点**那一秒的】Tempo Map 在 4 秒从 120 变 60 时，1/16 的步长
             * 在两段里差一倍 —— 用 0 秒那一段的步长去推 8 秒处的长度，按一次 → 会跳过
             * 一个与它无关的距离。
             *
             * 落点又依赖步长，因此先按当前位置的步长求出方向上的粗略落点，再用**落点**
             * 的步长算最终值。两级就够：步长只在 Tempo Map 的段边界上跳变，而一次按键
             * 只会跨过至多一个段边界。
             */
            const stepAt = (sec: number) =>
                fine ? 0.01 : Math.max(1e-3, roll.stepSecFor(roll.grid, sec));
            const clampLength = (sec: number) =>
                Math.min(MIDI_TAKE_LENGTH.max, Math.max(MIDI_TAKE_LENGTH.min, sec));
            const next = (() => {
                switch (event.key) {
                    case "ArrowLeft":
                    case "ArrowRight": {
                        const direction = event.key === "ArrowLeft" ? -1 : 1;
                        const provisional = clampLength(
                            takeLengthSec + direction * stepAt(takeLengthSec),
                        );
                        // 一步的长度取**落点**所在那一段的，但只走一步。
                        return clampLength(takeLengthSec + direction * stepAt(provisional));
                    }
                    case "Home":
                        return clampLength(
                            contentEndOf({
                                notes: roll.notes,
                                expression: roll.expressionEvents,
                            }),
                        );
                    default:
                        return null;
                }
            })();
            if (next == null) return;
            event.preventDefault();
            event.stopPropagation();
            applyLength(next);
        },
        [applyLength, roll, takeLengthSec, writable],
    );

    /*
     * 右键菜单：与工具条「⋯」里的那一份**同一份**（见 `takeLengthMenu`）。
     *
     * 【为什么手柄这条也必须有「设为选中末端」】它曾经只有两条（贴合内容 / 对齐播放头），
     * 而工具条有四条。同一个量两个不同构的菜单，用户看不出哪个才是完整的。
     */
    const menuItems = React.useMemo<AppMenuItemSpec[]>(() => {
        // 内容末端含控制器事件：一条 8 秒处的 CC 同样把内容撑到 8 秒。
        const contentEnd = contentEndOf({
            notes: roll.notes,
            expression: roll.expressionEvents,
        });
        // 内容末端随控制器事件变：它进了 deps（下面那一行由 prettier 排版）。
        const playhead = readPlayheadSourceSec();
        return buildTakeLengthMenu({
            t,
            contentEndSec: contentEnd,
            selectionEndSec: selectedEndSec,
            playheadSec: playhead,
            onToContent: () => applyLength(contentEnd),
            onFromSelection: () => {
                if (selectedEndSec != null) applyLength(selectedEndSec);
            },
            onToPlayhead: () => {
                if (playhead != null && playhead > 0) applyLength(playhead);
            },
        });
    }, [applyLength, readPlayheadSourceSec, roll.expressionEvents, roll.notes, selectedEndSec, t]);

    return (
        <>
            {/*
             * 竖线：从标尺顶一直落到卷帘底（父级是右列，已 relative）。
             * `pointer-events-none` —— 它只是视觉，命中由抓手负责。
             */}
            <div
                ref={lineRef}
                aria-hidden
                data-hs-midi-take-length-line
                className="pointer-events-none absolute top-0 z-20 w-px"
                style={{
                    bottom: 0,
                    left: 0,
                    background: "var(--qt-highlight)",
                    /*
                     * 静止 45% → hover / 拖动 90%：与行栈抓手的悬停语言一致
                     * （"我正在抓的那条线会亮起来"）。透明度的切换在 pointerenter /
                     * pointerleave 里直接写 —— 这条线是命令式定位的，不值得为它加
                     * 一层 CSS 状态。
                     */
                    opacity: 0.45,
                    transition: "opacity 90ms linear",
                }}
            />
            {/*
             * 抓手：标尺里的整高命中带 + 顶端三角。
             *
             * 【为什么是整高而不是一个小三角】三角只有 8px 高，鼠标必须先精确
             * 找到它。整条标尺高度的命中带让"在标尺上那条线附近按下"就能拖。
             */}
            <div
                ref={gripRef}
                role="slider"
                tabIndex={writable ? 0 : -1}
                aria-label={t("midi_take_length")}
                aria-orientation="horizontal"
                aria-valuemin={MIDI_TAKE_LENGTH.min}
                aria-valuemax={MIDI_TAKE_LENGTH.max}
                aria-valuenow={takeLengthSec}
                aria-valuetext={roll.readoutDuration(takeLengthSec)}
                aria-disabled={writable ? undefined : true}
                data-hs-midi-take-length
                /* 动作，不是解释：这条 tooltip 只说"这一下会做什么"。 */
                data-tooltip={t("midi_take_length_handle_hint")}
                className="absolute top-0 z-30"
                style={{
                    left: 0,
                    width: GRIP_WIDTH_PX,
                    height: rulerHeightPx,
                    marginLeft: -GRIP_WIDTH_PX / 2,
                    cursor: writable ? "col-resize" : "default",
                    pointerEvents: "auto",
                    touchAction: "none",
                }}
                onPointerDown={onPointerDown}
                onKeyDown={onKeyDown}
                onPointerEnter={() => setLineActive(true)}
                onPointerLeave={() => {
                    // 拖动中不熄灭：指针可能已经离开这条 8px 的窄带。
                    if (dragCleanupRef.current == null) setLineActive(false);
                }}
                onContextMenu={(event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    setMenuAt({ x: event.clientX, y: event.clientY });
                }}
            >
                <div
                    aria-hidden
                    className="absolute left-1/2 top-0 -translate-x-1/2"
                    style={{
                        width: 0,
                        height: 0,
                        borderLeft: "5px solid transparent",
                        borderRight: "5px solid transparent",
                        borderTop: "6px solid var(--qt-highlight)",
                    }}
                />
            </div>
            {/*
             * 菜单**必须**经 `MidiContextMenu` 渲染：它 portal 到视口级容器、并登记成
             * 面板的一层。这条手柄挂在一层 `pointer-events: none` 的浮层里，而
             * `pointer-events` 是继承属性 —— 内联渲染的菜单会继承到 `none`，
             * 菜单项**看得见、点不到**（实测 `elementFromPoint` 在项中心返回底下的画布）。
             */}
            {menuAt ? (
                <MidiContextMenu
                    id="takeLengthMenu"
                    x={menuAt.x}
                    y={menuAt.y}
                    items={menuItems}
                    onClose={() => setMenuAt(null)}
                    ariaLabel={t("midi_take_length")}
                />
            ) : null}
        </>
    );
}
