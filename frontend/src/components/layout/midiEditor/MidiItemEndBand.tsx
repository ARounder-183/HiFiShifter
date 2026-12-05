/**
 * 标尺底部的**片段末端命中带** —— 一条整宽的 6px 带，不是一枚 11×6 的浮块。
 *
 * # 为什么整宽
 *
 * REAPER 的 item-end 手柄本身就是"标尺上任意位置都能拖"：指针一进入这条带就变成
 * `col-resize`，按住后抓的是**当前片段末端**。整宽带还解决了一个隐蔽问题 ——
 * 片段末端在视口之外时，用户原本没有任何办法把它拖回来（那枚 11×6 的浮块跟着
 * 末端一起跑到视口外了）。现在只要在带内任意处按下，就会从"当前长度"开始拖。
 *
 * ```text
 * 标尺 48px
 *   1   2   3   4  ...
 * +---------------------------------------------------+
 * |                                                   |
 * +-------------------------------------------------+-+  <- 6px 命中带（整宽）
 *                                                    ^
 *                                               末端锚点（3x6，pointer-events: none）
 * ```
 *
 * # 为什么它仍然是 `role="slider"`
 *
 * 旧实现是一个 `role="separator"` 的 11×6 div：没有 `tabIndex`、没有
 * `aria-valuenow`、键盘完全够不到。**键盘用户没有任何办法改片段长度** ——
 * 而这是一个有明确数值（秒）、有明确值域（`MIDI_ITEM_LENGTH`）的控件，
 * 它本来就该是 slider（I11：可访问性不是补丁）。
 *
 * | 键 | 行为 |
 * |---|---|
 * | ← / → | 一步网格（按住「免吸附」键 = 1ms） |
 * | Home / End | 到最小 / 最大长度 |
 * | PageUp / PageDown | ±1 小节 |
 * | Enter / 双击 | 收口到内容末端 |
 *
 * # 为什么 aria 值走命令式写入
 *
 * 拖动期间只写草稿（DOM + 画布，不碰 React、不发 IPC）。若 `aria-valuenow` 走
 * React state，每一次 pointermove 都要重渲染整个面板。这里在同一个 `place()`
 * 里写位置与值：读屏在焦点元素上会读到最新的 `aria-valuenow` / `aria-valuetext`。
 *
 * 一次拖动 / 一次按键 = 一个撤销单元（松手 / 按键各提交一条 `set_clip_state`）。
 */
import React from "react";

import { MIDI_ITEM_LENGTH } from "../../../features/midiEditor/settings";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import { beginSnapGesture, endSnapGesture } from "../../../utils/timelineSnapping";
import { startPointerGesture } from "../pianoRoll/gestures/pointerGesture";
import { clampMidiItemLength } from "../../../features/midiEditor/settings";
import { secToX, type MidiViewport } from "./midiViewport";
import { midiItemEndSourceSec, type MidiItemWindow } from "../../../features/midiEditor/itemWindow";
import type { MidiProjectGrid } from "../../../features/midiEditor/musicalGrid";

/**
 * 命中带高度（CSS px）。
 *
 * 【为什么是 6】它是"标尺底部的一条带"，与标尺里其它可点区域不重叠；再高就会
 * 抢走标尺定位的指针面积，再低在 4K 屏上只剩 3 物理像素。
 */
export const MIDI_ITEM_END_HIT_PX = 6;

/** 修饰键判定的最小事件形状（与 `isModifierActive` 的入参一致）。 */
type ModifierEventLike = {
    readonly altKey: boolean;
    readonly ctrlKey: boolean;
    readonly shiftKey: boolean;
    readonly metaKey?: boolean;
};

export function MidiItemEndBand({
    readViewport,
    readItemWindow,
    onDraft,
    onCommit,
    onReset,
    onReadout,
    onReadoutEnd,
    subscribePaint,
    projectGrid,
    snapEnabled,
    label,
    tooltip,
    disabledTooltip,
    canResize,
    isNoSnap,
    formatLength,
}: {
    readViewport: () => MidiViewport;
    readItemWindow: () => MidiItemWindow;
    /** 拖动中：写入草稿长度（null = 结束草稿）。 */
    onDraft: (lengthSec: number | null) => void;
    onCommit: (lengthSec: number) => void;
    onReset: () => void;
    /** 拖动中显示长度读数（与音符拉伸同一套模板键）。 */
    onReadout: (anchor: { clientX: number; clientY: number }, lengthSec: number) => void;
    onReadoutEnd: () => void;
    subscribePaint: (listener: () => void) => () => void;
    /** 工程网格：片段长度是工程域属性，与音符网格分开（I18）。 */
    projectGrid: MidiProjectGrid;
    snapEnabled: boolean;
    label: string;
    tooltip: string;
    /** 宿主不允许改长度时的说明（不是"消失"，而是"说明为什么不能"）。 */
    disabledTooltip: string;
    canResize: boolean;
    /** 事件是否按住「免吸附」修饰键（用户绑定，不是写死的 Shift）。 */
    isNoSnap: (event: ModifierEventLike) => boolean;
    /** 秒 → 当前时间单位的可读文本（与标尺、读数同一套格式化器）。 */
    formatLength: (lengthSec: number) => string;
}) {
    const hostRef = React.useRef<HTMLDivElement | null>(null);
    const anchorRef = React.useRef<HTMLDivElement | null>(null);

    /** 把末端锚点放到当前片段末端（视口坐标，每帧刷新），并同步 aria 值。 */
    const place = React.useCallback(() => {
        const host = hostRef.current;
        if (!host) return;
        const view = readViewport();
        const window = readItemWindow();
        const lengthSec = Math.max(0, window.projectLengthSec);
        // 末端只有一个数（I23）：倒放片段的锚点落在窗口**左缘**。
        const x = secToX(view, midiItemEndSourceSec(window));
        /*
         * 【为什么 aria 值在这里写】见模块头。`aria-valuenow` 用毫秒整数：读屏与
         * 断言都需要一个稳定、可比较的数；`aria-valuetext` 才是给人念的那一句。
         */
        host.setAttribute("aria-valuenow", String(clampMidiItemLength(lengthSec)));
        host.setAttribute("aria-valuetext", formatLength(lengthSec));
        const anchor = anchorRef.current;
        if (!anchor) return;
        // 视口外不画锚点（留 2px 余量，避免半条锚点贴在边缘闪）。
        // 【为什么只藏锚点、不藏命中带】带是整宽的：末端跑出视口时，用户仍然
        // 需要在带内按下去把它拖回来。
        if (x < -2 || x > view.viewportWidthPx + 2) {
            anchor.style.display = "none";
            return;
        }
        anchor.style.display = "";
        anchor.style.left = `${x}px`;
    }, [formatLength, readItemWindow, readViewport]);

    React.useLayoutEffect(() => {
        place();
    });
    React.useEffect(() => subscribePaint(place), [place, subscribePaint]);

    const onPointerDown = React.useCallback(
        (event: React.PointerEvent<HTMLDivElement>) => {
            if (event.button !== 0) return;
            event.preventDefault();
            event.stopPropagation();
            // 拖动前先聚焦：松手后键盘可以继续微调（与原生滑块一致）。
            event.currentTarget.focus({ preventScroll: true });
            if (!canResize) return;
            const view = readViewport();
            const startX = event.clientX;
            const startWindow = readItemWindow();
            const startLength = Math.max(MIDI_ITEM_LENGTH.min, startWindow.projectLengthSec);
            const pxPerSec = Math.max(1e-9, view.pxPerSec);
            let draft = startLength;
            let abort: (() => void) | null = null;
            // 拖末端也是吸附感知的手势：按住免吸附键时吸附按钮必须翻灰（I24）。
            beginSnapGesture("midi");
            const handle = startPointerGesture({
                pointerId: event.nativeEvent.pointerId,
                captureTarget: event.currentTarget,
                onMove: (move) => {
                    /*
                     * 手柄画在**源域**（它跟着内容末端走），提交的是**工程长度**。
                     * 指针位移直接加在**末端**上（末端是 I23 的那一个数），长度由
                     * "新末端"反算，反算公式随方向翻转 —— 这就是"一个值，两个域"
                     * 的全部算术。
                     *
                     * 【为什么手柄永远跟手、只有公式翻转】倒放片段的工程末端在源
                     * 窗口**左缘**，所以"往左拖 = 变长"是几何事实，不是反直觉：
                     * 指针在左、末端就在左，长度读数（已有）同步报出变长。
                     */
                    const rate = Math.max(1e-9, startWindow.playbackRate);
                    const nextEnd =
                        midiItemEndSourceSec(startWindow) + (move.clientX - startX) / pxPerSec;
                    const rawLength = startWindow.reversed
                        ? (startWindow.sourceEndSec - nextEnd) / rate
                        : (nextEnd - startWindow.sourceStartSec) / rate;
                    const rawProjectEnd = startWindow.projectStartSec + rawLength;
                    const snappedProjectEnd =
                        snapEnabled && !isNoSnap(move)
                            ? projectGrid.snapSec(rawProjectEnd)
                            : rawProjectEnd;
                    draft = clampMidiItemLength(snappedProjectEnd - startWindow.projectStartSec);
                    onDraft(draft);
                    // 锚点自己跟手：不依赖"下一帧有人重绘"（拖动期间不碰 React）。
                    place();
                    // 读数跟着手指：今天拖末端手柄完全没有数值反馈（S-15）。
                    onReadout({ clientX: move.clientX, clientY: move.clientY }, draft);
                },
                onEnd: (reason) => {
                    endSnapGesture("midi");
                    abort?.();
                    abort = null;
                    onDraft(null);
                    place();
                    onReadoutEnd();
                    if (reason === "cancel") return;
                    if (Math.abs(draft - startLength) < 1e-6) return;
                    onCommit(draft);
                },
            });
            abort = registerDragAbort(() => handle.end("cancel"));
        },
        [
            canResize,
            isNoSnap,
            onCommit,
            onDraft,
            onReadout,
            onReadoutEnd,
            place,
            projectGrid,
            readItemWindow,
            readViewport,
            snapEnabled,
        ],
    );

    const onKeyDown = React.useCallback(
        (event: React.KeyboardEvent<HTMLDivElement>) => {
            if (!canResize) return;
            const current = Math.max(MIDI_ITEM_LENGTH.min, readItemWindow().projectLengthSec);
            /*
             * 步长：一步网格；按住「免吸附」键 = 1ms 精细调整。
             *
             * 【为什么用 isNoSnap 而不是写死 Shift】与拖动同一条语义：这个键是
             * "这一次不要吸格"，键盘与指针不该有两条不同的绑定。
             */
            const fine = isNoSnap(event.nativeEvent);
            const step = fine
                ? 0.001
                : snapEnabled
                  ? Math.max(
                        0.001,
                        projectGrid.stepSecAt(readItemWindow().projectStartSec + current),
                    )
                  : 0.001;
            // 每个非 return 的分支都会赋值，因此不需要初始值（默认分支直接 return）。
            let next: number;
            switch (event.key) {
                case "ArrowLeft":
                case "ArrowDown":
                    next = current - step;
                    break;
                case "ArrowRight":
                case "ArrowUp":
                    next = current + step;
                    break;
                case "PageDown":
                    next =
                        current -
                        Math.max(
                            0.05,
                            projectGrid.barSecAt(readItemWindow().projectStartSec + current),
                        );
                    break;
                case "PageUp":
                    next =
                        current +
                        Math.max(
                            0.05,
                            projectGrid.barSecAt(readItemWindow().projectStartSec + current),
                        );
                    break;
                case "Home":
                    next = MIDI_ITEM_LENGTH.min;
                    break;
                case "End":
                    next = MIDI_ITEM_LENGTH.max;
                    break;
                case "Enter":
                    event.preventDefault();
                    event.stopPropagation();
                    onReset();
                    return;
                default:
                    return;
            }
            event.preventDefault();
            event.stopPropagation();
            const clamped = clampMidiItemLength(next);
            if (Math.abs(clamped - current) < 1e-9) return;
            // 一次按键 = 一个撤销单元（与拖动松手一致）。
            onCommit(clamped);
        },
        [canResize, isNoSnap, onCommit, onReset, projectGrid, readItemWindow, snapEnabled],
    );

    return (
        <div
            ref={hostRef}
            data-hs-midi-item-end
            role="slider"
            tabIndex={0}
            aria-orientation="horizontal"
            aria-label={label}
            aria-valuemin={MIDI_ITEM_LENGTH.min}
            aria-valuemax={MIDI_ITEM_LENGTH.max}
            aria-disabled={canResize ? undefined : true}
            data-tooltip={canResize ? tooltip : disabledTooltip}
            className="absolute bottom-0 left-0 right-0 z-20 cursor-col-resize select-none"
            style={{
                height: MIDI_ITEM_END_HIT_PX,
                touchAction: "none",
            }}
            onPointerDown={onPointerDown}
            onKeyDown={onKeyDown}
            onDoubleClick={(event) => {
                event.preventDefault();
                event.stopPropagation();
                if (!canResize) return;
                onReset();
            }}
        >
            <div
                ref={anchorRef}
                className="pointer-events-none absolute top-0 rounded-sm"
                style={{
                    width: 3,
                    height: MIDI_ITEM_END_HIT_PX,
                    transform: "translateX(-50%)",
                    background: "var(--qt-text-muted)",
                    opacity: 0.75,
                }}
            />
        </div>
    );
}
