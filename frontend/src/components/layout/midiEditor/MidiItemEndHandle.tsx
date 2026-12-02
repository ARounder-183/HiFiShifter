/**
 * 标尺底部的**片段末端手柄** —— 一个真正的 `role="slider"`。
 *
 * # 为什么手柄在标尺上
 *
 * 片段长度是**时间**属性，不是卷帘属性：它属于标尺这一排。放在卷帘里会和"拖动音符末端"
 * 抢同一块像素；放在标尺底部则既不挡音符，也和 DAW 的 item-end 手柄位置一致。
 *
 * # 交互
 *
 * | 输入 | 行为 |
 * |---|---|
 * | 拖动 | 改长度（吸附到当前网格；按住"免吸附"键时自由） |
 * | ←/→ | 一步网格（按住"免吸附"键 = 1ms） |
 * | Home / End | 到最小 / 最大长度 |
 * | Enter / 双击 | 收口到内容长度（fitLengthFromContent） |
 *
 * # 为什么它是 slider 而不是 `role="separator"`
 *
 * 旧实现是一个 `role="separator"` 的 11×6 像素 div：没有 `tabIndex`、没有
 * `aria-valuenow`、键盘完全够不到。**键盘用户没有任何办法改片段长度** ——
 * 而这是一个有明确数值（秒）、有明确值域（`MIDI_ITEM_LENGTH`）的控件，
 * 它本来就该是 slider（I11：可访问性不是补丁）。
 *
 * # 为什么 aria 值走命令式写入
 *
 * 拖动期间只写草稿（DOM + 画布，不碰 React、不发 IPC）。若 `aria-valuenow` 走
 * React state，每一次 pointermove 都要重渲染整个面板。这里在同一个 `place()`
 * 里写位置与值：读屏在焦点元素上会读到最新的 `aria-valuenow` / `aria-valuetext`。
 *
 * 一次按键 = 一个撤销单元（与拖动一致：松手/按键各提交一条 `set_length`）。
 */
import React from "react";

import { MIDI_ITEM_LENGTH } from "../../../features/midiEditor/settings";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import { startPointerGesture } from "../pianoRoll/gestures/pointerGesture";
import { secToX, type MidiViewport } from "./midiViewport";

/** 修饰键判定的最小事件形状（与 `isModifierActive` 的入参一致）。 */
type ModifierEventLike = {
    readonly altKey: boolean;
    readonly ctrlKey: boolean;
    readonly shiftKey: boolean;
    readonly metaKey?: boolean;
};

export function MidiItemEndHandle({
    readViewport,
    readItemEndSec,
    onDraft,
    onCommit,
    onReset,
    subscribePaint,
    gridSec,
    snapEnabled,
    label,
    tooltip,
    isNoSnap,
    formatLength,
}: {
    readViewport: () => MidiViewport;
    readItemEndSec: () => number;
    /** 拖动中：写入草稿长度（null = 结束草稿）。 */
    onDraft: (lengthSec: number | null) => void;
    onCommit: (lengthSec: number) => void;
    onReset: () => void;
    subscribePaint: (listener: () => void) => () => void;
    gridSec: number;
    snapEnabled: boolean;
    label: string;
    tooltip: string;
    /** 事件是否按住「免吸附」修饰键（用户绑定，不是写死的 Shift）。 */
    isNoSnap: (event: ModifierEventLike) => boolean;
    /** 秒 → 当前时间单位的可读文本（与标尺、读数同一套格式化器）。 */
    formatLength: (lengthSec: number) => string;
}) {
    const hostRef = React.useRef<HTMLDivElement | null>(null);

    /** 把 handle 放到当前片段末端（视口坐标，每帧刷新），并同步 aria 值。 */
    const place = React.useCallback(() => {
        const host = hostRef.current;
        if (!host) return;
        const view = readViewport();
        const lengthSec = Math.max(0, readItemEndSec());
        const x = secToX(view, lengthSec);
        /*
         * 【为什么 aria 值在这里写】见模块头。`aria-valuenow` 用毫秒整数：读屏与
         * 断言都需要一个稳定、可比较的数；`aria-valuetext` 才是给人念的那一句。
         */
        host.setAttribute("aria-valuenow", String(Math.round(lengthSec * 1000) / 1000));
        host.setAttribute("aria-valuetext", formatLength(lengthSec));
        // 视口外不显示（留 2px 余量，避免半枚把手贴在边缘闪）。
        if (x < -2 || x > view.viewportWidthPx + 2) {
            host.style.display = "none";
            return;
        }
        host.style.display = "";
        host.style.left = `${x}px`;
    }, [formatLength, readItemEndSec, readViewport]);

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
            const view = readViewport();
            const startX = event.clientX;
            const startLength = Math.max(MIDI_ITEM_LENGTH.min, readItemEndSec());
            const pxPerSec = Math.max(1e-9, view.pxPerSec);
            let draft = startLength;
            let abort: (() => void) | null = null;
            const handle = startPointerGesture({
                pointerId: event.nativeEvent.pointerId,
                captureTarget: event.currentTarget,
                onMove: (move) => {
                    const raw = startLength + (move.clientX - startX) / pxPerSec;
                    const snapped =
                        snapEnabled && !isNoSnap(move) && gridSec > 1e-9
                            ? Math.round(raw / gridSec) * gridSec
                            : raw;
                    draft = Math.max(MIDI_ITEM_LENGTH.min, Math.min(MIDI_ITEM_LENGTH.max, snapped));
                    onDraft(draft);
                },
                onEnd: (reason) => {
                    abort?.();
                    abort = null;
                    onDraft(null);
                    if (reason === "cancel") return;
                    if (Math.abs(draft - startLength) < 1e-6) return;
                    onCommit(draft);
                },
            });
            abort = registerDragAbort(() => handle.end("cancel"));
        },
        [gridSec, isNoSnap, onCommit, onDraft, readItemEndSec, readViewport, snapEnabled],
    );

    const onKeyDown = React.useCallback(
        (event: React.KeyboardEvent<HTMLDivElement>) => {
            const current = Math.max(MIDI_ITEM_LENGTH.min, readItemEndSec());
            /*
             * 步长：一步网格；按住「免吸附」键 = 1ms 精细调整。
             *
             * 【为什么用 isNoSnap 而不是写死 Shift】与拖动同一条语义：这个键是
             * "这一次不要吸格"，键盘与指针不该有两条不同的绑定。
             */
            const fine = isNoSnap(event.nativeEvent);
            const step = fine ? 0.001 : snapEnabled && gridSec > 1e-9 ? gridSec : 0.001;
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
            const clamped = Math.max(MIDI_ITEM_LENGTH.min, Math.min(MIDI_ITEM_LENGTH.max, next));
            if (Math.abs(clamped - current) < 1e-9) return;
            // 一次按键 = 一个撤销单元（与拖动松手一致）。
            onCommit(clamped);
        },
        [gridSec, isNoSnap, onCommit, onReset, readItemEndSec, snapEnabled],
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
            data-tooltip={tooltip}
            className="absolute z-20 -translate-x-1/2 cursor-col-resize select-none"
            style={{
                bottom: 0,
                width: 11,
                height: 6,
                touchAction: "none",
            }}
            onPointerDown={onPointerDown}
            onKeyDown={onKeyDown}
            onDoubleClick={(event) => {
                event.preventDefault();
                event.stopPropagation();
                onReset();
            }}
        >
            <div
                className="pointer-events-none absolute left-1/2 rounded-sm"
                style={{
                    top: 0,
                    width: 3,
                    height: 6,
                    transform: "translateX(-50%)",
                    background: "var(--qt-text-muted)",
                    opacity: 0.75,
                }}
            />
        </div>
    );
}
