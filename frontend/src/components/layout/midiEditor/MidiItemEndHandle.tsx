/**
 * 标尺底部的**片段末端手柄**。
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
 * | 双击 | 收口到内容长度（fitLengthToContent） |
 *
 * 拖动期间只写**草稿**（DOM + 画布，不碰 React、不发 IPC），松手才提交一条
 * set_length —— 一次拖动 = 一个撤销单元。
 */
import React from "react";

import { MIDI_ITEM_LENGTH } from "../../../features/midiEditor/settings";
import { registerDragAbort } from "../../../utils/gestureFocusGuard";
import { startPointerGesture } from "../pianoRoll/gestures/pointerGesture";
import { secToX, type MidiViewport } from "./midiViewport";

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
    isNoSnap: (event: MouseEvent) => boolean;
}) {
    const hostRef = React.useRef<HTMLDivElement | null>(null);

    /** 把 handle 放到当前片段末端（视口坐标，每帧刷新）。 */
    const place = React.useCallback(() => {
        const host = hostRef.current;
        if (!host) return;
        const view = readViewport();
        const x = secToX(view, Math.max(0, readItemEndSec()));
        // 视口外不显示（留 2px 余量，避免半枚把手贴在边缘闪）。
        if (x < -2 || x > view.viewportWidthPx + 2) {
            host.style.display = "none";
            return;
        }
        host.style.display = "";
        host.style.left = `${x}px`;
    }, [readItemEndSec, readViewport]);

    React.useLayoutEffect(() => {
        place();
    });
    React.useEffect(() => subscribePaint(place), [place, subscribePaint]);

    const onPointerDown = React.useCallback(
        (event: React.PointerEvent<HTMLDivElement>) => {
            if (event.button !== 0) return;
            event.preventDefault();
            event.stopPropagation();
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

    return (
        <div
            ref={hostRef}
            data-hs-midi-item-end
            role="separator"
            aria-orientation="vertical"
            aria-label={label}
            data-tooltip={tooltip}
            className="absolute z-20 -translate-x-1/2 cursor-col-resize select-none"
            style={{
                bottom: 0,
                width: 11,
                height: 6,
                touchAction: "none",
            }}
            onPointerDown={onPointerDown}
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
