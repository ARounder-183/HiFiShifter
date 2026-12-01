/**
 * 卷帘与控制器行之间的**可拖拽分隔条**（复用 `DockGutter`）。
 *
 * 它横跨左右两列，绝对定位在边界上 —— 不参与 flex 布局，因此不会把卷帘或 lane
 * 挤矮。折叠时它仍然在（贴在横向滚动条上方），向上拖 ≥ 12px 就能把 lane 拉回来。
 */
import React from "react";

import { PARAM_EDITOR_BOTTOM_BAR_PX } from "../pianoRoll/constants";
import { DockGutter } from "../../dock/DockGutter";

export function MidiLaneSplitter({
    laneVisible,
    laneHeightPx,
    maxHeightPx,
    onLive,
    onCommit,
    onReset,
    label,
}: {
    readonly laneVisible: boolean;
    readonly laneHeightPx: number;
    readonly maxHeightPx: number;
    /** 拖动中只改 DOM（由调用方写两侧容器的 height）。 */
    readonly onLive: (px: number) => void;
    readonly onCommit: (px: number) => void;
    readonly onReset: () => void;
    readonly label: string;
}) {
    const hostRef = React.useRef<HTMLDivElement | null>(null);
    const bottom = PARAM_EDITOR_BOTTOM_BAR_PX + (laneVisible ? laneHeightPx : 0);
    /*
     * 拖动中分隔条必须跟着指针走：`onLive` 只改 DOM，若只改两侧 lane 的高度，
     * 分隔条自己会停在旧边界上，看起来像"拖的是别的东西"。
     */
    const handleLive = (px: number) => {
        if (hostRef.current) {
            const visual = laneVisible || px >= 12 ? Math.max(0, px) : 0;
            hostRef.current.style.bottom = String(PARAM_EDITOR_BOTTOM_BAR_PX + visual) + "px";
        }
        onLive(px);
    };
    return (
        <div
            ref={hostRef}
            data-hs-midi-lane-splitter
            data-collapsed={laneVisible ? "false" : "true"}
            style={{
                position: "absolute",
                left: 0,
                right: 0,
                bottom,
                height: 5,
                zIndex: 30,
            }}
        >
            <DockGutter
                dir="row"
                sign={-1}
                value={laneVisible ? laneHeightPx : 0}
                min={0}
                max={maxHeightPx}
                label={label}
                onLive={handleLive}
                onCommit={onCommit}
                onReset={onReset}
            />
        </div>
    );
}
