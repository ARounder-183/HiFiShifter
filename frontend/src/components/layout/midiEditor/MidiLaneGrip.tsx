/**
 * 控制器行的**拖拽手柄**：贴在 lane 顶边**内侧**的一条 6px 带。
 *
 * # 为什么不是原来那条"分隔条"
 *
 * 旧实现是一个绝对定位在 lane **上边缘之外**（实测 837–842，而 lane 从 842 开始）的
 * 5px 盒子，且 `DockGutter` 本身没有任何可见样式。用户看到的"手柄"其实是 lane 的
 * `border-t`（不可拖），真正可拖的区域在那条线**上方** 5px —— 这就是"手柄像外挂控件"
 * 的全部原因。
 *
 * 新结构把"看得见的边"和"拖得动的边"合成同一条：手柄是 lane 容器的第一个子元素，
 * `top: 0`、高度 6px，永远不越出 lane。拖动时 lane 的高度变，容器顶边跟着动，
 * 手柄因此始终贴在同一条边上（不需要单独跟随）。
 *
 * # 折叠态
 *
 * 折叠后手柄不消失：它变成**卷帘底边内侧**的同一条 6px 带（由 `MidiEditorArea`
 * 放在卷帘容器底部）。向上拖 ≥ 12px 恢复 —— 与旧行为一致，只是位置终于对了。
 */
import { DockGutter } from "../../dock/DockGutter";
import {
    MIDI_LANE_GRIP_BAR,
    MIDI_LANE_GRIP_PX,
    collapsedGripRect,
    laneGripRect,
} from "./midiLaneChrome";

export function MidiLaneGrip({
    laneVisible,
    laneHeightPx,
    maxHeightPx,
    onLive,
    onCommit,
    onReset,
    label,
    placement = "top",
}: {
    readonly laneVisible: boolean;
    readonly laneHeightPx: number;
    readonly maxHeightPx: number;
    /** 拖动中只改 DOM（由调用方写两侧容器的 height）。 */
    readonly onLive: (px: number) => void;
    readonly onCommit: (px: number) => void;
    readonly onReset: () => void;
    readonly label: string;
    /** `bottom` = 折叠态（贴在卷帘底边内侧）。 */
    readonly placement?: "top" | "bottom";
}) {
    /*
     * 高度由**纯函数**给出，而不是直接写 6：`laneGripRect` 保证手柄永不越出 lane
     * （lane 比手柄还矮时取 lane 的高度），`collapsedGripRect` 保证折叠态那条带
     * 仍在卷帘内侧。两条都可在 node 里断言（见 midiLaneChrome.test.ts）。
     */
    const rect =
        placement === "top"
            ? laneGripRect({ topPx: 0, heightPx: Math.max(0, laneHeightPx) })
            : collapsedGripRect({ bottomPx: MIDI_LANE_GRIP_PX });

    return (
        <div
            data-hs-midi-lane-grip
            data-collapsed={laneVisible ? "false" : "true"}
            className={
                "group absolute left-0 right-0 z-30 cursor-row-resize " +
                (placement === "top" ? "top-0" : "bottom-0")
            }
            style={{ height: rect.heightPx }}
        >
            <DockGutter
                dir="row"
                sign={-1}
                value={laneVisible ? laneHeightPx : 0}
                min={0}
                max={maxHeightPx}
                label={label}
                onLive={onLive}
                onCommit={onCommit}
                onReset={onReset}
            />
            {/* 视觉提示：默认极淡，悬停/拖动时变清晰（"这条边可以拖"）。 */}
            <span
                aria-hidden
                className="pointer-events-none absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-qt-border opacity-60 transition-opacity duration-100 group-hover:bg-qt-accent group-hover:opacity-100"
                style={{ width: MIDI_LANE_GRIP_BAR.width, height: MIDI_LANE_GRIP_BAR.height }}
            />
        </div>
    );
}
