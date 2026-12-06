/**
 * 行栈**左列**的一行：标签（下拉）+ 值刻度 + 顶边的拖高手柄。
 *
 * # 为什么手柄只在左列
 *
 * 旧实现把 6px 的手柄盖在 lane **绘图区**顶边上（`absolute left-0 right-0 top-0`）：
 * 用户想点最上面那根力度柱，点到的是"拖高"（F-11）。行栈里每行都有顶边，这个冲突
 * 会乘以行数。手柄因此只留在左列 56px 里 —— 那里本来就没有数据可点。
 *
 * # 为什么左右两列必须逐像素相同
 *
 * 左列是标签，右列是画布；两列各自是一棵 flex 子树。只要有一边多出 1px（分隔线画在
 * 外面、内边距算错），第 3 行的刻度就会与第 3 行的柱子错开 —— 而这种错位在截图里
 * 只能看出"有点歪"。因此两边用**同一个** `heightPx`、同一条 `border-t`。
 *
 * # 拖动期间只写 DOM
 *
 * `onLive` 由面板按"预算内重新分配"算出每一行的高度，直接写两列元素的 style；
 * 松手才提交一次设置（`onCommit`）。走 React 等于每个 pointermove 一次全树重渲染。
 */

import React from "react";
import { ChevronDownIcon, LockClosedIcon } from "@radix-ui/react-icons";

import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { PanelToolbarTextButton } from "../shared/PanelToolbar";
import { midiLaneLabel } from "../../../features/midiEditor/labels";
import { MIDI_LANE_HEIGHT, type MidiLaneSpec } from "../../../features/midiEditor/lanes";
import { buildMidiLaneStackMenu } from "./midiLaneMenu";
import type { MidiLanesModel } from "./midiModelFacades";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";
import { MIDI_LANE_GRIP_BAR, laneGripRect } from "./midiLaneChrome";
import { DockGutter } from "../../dock/DockGutter";
import { createMidiLaneAxis } from "./midiLaneAxis";

/** 拖高手柄：左列顶边内侧的 6px 带，**永远**不越出这一行。 */
function LaneGrip({
    spec,
    onLive,
    onCommit,
    label,
}: {
    readonly spec: MidiLaneSpec;
    readonly onLive: (heightPx: number) => void;
    readonly onCommit: (heightPx: number) => void;
    readonly label: string;
}) {
    const rect = laneGripRect({ topPx: 0, heightPx: Math.max(0, spec.heightPx) });
    return (
        <div
            data-hs-midi-lane-grip={spec.id}
            className="group absolute left-0 right-0 top-0 z-30 cursor-row-resize"
            style={{ height: rect.heightPx }}
        >
            <DockGutter
                dir="row"
                sign={-1}
                value={spec.heightPx}
                min={MIDI_LANE_HEIGHT.min}
                /*
                 * 上限是**单行**的物理上限，不是行栈预算。
                 *
                 * 【为什么不是预算】预算随面板高度变化：面板矮时它可能只有 60px，
                 * 于是用户把力度行往上拖，手柄在 60px 处停住 —— 而屏幕下方明明还有
                 * 空间。超出预算的部分由 `fitMidiLaneHeights` 在渲染时压缩其它行，
                 * 拖动本身永远不该被拒绝（见 lanes.ts 的 `midiLaneHeightBudget`）。
                 */
                max={MIDI_LANE_HEIGHT.max}
                label={label}
                onLive={onLive}
                onCommit={onCommit}
                onReset={() => onCommit(MIDI_LANE_HEIGHT.default)}
            />
            <span
                aria-hidden
                className="pointer-events-none absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-qt-border opacity-60 transition-opacity duration-100 group-hover:bg-qt-accent group-hover:opacity-100"
                style={{ width: MIDI_LANE_GRIP_BAR.width, height: MIDI_LANE_GRIP_BAR.height }}
            />
        </div>
    );
}

/**
 * 一行 lane 的左列（标签 + 刻度 + 手柄）。
 *
 * 左键与右键都打开**这一行**的菜单：它本身就是下拉（带 chevron），没有"那件事"可做。
 */
export function MidiLaneLabel({
    lanes,
    spec,
    onLiveHeight,
}: {
    readonly lanes: MidiLanesModel;
    readonly spec: MidiLaneSpec;
    /** 拖动中：把每一行的新高度写进 DOM（不提交）。 */
    readonly onLiveHeight: (heightPx: number) => void;
}) {
    const anchorRef = React.useRef<HTMLButtonElement | null>(null);
    const menuRef = React.useRef<HTMLDivElement | null>(null);
    const [open, setOpen] = React.useState(false);
    const { t, tVars } = lanes;

    const readonly = lanes.laneReadonlyFor(spec);
    const label = midiLaneLabel(t, tVars, spec.source);
    const tooltip = readonly
        ? (lanes.laneReadonlyReasonFor(spec) ?? t("midi_expression_readonly"))
        : t("midi_lane_menu");

    const items: AppMenuItemSpec[] = buildMidiLaneStackMenu(
        {
            lanes: lanes.laneSpecs,
            laneVisible: lanes.laneVisible,
            expressionRoundTrip: lanes.expressionRoundTrip,
            targetLaneId: spec.id,
            t,
            tVars,
        },
        {
            addLane: lanes.addLane,
            removeLane: lanes.removeLane,
            setLaneSource: lanes.setLaneSource,
            setLaneChannel: lanes.setLaneChannel,
            setLaneVisible: lanes.setLaneVisible,
            setLaneHeight: lanes.setLaneHeight,
        },
    );

    return (
        <>
            <div data-hs-midi-lane-label={spec.id} className="relative h-full w-full">
                <div className="absolute left-1 right-1 top-[4px] z-10 h-5">
                    <span
                        data-hs-context-menu
                        onContextMenu={(event) => {
                            event.preventDefault();
                            setOpen(true);
                        }}
                    >
                        <PanelToolbarTextButton
                            buttonRef={anchorRef}
                            label={label}
                            tooltip={tooltip}
                            active={open}
                            icon={
                                readonly ? (
                                    <LockClosedIcon width={10} height={10} aria-hidden />
                                ) : spec.source.kind === "velocity" ? undefined : (
                                    /*
                                     * 通道色点只属于控制器行：力度柱按"经过的柱"聚合，
                                     * 没有单一通道可指。
                                     */
                                    <span
                                        aria-hidden
                                        data-hs-midi-lane-channel
                                        className="size-1.5 shrink-0 rounded-[var(--qt-radius-sm)]"
                                        style={{
                                            background: midiChannelPaint(
                                                spec.channel ?? 0,
                                                lanes.isDark ? "dark" : "light",
                                            ).chip,
                                        }}
                                    />
                                )
                            }
                            trailing={<ChevronDownIcon width={10} height={10} aria-hidden />}
                            className="h-5 w-full px-1 text-qt-micro"
                            onClick={() => setOpen((value) => !value)}
                        />
                    </span>
                </div>
                <div
                    aria-hidden
                    data-hs-midi-lane-scale
                    className="pointer-events-none absolute inset-0 text-right text-qt-micro text-qt-text-muted tabular-nums"
                >
                    {createMidiLaneAxis(spec.heightPx)
                        .labels(spec.source, (value) => String(value))
                        .map((label) => (
                            <span
                                key={label.value}
                                className="absolute right-1 -translate-y-1/2 leading-none"
                                style={{ top: label.yPx }}
                            >
                                {label.text}
                            </span>
                        ))}
                </div>
            </div>
            <LaneGrip
                spec={spec}
                onLive={onLiveHeight}
                onCommit={(heightPx) => lanes.setLaneHeight(spec.id, heightPx)}
                label={t("midi_lane_resize")}
            />
            <AppAnchoredMenu
                open={open}
                anchorRef={anchorRef}
                menuRef={menuRef}
                items={items}
                onClose={() => setOpen(false)}
                ariaLabel={t("midi_lane_menu")}
            />
        </>
    );
}
