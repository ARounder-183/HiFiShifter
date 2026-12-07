/**
 * 行栈**左列**的一行：标签（下拉）+ 顶边的拖高手柄 + 通道色条。
 *
 * # 为什么手柄只在左列
 *
 * 旧实现把 6px 的手柄盖在 lane **绘图区**顶边上（`absolute left-0 right-0 top-0`）：
 * 用户想点最上面那根力度柱，点到的是"拖高"（F-11）。行栈里每行都有顶边，这个冲突
 * 会乘以行数。手柄因此只留在左列 56px 里 —— 那里本来就没有数据可点。
 *
 * # 一个可拖区域只有**一个**可拖元素
 *
 * 这里曾经有**两个**看起来能拖的东西：真正起作用的 `DockGutter`（5px，带悬停高亮），
 * 和旁边一条 24×3 的圆角短杠（`pointer-events-none`，纯装饰）。实测短杠的下半截
 * 落在命中区之外 —— 抓住它等于抓空。用户看到的是"一条短杠 + 一条分隔线"，
 * 于是"有时候能拖、有时候不能"。
 *
 * 现在只有一个：6px 的带，上下各 3px 居中在**这条行的顶边**上。视觉的那条线在哪，
 * 命中区就在哪。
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
import { ChevronDownIcon } from "@radix-ui/react-icons";

import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { PanelToolbarTextButton } from "../shared/PanelToolbar";
import { midiLaneLabel } from "../../../features/midiEditor/labels";
import {
    fitMidiLaneHeights,
    MIDI_LANE_HEIGHT,
    updateMidiLane,
    type MidiLaneSpec,
} from "../../../features/midiEditor/lanes";
import { buildMidiLaneStackMenu } from "./midiLaneMenu";
import type { MidiLanesModel } from "./midiModelFacades";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";
import { MIDI_LANE_GRIP_PX } from "./midiLaneChrome";
import { DockGutter } from "../../dock/DockGutter";

/** 通道色条的宽度（CSS px）：整行高、贴左缘。 */
const LANE_CHANNEL_STRIPE_PX = 2;

/**
 * 拖高手柄：居中在这一行**顶边**上的 6px 带（上下各 3px）。
 *
 * 【为什么它比行本身高出去】分隔线是两行共有的：用户抓的是那条线，不是"上面那行的
 * 最下面 3px"。把命中区只放在一侧，就会出现"从上往下抓能拖、从下往上抓不能"。
 */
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
    return (
        <div
            data-hs-midi-lane-grip={spec.id}
            className="absolute left-0 right-0 z-30"
            style={{ top: -MIDI_LANE_GRIP_PX / 2, height: MIDI_LANE_GRIP_PX }}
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
                 * 空间。超出预算的部分由提交时的 `fitMidiLaneHeights` 压到当前预算
                 * （见下面的 `commitHeight`），拖动本身永远不该被拒绝。
                 */
                max={MIDI_LANE_HEIGHT.max}
                label={label}
                onLive={onLive}
                onCommit={onCommit}
                onReset={() => onCommit(MIDI_LANE_HEIGHT.default)}
            />
        </div>
    );
}

/**
 * 一行 lane 的左列（标签 + 手柄 + 通道色条）。
 *
 * 左键与右键都打开**这一行**的菜单：它本身就是下拉（带 chevron），没有"那件事"可做。
 */
export function MidiLaneLabel({
    lanes,
    spec,
    maxStackPx,
    onLiveHeight,
}: {
    readonly lanes: MidiLanesModel;
    readonly spec: MidiLaneSpec;
    /** 行栈当前的高度预算：提交前把高度夹到它，**屏幕上的值 = 存进去的值**。 */
    readonly maxStackPx: number;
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

    /**
     * 提交一次行高：**先夹到当前预算，再存**。
     *
     * 【为什么不能直接存 320】拖动时手柄只受单行物理上限约束（那是刻意的：面板矮时
     * 也不该拒绝这一次拖动）。但存进去的如果是 320，渲染时又会被 `fitMidiLaneHeights`
     * 压回预算 —— 用户松手看到行高**回弹**，而设置里留下一个屏幕从未显示过的数。
     */
    const commitHeight = React.useCallback(
        (heightPx: number) => {
            const fitted = fitMidiLaneHeights(
                updateMidiLane(lanes.laneSpecs, spec.id, { heightPx }),
                maxStackPx,
                spec.id,
            ).find((lane) => lane.id === spec.id);
            lanes.setLaneHeight(spec.id, fitted?.heightPx ?? heightPx);
        },
        [lanes, maxStackPx, spec.id],
    );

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
                {/*
                 * 通道色条：整行高、贴左缘 2px。
                 *
                 * 【为什么不是按钮里的色点】色点占掉了本来就不够的横向空间（见下），
                 * 而且它只能表示"按钮上有一个颜色"，说不出"这一整行都是这个通道"。
                 * 整行高的色条两个问题一起解决。
                 *
                 * 【为什么 channel 为 null 时不画】null = 全部通道。画一个"通道 1"的
                 * 颜色是在说谎（旧实现用 `spec.channel ?? 0` 干了这件事）。
                 */}
                {spec.channel != null ? (
                    <span
                        aria-hidden
                        data-hs-midi-lane-channel
                        className="pointer-events-none absolute bottom-0 left-0 top-0"
                        style={{
                            width: LANE_CHANNEL_STRIPE_PX,
                            background: midiChannelPaint(
                                spec.channel,
                                lanes.isDark ? "dark" : "light",
                            ).chip,
                        }}
                    />
                ) : null}
                {/*
                 * 标题：**只有名字 + chevron**。
                 *
                 * 56px 列减去左右各 4px = 47px 的按钮；再减 8px 内边距、8px 箭头、
                 * 4px 间距，只剩 27px 给文字 —— 恰好够「力度」「CC 11」。多一个
                 * 6px 色点 + 4px 间距就会把「力度」截成「力...」。
                 */}
                <div className="absolute left-1 right-1 top-[4px] z-10 h-[18px]">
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
                            size="micro"
                            /*
                             * 【为什么这里没有锁图标】56px 列减去内边距 / 箭头 / 间距只剩
                             * 29px 给文字，「力度」「CC 11」刚好放得下；再加一个 10px 的锁
                             * 就会把名字截成「力...」。只读这件事由 tooltip（含原因）与
                             * 菜单里的禁用项表达 —— 它们说的是同一件事，而且不占宽度。
                             */
                            trailing={<ChevronDownIcon width={8} height={8} aria-hidden />}
                            className="h-[18px] w-full justify-start gap-0.5 px-1"
                            onClick={() => setOpen((value) => !value)}
                        />
                    </span>
                </div>
            </div>
            <LaneGrip
                spec={spec}
                onLive={onLiveHeight}
                onCommit={commitHeight}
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
