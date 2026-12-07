/**
 * 行带的**头部**（名字 + chevron）与**抓手**（顶边那条整宽的带）。
 *
 * # 为什么名字搬到了头部
 *
 * 旧实现在 56px 的标签列里放"名字 + chevron + 色点"。那一列减去内边距、箭头、
 * 间距之后只剩 27px 给文字 —— 恰好够「力度」「CC 11」，多一个 6px 的色点就会把
 * 「力度」截成「力...」。而那一列现在**必须**留给值刻度（值刻度的唯一位置是左列，
 * 见 `laneAxis`）。两个需求抢同一块像素，唯一的结构性解法是让名字离开这一列：
 * 头部横贯整宽，名字能有多长写多长。
 *
 * # 为什么抓手仍然只有一个可拖元素
 *
 * 这里曾经有**两个**看起来能拖的东西：真正起作用的 `DockGutter`，和旁边一条
 * 24×3 的圆角短杠（`pointer-events-none`，纯装饰）。实测短杠的下半截落在命中区
 * 之外 —— 抓住它等于抓空。现在只有一个：6px 的带，上下各 3px 居中在这条行的
 * **顶边**上。视觉的那条线在哪，命中区就在哪。
 *
 * # 为什么抓手不会抢走最上面那根柱子
 *
 * 抓手曾经盖在**绘图区**顶边（`top: 0`），用户想点力度 127 的柱子，点到的是
 * "拖高"。现在它居中在**行带**顶边上，而绘图区从头部之下才开始 —— 两者之间永远
 * 隔着一条头部（`MIDI_LANE_HEADER_PX`），重叠在结构上不可能。
 */
import React from "react";
import { ChevronDownIcon } from "@radix-ui/react-icons";

import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { PanelToolbarTextButton } from "../shared/PanelToolbar";
import { midiLaneLabel } from "../../../features/midiEditor/labels";
import {
    MIDI_LANE_HEADER_PX,
    MIDI_LANE_HEIGHT,
    type MidiLaneSpec,
} from "../../../features/midiEditor/lanes";
import { buildMidiLaneStackMenu } from "./midiLaneMenu";
import type { MidiLanesModel } from "./midiModelFacades";
import { MIDI_LANE_GRIP_PX } from "./midiLaneChrome";
import { DockGutter } from "../../dock/DockGutter";

/**
 * 拖高手柄：居中在这一行**顶边**上的 6px 带（上下各 3px）。
 *
 * 【为什么它比行带高出去】分隔线是两行共有的：用户抓的是那条线，不是"上面那行的
 * 最下面 3px"。把命中区只放在一侧，就会出现"从上往下抓能拖、从下往上抓不能"。
 *
 * 【为什么它的包含块必须是行带】`left-0 right-0` 的宽度来自包含块。挂在一个
 * 56px 的窄列里，它就是"左上角一个很短的抓手"（用户报的原始现象）。
 */
export function LaneGrip({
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
                 * （见 `MidiLaneRow.commitHeight`），拖动本身永远不该被拒绝。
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
 * 一条行带的头部：名字 + chevron，横贯整宽。
 *
 * 左键与右键都打开**这一行**的菜单：它本身就是下拉（带 chevron），没有"那件事"可做。
 */
export function MidiLaneHeader({
    lanes,
    spec,
}: {
    readonly lanes: MidiLanesModel;
    readonly spec: MidiLaneSpec;
}) {
    const anchorRef = React.useRef<HTMLButtonElement | null>(null);
    const menuRef = React.useRef<HTMLDivElement | null>(null);
    const [open, setOpen] = React.useState(false);
    const { t, tVars } = lanes;

    const readonly = lanes.laneReadonlyFor(spec);
    const label = midiLaneLabel(t, tVars, spec.source, spec.channel);
    /*
     * 【tooltip 只写"这是什么"与"为什么不能改"】它曾经是「行菜单」—— 一个把"左边
     * 那个按钮叫什么"再说一遍的空话（可见的 chevron 已经在说"这里能展开"）。
     *
     * 手势语法**不写在这里**（G-NO-PROSE-TOOLTIP）：一句 20 字的手势说明是一条
     * 说明书，而用户读它的时机恰好是他已经在操作的时候。空行里的那行提示（见
     * `MidiExpressionLane` 的 emptyHint）在他真正需要的时候才出现，且不占 chrome。
     */
    const tooltip = readonly
        ? (lanes.laneReadonlyReasonFor(spec) ?? t("midi_expression_readonly"))
        : undefined;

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
        },
    );

    return (
        <div
            data-hs-midi-lane-head={spec.id}
            className="flex shrink-0 items-center bg-qt-window pl-1"
            style={{ height: MIDI_LANE_HEADER_PX }}
        >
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
                     * 【为什么没有锁图标】只读这件事由 tooltip（含原因）与菜单里的
                     * 禁用项表达 —— 它们说的是同一件事，而且不占宽度。头部虽然已经
                     * 横贯整宽，也没有理由为一条重复的信息付出一枚图标的位置。
                     */
                    trailing={<ChevronDownIcon width={10} height={10} aria-hidden />}
                    className="max-w-full justify-start gap-1 px-1"
                    onClick={() => setOpen((value) => !value)}
                />
            </span>
            <AppAnchoredMenu
                open={open}
                anchorRef={anchorRef}
                menuRef={menuRef}
                items={items}
                onClose={() => setOpen(false)}
                ariaLabel={t("midi_lane_menu")}
            />
        </div>
    );
}
