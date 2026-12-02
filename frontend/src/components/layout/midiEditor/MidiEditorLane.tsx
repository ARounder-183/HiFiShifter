/**
 * lane 容器：左侧 56px 标签列 + 右侧绘图区。
 *
 * # 为什么标签列在**左列**（与琴键同宽）
 *
 * 三条横线（标尺底边、卷帘底边、lane 顶边）要在左列上也连续，否则会出现
 * "左列断了一截"的视觉裂缝。因此 lane 的标签块与琴键列同宽同色，由
 * `MidiEditorArea` 放在左列末尾；这里只画右侧的绘图区。
 *
 * # 为什么一次只有一条 lane
 *
 * 三条 lane 叠起来正是"吃掉半个面板"的来源之一。DAW 里也是单 lane 切换。
 *
 * # 显隐与类型是两件事
 *
 * 展开/收起由工具条按钮的左键负责（`MidiEditorSettings.laneVisible`），标签只管
 * "当前是哪一条"与"换成哪一条"。因此标签里**没有**「隐藏」项 —— 那是按钮的事。
 */

import React from "react";
import { ChevronDownIcon, LockClosedIcon } from "@radix-ui/react-icons";

import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { PanelToolbarTextButton } from "../shared/PanelToolbar";
import { midiLaneLabel } from "../../../features/midiEditor/labels";
import { buildMidiLaneMenu } from "./midiLaneMenu";
import type { MidiEditorModel } from "./useMidiEditorModel";
import { MidiVelocityLane } from "./MidiVelocityLane";
import { MidiExpressionLane } from "./MidiExpressionLane";
import { midiChannelPaint } from "../../../features/midiEditor/channelIdentity";

/**
 * lane 左侧值刻度的三个标签（与 lane 里的三条横线一一对应）。
 *
 * 力度：127 / 64 / 0；弯音：满量程两条 + 中线。CC 与力度同一套 0..127。
 */
function laneScaleLabels(model: MidiEditorModel): readonly string[] {
    if (model.lane === "velocity") return ["127", "64", "0"];
    return model.expressionKind === "pitch_bend" ? ["+8191", "0", "-8192"] : ["127", "64", "0"];
}

/**
 * lane 左侧标签（按钮 + 锚定菜单）。
 *
 * 它同时是"当前在看哪条 lane"的指示器与"换源"的入口 —— 占 56px 宽、与琴键列对齐。
 *
 * 【左键与右键都打开同一个菜单】它**本身就是**一个下拉（带 chevron），没有"那件事"
 * 可做；与同一排的其它控件不冲突 —— 那些是图标按钮，这个是下拉标签。
 */
export function MidiLaneLabel({ model }: { model: MidiEditorModel }) {
    const anchorRef = React.useRef<HTMLButtonElement | null>(null);
    const menuRef = React.useRef<HTMLDivElement | null>(null);
    const [open, setOpen] = React.useState(false);
    const { t } = model;

    /*
     * 标签用**本地化名称**，不用 VEL / PB 这类英文缩写。
     *
     * 56px 足够放下"力度""弯音""CC 11"；缩写只在英文界面里省 3px，却让中文用户
     * 必须去猜。锁图标只在**往返能力位为 partial** 时出现 —— 那是"这条 take 里的
     * 控制器事件写回去会丢"的唯一提示（菜单与 tooltip 各有一次说明，但用户第一眼
     * 看的是这里）。
     */
    /*
     * 只读不再等于「控制器行」：控制器行在阶段 4 变成可写，只读只由**往返能力位**决定。
     * 因此这里读模型算好的 `laneReadonly`（含原因文案），而不是自己判断 lane 类型。
     */
    const readonly = model.laneReadonly;
    const label = midiLaneLabel(t, {
        lane: model.lane,
        expressionKind: model.expressionKind,
        expressionController: model.expressionController,
    });
    const tooltip = readonly
        ? (model.laneReadonlyReason ?? t("midi_expression_readonly"))
        : t("midi_lane_menu");

    // 与工具条上的控制器行按钮共用**同一份**菜单数据（见 midiLaneMenu）。
    const items: AppMenuItemSpec[] = buildMidiLaneMenu(
        {
            lane: model.lane,
            expressionKind: model.expressionKind,
            expressionController: model.expressionController,
            expressionChannel: model.expressionChannel,
            expressionRoundTrip: model.expressionRoundTrip,
            t,
            tVars: model.tVars,
        },
        {
            setLane: model.setLane,
            setExpressionKind: model.setExpressionKind,
            setExpressionController: model.setExpressionController,
            setExpressionChannel: model.setExpressionChannel,
        },
    );

    return (
        <>
            {/*
             * lane 标签走**项目文字按钮原语**（`PanelToolbarTextButton`）。
             *
             * 旧实现是裸 `<button>` + 自制字号/字距/hover：它既不吃主题的按钮度量，
             * 也不吃禁用/焦点/密度规则 —— 并排时一眼就能看出"这块不是按钮"。
             */}
            {/* 右键菜单的锚点外壳：项目约定 `data-hs-context-menu`（无值）标记
                "这枚控件有右键菜单"，与工具条上的三个按钮同一条。 */}
            <div className="flex h-full w-full flex-col">
                <span
                    style={{ display: "contents" }}
                    data-hs-context-menu
                    onContextMenu={(event) => {
                        event.preventDefault();
                        setOpen(true);
                    }}
                >
                    {/*
                     * 【为什么是 20px 的小 chip，而不是撑满整列的按钮】DAW 的 lane 标签
                     * 是左上角一枚小标签，下面留给值刻度。撑满整列（旧实现 `h-full`）
                     * 会让 56×96 的区域看起来像一个巨型按钮，而且没有地方放刻度。
                     */}
                    <PanelToolbarTextButton
                        buttonRef={anchorRef}
                        label={label}
                        tooltip={tooltip}
                        active={open}
                        icon={
                            readonly ? (
                                <LockClosedIcon width={10} height={10} aria-hidden />
                            ) : model.lane === "expression" ? (
                                /*
                                 * 通道色点只属于控制器行：力度柱按"经过的柱"聚合，
                                 * 没有单一通道可指。在力度行显示色点会让用户以为
                                 * 它只改某一个通道。
                                 */
                                <span
                                    aria-hidden
                                    data-hs-midi-lane-channel
                                    className="size-1.5 shrink-0 rounded-[2px]"
                                    style={{
                                        background: midiChannelPaint(
                                            model.expressionEditChannel,
                                            model.isDark ? "dark" : "light",
                                        ).chip,
                                    }}
                                />
                            ) : undefined
                        }
                        trailing={<ChevronDownIcon width={10} height={10} aria-hidden />}
                        className="h-5 w-full px-1 text-qt-micro"
                        onClick={() => setOpen((value) => !value)}
                    />
                </span>
                {/* 值刻度：与 lane 里的横线一一对应，右对齐贴边。 */}
                <div
                    aria-hidden
                    data-hs-midi-lane-scale
                    className="flex flex-1 flex-col justify-between pr-1 text-right text-qt-micro text-qt-text-muted tabular-nums"
                >
                    {laneScaleLabels(model).map((text) => (
                        <span key={text}>{text}</span>
                    ))}
                </div>
            </div>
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

/**
 * lane 绘图区（右侧）。
 *
 * 【它与卷帘共享什么】时间轴（同一份 `ticks` 与同一份 `scrollLeftPx`）、播放头
 * （同一条设备像素竖线、同一时刻）、网格密度。控制器行存在的理由就是"把 CC 点对到
 * 小节线"，没有网格与播放头的 lane 只是一张画。
 */
export function MidiEditorLane({
    model,
    playheadLineRef,
}: {
    model: MidiEditorModel;
    /** 播放头竖线（由 `MidiPlayheadDriver` 逐帧写入，见该组件头注）。 */
    playheadLineRef?: React.RefObject<HTMLDivElement | null>;
}) {
    const ticks = model.viewportApi.timelineTicks;
    return (
        <div className="relative h-full w-full overflow-hidden">
            {/* 与卷帘同一条播放头：同一函数算左缘、同一颜色、同一帧更新。 */}
            <div
                ref={playheadLineRef}
                data-hs-midi-lane-playhead
                aria-hidden
                className="pointer-events-none absolute top-0 bottom-0 w-px"
                style={{ background: "var(--qt-playhead)", display: "none" }}
            />
            {model.lane === "velocity" ? (
                <MidiVelocityLane
                    ticks={ticks}
                    readNotes={model.readDisplayNotes}
                    readSelected={model.readSelected}
                    colors={model.colors}
                    readViewport={model.readViewport}
                    subscribePaint={model.subscribePaint}
                    onPointerDown={model.onVelocityPointerDown}
                    onPointerMove={model.onVelocityPointerMove}
                    onPointerLeave={model.onVelocityPointerLeave}
                    onContextMenu={model.onVelocityContextMenu}
                />
            ) : (
                <MidiExpressionLane
                    ticks={ticks}
                    readEvents={model.readExpressionEvents}
                    source={
                        model.expressionKind === "pitch_bend"
                            ? { kind: "pitch_bend" }
                            : { kind: "control_change", controller: model.expressionController }
                    }
                    channel={model.expressionChannel}
                    colors={model.colors}
                    readViewport={model.readViewport}
                    subscribePaint={model.subscribePaint}
                    readOnly={model.laneReadonly}
                    onPointerDown={model.onExpressionPointerDown}
                    onPointerMove={model.onExpressionPointerMove}
                    onPointerLeave={model.onExpressionPointerLeave}
                    onDoubleClick={model.onExpressionDoubleClick}
                    onContextMenu={model.onExpressionContextMenu}
                />
            )}
        </div>
    );
}
