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

/** lane 高度（CSS px）。 */
export const MIDI_LANE_HEIGHT_PX = 72;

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
            <span
                style={{ display: "contents" }}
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
                    icon={readonly ? <LockClosedIcon width={10} height={10} aria-hidden /> : null}
                    trailing={<ChevronDownIcon width={10} height={10} aria-hidden />}
                    className="h-full w-full px-1 text-qt-micro"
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
        </>
    );
}

/** lane 绘图区（右侧）。 */
export function MidiEditorLane({ model }: { model: MidiEditorModel }) {
    return (
        <div className="relative h-full w-full overflow-hidden">
            {model.lane === "velocity" ? (
                <MidiVelocityLane
                    readNotes={model.readDisplayNotes}
                    readSelected={model.readSelected}
                    colors={model.colors}
                    readViewport={model.readViewport}
                    subscribePaint={model.subscribePaint}
                    onPointerDown={model.onVelocityPointerDown}
                    onPointerMove={model.onVelocityPointerMove}
                    onPointerLeave={model.onVelocityPointerLeave}
                />
            ) : (
                <MidiExpressionLane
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
                />
            )}
        </div>
    );
}
