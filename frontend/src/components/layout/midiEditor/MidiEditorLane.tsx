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
 */

import React from "react";
import { ChevronDownIcon, LockClosedIcon } from "@radix-ui/react-icons";

import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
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
     * 必须去猜。控制器行是**只读**的，因此带一枚 10px 的锁 —— 那是"这里画不了"的
     * 唯一提示（菜单项与手册各有一次说明，但用户第一眼看的是这里）。
     */
    const readonly = model.lane === "expression";
    const label =
        model.lane === "velocity"
            ? t("midi_velocity_lane")
            : model.expressionKind === "pitch_bend"
              ? t("midi_expression_pitch_bend")
              : "CC " + String(model.expressionController);
    const tooltip = readonly ? t("midi_expression_readonly") : t("midi_lane_menu");

    // 与工具条上的控制器行按钮共用**同一份**菜单数据（见 midiLaneMenu）。
    const items: AppMenuItemSpec[] = buildMidiLaneMenu(
        {
            lane: model.lane,
            expressionKind: model.expressionKind,
            expressionController: model.expressionController,
            expressionChannel: model.expressionChannel,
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
            <button
                ref={anchorRef}
                type="button"
                data-tooltip={tooltip}
                aria-label={tooltip}
                aria-haspopup="menu"
                aria-expanded={open}
                data-hs-midi-lane-label
                className="flex h-full w-full items-center justify-center gap-1 text-qt-micro font-medium tracking-wide text-qt-text-muted hover:bg-qt-hover hover:text-qt-text"
                onClick={() => setOpen((value) => !value)}
            >
                <span className="truncate">{label}</span>
                {readonly ? <LockClosedIcon width={10} height={10} aria-hidden /> : null}
                <ChevronDownIcon width={10} height={10} aria-hidden />
            </button>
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
    if (model.lane === "none") return null;
    return (
        <div className="relative h-full w-full overflow-hidden">
            {model.lane === "velocity" ? (
                <MidiVelocityLane
                    readNotes={model.readDisplayNotes}
                    selectedIds={model.selection}
                    colors={model.colors}
                    readViewport={model.readViewport}
                    subscribePaint={model.subscribePaint}
                    onPointerDown={model.onVelocityPointerDown}
                    onPointerMove={model.onVelocityPointerMove}
                />
            ) : (
                <MidiExpressionLane
                    events={model.expressionEvents}
                    source={
                        model.expressionKind === "pitch_bend"
                            ? { kind: "pitch_bend" }
                            : { kind: "control_change", controller: model.expressionController }
                    }
                    channel={model.expressionChannel}
                    colors={model.colors}
                    readViewport={model.readViewport}
                    subscribePaint={model.subscribePaint}
                />
            )}
        </div>
    );
}
