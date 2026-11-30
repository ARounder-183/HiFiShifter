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

import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import type { MidiEditorModel } from "./useMidiEditorModel";
import { MidiVelocityLane } from "./MidiVelocityLane";
import { MidiExpressionLane } from "./MidiExpressionLane";

/** lane 高度（CSS px）。 */
export const MIDI_LANE_HEIGHT_PX = 72;

/** 表情源的可选项（常见控制器 + 弯音）。 */
const CONTROLLER_CHOICES = [1, 7, 11, 64];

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

    const label =
        model.lane === "velocity"
            ? "VEL"
            : model.expressionKind === "pitch_bend"
              ? "PB"
              : "CC" + String(model.expressionController);

    const items: AppMenuItemSpec[] = [
        {
            key: "pitch_bend",
            label: t("midi_expression_pitch_bend"),
            radio: true,
            checked: model.expressionKind === "pitch_bend",
            onSelect: () => {
                model.setExpressionKind("pitch_bend");
                model.setLane("expression");
            },
        },
        {
            key: "cc-header",
            label: t("midi_expression_cc"),
            heading: true,
        },
        ...CONTROLLER_CHOICES.map((controller) => ({
            key: "cc-" + String(controller),
            label: "CC " + String(controller),
            radio: true,
            checked: model.expressionKind === "cc" && model.expressionController === controller,
            onSelect: () => {
                model.setExpressionKind("cc");
                model.setExpressionController(controller);
                model.setLane("expression");
            },
        })),
        {
            key: "channel",
            label: t("midi_expression_channel"),
            separatorBefore: true,
            items: [
                {
                    key: "channel-all",
                    label: t("midi_expression_channel_all"),
                    radio: true,
                    checked: model.expressionChannel == null,
                    onSelect: () => model.setExpressionChannel(null),
                },
                ...Array.from({ length: 16 }, (_, channel) => ({
                    key: "channel-" + String(channel),
                    label: String(channel + 1),
                    radio: true,
                    checked: model.expressionChannel === channel,
                    onSelect: () => model.setExpressionChannel(channel),
                })),
            ],
        },
    ];

    return (
        <>
            <button
                ref={anchorRef}
                type="button"
                data-tooltip={t("midi_expression_lane")}
                aria-label={t("midi_expression_lane")}
                aria-haspopup="menu"
                aria-expanded={open}
                className="h-full w-full text-qt-micro font-medium tracking-wide text-qt-text-muted hover:bg-qt-hover hover:text-qt-text"
                onClick={() => setOpen((value) => !value)}
            >
                {label}
            </button>
            <AppAnchoredMenu
                open={open}
                anchorRef={anchorRef}
                menuRef={menuRef}
                items={items}
                onClose={() => setOpen(false)}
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
                    notes={model.notes}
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
