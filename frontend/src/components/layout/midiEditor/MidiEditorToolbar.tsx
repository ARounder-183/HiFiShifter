/**
 * 工具条：**一行 26px**，9 个槽位，放不下时按层级表让位，永不换行。
 *
 * # 为什么命令不在这里
 *
 * 项目的惯例是"高频 + 有状态"上工具条、"命令"进菜单、"动作"有快捷键。
 * 旧实现把 18 个命令（复制/剪切/粘贴/重复/删除/分割/合并/量化/移调/连奏/撤销/重做…）
 * 全做成常驻按钮，于是窄面板会折成 3 行、吃掉近一半高度，而按钮又都没有快捷键提示。
 * 现在工具条只留**工具**（选择/绘制/擦除）与**视图开关**（跟随/lane/通道），
 * 命令全部进右键菜单与「⋯」，撤销/重做回到全局菜单栏。
 */

import React from "react";

import { AppSelect, AppStatusChip, SlotText } from "../../../ui";
import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { AppToolbar, AppToolbarSeparator } from "../../../ui/Toolbar";
import { PanelToolbarButton } from "../shared/PanelToolbar";
import { ToolbarSlot } from "../pianoRoll/panel/toolbarParts";
import { useToolbarOverflowTier } from "../pianoRoll/useToolbarOverflowTier";
import { MIDI_GRID_CHOICES, type MidiEditCommand } from "./midiMenuModel";
import { MIDI_TOOLBAR_MAX_TIER, MIDI_TOOLBAR_SLOTS } from "./midiToolbarSlots";
import type { MidiEditorModel } from "./useMidiEditorModel";
import { toMenuSpecs } from "./midiMenuSpecs";

/** 选择工具图标：箭头。 */
const SelectIcon = () => (
    <svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden>
        <path d="M2 1.5L10 6.2L6.2 6.9L4.6 10.5L2 1.5Z" fill="currentColor" />
    </svg>
);

/** 绘制工具图标：铅笔。 */
const DrawIcon = () => (
    <svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden>
        <path d="M8.6 1.4L10.6 3.4L4.2 9.8L1.4 10.6L2.2 7.8L8.6 1.4Z" fill="currentColor" />
    </svg>
);

/** 擦除工具图标：橡皮。 */
const EraseIcon = () => (
    <svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden>
        <path d="M6.4 1.6L10.4 5.6L6.8 9.2H3.2L1.6 7.6L6.4 1.6Z" fill="currentColor" />
        <path d="M3.2 9.2H10.6" stroke="currentColor" strokeWidth="1.1" strokeLinecap="round" />
    </svg>
);

/** 跟随播放头图标：播放头 + 右箭头。 */
const FollowIcon = () => (
    <svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden>
        <path d="M4 1.5V10.5" stroke="currentColor" strokeWidth="1.2" strokeLinecap="round" />
        <path
            d="M6.6 6H11M9 4L11 6L9 8"
            stroke="currentColor"
            strokeWidth="1.2"
            strokeLinecap="round"
            strokeLinejoin="round"
        />
    </svg>
);

/** 通道图标：推子。 */
const ChannelIcon = () => (
    <svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden>
        <path
            d="M3 1.5V10.5M6 1.5V10.5M9 1.5V10.5"
            stroke="currentColor"
            strokeWidth="1.2"
            strokeLinecap="round"
        />
        <circle cx="3" cy="4" r="1.4" fill="currentColor" />
        <circle cx="6" cy="7.5" r="1.4" fill="currentColor" />
        <circle cx="9" cy="3.5" r="1.4" fill="currentColor" />
    </svg>
);

/** 「⋯」图标。 */
const MoreIcon = () => (
    <svg width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden>
        <circle cx="2.5" cy="6" r="1.1" fill="currentColor" />
        <circle cx="6" cy="6" r="1.1" fill="currentColor" />
        <circle cx="9.5" cy="6" r="1.1" fill="currentColor" />
    </svg>
);

/** 工具定义（顺序即槽位顺序）。 */
const TOOLS: Array<{
    id: "select" | "draw" | "erase";
    icon: React.ReactNode;
    labelKey: "midi_tool_select" | "midi_tool_draw" | "midi_tool_erase";
    command: MidiEditCommand;
}> = [
    { id: "select", icon: <SelectIcon />, labelKey: "midi_tool_select", command: "toolSelect" },
    { id: "draw", icon: <DrawIcon />, labelKey: "midi_tool_draw", command: "toolDraw" },
    { id: "erase", icon: <EraseIcon />, labelKey: "midi_tool_erase", command: "toolErase" },
];

export function MidiEditorToolbar({ model }: { model: MidiEditorModel }) {
    const rowRef = React.useRef<HTMLDivElement | null>(null);
    const tier = useToolbarOverflowTier(rowRef, MIDI_TOOLBAR_MAX_TIER);
    const { t, tVars } = model;

    const channelAnchorRef = React.useRef<HTMLButtonElement | null>(null);
    const channelMenuRef = React.useRef<HTMLDivElement | null>(null);
    const [channelOpen, setChannelOpen] = React.useState(false);

    const overflowAnchorRef = React.useRef<HTMLButtonElement | null>(null);
    const overflowMenuRef = React.useRef<HTMLDivElement | null>(null);
    const [overflowOpen, setOverflowOpen] = React.useState(false);

    const preview = model.snapshot?.data.preview ?? null;
    const mask = preview?.channels ?? 0xffff;

    const setMask = React.useCallback(
        (next: number) => {
            if (!preview) return;
            void model.applyPreview({ ...preview, channels: next });
        },
        [model, preview],
    );

    const channelItems: AppMenuItemSpec[] = [
        {
            key: "all",
            label: t("midi_channel_all"),
            onSelect: () => setMask(0xffff),
        },
        {
            key: "none",
            label: t("midi_deselect_all"),
            onSelect: () => setMask(0),
        },
        ...Array.from({ length: 16 }, (_, channel) => {
            const bit = 1 << channel;
            return {
                key: "ch-" + String(channel),
                label: String(channel + 1),
                checked: (mask & bit) !== 0,
                keepOpen: true,
                separatorBefore: channel === 0,
                onSelect: () => setMask(mask ^ bit),
            } satisfies AppMenuItemSpec;
        }),
    ];

    const readout =
        model.selectedCount > 0
            ? tVars("midi_selected_count", { n: model.selectedCount })
            : tVars("midi_note_count", { n: model.noteCount });

    return (
        <AppToolbar
            height="compact"
            leading={
                <div ref={rowRef} className="flex min-w-0 flex-1 items-center gap-1">
                    <ToolbarSlot tier={tier} hideAt={MIDI_TOOLBAR_SLOTS.grid.hideAt ?? undefined}>
                        {/* 【fullWidth 必须显式关掉】ui/Select 的默认值是 fullWidth = true
                            （触发器 class 是 w-full）。在工具条的 flex 行里，这会让
                            select 去抢满整行宽度（实测 1904px），把右簇压扁、把网格
                            槽位挤出可视区 —— 宽屏因此被当成窄屏处理，一路让位到第 5 级。 */}
                        <AppSelect
                            value={model.grid}
                            onValueChange={(value) => model.runCommand("setGrid", value)}
                            options={MIDI_GRID_CHOICES.map((value) => ({
                                value,
                                label: value,
                            }))}
                            ariaLabel={t("midi_toolbar_grid")}
                            fullWidth={false}
                            minWidth={76}
                        />
                    </ToolbarSlot>
                    <ToolbarSlot tier={tier}>
                        {/* 分隔线必须住在槽位**内部**：挂在槽位外面时，网格槽位一旦让位，
                            它就成了行首一条孤零零的竖线（截图 x≈30 的那条）。 */}
                        <AppToolbarSeparator />
                        {TOOLS.map((tool) => (
                            <PanelToolbarButton
                                key={tool.id}
                                icon={tool.icon}
                                tooltip={t(tool.labelKey)}
                                active={model.tool === tool.id}
                                onClick={() => model.runCommand(tool.command)}
                            />
                        ))}
                    </ToolbarSlot>

                    <div className="ml-auto flex items-center gap-1">
                        <ToolbarSlot
                            tier={tier}
                            hideAt={MIDI_TOOLBAR_SLOTS.readout.hideAt ?? undefined}
                        >
                            <SlotText text={readout} className="text-qt-text-muted" />
                        </ToolbarSlot>
                        {model.busy ? (
                            <AppStatusChip tone="accent">{t("midi_saving")}</AppStatusChip>
                        ) : null}
                        {!model.canWrite ? (
                            <AppStatusChip tone="warning" tooltip={t("midi_readonly_host_hint")}>
                                {t("midi_readonly_host")}
                            </AppStatusChip>
                        ) : null}
                        <ToolbarSlot tier={tier}>
                            <PanelToolbarButton
                                icon={<FollowIcon />}
                                tooltip={t("midi_follow_playhead")}
                                active={model.followPlayhead}
                                onClick={() => model.runCommand("toggleFollow")}
                            />
                        </ToolbarSlot>
                        <ToolbarSlot
                            tier={tier}
                            hideAt={MIDI_TOOLBAR_SLOTS.lane.hideAt ?? undefined}
                        >
                            <AppSelect
                                value={model.lane}
                                onValueChange={(value) => model.runCommand("setLane", value)}
                                options={[
                                    { value: "none", label: t("midi_lane_none") },
                                    { value: "velocity", label: t("midi_velocity_lane") },
                                    { value: "expression", label: t("midi_expression_lane") },
                                ]}
                                ariaLabel={t("midi_expression_lane")}
                                fullWidth={false}
                                minWidth={84}
                            />
                        </ToolbarSlot>
                        <ToolbarSlot
                            tier={tier}
                            hideAt={MIDI_TOOLBAR_SLOTS.channel.hideAt ?? undefined}
                        >
                            <PanelToolbarButton
                                icon={<ChannelIcon />}
                                tooltip={t("midi_channel_filter")}
                                buttonRef={channelAnchorRef}
                                active={mask !== 0xffff}
                                onClick={() => setChannelOpen((value) => !value)}
                            />
                        </ToolbarSlot>
                        <ToolbarSlot
                            tier={tier}
                            showAt={MIDI_TOOLBAR_SLOTS.overflow.showAt ?? undefined}
                        >
                            <PanelToolbarButton
                                icon={<MoreIcon />}
                                tooltip={t("midi_more")}
                                buttonRef={overflowAnchorRef}
                                active={overflowOpen}
                                onClick={() => setOverflowOpen((value) => !value)}
                            />
                        </ToolbarSlot>
                    </div>

                    <AppAnchoredMenu
                        open={channelOpen}
                        anchorRef={channelAnchorRef}
                        menuRef={channelMenuRef}
                        items={channelItems}
                        onClose={() => setChannelOpen(false)}
                        ariaLabel={t("midi_channel_filter")}
                    />
                    <AppAnchoredMenu
                        open={overflowOpen}
                        anchorRef={overflowAnchorRef}
                        menuRef={overflowMenuRef}
                        items={toMenuSpecs(model.overflowEntries, (command, payload) => {
                            model.runCommand(command, payload);
                        })}
                        onClose={() => setOverflowOpen(false)}
                        ariaLabel={t("midi_more")}
                    />
                </div>
            }
        />
    );
}
