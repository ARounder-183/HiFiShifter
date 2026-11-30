/**
 * MIDI 音符编辑器工具条：**一行 32px**，与参数编辑器逐像素同构。
 *
 * # 为什么是 32px 而不是 26px
 *
 * 参数编辑器的工具条是 \`h-qt-bar-main\`（32px）+ \`bg-qt-base\` + 24×24 的
 * \`AppIconButton\` + 14px 的 Radix 图标。旧实现用的是 26px 的 \`--qt-bar-compact\`、
 * \`--qt-window\` 底色、20px 的 \`PanelToolbarButton\` 与 12px 的手绘填充图标 ——
 * 两个面板并排时差 6px，按钮的盒模型与图标语言也完全是另一套。
 * 这一版把外壳抽成 \`EDITOR_TOOLBAR_CLASS\`（与 \`ParamToolbar\` 同一个字符串），
 * 按钮与图标全部回到项目原语上。
 *
 * # 槽位（从左到右）
 *
 * \`\`\`text
 * [|◀] [▶/⏸] [■] │ [✥] [✎] [⌫] │ [1/16 ▾] [▤]      8 音符 · 已选 3 │ [🔊] [▥]
 * \`\`\`
 *
 * - 左簇：传输（3）→ 分隔线 → 工具（3）→ 分隔线 → 网格 → 控制器行；
 * - 右簇（\`ml-auto\`）：读数 → 状态片（角色/只读/保存/错误）→ 试听 → 试听通道。
 *
 * # 没有「⋯」
 *
 * 本项目的常规是"高频上按钮、低频进右键菜单与全局菜单栏、动作有快捷键"。
 * 一个把六组命令塞进兜底菜单的「⋯」既不是前两者也不是后者；它此前出现，只是因为
 * 网格下拉的默认 \`fullWidth\` 抢满了整行，让 1904px 的宽屏被量成窄屏
 * （见 §1.1）。修掉那个 bug 之后，480px 的面板仍放得下全部主控件，
 * 因此这一级让位被彻底删除（\`MIDI_TOOLBAR_MAX_TIER = 1\`，只留读数让位）。
 *
 * # 分隔线为什么在槽位**内部**
 *
 * 挂在槽位外面的分隔线在槽位让位后会留在行首，成为一条孤零零的竖线。
 */

import React from "react";
import { Box, Flex } from "@radix-ui/themes";
import {
    CursorArrowIcon,
    EraserIcon,
    MixerVerticalIcon,
    PauseIcon,
    Pencil1Icon,
    PlayIcon,
    SliderIcon,
    SpeakerLoudIcon,
    SpeakerOffIcon,
    StopIcon,
    TrackPreviousIcon,
} from "@radix-ui/react-icons";

import { AppIconButton, AppSelect, AppStatusChip, SlotText } from "../../../ui";
import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { AppToolbarSeparator } from "../../../ui/Toolbar";
import { useDevicePixelRatio } from "../../../hooks/useDevicePixelRatio";
import { wholeDevicePxLength } from "../../../utils/devicePixelLine";
import { EDITOR_TOOLBAR_CLASS } from "../shared/editorToolbar";
import { TransportIconButton } from "../transport/TransportIconButton";
import { ToolbarSlot } from "../pianoRoll/panel/toolbarParts";
import { useToolbarOverflowTier } from "../pianoRoll/useToolbarOverflowTier";
import { MIDI_GRID_CHOICES } from "./midiMenuModel";
import { MIDI_TOOLBAR_MAX_TIER, MIDI_TOOLBAR_SLOTS } from "./midiToolbarSlots";
import { buildMidiLaneMenu } from "./midiLaneMenu";
import { dispatchTransportAction } from "./midiTransport";
import type { MidiEditorTool } from "./midiEditorState";
import type { MidiEditorModel } from "./useMidiEditorModel";

/** 工具定义（顺序即槽位顺序）。图标一律不带 width/height：由 AppIconButton 注入。 */
const TOOLS: ReadonlyArray<{
    readonly id: MidiEditorTool;
    readonly icon: React.ReactNode;
    readonly labelKey: "midi_tool_select" | "midi_tool_draw" | "midi_tool_erase";
    readonly command: "toolSelect" | "toolDraw" | "toolErase";
    /** 只读形态下是否禁用（选择/试听是读操作，绘制/擦除是写操作）。 */
    readonly writeOnly: boolean;
}> = [
    {
        id: "select",
        icon: <CursorArrowIcon />,
        labelKey: "midi_tool_select",
        command: "toolSelect",
        writeOnly: false,
    },
    {
        id: "draw",
        icon: <Pencil1Icon />,
        labelKey: "midi_tool_draw",
        command: "toolDraw",
        writeOnly: true,
    },
    {
        id: "erase",
        icon: <EraserIcon />,
        labelKey: "midi_tool_erase",
        command: "toolErase",
        writeOnly: true,
    },
];

export function MidiEditorToolbar({ model }: { model: MidiEditorModel }) {
    const rowRef = React.useRef<HTMLDivElement | null>(null);
    const tier = useToolbarOverflowTier(rowRef, MIDI_TOOLBAR_MAX_TIER);
    const { t, tVars } = model;
    const dpr = useDevicePixelRatio();

    const laneAnchorRef = React.useRef<HTMLButtonElement | null>(null);
    const laneMenuRef = React.useRef<HTMLDivElement | null>(null);
    const [laneOpen, setLaneOpen] = React.useState(false);

    const channelAnchorRef = React.useRef<HTMLButtonElement | null>(null);
    const channelMenuRef = React.useRef<HTMLDivElement | null>(null);
    const [channelOpen, setChannelOpen] = React.useState(false);

    const preview = model.preview;
    const mask = preview?.channels ?? 0xffff;

    const channelItems: AppMenuItemSpec[] = [
        {
            key: "all",
            label: t("midi_channel_all"),
            onSelect: () => model.patchPreview({ channels: 0xffff }),
        },
        {
            key: "none",
            label: t("midi_channel_none"),
            onSelect: () => model.patchPreview({ channels: 0 }),
        },
        ...Array.from({ length: 16 }, (_, channel) => {
            const bit = 1 << channel;
            return {
                key: "ch-" + String(channel),
                label: String(channel + 1),
                checked: (mask & bit) !== 0,
                keepOpen: true,
                separatorBefore: channel === 0,
                /*
                 * 用**函数式 patch**，不要用渲染闭包里的 \`mask\`。
                 *
                 * 【为什么】每次切换都要发一次 IPC 并回读快照。连点两个通道时，
                 * 第二次点击若按旧 \`mask\` 算补集，就会把第一次的结果抹掉 ——
                 * 用户看到的是"点了没反应"。函数式 patch 读到的是草稿/快照里的
                 * 最新值（见 \`previewDraft\`）。
                 */
                onSelect: () =>
                    model.patchPreview((current) => ({
                        channels: (current.channels ^ bit) & 0xffff,
                    })),
            } satisfies AppMenuItemSpec;
        }),
    ];

    const readout =
        model.selectedCount > 0
            ? tVars("midi_selection_summary", {
                  selected: model.selectedCount,
                  total: model.noteCount,
              })
            : tVars("midi_note_count", { n: model.noteCount });

    const laneTooltip =
        t("midi_lane_menu") +
        "：" +
        (model.lane === "velocity"
            ? t("midi_velocity_lane")
            : model.lane === "expression"
              ? t("midi_expression_lane")
              : t("midi_lane_none"));

    const laneMenuItems = buildMidiLaneMenu(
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
        <Flex
            align="center"
            justify="between"
            className={EDITOR_TOOLBAR_CLASS}
            ref={rowRef}
            data-toolbar-tier={tier}
            style={
                {
                    // 分隔线的宽度取整数个物理像素：1 CSS px 在 dpr=1.25 下是 1.25
                    // 物理像素，边缘必发虚。与 AppToolbar 用同一个自定义属性。
                    "--hs-toolbar-hairline": wholeDevicePxLength(1, dpr) + "px",
                } as React.CSSProperties
            }
        >
            <Flex align="center" gap="1" style={{ flex: "1 1 auto", minWidth: 0 }}>
                {/*
                 * 传输组：它是"这个面板能发声"的第一眼证据，因此放在最左。
                 *
                 * 【为什么整组 flex 0 0 auto】flex 子项默认可以收缩。按钮一收缩，
                 * 行的 scrollWidth 就永远等于 clientWidth —— 让位判据
                 * （toolbarGauge 的"溢出"）永远看不到"放不下"，于是窄面板上按钮被
                 * 压扁、互相重叠，而层级表一次都不会动。参数编辑器的每个工具组都
                 * 是 shrink-0，这里照抄同一条契约。
                 */}
                <Flex align="center" gap="1" style={{ flex: "0 0 auto" }}>
                    <TransportIconButton
                        fill="ghost"
                        icon={<TrackPreviousIcon />}
                        tooltip={t("midi_transport_locate")}
                        tabIndex={-1}
                        onClick={() => model.locateClipStart()}
                    />
                    <TransportIconButton
                        tone="accent"
                        fill="solid"
                        icon={model.isPlaying ? <PauseIcon /> : <PlayIcon />}
                        tooltip={t("midi_transport_play")}
                        tabIndex={-1}
                        onClick={() => dispatchTransportAction("playback.toggle")}
                    />
                    <TransportIconButton
                        fill="soft"
                        icon={<StopIcon />}
                        tooltip={t("midi_transport_stop")}
                        tabIndex={-1}
                        onClick={() => dispatchTransportAction("playback.stop")}
                    />
                </Flex>

                <AppToolbarSeparator height={18} />

                <Flex align="center" gap="1" style={{ flex: "0 0 auto" }}>
                    {TOOLS.map((tool) => (
                        <AppIconButton
                            key={tool.id}
                            icon={tool.icon}
                            tooltip={t(tool.labelKey)}
                            active={model.tool === tool.id}
                            emphasis="accent"
                            disabled={tool.writeOnly && !model.canWrite}
                            tabIndex={-1}
                            data-hs-tool={tool.id}
                            onClick={() => model.runCommand(tool.command)}
                        />
                    ))}
                </Flex>

                <AppToolbarSeparator height={18} />

                <Box style={{ flex: "0 0 auto" }} data-toolbar-control="midiGrid">
                    <AppSelect
                        value={model.grid}
                        onValueChange={(value) => model.runCommand("setGrid", value)}
                        options={MIDI_GRID_CHOICES.map((value) => ({ value, label: value }))}
                        ariaLabel={t("midi_toolbar_grid")}
                        // 【必须显式关掉】默认 fullWidth = true（触发器 w-full）会让它
                        // 抢满整行，把右簇压扁、把槽位挤出可视区（见模块头）。
                        fullWidth={false}
                        density="compact"
                        minWidth={64}
                    />
                </Box>

                <AppIconButton
                    ref={laneAnchorRef}
                    className="shrink-0"
                    icon={<SliderIcon />}
                    tooltip={laneTooltip}
                    active={model.lane !== "none"}
                    emphasis="accent"
                    menuCaret
                    tabIndex={-1}
                    data-toolbar-control="midiLane"
                    onClick={() => setLaneOpen((value) => !value)}
                />
            </Flex>

            <Flex align="center" gap="1" style={{ flex: "0 0 auto" }}>
                <ToolbarSlot tier={tier} hideAt={MIDI_TOOLBAR_SLOTS.readout.hideAt ?? undefined}>
                    <SlotText text={readout} className="text-qt-text-muted" />
                </ToolbarSlot>
                {model.snapshot?.role === "pitch_reference" ? (
                    <AppStatusChip tone="neutral" tooltip={t("midi_role_pitch_reference_hint")}>
                        {t("midi_role_pitch_reference")}
                    </AppStatusChip>
                ) : null}
                {!model.canWrite ? (
                    <AppStatusChip tone="warning" tooltip={t("midi_readonly_host_hint")}>
                        {t("midi_readonly_host")}
                    </AppStatusChip>
                ) : null}
                {model.busy ? (
                    <AppStatusChip tone="accent">{t("midi_saving")}</AppStatusChip>
                ) : null}
                {model.error || model.notice ? (
                    <AppStatusChip
                        tone={model.error ? "danger" : "neutral"}
                        className="max-w-[180px] truncate"
                        tooltip={model.error || model.notice}
                    >
                        {model.error || model.notice}
                    </AppStatusChip>
                ) : null}
                <AppIconButton
                    className="shrink-0"
                    icon={preview?.enabled === false ? <SpeakerOffIcon /> : <SpeakerLoudIcon />}
                    tooltip={
                        preview?.enabled === false ? t("midi_preview_off") : t("midi_preview_on")
                    }
                    active={preview?.enabled !== false}
                    emphasis="accent"
                    menuCaret
                    tabIndex={-1}
                    data-toolbar-control="midiPreview"
                    onClick={() => model.patchPreview((current) => ({ enabled: !current.enabled }))}
                    onContextMenu={(event) => {
                        event.preventDefault();
                        model.runCommand("previewSettings");
                    }}
                />
                <AppIconButton
                    ref={channelAnchorRef}
                    className="shrink-0"
                    icon={<MixerVerticalIcon />}
                    tooltip={t("midi_channel_filter")}
                    active={mask !== 0xffff}
                    emphasis="accent"
                    tabIndex={-1}
                    data-toolbar-control="midiChannelFilter"
                    onClick={() => setChannelOpen((value) => !value)}
                />
            </Flex>

            <AppAnchoredMenu
                open={laneOpen}
                anchorRef={laneAnchorRef}
                menuRef={laneMenuRef}
                items={laneMenuItems}
                onClose={() => setLaneOpen(false)}
                ariaLabel={t("midi_lane_menu")}
            />
            <AppAnchoredMenu
                open={channelOpen}
                anchorRef={channelAnchorRef}
                menuRef={channelMenuRef}
                items={channelItems}
                onClose={() => setChannelOpen(false)}
                ariaLabel={t("midi_channel_filter")}
            />
        </Flex>
    );
}
