/**
 * MIDI 音符编辑器工具条：**一行 32px**，与参数编辑器逐像素同构。
 *
 * # 十个槽位（从左到右）
 *
 * ```text
 * [|◀][▶][■] │ [源 ▾][Take ▾] │ [网格][吸附][控制器行][试听][通道] │ [设置] │ …状态片…
 * ```
 *
 * # 两级让位
 *
 * 实测最小内容宽 482px（无状态片）/ 510px（一枚状态片），而面板声明的最小宽度是
 * 480px —— 在声明的最小宽度下已经排不下。没有策略时不是「按钮被挤出去」，而是
 * 「源下拉被压到读不出片段名」。因此按**工具条可用宽**分两档让位（见 midiToolbarTier）：
 *
 * | 档 | 可用宽 | 让位动作 |
 * |---|---|---|
 * | 0 | ≥ 640 | 全部显示 |
 * | 1 | 520–639 | 源收起片段名（色点 + 图标 + tooltip）；跟随选择并入源的菜单 |
 * | 2 | < 520 | 槽 5–10 整组进「⋯」 |
 *
 * **任何命令都不只活在「⋯」里**：槽 5–10 的每一项在右键菜单或菜单栏里都有第二入口。
 *
 * # 只有一个状态片
 *
 * 右簇的宽度就是状态片宽度，多一片就多 60–180px，而工具条没有第二行。因此按优先级
 * 只渲染**最高**的那一条，其余折叠进它的 tooltip（「另有 N 条状态」）。
 *
 * # 交互协议（与同一排的 MidiSnapMenu 同一条）
 *
 * **左键 = 立刻做那件事；右键 = 在这枚按钮下方展开它的完整设置。**
 * `menuCaret` 只在「确实有右键菜单」时出现。例外：本身就是选择器的控件（源 / 网格 /
 * Take）左键打开下拉。
 */

import React from "react";
import { Box, Flex } from "@radix-ui/themes";
import {
    GearIcon,
    MixerVerticalIcon,
    PauseIcon,
    PlayIcon,
    PlusIcon,
    SliderIcon,
    SpeakerLoudIcon,
    SpeakerOffIcon,
    StopIcon,
    TrackPreviousIcon,
} from "@radix-ui/react-icons";

import { AppIconButton, AppSelect, AppStatusChip } from "../../../ui";
import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { AppToolbarSeparator } from "../../../ui/Toolbar";
import { useDevicePixelRatio } from "../../../hooks/useDevicePixelRatio";
import { wholeDevicePxLength } from "../../../utils/devicePixelLine";
import { EDITOR_TOOLBAR_CLASS } from "../shared/editorToolbar";
import { TransportIconButton } from "../transport/TransportIconButton";
import { MIDI_GRID_SIZE_CHOICES } from "../../../features/midiEditor/settings";
import { midiLaneLabel } from "../../../features/midiEditor/labels";
import {
    MIDI_CHANNEL_ALL,
    MIDI_CHANNEL_INDICES,
    midiChannelBit,
} from "../../../features/midiEditor/channels";
import {
    midiPitchFlattenLabelKey,
    normalizeMidiPitchReference,
} from "../../../features/midiEditor/pitchReference";
import { buildMidiLaneMenu } from "./midiLaneMenu";
import { midiChannelMenuItems } from "./midiChannelMenu";
import { MidiSnapMenu } from "./MidiSnapMenu";
import { MidiSourceMenu } from "./MidiSourceMenu";
import { MidiToolbarOverflow } from "./MidiToolbarOverflow";
import { MidiSettingsMenu } from "./MidiSettingsMenu";
import { resolveMidiToolbarTier, type MidiToolbarTier } from "./midiToolbarTier";
import { dispatchTransportAction } from "./midiTransport";
import type { MidiEditorModel } from "./useMidiEditorModel";

/** 右簇的一条状态。 */
interface MidiStatusEntry {
    readonly tone: "neutral" | "accent" | "warning" | "danger";
    readonly text: string;
    readonly detail?: string;
}

/**
 * 状态片优先级：**顺序即优先级**，只渲染第一条。
 *
 * 错误在最前：它是唯一「用户现在必须知道」的状态。只读/角色次之（它们解释"为什么
 * 有些东西点不动"），空态最后。
 *
 * # 瞬态过程永不上屏
 *
 * `busy` 在**每一次**编辑提交里都会被置位（`beginCommit` → `flushCommit` 的
 * finally），把它做成状态片等于"每画一个音符就闪一下正在保存"。载入同理：它是过程，
 * 不是结论 —— 载入中的反馈画在**画布中央**（见 MidiEditorArea 的骨架），不是工具条。
 * 只有失败才需要占用这一格：它是唯一"现在必须知道"的结论。
 */
function collectStatuses(model: MidiEditorModel, t: MidiEditorModel["t"]): MidiStatusEntry[] {
    const out: MidiStatusEntry[] = [];
    if (model.error)
        out.push({ tone: "danger", text: model.error, detail: model.errorDetail || undefined });
    else if (model.notice) out.push({ tone: "neutral", text: model.notice });
    if (!model.canWrite) {
        out.push({
            tone: "warning",
            text: t("midi_readonly_host"),
            detail: t("midi_readonly_host_hint"),
        });
    }
    if (model.takeReadonly) {
        out.push({ tone: "warning", text: t("midi_take_readonly") });
    }
    if (model.snapshot?.role === "pitch_reference") {
        /*
         * 状态片必须带上**压平策略**：只写"音高参考"时，用户看不出这条曲线
         * 取的是最高音、最低音还是某条通道 —— 而这三个结果完全不同。
         */
        const options = normalizeMidiPitchReference(model.snapshot.data.pitchReference);
        const flatten =
            typeof options.flatten === "string"
                ? t(midiPitchFlattenLabelKey(options.flatten))
                : model.tVars("midi_pitch_reference_channel", {
                      channel: options.flatten.channel + 1,
                  });
        out.push({
            tone: "neutral",
            text: t("midi_role_pitch_reference") + " · " + flatten,
            detail: t("midi_role_pitch_reference_hint"),
        });
    }
    if (!model.isMidiClip) {
        out.push({
            tone: "neutral",
            text: model.clip != null ? t("midi_editor_not_midi") : t("midi_editor_empty"),
        });
    }
    return out;
}

export function MidiEditorToolbar({
    model,
    onCreateClip,
}: {
    model: MidiEditorModel;
    /** 无绑定 / 音频片段时工具条上的「新建 MIDI 片段」入口。 */
    onCreateClip?: () => void;
}) {
    const { t, tVars } = model;
    const dpr = useDevicePixelRatio();

    const rowRef = React.useRef<HTMLDivElement | null>(null);
    const rightRef = React.useRef<HTMLDivElement | null>(null);
    const [tier, setTier] = React.useState<MidiToolbarTier>(0);

    /*
     * 可用宽 = 工具条 clientWidth − 右簇实测宽。
     *
     * 【为什么不用窗口宽】面板可以被拖到很窄而窗口很宽（停靠布局里就是这样）。
     * 【为什么右簇要单独量】它的宽度随状态片变化（0–211px 实测），而它是**不参与让位**
     * 的那一半 —— 用整行宽度算档位会在"刚好出现一个错误片"时漏掉一次让位。
     */
    const measure = React.useCallback(() => {
        const row = rowRef.current;
        if (!row) return;
        const right = rightRef.current?.getBoundingClientRect().width ?? 0;
        setTier(resolveMidiToolbarTier(row.clientWidth - right));
    }, []);

    /*
     * 【为什么不再"每次提交都量一次"】右簇宽度随状态片变化，而状态片的出现/消失
     * 不改变容器宽度 —— 旧实现只能靠无依赖的 layout effect 逐渲染量一次，于是
     * **选中一个音符也会强制一次 reflow**。改成同时观察行与右簇：两者任一宽度变化
     * 都会回调，量测次数从"每次渲染"降到"布局真的变了"。
     */
    React.useLayoutEffect(() => {
        measure();
    }, [measure]);

    React.useEffect(() => {
        const row = rowRef.current;
        if (!row || typeof ResizeObserver !== "function") return;
        const observer = new ResizeObserver(() => measure());
        observer.observe(row);
        const right = rightRef.current;
        if (right) observer.observe(right);
        return () => observer.disconnect();
    }, [measure]);

    const laneAnchorRef = React.useRef<HTMLButtonElement | null>(null);
    const laneMenuRef = React.useRef<HTMLDivElement | null>(null);
    const [laneOpen, setLaneOpen] = React.useState(false);

    const channelAnchorRef = React.useRef<HTMLButtonElement | null>(null);
    const channelMenuRef = React.useRef<HTMLDivElement | null>(null);
    const [channelOpen, setChannelOpen] = React.useState(false);

    const settingsAnchorRef = React.useRef<HTMLButtonElement | null>(null);
    const settingsMenuRef = React.useRef<HTMLDivElement | null>(null);
    const [settingsOpen, setSettingsOpen] = React.useState(false);

    const preview = model.preview;
    const mask = preview?.channels ?? MIDI_CHANNEL_ALL;
    const patchChannels = React.useCallback(
        (updater: (current: number) => number) =>
            model.patchPreview((current) => ({ channels: updater(current.channels) })),
        [model],
    );

    const channelItems = React.useMemo(
        () =>
            midiChannelMenuItems({
                value: mask,
                onPatch: patchChannels,
                t,
                theme: model.isDark ? "dark" : "light",
            }),
        [mask, patchChannels, t, model.isDark],
    );

    const laneLabel = midiLaneLabel(t, {
        lane: model.lane,
        expressionKind: model.expressionKind,
        expressionController: model.expressionController,
    });
    const laneTooltip = tVars("midi_lane_tooltip", { lane: laneLabel });

    const laneMenuItems = buildMidiLaneMenu(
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

    const snapLabel = tVars("midi_snap_value", { grid: model.grid });
    const compact = tier >= 1;

    const statuses = collectStatuses(model, t);
    const primary = statuses[0] ?? null;
    const extraStatuses = statuses.length - 1;
    const statusTooltip = primary
        ? [
              primary.detail ?? primary.text,
              extraStatuses > 0 ? tVars("midi_status_more", { n: extraStatuses }) : "",
          ]
              .filter(Boolean)
              .join("\n")
        : undefined;

    /* 槽 5–10 的「⋯」形态：每一项都在别处有第二入口（右键菜单 / 菜单栏）。 */
    const overflowItems: AppMenuItemSpec[] = React.useMemo(() => {
        const items: AppMenuItemSpec[] = [
            {
                key: "grid",
                label: t("midi_toolbar_grid"),
                items: MIDI_GRID_SIZE_CHOICES.map((value) => ({
                    key: "grid-" + value,
                    label: value,
                    radio: true,
                    checked: model.grid === value,
                    disabled: model.followArrangeGrid,
                    onSelect: () => model.runCommand("setGrid", value),
                })),
            },
            {
                key: "snap",
                label: t("midi_snap"),
                checked: model.snapEnabled,
                onSelect: () => model.runCommand("toggleMidiSnap"),
            },
            {
                key: "snap-grid",
                label: t("midi_snap"),
                items: MIDI_GRID_SIZE_CHOICES.map((value) => ({
                    key: "snap-grid-" + value,
                    label: value,
                    radio: true,
                    checked: model.grid === value,
                    disabled: model.followArrangeGrid,
                    onSelect: () => model.runCommand("setMidiSnapGrid", value),
                })),
            },
            {
                key: "lane",
                label: laneLabel,
                checked: model.laneVisible,
                separatorBefore: true,
                onSelect: () => model.setLaneVisible(!model.laneVisible),
            },
            { key: "lane-kind", label: t("midi_lane_menu"), items: laneMenuItems },
            {
                key: "settings",
                label: t("midi_settings"),
                separatorBefore: true,
                onSelect: () => model.setDialogs((previous) => ({ ...previous, settings: true })),
            },
            {
                key: "preview",
                label: t("midi_preview_toggle"),
                checked: preview?.enabled !== false,
                separatorBefore: true,
                onSelect: () => model.patchPreview((current) => ({ enabled: !current.enabled })),
            },
            {
                key: "preview-settings",
                label: t("midi_preview_settings"),
                onSelect: () => model.setDialogs((previous) => ({ ...previous, preview: true })),
            },
            {
                key: "channels",
                label: t("midi_channel_filter"),
                separatorBefore: true,
                items: channelItems,
            },
        ];
        return items;
    }, [channelItems, laneLabel, laneMenuItems, model, preview?.enabled, t]);

    return (
        <Flex
            ref={rowRef}
            align="center"
            justify="between"
            className={EDITOR_TOOLBAR_CLASS}
            data-toolbar-tier={tier}
            style={
                {
                    "--hs-toolbar-hairline": wholeDevicePxLength(1, dpr) + "px",
                } as React.CSSProperties
            }
        >
            <Flex align="center" gap="1" style={{ flex: "1 1 auto", minWidth: 0 }}>
                {/* 传输组：它是「这个面板能发声」的第一眼证据，因此放在最左。 */}
                <Flex align="center" gap="1" style={{ flex: "0 0 auto" }}>
                    <TransportIconButton
                        fill="ghost"
                        icon={<TrackPreviousIcon />}
                        tooltip={t("midi_transport_locate")}
                        onClick={() => model.locateClipStart()}
                    />
                    <TransportIconButton
                        tone="accent"
                        fill="solid"
                        icon={model.isPlaying ? <PauseIcon /> : <PlayIcon />}
                        tooltip={t("midi_transport_play")}
                        onClick={() => dispatchTransportAction("playback.toggle")}
                    />
                    <TransportIconButton
                        fill="soft"
                        icon={<StopIcon />}
                        tooltip={t("midi_transport_stop")}
                        onClick={() => dispatchTransportAction("playback.stop")}
                    />
                </Flex>

                <AppToolbarSeparator height={18} />

                {/* 源：窗口只有一个，「里面是谁」由这里决定（见 MidiSourceMenu 头注）。 */}
                <Box style={{ flex: "0 1 auto", minWidth: 0 }}>
                    <MidiSourceMenu compact={compact} showFollow={!compact} />
                </Box>

                {/* 让位到「⋯」时这条分隔线也一起收走，否则会出现"分隔线 + ⋯"的悬空。 */}
                {tier < 2 ? <AppToolbarSeparator height={18} /> : null}

                {tier < 2 ? (
                    <>
                        <Box
                            style={{ flex: "0 0 auto" }}
                            data-toolbar-control="midiGrid"
                            title={
                                model.followArrangeGrid ? t("midi_settings_follow_grid") : undefined
                            }
                        >
                            <AppSelect
                                value={model.grid}
                                onValueChange={(value) => model.runCommand("setGrid", value)}
                                options={MIDI_GRID_SIZE_CHOICES.map((value) => ({
                                    value,
                                    label: value,
                                }))}
                                ariaLabel={t("midi_toolbar_grid")}
                                fullWidth={false}
                                density="compact"
                                minWidth={64}
                                /*
                                 * 跟随时间轴网格时这个下拉是**只读的**：它的值由
                                 * session.timelineSnap.snapSpacing 决定，在这里改只会
                                 * 改到一个用户看不见的字段（下次打开又变回去）。
                                 * 想改就先去设置里关掉跟随 —— 那是唯一的事实来源。
                                 */
                                disabled={model.followArrangeGrid}
                            />
                        </Box>

                        <MidiSnapMenu
                            enabled={model.snapEnabled}
                            grid={model.grid}
                            label={snapLabel}
                            menuLabel={t("midi_snap")}
                            choices={MIDI_GRID_SIZE_CHOICES}
                            onToggle={() => model.runCommand("toggleMidiSnap")}
                            onSelectGrid={(next) => model.runCommand("setMidiSnapGrid", next)}
                            gridLocked={model.followArrangeGrid}
                            modifierHint={model.snapModifierHint}
                        />

                        {/* 控制器行：左键显隐、右键选哪条（见 MidiEditorToolbar 头注）。 */}
                        <Box data-hs-context-menu style={{ flex: "0 0 auto" }}>
                            <AppIconButton
                                ref={laneAnchorRef}
                                className="shrink-0"
                                icon={<SliderIcon />}
                                tooltip={laneTooltip}
                                active={model.laneVisible}
                                emphasis="accent"
                                menuCaret
                                data-toolbar-control="midiLane"
                                aria-pressed={model.laneVisible}
                                onClick={() => model.setLaneVisible(!model.laneVisible)}
                                onContextMenu={(event) => {
                                    event.preventDefault();
                                    setLaneOpen(true);
                                }}
                            />
                        </Box>

                        {/* 试听：左键开关、右键设置。 */}
                        <Box data-hs-context-menu style={{ flex: "0 0 auto" }}>
                            <AppIconButton
                                className="shrink-0"
                                icon={
                                    preview?.enabled === false ? (
                                        <SpeakerOffIcon />
                                    ) : (
                                        <SpeakerLoudIcon />
                                    )
                                }
                                tooltip={
                                    preview?.enabled === false
                                        ? t("midi_preview_off")
                                        : t("midi_preview_on")
                                }
                                active={preview?.enabled !== false}
                                emphasis="accent"
                                menuCaret
                                data-toolbar-control="midiPreview"
                                aria-pressed={preview?.enabled !== false}
                                onClick={() =>
                                    model.patchPreview((current) => ({ enabled: !current.enabled }))
                                }
                                onContextMenu={(event) => {
                                    event.preventDefault();
                                    model.setDialogs((previous) => ({
                                        ...previous,
                                        preview: true,
                                    }));
                                }}
                            />
                        </Box>

                        {/* 通道过滤：左键 = 全部 ↔ 上次的掩码，右键 = 16 位矩阵。 */}
                        <Box data-hs-context-menu style={{ flex: "0 0 auto" }}>
                            <AppIconButton
                                ref={channelAnchorRef}
                                className="shrink-0"
                                icon={<MixerVerticalIcon />}
                                tooltip={
                                    t("midi_channel_filter") +
                                    " · " +
                                    tVars("midi_channel_new_note", {
                                        channel: (model.midiSettings?.defaultChannel ?? 0) + 1,
                                    }) +
                                    (mask === MIDI_CHANNEL_ALL
                                        ? ""
                                        : " · " +
                                          tVars("midi_preview_channels_active", {
                                              channels: MIDI_CHANNEL_INDICES.filter(
                                                  (channel) =>
                                                      (mask & midiChannelBit(channel)) !== 0,
                                              )
                                                  .map((channel) => channel + 1)
                                                  .join(", "),
                                          }))
                                }
                                active={mask !== MIDI_CHANNEL_ALL}
                                emphasis="accent"
                                menuCaret
                                data-toolbar-control="midiChannelFilter"
                                aria-pressed={mask !== MIDI_CHANNEL_ALL}
                                onClick={() => model.toggleChannelFilter()}
                                onContextMenu={(event) => {
                                    event.preventDefault();
                                    setChannelOpen(true);
                                }}
                            />
                        </Box>

                        {/* 命令簇：与开关簇用分隔线隔开（设置不是开关，见方案 §8）。 */}
                        <AppToolbarSeparator height={18} />
                        <Box data-hs-context-menu style={{ flex: "0 0 auto" }}>
                            <AppIconButton
                                ref={settingsAnchorRef}
                                className="shrink-0"
                                icon={<GearIcon />}
                                tooltip={t("midi_settings")}
                                /*
                                 * 【emphasis 不是装饰】这一排里 `neutral` 与禁用态同属
                                 * 灰档：实测设置按钮是工具条里**唯一**一个 neutral，于是
                                 * 用户读到的不是"另一种按钮"，而是"这枚不能用"。
                                 * 颜色只表达状态（active/disabled），不表达类别。
                                 */
                                emphasis="accent"
                                menuCaret
                                data-toolbar-control="midiSettings"
                                onClick={() =>
                                    model.setDialogs((previous) => ({
                                        ...previous,
                                        settings: true,
                                    }))
                                }
                                onContextMenu={(event) => {
                                    event.preventDefault();
                                    setSettingsOpen(true);
                                }}
                            />
                        </Box>
                    </>
                ) : (
                    <MidiToolbarOverflow items={overflowItems} label={t("midi_more_actions")} />
                )}
            </Flex>

            <Flex ref={rightRef} align="center" gap="1" style={{ flex: "0 0 auto" }}>
                {primary ? (
                    <AppStatusChip
                        tone={primary.tone}
                        className="max-w-[180px] truncate"
                        tooltip={statusTooltip}
                    >
                        {primary.text}
                    </AppStatusChip>
                ) : null}
                {!model.isMidiClip && onCreateClip ? (
                    <AppIconButton
                        className="shrink-0"
                        icon={<PlusIcon />}
                        tooltip={
                            model.canImportMidiAsClip()
                                ? t("midi_new_clip_title")
                                : t("midi_editor_requires_midi_item")
                        }
                        emphasis="accent"
                        disabled={!model.canImportMidiAsClip()}
                        data-toolbar-control="midiNewClip"
                        onClick={onCreateClip}
                    />
                ) : null}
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
            <MidiSettingsMenu
                model={model}
                open={settingsOpen}
                anchorRef={settingsAnchorRef}
                menuRef={settingsMenuRef}
                onClose={() => setSettingsOpen(false)}
            />
        </Flex>
    );
}
