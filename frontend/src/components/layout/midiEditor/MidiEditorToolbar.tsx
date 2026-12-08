/**
 * MIDI 音符编辑器工具条：**一行 32px**，与参数编辑器逐像素同构。
 *
 * # 与项目其余工具条同一套按钮
 *
 * 两类控件，两条规则：
 *
 * | 类别 | 规则 |
 * |---|---|
 * | **选择器 / 字段**（`AppSelect` / 内容长度） | 名词 + 值并排，名词用 `hs-type-muted`。用户必须能直接读出"这是什么"，而不是悬停才知道。 |
 * | **图标按钮**（`AppIconButton` / `TransportIconButton`） | 只有图标与 tooltip。32px 的行里放不下它们的名字，也不该放。 |
 *
 * 这条区分是本轮修的：旧实现把"图标按钮不要文字"错误地推广到了 ComboBox，
 * 于是「默认长度」只有 `1/16` 一个值、没有任何名词 —— 用户只能靠悬停猜它是什么。
 * 项目里的范例是 `ToolbarStrip` 的 `<span className="hs-type-muted">网格:</span>`。
 *
 * # 右上角零文本
 *
 * 读数与状态都不在工具条上：状态属于**应用底部状态栏**（面板里没有常驻状态条），
 * 读数删除。右端只剩「⋯」这一个图标入口。
 *
 * # 让位：与参数编辑器同一台 gauge
 *
 * 接入共享的 `useToolbarOverflowTier`；档位表见 `midiToolbarSlots.ts`。
 * 渲染侧**一律**写成 `<ToolbarSlot hideAt={…} tier={tier}>`：没有任何
 * `tier < N ? … : …`。条件渲染会让判据变成自反馈（见 `shared/toolbarOverflow`）。
 *
 * # 交互协议
 *
 * **左键 = 立刻做那件事；右键 = 在这枚按钮下方展开它的完整设置。**
 * `menuCaret` 只在「确实有右键菜单」时出现。例外：本身就是选择器的控件（源 / 网格）
 * 左键打开下拉。
 *
 * # Tab 序只有一套
 *
 * 工具条上的按钮**全部** `tabIndex={-1}`。Tab 从菜单栏直接进入卷帘与琴键。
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

import { AppIconButton, AppSelect } from "../../../ui";
import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { AppToolbarSeparator } from "../../../ui/Toolbar";
import { useDevicePixelRatio } from "../../../hooks/useDevicePixelRatio";
import { wholeDevicePxLength } from "../../../utils/devicePixelLine";
import { EDITOR_TOOLBAR_CLASS, EDITOR_TOOLBAR_GAP } from "../shared/editorToolbar";
import { useMidiSnapVisual } from "./midiSnapVisual";
import { MidiPitchSourceButton, type MidiPitchSourceMode } from "./MidiPitchSourceButton";
import { ToolbarOverflowButton } from "../shared/ToolbarOverflowButton";
import { ToolbarSlot } from "../shared/ToolbarSlot";
import { useToolbarOverflowTier } from "../shared/useToolbarOverflowTier";
import { TransportIconButton } from "../transport/TransportIconButton";
import { MIDI_GRID_SIZE_CHOICES } from "../../../features/midiEditor/settings";
import { contentEndSec as contentEnd } from "../../../features/midiEditor/takeLength";
import { midiLaneLabel } from "../../../features/midiEditor/labels";
import {
    MIDI_CHANNEL_ALL,
    MIDI_CHANNEL_INDICES,
    midiChannelBit,
} from "../../../features/midiEditor/channels";
import { buildTakeLengthMenu } from "./takeLengthMenu";
import { buildMidiLaneStackMenu } from "./midiLaneMenu";
import { midiChannelMenuItems } from "./midiChannelMenu";
import { MidiSnapMenu } from "./MidiSnapMenu";
import { MidiSourceMenu } from "./MidiSourceMenu";
import { MidiTakeLengthControl } from "./MidiTakeLengthControl";
import { MidiSettingsMenu } from "./MidiSettingsMenu";
import { MIDI_TOOLBAR_MAX_TIER, MIDI_TOOLBAR_TIERS } from "./midiToolbarSlots";
import { dispatchTransportAction } from "./midiTransport";
import type { MidiShellModel, MidiToolbarModel } from "./midiModelFacades";

export function MidiEditorToolbar({
    toolbar,
    shell,
    onCreateClip,
}: {
    /** 工具条窗口（控件状态与动作）。 */
    toolbar: MidiToolbarModel;
    /** 外壳窗口（源菜单 / 设置菜单要读的结论）。 */
    shell: MidiShellModel;
    /** 无绑定 / 音频片段时的新建入口。 */
    onCreateClip?: () => void;
}) {
    const { t, tVars } = shell;
    const dpr = useDevicePixelRatio();
    /*
     * 内容末端：内容长度编辑器的「收口到内容」目标。
     *
     * 【为什么读 shell.notes 而不是 roll】工具条只拿得到 shell / toolbar 两个门面；
     * `shell.notes` 与卷帘读到的是同一份 confirmed 表（`displayNotes` 的最后一层），
     * 因此这里算出的末端与画布上看到的最后一条音符完全一致。
     */
    /*
     * 内容末端包含**控制器事件**：在 8 秒处画一个 CC，内容长度就该能收到 8 秒。
     * 只看音符会让"收口到内容"把一个看得见的 CC 切在 Loop 之外。
     */
    const contentEndSec = React.useMemo(
        () => contentEnd({ notes: shell.notes, expression: toolbar.expressionEvents }),
        [shell.notes, toolbar.expressionEvents],
    );

    /** 选中音符的末端（"把内容长度设为选中末端"的落点与禁用判据）。 */
    const selectionEndSec = React.useMemo(() => {
        let end = 0;
        for (const note of shell.selectedNotes) {
            if (Number.isFinite(note.endSec) && note.endSec > end) end = note.endSec;
        }
        return end > 0 ? end : null;
    }, [shell.selectedNotes]);

    const rowRef = React.useRef<HTMLDivElement | null>(null);
    const tier = useToolbarOverflowTier(rowRef, MIDI_TOOLBAR_MAX_TIER);

    const laneAnchorRef = React.useRef<HTMLButtonElement | null>(null);
    const laneMenuRef = React.useRef<HTMLDivElement | null>(null);
    const [laneOpen, setLaneOpen] = React.useState(false);

    const channelAnchorRef = React.useRef<HTMLButtonElement | null>(null);
    const channelMenuRef = React.useRef<HTMLDivElement | null>(null);
    const [channelOpen, setChannelOpen] = React.useState(false);

    const settingsAnchorRef = React.useRef<HTMLButtonElement | null>(null);
    const settingsMenuRef = React.useRef<HTMLDivElement | null>(null);
    const [settingsOpen, setSettingsOpen] = React.useState(false);

    /*
     * 吸附按钮的高亮读**有效**状态，不读开关（I24）。
     *
     * 手势中按住免吸附键时，这一次拖动不吸 —— 按钮当场变灰，与参数编辑器的音高吸附
     * 按钮逐字同构。手势登记在 `midiInteractionScope` / 标尺拖动 / 末端拖动三处，
     * 都登记在 `"midi"` 这个主人名下。
     */
    const snapVisual = useMidiSnapVisual({
        snapEnabled: toolbar.snapEnabled,
        keybinding: toolbar.snapModifierKeybinding,
    });

    /*
     * 音高来源按钮的三种状态：关 / 取最高音 / 取最低音。
     *
     * 【为什么读快照而不读命令状态】工具条读的是"这条 take 现在是什么"；命令状态
     * 是菜单的输入（它还要回答勾选、禁用）。两者同源（`snapshot.pitchSource`），
     * 因此按钮与菜单永远说同一句话。
     */
    const pitchSource = shell.snapshot?.pitchSource ?? null;
    const pitchSourceMode: MidiPitchSourceMode =
        pitchSource == null || !pitchSource.enabled
            ? "off"
            : pitchSource.options.flatten === "lowest"
              ? "lowest"
              : "highest";
    /*
     * 三个**稳定引用**提到 memo 外面：`exhaustive-deps` 无法穿透 `[...a.b]` 这种
     * 展开表达式，只能退化成"依赖整个 toolbar"（于是选中一枚音符就重建整张「⋯」）。
     */
    const pitchSourceItems = toolbar.pitchSourceMenuEntries;
    const noteLength = toolbar.midiSettings.noteLength;
    const patchMidiSettings = toolbar.patchMidiSettings;

    const preview = toolbar.preview;
    const previewEnabled = preview?.enabled !== false;
    const mask = preview?.channels ?? MIDI_CHANNEL_ALL;
    const patchChannels = React.useCallback(
        (updater: (current: number) => number) =>
            toolbar.patchPreview((current) => ({ channels: updater(current.channels) })),
        [toolbar],
    );

    const theme = shell.isDark ? "dark" : "light";
    const channelItems = React.useMemo(
        () => midiChannelMenuItems({ value: mask, onPatch: patchChannels, t, tVars, theme }),
        [mask, patchChannels, t, tVars, theme],
    );

    /*
     * 行栈的标签与提示：一条行时就是它的名字，多条时用本语言的列举分隔符串起来。
     *
     * 【为什么不在按钮上写"3 条"】按钮是图标（SliderIcon），数字只能进 tooltip；
     * 而"哪几条"正是用户打开菜单前最想知道的事。
     */
    const laneNames = toolbar.laneSpecs.map((spec) =>
        midiLaneLabel(t, tVars, spec.source, spec.channel),
    );
    const laneLabel = laneNames[0] ?? t("midi_expression_lane");
    const laneTooltip =
        laneNames.length > 0
            ? tVars("midi_lane_tooltip", { lane: laneNames.join(t("midi_list_separator")) })
            : t("midi_lane_stack_empty");

    const laneMenuItems = buildMidiLaneStackMenu(
        {
            lanes: toolbar.laneSpecs,
            laneVisible: toolbar.laneVisible,
            expressionRoundTrip: toolbar.expressionRoundTrip,
            targetLaneId: null,
            t,
            tVars,
        },
        {
            addLane: toolbar.addLane,
            removeLane: toolbar.removeLane,
            setLaneSource: toolbar.setLaneSource,
            setLaneChannel: toolbar.setLaneChannel,
            setLaneVisible: toolbar.setLaneVisible,
        },
    );

    const snapLabel = t("midi_toolbar_snap_short");
    /** 通道按钮 tooltip 的前两段（功能名 + 新音符通道），掩码部分按需追加。 */
    const channelTooltipBase = tVars("midi_channel_tooltip", {
        filter: t("midi_channel_filter"),
        note: tVars("midi_channel_new_note", {
            channel: (shell.midiSettings?.defaultChannel ?? 0) + 1,
        }),
    });

    const { runCommand, patchPreview, setLaneVisible, locateClipStart, openDialog } = toolbar;

    /*
     * 内容长度编辑器是**对话框联合里的一支**（`takeLength`），因此这里没有开关
     * 状态：窄面板下字段本身会让位（档位 ≥ 6），「⋯」里的「内容长度 ▸ 编辑…」
     * 与字段按钮打开的是同一个对话框（`toolbar.openTakeLengthDialog`）。
     *
     * 【为什么不再是本地 `useState`】那个状态让工具条成了面板里**第二处**能开模态
     * 的地方 —— 而它开的对话框不登记 `midiLayerStack`，Esc 关不掉它却会清空选区。
     */

    /*
     * 「⋯」的内容 = 被收走的六个控件各自的**菜单形态**（不是它们的第二份命令清单）。
     *
     * 【为什么依赖数组只列真正读到的字段】旧实现把整个 `model` 放进依赖，
     * 于是选中一个音符就会重建 16 个通道项 + 10 条菜单项。
     */
    const overflowItems: AppMenuItemSpec[] = React.useMemo(() => {
        const gridChoices = MIDI_GRID_SIZE_CHOICES.map((value) => ({
            key: "grid-" + value,
            label: value,
            radio: true,
            checked: toolbar.grid === value,
            disabled: toolbar.followArrangeGrid,
            onSelect: () => runCommand("setGrid", value),
        }));
        return [
            {
                key: "locate",
                label: t("midi_transport_locate"),
                onSelect: () => locateClipStart(),
            },
            {
                key: "grid",
                label: t("midi_toolbar_grid"),
                separatorBefore: true,
                items: gridChoices,
            },
            {
                key: "noteLength",
                label: t("midi_settings_note_length"),
                items: MIDI_GRID_SIZE_CHOICES.map((value) => ({
                    key: "note-length-" + value,
                    label: value,
                    radio: true,
                    checked: noteLength === value,
                    onSelect: () => patchMidiSettings({ noteLength: value }),
                })),
            },
            /*
             * 内容长度：字段在档位 6 让位，这里必须仍然可达（I83）。
             *
             * 【为什么是子菜单而不是三条平铺项】前三条是"把长度对齐到某个东西"，
             * 最后一条是"我要自己填一个数"—— 它们是同一个量的四种操作，平铺会把
             * 「⋯」拉长到需要滚动。
             */
            {
                key: "take-length",
                label: t("midi_take_length"),
                items: buildTakeLengthMenu({
                    t,
                    contentEndSec,
                    selectionEndSec: selectionEndSec,
                    // 播放头不传：工具条只拿得到 render 时刻的镜像（见 takeLengthMenu 头注）。

                    // 三条落点走命令层（命令自己会重算落点）。
                    onToContent: () => runCommand("takeLengthToContent"),
                    onFromSelection: () => runCommand("takeLengthFromSelection"),
                    onToPlayhead: () => runCommand("takeLengthToPlayhead"),
                    // 「编辑…」打开的是对话框联合里的那一支（与字段按钮同一个）。
                    onEdit: () =>
                        toolbar.openTakeLengthDialog(toolbar.takeLengthSec, contentEndSec),
                    editDisabled: !shell.itemTarget.writable,
                }),
            },
            {
                key: "snap",
                label: t("midi_snap"),
                checked: toolbar.snapEnabled,
                onSelect: () => runCommand("toggleMidiSnap"),
            },
            {
                key: "lane",
                label: laneLabel,
                checked: toolbar.laneVisible,
                separatorBefore: true,
                onSelect: () => setLaneVisible(!toolbar.laneVisible),
            },
            { key: "lane-stack", label: t("midi_lane_menu"), items: laneMenuItems },
            /*
             * 音高来源盒子：与按钮右键**同一份条目**（`midiSubmenuEntries`）。
             * 让位之后仍然可达，而且不会出现"菜单里的规则与按钮报告的不一样"。
             */
            {
                key: "pitch-source",
                label: t("midi_pitch_source"),
                separatorBefore: true,
                items: [...pitchSourceItems],
            },
            {
                key: "preview",
                label: t("midi_preview_toggle"),
                checked: previewEnabled,
                separatorBefore: true,
                onSelect: () => patchPreview((current) => ({ enabled: !current.enabled })),
            },
            {
                key: "preview-settings",
                label: t("midi_preview_settings"),
                onSelect: () => openDialog("preview"),
            },
            {
                key: "channels",
                label: t("midi_channel_filter"),
                separatorBefore: true,
                items: channelItems,
            },
            {
                key: "midi-info",
                label: t("midi_info"),
                separatorBefore: true,
                onSelect: () => runCommand("midiInfo"),
            },
            {
                key: "copy-midi",
                label: t("ctx_copy_midi"),
                onSelect: () => runCommand("copyMidiToClipboard"),
            },
            {
                key: "export-midi",
                label: t("midi_export"),
                onSelect: () => runCommand("exportMidi"),
            },
            {
                key: "open-host-editor",
                label: t("midi_open_host_editor"),
                onSelect: () => runCommand("openHostEditor"),
            },
            {
                key: "settings",
                label: t("midi_settings"),
                separatorBefore: true,
                onSelect: () => openDialog("settings"),
            },
        ];
    }, [
        channelItems,
        laneLabel,
        laneMenuItems,
        locateClipStart,
        toolbar.followArrangeGrid,
        toolbar.grid,
        toolbar.laneVisible,
        noteLength,
        patchMidiSettings,
        pitchSourceItems,
        toolbar.snapEnabled,
        openDialog,
        patchPreview,
        previewEnabled,
        runCommand,
        setLaneVisible,
        shell.itemTarget.writable,
        contentEndSec,
        selectionEndSec,
        t,
        toolbar.openTakeLengthDialog,
        toolbar.takeLengthSec,
    ]);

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
            <Flex align="center" gap={EDITOR_TOOLBAR_GAP} style={{ flex: "1 1 auto", minWidth: 0 }}>
                {/* 传输组：它是「这个面板能发声」的第一眼证据，因此放在最左。 */}
                <Flex align="center" gap={EDITOR_TOOLBAR_GAP} style={{ flex: "0 0 auto" }}>
                    <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.transportLocate} tier={tier}>
                        <TransportIconButton
                            fill="ghost"
                            icon={<TrackPreviousIcon />}
                            tooltip={t("midi_transport_locate")}
                            tabIndex={-1}
                            onClick={() => locateClipStart()}
                        />
                    </ToolbarSlot>
                    <TransportIconButton
                        tone="accent"
                        fill="solid"
                        icon={toolbar.isPlaying ? <PauseIcon /> : <PlayIcon />}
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

                {/* 源：窗口只有一个，「里面是谁」由这里决定（见 MidiSourceMenu 头注）。
                    两种形态**都常挂载**、由槽位控制显隐（见 shared/toolbarOverflow 铁律）。 */}
                <Box style={{ flex: "0 1 auto", minWidth: 0 }}>
                    <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.sourceName} tier={tier}>
                        <MidiSourceMenu variant="select" />
                    </ToolbarSlot>
                    <ToolbarSlot showAt={MIDI_TOOLBAR_TIERS.sourceName} tier={tier}>
                        <MidiSourceMenu variant="icon" />
                    </ToolbarSlot>
                </Box>

                {!shell.isMidiClip && onCreateClip ? (
                    <AppIconButton
                        className="shrink-0"
                        icon={<PlusIcon />}
                        tooltip={
                            toolbar.canImportMidiAsClip()
                                ? t("midi_new_clip_title")
                                : t("midi_editor_requires_midi_item")
                        }
                        emphasis="accent"
                        tabIndex={-1}
                        disabled={!toolbar.canImportMidiAsClip()}
                        data-toolbar-control="midiNewClip"
                        onClick={onCreateClip}
                    />
                ) : null}

                {/* 让位到「⋯」时这条分隔线也一起收走，否则会出现"分隔线 + ⋯"的悬空。 */}
                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.grid} tier={tier}>
                    <AppToolbarSeparator height={18} />
                </ToolbarSlot>

                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.grid} tier={tier}>
                    <Flex
                        align="center"
                        gap={EDITOR_TOOLBAR_GAP}
                        style={{ flex: "0 0 auto" }}
                        data-toolbar-control="midiGrid"
                        data-tooltip={
                            toolbar.followArrangeGrid ? t("midi_settings_follow_grid") : undefined
                        }
                    >
                        {/* 名词在行内，不靠悬停（S-12）。 */}
                        <span className="hs-type-muted">{t("midi_toolbar_grid")}:</span>
                        <AppSelect
                            value={toolbar.grid}
                            onValueChange={(value) => runCommand("setGrid", value)}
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
                            disabled={toolbar.followArrangeGrid}
                        />
                    </Flex>
                </ToolbarSlot>

                {/*
                 * 音符长度（M-01）：与网格**同档**让位。
                 *
                 * 【为什么它该在工具条上】"画多长"是画音符时每十秒用一次的设置，而它此前
                 * 只在设置对话框里 —— 同一类控件（时值网格）分居两处，用户改一次要开一个
                 * 对话框、改一次网格却只要点一下。让位时两枚一起走，收容在「⋯」里。
                 */}
                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.noteLength} tier={tier}>
                    <Flex
                        align="center"
                        gap={EDITOR_TOOLBAR_GAP}
                        style={{ flex: "0 0 auto" }}
                        data-toolbar-control="midiNoteLength"
                    >
                        <span className="hs-type-muted">{t("midi_settings_note_length")}:</span>
                        <AppSelect
                            value={toolbar.midiSettings.noteLength}
                            onValueChange={(value) =>
                                toolbar.patchMidiSettings({
                                    noteLength: value as (typeof MIDI_GRID_SIZE_CHOICES)[number],
                                })
                            }
                            options={MIDI_GRID_SIZE_CHOICES.map((value) => ({
                                value,
                                label: value,
                            }))}
                            ariaLabel={t("midi_settings_note_length")}
                            fullWidth={false}
                            density="compact"
                            minWidth={64}
                        />
                    </Flex>
                </ToolbarSlot>

                {/*
                 * 内容长度（take 的内容总长 / 循环周期）：与默认长度同档让位 ——
                 * 两者都是"时间值"字段，一起走一起留，用户不会看到半排时值字段。
                 * 窄面板下仍可从「⋯」里的内容长度子菜单进入。
                 */}
                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.noteLength} tier={tier}>
                    <MidiTakeLengthControl
                        toolbar={toolbar}
                        contentEndSec={contentEndSec}
                        /* 草稿也能写：它改的是本地草稿长度，物化时成为新片段的长度。 */
                        writable={shell.itemTarget.writable}
                    />
                </ToolbarSlot>

                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.snap} tier={tier}>
                    {/*
                     * 纯开关：网格划分只有一个主入口（左边那个下拉），
                     * 窄面板时由「⋯」里的网格子菜单兜底。见 MidiSnapMenu 头注。
                     */}
                    <MidiSnapMenu
                        label={snapLabel}
                        onToggle={() => runCommand("toggleMidiSnap")}
                        effective={snapVisual.effective}
                    />
                </ToolbarSlot>

                {/* 控制器行：左键显隐、右键选哪条（见 MidiEditorToolbar 头注）。 */}
                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.laneStack} tier={tier}>
                    <Box data-hs-context-menu style={{ flex: "0 0 auto" }}>
                        <AppIconButton
                            ref={laneAnchorRef}
                            className="shrink-0"
                            icon={<SliderIcon />}
                            tooltip={laneTooltip}
                            active={toolbar.laneVisible}
                            emphasis="accent"
                            menuCaret
                            tabIndex={-1}
                            data-toolbar-control="midiLane"
                            aria-pressed={toolbar.laneVisible}
                            onClick={() => setLaneVisible(!toolbar.laneVisible)}
                            onContextMenu={(event) => {
                                event.preventDefault();
                                setLaneOpen(true);
                            }}
                        />
                    </Box>
                </ToolbarSlot>

                {/* 音高来源：左键开关、右键规则菜单（D-09）。 */}
                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.pitchSource} tier={tier}>
                    <MidiPitchSourceButton
                        mode={pitchSourceMode}
                        items={toolbar.pitchSourceMenuEntries}
                        onToggle={() => runCommand("pitchSourceEnabled")}
                        t={t}
                        tVars={tVars}
                    />
                </ToolbarSlot>

                {/* 试听：左键开关、右键设置。 */}
                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.preview} tier={tier}>
                    <Box data-hs-context-menu style={{ flex: "0 0 auto" }}>
                        <AppIconButton
                            className="shrink-0"
                            icon={previewEnabled ? <SpeakerLoudIcon /> : <SpeakerOffIcon />}
                            tooltip={previewEnabled ? t("midi_preview_on") : t("midi_preview_off")}
                            active={previewEnabled}
                            emphasis="accent"
                            menuCaret
                            tabIndex={-1}
                            data-toolbar-control="midiPreview"
                            aria-pressed={previewEnabled}
                            onClick={() =>
                                patchPreview((current) => ({ enabled: !current.enabled }))
                            }
                            onContextMenu={(event) => {
                                event.preventDefault();
                                openDialog("preview");
                            }}
                        />
                    </Box>
                </ToolbarSlot>

                {/* 通道过滤：左键 = 全部 ↔ 上次的掩码，右键 = 16 位矩阵。 */}
                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.channel} tier={tier}>
                    <Box data-hs-context-menu style={{ flex: "0 0 auto" }}>
                        <AppIconButton
                            ref={channelAnchorRef}
                            className="shrink-0"
                            icon={<MixerVerticalIcon />}
                            /*
                             * 三段信息（功能名 / 新音符通道 / 当前掩码）走**模板键**拼装：
                             * 分隔符各语系不同，`+` 拼出来的东西一翻译就塌（§3.3）。
                             */
                            tooltip={
                                mask === MIDI_CHANNEL_ALL
                                    ? channelTooltipBase
                                    : tVars("midi_channel_tooltip_active", {
                                          base: channelTooltipBase,
                                          channels: tVars("midi_preview_channels_active", {
                                              channels: MIDI_CHANNEL_INDICES.filter(
                                                  (channel) =>
                                                      (mask & midiChannelBit(channel)) !== 0,
                                              )
                                                  .map((channel) => channel + 1)
                                                  .join(", "),
                                          }),
                                      })
                            }
                            active={mask !== MIDI_CHANNEL_ALL}
                            emphasis="accent"
                            menuCaret
                            tabIndex={-1}
                            data-toolbar-control="midiChannelFilter"
                            aria-pressed={mask !== MIDI_CHANNEL_ALL}
                            onClick={() => toolbar.toggleChannelFilter()}
                            onContextMenu={(event) => {
                                event.preventDefault();
                                setChannelOpen(true);
                            }}
                        />
                    </Box>
                </ToolbarSlot>

                {/* 命令簇：与开关簇用分隔线隔开（设置不是开关）。 */}
                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.settings} tier={tier}>
                    <AppToolbarSeparator height={18} />
                </ToolbarSlot>
                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.settings} tier={tier}>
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
                            tabIndex={-1}
                            data-toolbar-control="midiSettings"
                            onClick={() => openDialog("settings")}
                            onContextMenu={(event) => {
                                event.preventDefault();
                                setSettingsOpen(true);
                            }}
                        />
                    </Box>
                </ToolbarSlot>

                <ToolbarOverflowButton
                    tier={tier}
                    showAt={MIDI_TOOLBAR_TIERS.overflowShowAt}
                    label={t("midi_more_actions")}
                    control="midiOverflow"
                    items={overflowItems}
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
            <MidiSettingsMenu
                toolbar={toolbar}
                open={settingsOpen}
                anchorRef={settingsAnchorRef}
                menuRef={settingsMenuRef}
                onClose={() => setSettingsOpen(false)}
            />
        </Flex>
    );
}
