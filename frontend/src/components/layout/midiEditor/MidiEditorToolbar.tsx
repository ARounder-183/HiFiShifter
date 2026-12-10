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
 * 工具条上的按钮**全部** `tabIndex={-1}`。Tab 从面板外直接进入卷帘与琴键。
 */

import React from "react";
import { Box, Flex } from "@radix-ui/themes";
import {
    GearIcon,
    MixerVerticalIcon,
    PlusIcon,
    SliderIcon,
    SpeakerLoudIcon,
    SpeakerOffIcon,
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
import { buildMidiLaneStackMenu } from "./midiLaneMenu";
import { useMidiToolbarChannelItems } from "./useMidiToolbarChannelItems";
import { midiChannelStateOf } from "../../../features/midiEditor/channelState";
import { MidiSnapMenu } from "./MidiSnapMenu";
import { MidiSourceMenu } from "./MidiSourceMenu";
import { MidiLoopButton } from "./MidiLoopButton";
import { MidiTakeLengthField } from "./MidiTakeLengthField";
import { buildMidiOverflowMenu } from "./midiOverflowMenu";
import { MidiSettingsMenu } from "./MidiSettingsMenu";
import {
    MIDI_TOOLBAR_CONTROLS,
    MIDI_TOOLBAR_MAX_TIER,
    MIDI_TOOLBAR_TIERS,
} from "./midiToolbarSlots";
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
    /* 循环（I307）：片段自己的属性 + "有没有意义"的一个布尔。 */
    const loopEnabled = shell.clip?.loopEnabled === true;
    const loopAvailable = (shell.clip?.lengthSec ?? 0) > contentEndSec + 1e-6;

    const theme = shell.isDark ? "dark" : "light";
    /*
     * 通道矩阵：**三列**（听 / 看 / 写）来自同一个 `MidiChannelState`（I305）。
     * 工具条按钮的右键摆的就是这三列 —— 它们此前分居工具条、设置、音符属性
     * 三个入口，用户要拼出"这条 take 的通道状态"必须打开三个地方。
     */
    const channelState = midiChannelStateOf({
        previewChannels: preview?.channels ?? null,
        visibleChannels: toolbar.midiSettings.visibleChannels,
        defaultChannel: toolbar.midiSettings.defaultChannel,
    });
    const channelItems = useMidiToolbarChannelItems({
        state: channelState,
        runCommand: toolbar.runMenuCommand,
        t,
        tVars,
        theme,
    });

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

    const laneMenuItems = buildMidiLaneStackMenu({
        lanes: toolbar.laneSpecs,
        laneVisible: toolbar.laneVisible,
        expressionRoundTrip: toolbar.expressionRoundTrip,
        targetLaneId: null,
        t,
        tVars,
        runCommand: toolbar.runMenuCommand,
    });

    const snapLabel = t("midi_toolbar_snap_short");
    /** 通道按钮 tooltip 的前两段（功能名 + 新音符通道），掩码部分按需追加。 */
    const channelTooltipBase = tVars("midi_channel_tooltip", {
        filter: t("midi_channel_filter"),
        note: tVars("midi_channel_new_note", {
            channel: (shell.midiSettings?.defaultChannel ?? 0) + 1,
        }),
    });

    const {
        runCommand,
        runMenuCommand,
        patchPreview,
        setLaneVisible,
        locateClipStart,
        openDialog,
    } = toolbar;

    /*
     * 内容长度是一个**就地可编辑的字段**（`MidiTakeLengthField`），没有对话框、
     * 也没有开关状态：窄面板下它自己会让位（档位 ≥ 6），「⋯」里保留三条**落点**
     * 命令（贴合内容 / 选中末端 / 播放头）—— 那是这个数仅有的三个"一次到位"。
     *
     * 【为什么删掉「编辑…」】同一个数已经有"直接操作（标尺手柄）+ 数值输入"，
     * 再开一个模态对话框只是把同一个值抄第三遍。
     */

    /*
     * 「⋯」的内容 = 被收走的六个控件各自的**菜单形态**（不是它们的第二份命令清单）。
     *
     * 【为什么依赖数组只列真正读到的字段】旧实现把整个 `model` 放进依赖，
     * 于是选中一个音符就会重建 16 个通道项 + 10 条菜单项。
     */
    /*
     * 「⋯」的内容 = 被收走的六个控件各自的**菜单形态**（不是它们的第二份命令清单）。
     *
     * 【为什么它是一个纯函数】判据（I128）是"里面每一项都必须是某个让位的控件形态，
     * 命令不进这里"。把它留在 `useMemo` 里，这条判据就只能靠读源码判断；抽出去之后
     * 测试可以拿白名单逐项比对（见 `midiOverflowMenu.test.ts`）。
     *
     * 【为什么依赖数组只列真正读到的字段】旧实现把整个 `model` 放进依赖，
     * 于是选中一个音符就会重建 16 个通道项 + 10 条菜单项。
     */
    const overflowItems: AppMenuItemSpec[] = React.useMemo(
        () =>
            buildMidiOverflowMenu({
                t,
                grid: toolbar.grid,
                followArrangeGrid: toolbar.followArrangeGrid,
                noteLength,
                snapEnabled: toolbar.snapEnabled,
                loopEnabled: shell.clip?.loopEnabled === true,
                loopAvailable: (shell.clip?.lengthSec ?? 0) > contentEndSec + 1e-6,
                previewEnabled,
                laneLabel,
                laneVisible: toolbar.laneVisible,
                contentEndSec,
                selectionEndSec,
                takeLengthWritable: shell.itemTarget.writable,
                laneStackItems: laneMenuItems,
                pitchSourceItems,
                channelItems,
                actions: {
                    locate: () => locateClipStart(),
                    setGrid: (value) => runCommand("setGrid", value),
                    setNoteLength: (value) => patchMidiSettings({ noteLength: value }),
                    // 内容长度的三条落点由 buildTakeLengthMenu 直接写成命令。
                    runCommand: runMenuCommand,
                    toggleSnap: () => runCommand("toggleMidiSnap"),
                    // 循环（I307）：与工具条那枚开关同一条命令。
                    toggleLoop: () => runMenuCommand("toggleLoop"),
                    toggleLane: () => setLaneVisible(!toolbar.laneVisible),
                    /*
                     * 试听开关**只有这一份实现**（乐观写）。
                     *
                     * 注册表里那两条命令（`togglePreview` / `previewSettings`）是
                     * 第二份实现 —— 一次 IPC 往返、语义与这里不同，而且从来没有被
                     * 派发过。它们已经删除（见门禁 6）。
                     */
                    togglePreview: () => patchPreview((current) => ({ enabled: !current.enabled })),
                    // 「试听设置」= 设置对话框的试听节（一个子系统一个表面）。
                    openPreviewSettings: () => openDialog("settings", { section: "audition" }),
                    // 「MIDI 设置」= 注册表里的 openSettings（与设置按钮的右键同一条）。
                    openSettings: () => runMenuCommand("openSettings"),
                },
            }),
        /*
         * 【为什么依赖列的是字段而不是 `toolbar`】`toolbar` 是门面对象，每次渲染
         * 都是新的 —— 把它放进依赖等于宣布"这个 memo 永不命中"，而它内部是四条
         * 各自稳定的回调 + 一张通道列表。列字段是唯一能让 memo 真的生效的写法。
         */
        // eslint-disable-next-line react-hooks/exhaustive-deps
        [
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
            toolbar.takeLengthSec,
        ],
    );

    return (
        <Flex
            ref={rowRef}
            align="center"
            justify="between"
            className={EDITOR_TOOLBAR_CLASS}
            data-toolbar-tier={tier}
            data-hs-midi-toolbar-controls={MIDI_TOOLBAR_CONTROLS.length}
            style={
                {
                    "--hs-toolbar-hairline": wholeDevicePxLength(1, dpr) + "px",
                } as React.CSSProperties
            }
        >
            <Flex align="center" gap={EDITOR_TOOLBAR_GAP} style={{ flex: "1 1 auto", minWidth: 0 }}>
                {/*
                 * 面板名：与参数编辑器**同一个槽位**（`hideAt={1}`）。
                 *
                 * 【为什么它在这里】面板身份已经由 dock 标签表达，这一枚是"我现在在
                 * 哪个编辑器里"的冗余提示 —— 横向不足时它第一个让位。
                 *
                 * 【为什么不再有播放 / 停止】传输是**全局的**：全局工具条已经有完整
                 * 的播放 / 停止 / 定位，而参数编辑器工具条一枚传输键都没有。同一个
                 * 应用里两个编辑器两种结构，用户会先怀疑"这个面板坏了"。
                 * 只留「定位片段头」：它是**这个面板自己的**动作（滚到 take 的窗口起点），
                 * 全局工具条上没有对应项。
                 */}
                <ToolbarSlot hideAt={1} tier={tier}>
                    <span className="hs-type-label shrink-0 font-semibold">
                        {t("panel_midi_editor")}
                    </span>
                </ToolbarSlot>

                <Flex align="center" gap={EDITOR_TOOLBAR_GAP} style={{ flex: "0 0 auto" }}>
                    <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.transportLocate} tier={tier}>
                        <TransportIconButton
                            fill="ghost"
                            icon={<TrackPreviousIcon />}
                            tooltip={t("midi_transport_locate")}
                            tabIndex={-1}
                            /*
                             * 草稿态没有片段可定位：禁用而不是"按了没反应"。
                             * 一个可点但什么都不做的按钮，是这一轮反复清掉的那类缺陷。
                             */
                            disabled={shell.clip == null}
                            onClick={() => locateClipStart()}
                        />
                    </ToolbarSlot>
                </Flex>

                <AppToolbarSeparator height={18} />

                {/* 源：窗口只有一个，「里面是谁」由这里决定（见 MidiSourceMenu 头注）。
                    两种形态**都常挂载**、由槽位控制显隐（见 shared/toolbarOverflow 铁律）。 */}
                <Box style={{ flex: "0 1 auto", minWidth: 0 }}>
                    <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.sourceName} tier={tier}>
                        <MidiSourceMenu variant="select" runCommand={runMenuCommand} />
                    </ToolbarSlot>
                    <ToolbarSlot showAt={MIDI_TOOLBAR_TIERS.sourceName} tier={tier}>
                        <MidiSourceMenu variant="icon" runCommand={runMenuCommand} />
                    </ToolbarSlot>
                </Box>

                {!shell.isMidiTarget && onCreateClip ? (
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
                    <MidiTakeLengthField
                        toolbar={toolbar}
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

                <MidiLoopButton
                    tier={tier}
                    loopEnabled={loopEnabled}
                    loopAvailable={loopAvailable}
                    onToggle={() => runMenuCommand("toggleLoop")}
                    t={t}
                />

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
                            /*
                             * 右键 = 设置对话框的**试听**节。
                             *
                             * 【为什么不是第二个对话框】试听参数分居两个窗口时，用户要在
                             * 两个地方拼出一份完整的"试听现在是什么"，而通道矩阵还出现了
                             * 两次。现在只有一个设置表面，右键只是"直接落到那一节"。
                             */
                            onContextMenu={(event) => {
                                event.preventDefault();
                                openDialog("settings", { section: "audition" });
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
