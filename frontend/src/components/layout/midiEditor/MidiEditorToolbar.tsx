/**
 * MIDI 音符编辑器工具条：**一行 32px**，与参数编辑器逐像素同构。
 *
 * # 十一个槽位（从左到右）
 *
 * ```text
 * [|◀][▶][■] │ [源 ▾] │ [网格][吸附][行栈][试听][通道] │ [设置] │ … 读数 状态片
 * ```
 *
 * # 让位：与参数编辑器同一台 gauge
 *
 * 实测最小内容宽 482px（无状态片）/ 510px（一枚状态片），而面板声明的最小宽度是
 * 480px —— 在声明的最小宽度下已经排不下。没有策略时不是「按钮被挤出去」，而是
 * 「源下拉被压到读不出片段名」。因此接入共享的 `useToolbarOverflowTier`
 * （判据、预算固定、字体变化重测、指针按下期间不测量全部复用），档位表见
 * `midiToolbarSlots.ts`。
 *
 * 渲染侧**一律**写成 `<ToolbarSlot hideAt={…} tier={tier}>`：没有任何
 * `tier < N ? … : …`。条件渲染会让判据变成自反馈（见 `shared/toolbarOverflow`）。
 *
 * **任何命令都不只活在「⋯」里**：被收走的每一项在右键菜单或菜单栏里都有第二入口。
 *
 * # 只有一个状态片
 *
 * 右簇的宽度就是状态片宽度，多一片就多 60–180px，而工具条没有第二行。因此按优先级
 * 只渲染**最高**的那一条，其余折叠进它的 tooltip（「另有 N 条状态」）。
 *
 * # 交互协议（与同一排的 MidiSnapMenu 同一条）
 *
 * **左键 = 立刻做那件事；右键 = 在这枚按钮下方展开它的完整设置。**
 * `menuCaret` 只在「确实有右键菜单」时出现。例外：本身就是选择器的控件（源 / 网格）
 * 左键打开下拉。
 *
 * # Tab 序只有一套
 *
 * 工具条上的按钮**全部** `tabIndex={-1}` —— 它们是"用快捷键或鼠标操作的工具"，
 * 不是表单控件。Tab 从菜单栏直接进入卷帘与琴键（与参数编辑器同一条）。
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
import { useMidiSnapVisual } from "./midiSnapVisual";
import { MidiPitchSourceButton, type MidiPitchSourceMode } from "./MidiPitchSourceButton";
import { ToolbarOverflowButton } from "../shared/ToolbarOverflowButton";
import { ToolbarSlot } from "../shared/ToolbarSlot";
import { useToolbarOverflowTier } from "../shared/useToolbarOverflowTier";
import { TransportIconButton } from "../transport/TransportIconButton";
import { MIDI_GRID_SIZE_CHOICES } from "../../../features/midiEditor/settings";
import { midiLaneLabel } from "../../../features/midiEditor/labels";
import {
    MIDI_CHANNEL_ALL,
    MIDI_CHANNEL_COUNT,
    MIDI_CHANNEL_INDICES,
    countChannels,
    midiChannelBit,
} from "../../../features/midiEditor/channels";
import { pitchSourceMaskLabel } from "../../../features/midiEditor/pitchSource";
import { pitchSourceParticipation } from "../../../features/midiEditor/pitchRow";
import { resolveLoopRegion } from "../../../features/midiEditor/loopRegion";
import { buildMidiLaneStackMenu } from "./midiLaneMenu";
import { midiChannelMenuItems } from "./midiChannelMenu";
import { MidiSnapMenu } from "./MidiSnapMenu";
import { MidiSourceMenu } from "./MidiSourceMenu";
import { MidiSettingsMenu } from "./MidiSettingsMenu";
import { MidiSelectionReadout } from "./MidiSelectionReadout";
import { MIDI_TOOLBAR_MAX_TIER, MIDI_TOOLBAR_TIERS } from "./midiToolbarSlots";
import { dispatchTransportAction } from "./midiTransport";
import type { MidiShellModel, MidiToolbarModel } from "./midiModelFacades";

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
function collectStatuses(shell: MidiShellModel): MidiStatusEntry[] {
    const { t, tVars } = shell;
    const out: MidiStatusEntry[] = [];
    if (shell.error)
        out.push({ tone: "danger", text: shell.error, detail: shell.errorDetail || undefined });
    else if (shell.notice) out.push({ tone: "neutral", text: shell.notice });
    if (!shell.canWrite) {
        out.push({
            tone: "warning",
            text: t("midi_readonly_host"),
            detail: t("midi_readonly_host_hint"),
        });
    }
    if (shell.takeReadonly) {
        out.push({ tone: "warning", text: t("midi_take_readonly") });
    }
    /*
     * 被隐藏的通道必须说出来（S-08）。
     *
     * 【为什么这是一条状态而不是一个开关】隐藏之后音符**真的不在屏幕上**了：
     * 用户拖入一段 MIDI、点了"只显示选中通道"，然后看到一条空卷帘 —— 没有这条
     * 状态片，唯一的解释是他以为导入失败了。"隐藏 ≠ 静音"这句解释放在设置
     * 对话框的矩阵旁；这里只说"现在藏了几个"。
     */
    const hiddenChannels = MIDI_CHANNEL_COUNT - countChannels(shell.midiSettings.visibleChannels);
    if (hiddenChannels > 0) {
        out.push({
            tone: "neutral",
            text: tVars("midi_hidden_channels", { n: hiddenChannels }),
        });
    }
    if (shell.snapshot?.pitchSource?.enabled) {
        /*
         * 状态片必须带上**来源规则**：只写"音高来源"时，用户看不出这条曲线取的是
         * 最高音还是最低音、走的是哪几路 —— 而这些结果完全不同。
         */
        const source = shell.snapshot.pitchSource.options;
        const flatten = t(
            source.flatten === "lowest" ? "midi_pitch_source_lowest" : "midi_pitch_source_highest",
        );
        /*
         * **空态与异常态**（M-06）：掩码被清空、或所有音符都被静音时，派生线消失，
         * 而状态片仍写"音高来源 · 取最高音" —— 用户以为功能坏了。
         *
         * 判据与绘制**同一份**（I31）：参与状态由 `pitchSourceParticipation` 回答，
         * 不是这里再数一遍"没静音 && 通道对"。
         */
        const sourceNotes = shell.snapshot.data?.notes ?? [];
        const derivedRow = shell.snapshot.pitchSourceNotes ?? [];
        const participants = sourceNotes.filter(
            (note) => pitchSourceParticipation(note, source) === "in",
        ).length;
        if (participants === 0) {
            out.push({ tone: "warning", text: t("midi_pitch_source_empty") });
        } else {
            // 片段窗口可能缺失（草稿 / 夹具）：缺了就跳过"都在片段之外"这一态，
            // 而不是把一条正常的状态片判成异常。
            const consumed = shell.itemWindow ? resolveLoopRegion(shell.itemWindow) : null;
            const inWindow =
                consumed === null ||
                derivedRow.some(
                    (segment) =>
                        segment.endSec > consumed.startSec && segment.startSec < consumed.endSec,
                );
            if (derivedRow.length > 0 && !inWindow) {
                out.push({ tone: "warning", text: t("midi_pitch_source_outside") });
            } else {
                out.push({
                    tone: "neutral",
                    text: tVars("midi_detail_pair", {
                        a: t("midi_pitch_source"),
                        b: flatten,
                    }),
                    detail: pitchSourceMaskLabel(source, { t, tVars: shell.tVars }),
                });
            }
        }
    }
    /*
     * 空态状态片：说清楚"这里现在是什么"，以及"开始编辑会发生什么"。
     *
     * 【为什么不再是"未选择 MIDI 片段"】空编辑器已经**可以直接编辑**（草稿片段，
     * 见 §9）。告诉用户"未选择"会让他以为要点点什么才能开始 —— 而事实是画一笔
     * 就有一个片段。
     */
    /*
     * 内容读数：`N 枚`（Loop 片段再加 `循环 ×K`）。
     *
     * 【为什么不再是"每秒钟多少枚"】"枚/秒"不是任何 DAW 的语言 —— 它回答的是
     * "渲染器有多忙"，而用户想知道的是"这条 take 里有什么"。密度搬进了 MIDI 信息
     * 对话框（那是"查看详情"的地方），工具条只留**能一眼对上音乐结构**的两个数：
     * 音符数、循环圈数。
     *
     * 【为什么圈数值得常驻】Loop 是这条片段最重要的属性之一，而它在卷帘里曾经完全
     * 不可见（只有一层灰影暗示）。圈数把"我编辑的这一段会被播几次"变成可读的。
     *
     * 枚数取**全部**音符，不按通道掩码过滤：它是内容属性（"这条 take 有多少枚"），
     * 而"有几个通道被藏了"已经有它自己的状态片。混在一起会让这个数字在切换通道
     * 显示时跳动，而内容其实一点没变。
     */
    const readoutNotes = shell.snapshot?.data?.notes ?? [];
    if (readoutNotes.length > 0) {
        const region = shell.itemWindow ? resolveLoopRegion(shell.itemWindow) : null;
        const count = tVars("midi_note_count", { n: readoutNotes.length });
        out.push({
            tone: "neutral",
            text:
                region !== null && region.looped && region.repeatCount > 1
                    ? tVars("midi_detail_pair", {
                          a: count,
                          b: tVars("midi_loop_repeat", { cycles: region.repeatCount }),
                      })
                    : count,
        });
    }
    if (shell.itemTarget.kind === "draft") {
        out.push({
            tone: "neutral",
            text:
                shell.clip != null
                    ? t("midi_editor_not_midi")
                    : shell.itemTarget.writable
                      ? t("midi_draft_item")
                      : t("midi_editor_empty"),
            detail: shell.itemTarget.writable ? t("midi_draft_item_hint") : undefined,
        });
    }
    return out;
}

export function MidiEditorToolbar({
    toolbar,
    shell,
    onCreateClip,
}: {
    /** 工具条窗口（控件状态与动作）。 */
    toolbar: MidiToolbarModel;
    /** 外壳窗口（状态片读的结论）。 */
    shell: MidiShellModel;
    /** 无绑定 / 音频片段时工具条上的「新建 MIDI 片段」入口。 */
    onCreateClip?: () => void;
}) {
    const { t, tVars } = shell;
    const dpr = useDevicePixelRatio();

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
    const laneNames = toolbar.laneSpecs.map((spec) => midiLaneLabel(t, tVars, spec.source));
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
            setLaneHeight: toolbar.setLaneHeight,
        },
    );

    const snapLabel = tVars("midi_snap_value", { grid: toolbar.grid });
    /** 通道按钮 tooltip 的前两段（功能名 + 新音符通道），掩码部分按需追加。 */
    const channelTooltipBase = tVars("midi_channel_tooltip", {
        filter: t("midi_channel_filter"),
        note: tVars("midi_channel_new_note", {
            channel: (shell.midiSettings?.defaultChannel ?? 0) + 1,
        }),
    });

    const statuses = collectStatuses(shell);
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

    const { runCommand, patchPreview, setLaneVisible, locateClipStart, openDialog } = toolbar;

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
        t,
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
            <Flex align="center" gap="1" style={{ flex: "1 1 auto", minWidth: 0 }}>
                {/* 传输组：它是「这个面板能发声」的第一眼证据，因此放在最左。 */}
                <Flex align="center" gap="1" style={{ flex: "0 0 auto" }}>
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

                {/* 让位到「⋯」时这条分隔线也一起收走，否则会出现"分隔线 + ⋯"的悬空。 */}
                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.grid} tier={tier}>
                    <AppToolbarSeparator height={18} />
                </ToolbarSlot>

                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.grid} tier={tier}>
                    <Box
                        style={{ flex: "0 0 auto" }}
                        data-toolbar-control="midiGrid"
                        data-tooltip={
                            toolbar.followArrangeGrid ? t("midi_settings_follow_grid") : undefined
                        }
                    >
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
                    </Box>
                </ToolbarSlot>

                {/*
                 * 音符长度（M-01）：与网格**同档**让位。
                 *
                 * 【为什么它该在工具条上】"画多长"是画音符时每十秒用一次的设置，而它此前
                 * 只在设置对话框里 —— 同一类控件（时值网格）分居两处，用户改一次要开一个
                 * 对话框、改一次网格却只要点一下。让位时两枚一起走，收容在「⋯」里。
                 */}
                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.grid} tier={tier}>
                    <Box
                        style={{ flex: "0 0 auto" }}
                        data-toolbar-control="midiNoteLength"
                        data-tooltip={t("midi_settings_note_length")}
                    >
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
                    </Box>
                </ToolbarSlot>

                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.snap} tier={tier}>
                    <MidiSnapMenu
                        grid={toolbar.grid}
                        label={snapLabel}
                        menuLabel={t("midi_snap")}
                        choices={MIDI_GRID_SIZE_CHOICES}
                        onToggle={() => runCommand("toggleMidiSnap")}
                        onSelectGrid={(next) => runCommand("setGrid", next)}
                        gridLocked={toolbar.followArrangeGrid}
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
                    <Box data-hs-context-menu style={{ flex: "0 0 auto" }}>
                        <MidiPitchSourceButton
                            mode={pitchSourceMode}
                            items={toolbar.pitchSourceMenuEntries}
                            onToggle={() => runCommand("pitchSourceEnabled")}
                            t={t}
                            tVars={tVars}
                        />
                    </Box>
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

            <Flex align="center" gap="2" style={{ flex: "0 0 auto" }}>
                {/*
                 * 读数与状态片**并列**：读数是最先让位的槽位（tier 1），状态片永不隐藏。
                 * 两者承载不同的事实（见 MidiSelectionReadout 头注）。
                 */}
                <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.readout} tier={tier}>
                    <MidiSelectionReadout toolbar={toolbar} />
                </ToolbarSlot>
                {primary ? (
                    <AppStatusChip
                        tone={primary.tone}
                        className="max-w-[180px] truncate"
                        tooltip={statusTooltip}
                        /*
                         * 错误与只读是"现在必须知道、而且只发生一次"的结论 ⇒ 播报一次。
                         * 常规状态（角色 / 空态）不播报：否则每次切片段都念一遍。
                         */
                        live={
                            primary.tone === "danger" || primary.tone === "warning"
                                ? "polite"
                                : "off"
                        }
                    >
                        {primary.text}
                    </AppStatusChip>
                ) : null}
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
