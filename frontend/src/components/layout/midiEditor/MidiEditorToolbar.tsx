/**
 * MIDI 音符编辑器工具条：**一行 32px**，与参数编辑器逐像素同构。
 *
 * # 为什么是 32px 而不是 26px
 *
 * 参数编辑器的工具条是 `h-qt-bar-main`（32px）+ `bg-qt-base` + 24×24 的
 * `AppIconButton` + 14px 的 Radix 图标。旧实现用的是 26px 的 `--qt-bar-compact`、
 * `--qt-window` 底色、20px 的 `PanelToolbarButton` 与 12px 的手绘填充图标 ——
 * 两个面板并排时差 6px。这一版把外壳抽成 `EDITOR_TOOLBAR_CLASS`（与 `ParamToolbar`
 * 同一个字符串），按钮与图标全部回到项目原语上。
 *
 * # 槽位（从左到右）
 *
 * ```text
 * [|◀] [▶/⏸] [■] │ [源 ▾] │ [网格 1/16 ▾] [磁铁吸附] [控制器行] │ …瞬时状态片… [🔊] [▥]
 * ```
 *
 * # 没有读数
 *
 * 「8 音符 · 已选 3」曾经常驻在右簇。它回答的两个问题在画布上都直接看得见（音符就在
 * 那里；选中的音符有选中态），而 DAW 的 MIDI 编辑器不设这条读数 —— 选中数只在
 * 「选择」菜单里出现（本项目已有 `midi_inspector_selected`）。它还带来一条真实成本：
 * 为了让位，工具条长出了一整套槽位 / 让位层级机制，而那套机制的唯一消费者就是它。
 * 删除之后右簇只剩**瞬时**状态（载入 / 保存 / 只读 / 角色 / 错误），它们不是读数，
 * 是"这件事正在发生 / 出错了"（与 `AppStatusProgressChips` 同一条纪律）。
 *
 * # 交互协议（与同一排的 `MidiSnapMenu` / `PitchBridgeMenu` / `AutoScrollButton` 同一条）
 *
 * **左键 = 立刻做那件事；右键 = 在这枚按钮下方展开它的完整设置。**
 * `menuCaret` 只在"确实有右键菜单"时出现，左键**绝不**打开菜单 —— 除非这个控件
 * 本身就是选择器（"源"与"网格"是下拉，它们没有"那件事"可做）。
 *
 * 判据只有一条：左键做的那件事，能不能用一句话说清、且不需要用户在弹出层里再选一次。
 *
 * # 没有“工具”
 *
 * 三个工具按钮（选择 / 绘制 / 擦除）已删除。REAPER 的指针表由**鼠标修饰键**决定：
 * 左拖空白画、左拖音符移动、右拖框选、Alt 拖擦除。保留一个“当前工具”只会让用户
 * 每次动手前先想“我现在在哪个模式”。
 *
 * # 没有「⋯」
 *
 * 本项目的常规是“高频上按钮、低频进右键菜单与全局菜单栏、动作有快捷键”。一个把
 * 六组命令塞进兜底菜单的「⋯」既不是前两者也不是后者。
 */

import React from "react";
import { Box, Flex } from "@radix-ui/themes";
import {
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
import { buildMidiLaneMenu } from "./midiLaneMenu";
import { MidiSnapMenu } from "./MidiSnapMenu";
import { MidiSourceMenu } from "./MidiSourceMenu";
import { dispatchTransportAction } from "./midiTransport";
import type { MidiEditorModel } from "./useMidiEditorModel";

export function MidiEditorToolbar({
    model,
    onCreateClip,
}: {
    model: MidiEditorModel;
    /** 无绑定 / 音频片段时工具条上的“新建 MIDI 片段”入口。 */
    onCreateClip?: () => void;
}) {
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

    /*
     * 通道矩阵：**右键**菜单。
     *
     * 逐位切换用函数式 patch（见下方 `onSelect` 的说明）；「全选 / 全不选」是两条命令，
     * 与 16 个通道位分开一条分隔线 —— 它们改的是整组，不是某一位。
     */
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
                 * 用**函数式 patch**，不要用渲染闭包里的 `mask`。
                 *
                 * 【为什么】每次切换都要发一次 IPC 并回读快照。连点两个通道时，
                 * 第二次点击若按旧 `mask` 算补集，就会把第一次的结果抹掉 ——
                 * 用户看到的是“点了没反应”。函数式 patch 读到的是草稿/快照里的最新值。
                 */
                onSelect: () =>
                    model.patchPreview((current) => ({
                        channels: (current.channels ^ bit) & 0xffff,
                    })),
            } satisfies AppMenuItemSpec;
        }),
    ];

    /*
     * 控制器行按钮的 tooltip：**功能名：当前 lane**。
     *
     * 【为什么隐藏时仍写当前 lane】用户需要知道"再点一下会回来的是什么"。状态由
     * `aria-pressed` 与高亮表达，另加一个状态词 —— 与项目其余按钮"功能名：模式名"
     * 同一条格式（不写"开 / 关"，那会让同一句话在两种状态间跳变）。
     */
    const laneLabel =
        model.lane === "velocity"
            ? t("midi_velocity_lane")
            : model.expressionKind === "pitch_bend"
              ? t("midi_expression_pitch_bend")
              : "CC " + String(model.expressionController);
    // 整句模板（不拼接）：项目 i18n 的规矩是"拼接交给 tVars 模板" —— 中英日的
    // 分隔符不同，拼出来的句子总有一种语言读着别扭。
    const laneTooltip = tVars(
        model.laneVisible ? "midi_lane_tooltip" : "midi_lane_tooltip_hidden",
        { lane: laneLabel },
    );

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

    const snapLabel = tVars("midi_snap_value", { grid: model.grid });

    return (
        <Flex
            align="center"
            justify="between"
            className={EDITOR_TOOLBAR_CLASS}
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
                 * 传输组：它是“这个面板能发声”的第一眼证据，因此放在最左。
                 *
                 * 【为什么整组 flex 0 0 auto】flex 子项默认可以收缩。按钮一收缩，
                 * 行的 scrollWidth 就永远等于 clientWidth，窄面板上按钮被压扁、互相重叠。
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

                {/* 源：窗口只有一个，"里面是谁"由这里决定（见 MidiSourceMenu 头注）。 */}
                <Box style={{ flex: "0 1 auto", minWidth: 0 }} data-toolbar-control="midiSource">
                    <MidiSourceMenu />
                </Box>

                <AppToolbarSeparator height={18} />

                <Box style={{ flex: "0 0 auto" }} data-toolbar-control="midiGrid">
                    <AppSelect
                        value={model.grid}
                        onValueChange={(value) => model.runCommand("setGrid", value)}
                        options={MIDI_GRID_SIZE_CHOICES.map((value) => ({ value, label: value }))}
                        ariaLabel={t("midi_toolbar_grid")}
                        // 【必须显式关掉】默认 fullWidth = true（触发器 w-full）会让它
                        // 抢满整行，把右簇压扁、把按钮挤出可视区。
                        fullWidth={false}
                        density="compact"
                        minWidth={64}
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
                />

                {/*
                 * 控制器行：**左键 = 显隐，右键 = 选哪条**。
                 *
                 * 【为什么左键不是打开菜单】"显隐"是二元、独立、高频的动作，能用一句话
                 * 说清（"把这一行收起来 / 展开"），而且不需要用户在弹出层里再选一次 ——
                 * 按判据它就该由左键直接做。选哪条 lane 是多元、互斥、低频，进右键菜单。
                 *
                 * 关掉再打开会回到用户上次看的那一条（`lane` 与 `laneVisible` 是两个
                 * 正交字段，见 features/midiEditor/settings.ts）。
                 */}
                <Box data-hs-context-menu style={{ flex: "0 0 auto" }}>
                    <AppIconButton
                        ref={laneAnchorRef}
                        className="shrink-0"
                        icon={<SliderIcon />}
                        tooltip={laneTooltip}
                        active={model.laneVisible}
                        emphasis="accent"
                        menuCaret
                        tabIndex={-1}
                        data-toolbar-control="midiLane"
                        aria-pressed={model.laneVisible}
                        onClick={() => model.setLaneVisible(!model.laneVisible)}
                        onContextMenu={(event) => {
                            event.preventDefault();
                            setLaneOpen(true);
                        }}
                    />
                </Box>
            </Flex>

            <Flex align="center" gap="1" style={{ flex: "0 0 auto" }}>
                {/* 瞬时状态片：载入 / 保存 / 角色 / 只读 / 空态 / 错误。**没有读数。** */}
                {model.phase === "opening" && model.snapshot == null ? (
                    <AppStatusChip tone="neutral">{t("midi_loading")}</AppStatusChip>
                ) : null}
                {model.busy ? (
                    <AppStatusChip tone="accent">{t("midi_saving")}</AppStatusChip>
                ) : null}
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
                {/* 无绑定 / 音频片段：一条状态片 + 一个行动入口，不写居中说明。 */}
                {!model.isMidiClip ? (
                    <AppStatusChip tone="neutral">
                        {model.clip != null ? t("midi_editor_not_midi") : t("midi_editor_empty")}
                    </AppStatusChip>
                ) : null}
                {!model.isMidiClip && onCreateClip ? (
                    <AppIconButton
                        className="shrink-0"
                        icon={<PlusIcon />}
                        /*
                         * 不可建时把原因写进 tooltip：**只禁用不解释**会让用户以为面板坏了。
                         * 这不是页面级说明文字 —— 它不占画布，只在悬停时出现。
                         */
                        tooltip={
                            model.canImportMidiAsClip()
                                ? t("midi_new_clip_title")
                                : t("midi_editor_requires_midi_item")
                        }
                        emphasis="accent"
                        disabled={!model.canImportMidiAsClip()}
                        tabIndex={-1}
                        data-toolbar-control="midiNewClip"
                        onClick={onCreateClip}
                    />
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
                {/*
                 * 试听：**左键开关、右键设置**。
                 *
                 * 【为什么右键不是 `runCommand("previewSettings")`】那条路会绕过按钮锚点，
                 * 对话框居中弹出而不是贴着按钮 —— 与 `MidiSnapMenu` 的弹出面不一致。
                 * 直接写 dialogs 状态，`MidiPreviewSettingsDialog` 由面板渲染在同一处。
                 */}
                <Box data-hs-context-menu style={{ flex: "0 0 auto" }}>
                    <AppIconButton
                        className="shrink-0"
                        icon={preview?.enabled === false ? <SpeakerOffIcon /> : <SpeakerLoudIcon />}
                        tooltip={
                            preview?.enabled === false
                                ? t("midi_preview_off")
                                : t("midi_preview_on")
                        }
                        active={preview?.enabled !== false}
                        emphasis="accent"
                        menuCaret
                        tabIndex={-1}
                        data-toolbar-control="midiPreview"
                        aria-pressed={preview?.enabled !== false}
                        onClick={() =>
                            model.patchPreview((current) => ({ enabled: !current.enabled }))
                        }
                        onContextMenu={(event) => {
                            event.preventDefault();
                            model.setDialogs((previous) => ({ ...previous, preview: true }));
                        }}
                    />
                </Box>
                {/*
                 * 通道过滤：**左键 = 全部 ↔ 上次的掩码，右键 = 16 位矩阵**。
                 *
                 * 与控制器行同一类缺陷（左键被菜单占用）：通道过滤最高频的动作是
                 * "全开 / 回到我上次那组"，藏在两层菜单后面等于每次点四次。
                 */}
                <Box data-hs-context-menu style={{ flex: "0 0 auto" }}>
                    <AppIconButton
                        ref={channelAnchorRef}
                        className="shrink-0"
                        icon={<MixerVerticalIcon />}
                        tooltip={t("midi_channel_filter")}
                        active={mask !== 0xffff}
                        emphasis="accent"
                        menuCaret
                        tabIndex={-1}
                        data-toolbar-control="midiChannelFilter"
                        aria-pressed={mask !== 0xffff}
                        onClick={() => model.toggleChannelFilter()}
                        onContextMenu={(event) => {
                            event.preventDefault();
                            setChannelOpen(true);
                        }}
                    />
                </Box>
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
