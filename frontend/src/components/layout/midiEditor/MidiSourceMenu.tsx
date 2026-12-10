/**
 * MIDI 编辑器的**源**选择器：窗口只有一个，"里面是谁"由这里决定。
 *
 * # 为什么它在工具条里，而不在窗口标题里
 *
 * 窗口标题回答"这是什么窗口"（= 面板名）。一旦标题包含内容，就必须处理改名 / 多 take /
 * 重名 / 截断 / 五语言括号 —— 而每一个都是持久化陷阱：旧版本把派生标题写进了
 * `form.title`（用户改名位），于是"函数 · 函数"永远上屏，改多少遍派生逻辑都没用。
 *
 * # 两个维度：片段 + Take
 *
 * 旧实现把 take 名拼进片段名（`Track 3 / 函数 (take-2)`），于是**换 take 只能换片段**：
 * 用户在同一个片段的两个 take 之间切换，等于把编辑器切到另一条内容上再切回来。
 * 现在两件事各有一个下拉：片段（按轨道分组）与 Take（仅当片段真的有多个 take 时出现）。
 *
 * # 两种形态，由让位档位决定
 *
 * 窄面板下片段名读不出来（实测被压到约 120px），于是让位档位 ≥ 4 时换成"图标"形态：
 * 完整名字进 tooltip 与菜单。**不是**隐藏这个控件 —— 换源是面板的入口，任何宽度下都
 * 必须可达，因此两种形态都由 `ToolbarSlot` 常挂载、只改 `display`。
 *
 * # 跟随选择只留一个入口
 *
 * 它是低频设置，本轮起只住在源菜单里（工具条上不再有第三个按钮）—— 一个开关只留一个
 * 入口，否则"面板里关了、工具条上还亮着"这类分叉迟早出现。
 *
 * # 文案一律走模板键
 *
 * 轨道名与片段名之间、片段名与 take 名之间的分隔符各语系不同（英文是 ` / `，
 * 中文习惯全角括号），因此三者组合**不得**在组件里用 `+` 拼（见 i18n 风格指南 §3.3）。
 */

import React from "react";
import { Flex } from "@radix-ui/themes";
import { CheckCircledIcon, InputIcon } from "@radix-ui/react-icons";

import { AppIconButton, AppSelect } from "../../../ui";
import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import { useAppSelector } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import { clipHasMidiTake, listMidiTakes } from "../../../utils/takeContentKind";
import type { MidiRunCommand } from "./midiCommandSpecs";

/** 无绑定时的占位值：它必须出现在选项里，否则 Select 会显示空白。 */
const NONE_VALUE = "__hfs_midi_none__";

export function MidiSourceMenu({
    variant,
    runCommand,
}: {
    readonly variant: "select" | "icon";
    /** 命令分发（与右键菜单、命令带同一条路径，见 I309）。 */
    readonly runCommand: MidiRunCommand;
}) {
    const { t, tVars } = useI18n();
    const clips = useAppSelector((state) => state.session.clips);
    const tracks = useAppSelector((state) => state.session.tracks);
    const binding = useAppSelector((state) => state.session.midiEditorBinding);
    const followSelection = useAppSelector((state) => state.session.midiEditor.followSelection);

    const clip = React.useMemo(
        () => (binding ? (clips.find((entry) => entry.id === binding.clipId) ?? null) : null),
        [binding, clips],
    );
    // 【为什么要 memo】它是 `takeEntries` 的依赖项；`?? []` 每次渲染都是新数组，
    // 会让下游 useMemo 每帧失效（lint 的 exhaustive-deps 正是在报这个）。
    const takes = React.useMemo(() => clip?.takes ?? [], [clip]);
    const takeId = binding?.takeId ?? clip?.activeTakeId ?? null;
    const take = takes.find((entry) => entry.id === takeId) ?? null;
    const track = clip ? tracks.find((entry) => entry.id === clip.trackId) : undefined;

    /** 轨道名 + 片段名（走模板键，不拼字符串）。 */
    const clipLabel = React.useCallback(
        (name: string, trackName: string) =>
            trackName ? tVars("midi_source_track_clip", { track: trackName, clip: name }) : name,
        [tVars],
    );

    /*
     * 【为什么"活动 Take"要在这里出现】宿主（REAPER / ARA）只允许写**活动 take**：
     * 切到非活动 take 时整个编辑器变成只读，而此前唯一能把某条 take 变成活动的入口
     * 在时间轴的片段右键菜单里 —— 用户在这个面板里看到一个只读的 take，却没有任何
     * 办法让它可写。切换本身必须走 `setClipActiveTakeRemote`（带落库与撤销步），
     * 不能只改本地绑定。
     */
    const isActiveTake = clip == null || takeId == null || takeId === clip.activeTakeId;
    const activateTake = React.useCallback(() => {
        if (takeId == null) return;
        runCommand("activateTake", takeId);
    }, [runCommand, takeId]);

    const entries = React.useMemo(() => {
        // 【判据是"这条 Clip 里有没有 MIDI Take"】扁平判据会把混合 Take 的 Clip
        // 在 active 是音频时判成音频 —— 用户在源列表里找不到它。
        const midiClips = clips.filter((entry) => clipHasMidiTake(entry));
        const trackName = (trackId: string) =>
            tracks.find((entry) => entry.id === trackId)?.name ?? "";
        /*
         * 【按轨道分组，但不提供"整轨 MIDI"】本轮不做多 item 同时编辑：一个源永远是
         * 一条 clip。分组只是让"同一个轨道上的三段"在长列表里挨在一起。
         *
         * 【组内按起点排序】时间轴重排之后，Redux 里的数组顺序不再是时间顺序 ——
         * 按数组顺序渲染会让"下一段"出现在上一段前面。
         */
        const grouped = new Map<string, typeof midiClips>();
        for (const entry of midiClips) {
            const key = trackName(entry.trackId) || entry.trackId;
            const list = grouped.get(key);
            if (list) list.push(entry);
            else grouped.set(key, [entry]);
        }
        const out: Array<{ value: string; label: string } | { separator: true }> = [];
        if (midiClips.length === 0) {
            return [{ value: NONE_VALUE, label: t("midi_editor_source_empty") }];
        }
        let first = true;
        for (const [group, list] of grouped) {
            if (!first) out.push({ separator: true });
            first = false;
            for (const entry of [...list].sort((a, b) => a.startSec - b.startSec)) {
                out.push({ value: entry.id, label: clipLabel(entry.name, group) });
            }
        }
        return out;
    }, [clipLabel, clips, t, tracks]);

    const currentValue =
        binding &&
        entries.some((entry) => !("separator" in entry) && entry.value === binding.clipId)
            ? binding.clipId
            : NONE_VALUE;

    /*
     * 换源 = 一条命令（I309）。
     *
     * 【为什么不再在这里拼 binding】"绑到哪条片段"是编辑器状态，而状态只有一个写
     * 入口（命令层）。拼在组件里的那一份会让"换源"这条动作对命令带隐形 —— 用户
     * 在命令带里搜"源"，什么都搜不到。
     *
     * 【为什么"没有片段"传空串】空串 = 解绑（见 `bindSource`）：下拉里那一项叫
     * 「没有可编辑的 MIDI 片段」，它唯一合理的语义就是"什么都不绑"。
     */
    const selectClip = React.useCallback(
        (clipId: string) => {
            runCommand("bindSource", clipId === NONE_VALUE ? "" : clipId);
        },
        [runCommand],
    );

    /*
     * Take 子菜单只列 **MIDI Take**：这个编辑器编辑的是 MIDI，把音频 Take 列进来
     * 只会让用户点进一块空画布。要切 active Take 仍然有下面那条「设为活动 Take」。
     */
    const midiTakes = React.useMemo(() => listMidiTakes(clip), [clip]);
    const takeEntries = React.useMemo(
        () =>
            midiTakes.map((entry) => ({
                value: entry.id,
                label: entry.name || entry.id,
            })),
        [midiTakes],
    );

    /* 图标形态的菜单：片段清单（单选）+ Take 子菜单 + 跟随选择。 */
    const menuItems: AppMenuItemSpec[] = React.useMemo(() => {
        const items: AppMenuItemSpec[] = [];
        if (clip) {
            items.push({
                key: "source-current",
                label: clipLabel(clip.name, track?.name ?? ""),
                heading: true,
            });
        }
        /*
         * 分组分隔线：`entries` 里的 `{separator:true}` 是给 `AppSelect` 用的占位项，
         * 菜单里没有"分隔线条目"这种东西 —— 它必须表达成**下一项**的 `separatorBefore`。
         */
        let pendingSeparator = false;
        for (const entry of entries) {
            if ("separator" in entry) {
                pendingSeparator = true;
                continue;
            }
            items.push({
                key: "clip-" + entry.value,
                label: entry.label,
                radio: true,
                checked: entry.value === currentValue,
                separatorBefore: pendingSeparator,
                onSelect: () =>
                    runCommand("bindSource", entry.value === NONE_VALUE ? "" : entry.value),
            });
            pendingSeparator = false;
        }
        if (takeEntries.length > 1) {
            items.push({
                key: "takes",
                label: t("midi_take"),
                separatorBefore: true,
                items: takeEntries.map((entry) => ({
                    key: "take-" + entry.value,
                    label: entry.label,
                    radio: true,
                    checked: entry.value === takeId,
                    onSelect: () => runCommand("bindTake", entry.value),
                })),
            });
        }
        if (takeEntries.length > 1 && !isActiveTake) {
            items.push({
                key: "activate-take",
                label: t("midi_take_activate"),
                onSelect: () => {
                    if (takeId != null) runCommand("activateTake", takeId);
                },
            });
        }
        items.push({
            key: "follow",
            label: t("midi_editor_follow_selection"),
            checked: followSelection,
            separatorBefore: true,
            onSelect: () => runCommand("toggleFollowSelection"),
        });
        return items;
    }, [
        clip,
        clipLabel,
        currentValue,
        entries,
        followSelection,
        isActiveTake,
        runCommand,
        t,
        takeEntries,
        takeId,
        track?.name,
    ]);

    const anchorRef = React.useRef<HTMLButtonElement | null>(null);
    const menuRef = React.useRef<HTMLDivElement | null>(null);
    const [open, setOpen] = React.useState(false);

    if (variant === "icon") {
        const trackName = track?.name ?? "";
        const base = clip ? clipLabel(clip.name, trackName) : t("midi_editor_source_empty");
        const label =
            clip && take && take.name && take.name !== clip.name
                ? tVars("midi_source_with_take", { source: base, take: take.name })
                : base;
        return (
            <Flex
                align="center"
                gap="1"
                style={{ flex: "0 0 auto" }}
                data-toolbar-control="midiSource"
            >
                <AppIconButton
                    ref={anchorRef}
                    className="shrink-0"
                    icon={<InputIcon />}
                    tooltip={label}
                    active={open}
                    emphasis="accent"
                    tabIndex={-1}
                    aria-haspopup="menu"
                    aria-expanded={open}
                    onClick={() => setOpen((value) => !value)}
                />
                <AppAnchoredMenu
                    open={open}
                    anchorRef={anchorRef}
                    menuRef={menuRef}
                    items={menuItems}
                    onClose={() => setOpen(false)}
                    ariaLabel={t("midi_editor_source")}
                />
            </Flex>
        );
    }

    return (
        <Flex
            align="center"
            gap="1"
            style={{ flex: "0 0 auto", minWidth: 0 }}
            data-toolbar-control="midiSource"
        >
            <span className="hs-type-muted">{t("midi_editor_source")}:</span>
            <AppSelect
                value={currentValue}
                onValueChange={selectClip}
                options={entries}
                ariaLabel={t("midi_editor_source")}
                fullWidth={false}
                density="compact"
                minWidth={160}
                className="max-w-[260px]"
            />
            {takeEntries.length > 1 ? (
                <>
                    {/* 名词在行内（S-12）：多 take 时它是第二个选择器，必须能直接读出。 */}
                    <span className="hs-type-muted">{t("midi_take")}:</span>
                    <AppSelect
                        value={takeId ?? ""}
                        onValueChange={(next) => runCommand("bindTake", next)}
                        options={takeEntries}
                        ariaLabel={t("midi_take")}
                        fullWidth={false}
                        density="compact"
                        minWidth={72}
                        className="max-w-[140px]"
                    />
                </>
            ) : null}
            {takeEntries.length > 1 && !isActiveTake ? (
                <AppIconButton
                    className="shrink-0"
                    icon={<CheckCircledIcon />}
                    tooltip={t("midi_take_activate")}
                    emphasis="accent"
                    tabIndex={-1}
                    data-toolbar-control="midiActivateTake"
                    onClick={activateTake}
                />
            ) : null}
        </Flex>
    );
}
