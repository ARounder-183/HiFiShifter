/**
 * MIDI 编辑器的**目标**按钮：这一排唯一的"我们在编辑什么"。
 *
 * # 为什么是一个面包屑，而不是两个下拉
 *
 * 旧实现把"片段"与"Take"拆成两个选择器（再加一枚"设为活动 Take"）。用户要在
 * 两个控件之间拼出"我现在编辑的是哪一条"，而两者其实是**同一件事的三个层级**：
 * 轨道 › 片段 › Take。一个面包屑把这件事说完整，也把工具条的控件数从 13 降到 10。
 *
 * # 为什么它同时是**唯一**的换源入口
 *
 * 菜单里有：同一 Clip 的 Take、其它 MIDI Clip（按轨道分组）、"设为活动 Take"、
 * "跟随选择"。这四件事都是"目标是谁"，而一个控件只能有一个家 —— 分成两个下拉时，
 * "换片段"与"换 Take"会在两个不同的地方各写一份绑定。
 *
 * # 为什么两种形态都常挂载
 *
 * 窄面板下面包屑读不出来（实测被压到约 120px），于是让位档位到 3 时换成图标形态：
 * 完整路径进 tooltip 与菜单。换目标是编辑器的入口，任何宽度下都必须可达 ——
 * 因此两种形态都由 `ToolbarSlot` 常挂载、只改 `display`。
 *
 * # 只读不写"状态片"，写锁图标
 *
 * 绑定在**非活动** Take 上时，宿主只允许写活动 take，整个编辑器变成只读。此前
 * 那里挂一片"只读"文字；现在面包屑末尾多一枚锁，tooltip 说明原因。一个状态一个
 * 记号，不再在一排按钮中间塞一段文字。
 *
 * # 文案一律走模板键
 *
 * 层级之间的分隔符各语系不同，因此三者组合**不得**在组件里用 `+` 拼
 * （见 i18n 风格指南 §3.3）。
 */
import React from "react";
import { Flex } from "@radix-ui/themes";
import { ChevronDownIcon, InputIcon, LockClosedIcon } from "@radix-ui/react-icons";

import { AppAnchoredMenu, AppButton, AppIconButton, type AppMenuItemSpec } from "../../../ui";
import { useAppSelector } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import { canReadHostMidi, isPluginMode } from "../../../services/hostCapabilities";
import { listMidiTakes } from "../../../utils/takeContentKind";
import { buildMidiSourceEntries, NONE_VALUE } from "./midiSourceEntries";
import {
    isInternalMidiName,
    midiClipDisplayName,
    midiTakeDisplayName,
    midiTrackDisplayName,
} from "./midiDisplayName";
import type { MidiRunCommand } from "./midiCommandSpecs";

/** 面包屑的两种形态（由让位档位决定，见模块头）。 */
export type MidiTargetVariant = "breadcrumb" | "icon";

export function MidiTargetButton({
    variant,
    runCommand,
}: {
    readonly variant: MidiTargetVariant;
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

    /*
     * 【为什么"活动 Take"要在这里出现】宿主（REAPER / ARA）只允许写**活动 take**：
     * 切到非活动 take 时整个编辑器变成只读，而把某条 take 变成活动的入口在这里 ——
     * 用户在这个面板里看到一个只读的 take，必须能在同一个地方让它可写。切换本身走
     * `setClipActiveTakeRemote`（带落库与撤销步），不能只改本地绑定。
     */
    const isActiveTake = clip == null || takeId == null || takeId === clip.activeTakeId;
    const entries = React.useMemo(
        () => buildMidiSourceEntries({ clips, tracks, t, tVars }),
        [clips, t, tVars, tracks],
    );

    const currentValue =
        binding &&
        entries.some((entry) => !("separator" in entry) && entry.value === binding.clipId)
            ? binding.clipId
            : NONE_VALUE;

    /*
     * Take 子菜单只列 **MIDI Take**：这个编辑器编辑的是 MIDI，把音频 Take 列进来
     * 只会让用户点进一块空画布。
     */
    const midiTakes = React.useMemo(() => listMidiTakes(clip), [clip]);
    const takeEntries = React.useMemo(
        () =>
            midiTakes.map((entry, index) => ({
                value: entry.id,
                label: midiTakeDisplayName(entry, index, tVars),
            })),
        [midiTakes, tVars],
    );

    /** 面包屑上的一整行：轨道 › 片段 › Take（含"没有目标"的空态）。 */
    const breadcrumb = React.useMemo(() => {
        if (!clip) {
            /*
             * 【插件里"没有目标"分两种】宿主根本没有 MIDI 接口时，说"没有可编辑的
             * MIDI 片段"会把用户引向"去建一个片段"——而他建不出来。非 ARA 形态
             * 因此必须说清"这个宿主没有可用的 MIDI 目标"。
             */
            return isPluginMode() && !canReadHostMidi()
                ? t("midi_host_midi_unavailable")
                : t("midi_editor_source_empty");
        }
        const trackIndex = tracks.findIndex((entry) => entry.id === clip.trackId);
        const clipIndex = clips.findIndex((entry) => entry.id === clip.id);
        const trackLabel = midiTrackDisplayName(track, trackIndex < 0 ? null : trackIndex, tVars);
        const clipLabel = midiClipDisplayName(clip, clipIndex < 0 ? null : clipIndex, tVars);
        /*
         * 【第三段只在"确实有第二个名字"时出现】单 Take 的片段不需要把 Take 名
         * 再念一遍；无名 Take 也不该编一个序号来冒充身份。用户要选 Take 时，
         * 菜单里仍然有完整清单。
         */
        if (take && !isInternalMidiName(take.name) && take.name.trim() !== clip.name.trim()) {
            return tVars("midi_target_breadcrumb", {
                track: trackLabel,
                clip: clipLabel,
                take: midiTakeDisplayName(take, midiTakes.indexOf(take), tVars),
            });
        }
        return tVars("midi_target_breadcrumb_no_take", { track: trackLabel, clip: clipLabel });
    }, [clip, clips, midiTakes, t, tVars, take, track, tracks]);

    /* 菜单：片段清单（单选）+ Take 子菜单 + 设为活动 + 跟随选择。 */
    const menuItems: AppMenuItemSpec[] = React.useMemo(() => {
        const items: AppMenuItemSpec[] = [];
        if (clip) {
            items.push({
                key: "target-current",
                label: breadcrumb,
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
                onSelect: () => runCommand("activateTake", takeId ?? ""),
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
        breadcrumb,
        clip,
        currentValue,
        entries,
        followSelection,
        isActiveTake,
        runCommand,
        t,
        takeEntries,
        takeId,
    ]);

    const anchorRef = React.useRef<HTMLButtonElement | null>(null);
    const menuRef = React.useRef<HTMLDivElement | null>(null);
    const [open, setOpen] = React.useState(false);

    /** 只读记号：绑定在非活动 Take 上时，宿主不会接受写入。 */
    const readonly = clip != null && !isActiveTake;

    const lock = readonly ? (
        <LockClosedIcon
            aria-label={t("midi_readonly_badge_hint")}
            data-hs-midi-readonly="1"
            style={{ flex: "0 0 auto", opacity: 0.75 }}
        />
    ) : null;

    if (variant === "icon") {
        return (
            <Flex
                align="center"
                gap="1"
                style={{ flex: "0 0 auto" }}
                data-toolbar-control="midiTarget"
            >
                <AppIconButton
                    ref={anchorRef}
                    className="shrink-0"
                    icon={<InputIcon />}
                    tooltip={breadcrumb}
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
                    ariaLabel={t("midi_editor_target")}
                />
            </Flex>
        );
    }

    return (
        <Flex
            align="center"
            gap="1"
            style={{ flex: "0 1 auto", minWidth: 0 }}
            data-toolbar-control="midiTarget"
        >
            <AppButton
                ref={anchorRef}
                intent="subtle"
                size="sm"
                className="min-w-0 shrink"
                /*
                 * 走项目自己的 tooltip 通道（`data-tooltip` → AppTooltip），不用浏览器原生
                 * `title`：原生气泡延迟 ~1s、不可换主题、也不受禁用态控制。面包屑本身
                 * 已经写在按钮里，这一条只是给被截断的尾巴一个完整读数。
                 */
                data-tooltip={breadcrumb}
                aria-haspopup="menu"
                aria-expanded={open}
                aria-label={t("midi_editor_target")}
                data-hs-midi-target={readonly ? "readonly" : "writable"}
                onClick={() => setOpen((value) => !value)}
            >
                <span className="truncate">{breadcrumb}</span>
                <ChevronDownIcon aria-hidden="true" style={{ flex: "0 0 auto", opacity: 0.7 }} />
            </AppButton>
            {lock}
            <AppAnchoredMenu
                open={open}
                anchorRef={anchorRef}
                menuRef={menuRef}
                items={menuItems}
                onClose={() => setOpen(false)}
                ariaLabel={t("midi_editor_target")}
            />
        </Flex>
    );
}
