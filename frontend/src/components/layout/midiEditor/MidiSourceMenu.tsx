/**
 * MIDI 编辑器的**源**选择器：窗口只有一个，"里面是谁"由这里决定。
 *
 * # 为什么它在工具条里，而不在窗口标题里
 *
 * 窗口标题回答"这是什么窗口"（= 面板名）。一旦标题包含内容，就必须处理改名 / 多 take /
 * 重名 / 截断 / 五语言括号 —— 而每一个都是持久化陷阱：旧版本把派生标题写进了
 * `form.title`（用户改名位），于是"函数 · 函数"永远上屏，改多少遍派生逻辑都没用。
 *
 * # 数据来源
 *
 * 列表来自 `session.clips` 里 `resolveClipContentKind(clip) !== "audio"` 的片段，
 * 按轨道分组；选择只写 `session.midiEditorBinding`（会话级），不碰停靠布局。
 */

import React from "react";
import { Flex } from "@radix-ui/themes";
import { CursorArrowIcon } from "@radix-ui/react-icons";

import { AppIconButton, AppSelect } from "../../../ui";
import { useAppDispatch, useAppSelector } from "../../../app/hooks";
import { useI18n } from "../../../i18n/I18nProvider";
import { resolveClipContentKind } from "../../../utils/clipContentKind";
import {
    setMidiEditorBinding,
    setMidiEditorSettings,
} from "../../../features/session/sessionSlice";

/** 无绑定时的占位值：它必须出现在选项里，否则 Select 会显示空白。 */
const NONE_VALUE = "__hfs_midi_none__";

export function MidiSourceMenu() {
    const { t } = useI18n();
    const dispatch = useAppDispatch();
    const clips = useAppSelector((state) => state.session.clips);
    const tracks = useAppSelector((state) => state.session.tracks);
    const binding = useAppSelector((state) => state.session.midiEditorBinding);
    const followSelection = useAppSelector((state) => state.session.midiEditor.followSelection);

    const entries = React.useMemo(() => {
        const midiClips = clips.filter((clip) => resolveClipContentKind(clip) !== "audio");
        const trackName = (trackId: string) =>
            tracks.find((track) => track.id === trackId)?.name ?? "";
        /*
         * 【按轨道分组，但不提供"整轨 MIDI"】本轮不做多 item 同时编辑：一个源永远是
         * 一条 clip。分组只是让"同一个轨道上的三段"在长列表里挨在一起。
         */
        const grouped = new Map<string, typeof midiClips>();
        for (const clip of midiClips) {
            const key = trackName(clip.trackId) || clip.trackId;
            const list = grouped.get(key);
            if (list) list.push(clip);
            else grouped.set(key, [clip]);
        }
        const out: Array<{ value: string; label: string } | { separator: true }> = [];
        if (midiClips.length === 0) {
            return [{ value: NONE_VALUE, label: t("midi_editor_source_empty") }];
        }
        let first = true;
        for (const [group, list] of grouped) {
            if (!first) out.push({ separator: true });
            first = false;
            for (const clip of list) {
                const takeCount = clip.takes?.length ?? 0;
                const take = binding?.takeId
                    ? clip.takes?.find((entry) => entry.id === binding.takeId)
                    : null;
                const takeSuffix =
                    takeCount > 1 && take && take.name && take.name !== clip.name
                        ? ` (${take.name})`
                        : "";
                out.push({
                    value: clip.id,
                    label: `${group} / ${clip.name}${takeSuffix}`,
                });
            }
        }
        return out;
    }, [binding?.takeId, clips, t, tracks]);

    const currentValue =
        binding &&
        entries.some((entry) => !("separator" in entry) && entry.value === binding.clipId)
            ? binding.clipId
            : NONE_VALUE;

    return (
        <Flex align="center" gap="1" style={{ flex: "0 0 auto", minWidth: 0 }}>
            <AppSelect
                value={currentValue}
                onValueChange={(next) => {
                    if (next === NONE_VALUE) {
                        dispatch(setMidiEditorBinding(null));
                        return;
                    }
                    const clip = clips.find((entry) => entry.id === next);
                    if (!clip) return;
                    dispatch(
                        setMidiEditorBinding({
                            clipId: clip.id,
                            takeId: clip.activeTakeId ?? null,
                        }),
                    );
                }}
                options={entries}
                ariaLabel={t("midi_editor_source")}
                fullWidth={false}
                density="compact"
                minWidth={160}
                className="max-w-[260px]"
            />
            <AppIconButton
                className="shrink-0"
                icon={<CursorArrowIcon />}
                tooltip={t("midi_editor_follow_selection")}
                active={followSelection}
                emphasis="accent"
                tabIndex={-1}
                data-toolbar-control="midiFollowSelection"
                onClick={() =>
                    dispatch(setMidiEditorSettings({ followSelection: !followSelection }))
                }
            />
        </Flex>
    );
}
