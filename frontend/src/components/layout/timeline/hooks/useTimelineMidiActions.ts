// 时间轴 MIDI 导入 / 替换 / 导出与 Compose 联动。拆自 TimelinePanel。
import {
    setTrackStateRemote,
    replaceMidiClipDataRemote,
    fetchTimeline,
    importMidiDirectRemote,
    setClipActiveTakeRemote,
} from "../../../../features/session/sessionSlice";
import { webApi } from "../../../../services/webviewApi";
import { hostMode } from "../../../../services/hostCapabilities";
import { coreApi } from "../../../../services/api/core";
import { paramsApi } from "../../../../services/api/params";
import { resolveRootTrackId } from "../../../../features/session/trackUtils";
import { clipHasMidiTake, resolveActiveMidiTake } from "../../../../utils/takeContentKind";
import { resolveMidiClipSourcePath } from "../../../../features/midiEditor/pitchSourceTarget";
import { notifyPanel } from "../../../../utils/appNoticeBus";
import type { MessageKey } from "../../../../i18n/messages";
import {
    buildPitchMidiExportDraftFromClips,
    type PitchMidiExportDraft,
} from "../../pitchMidiExport/pitchMidiExportDraft";
import type { TimelineSessionSlice } from "./useTimelineState";
import type { AppDispatch } from "../../../../app/store";
import React from "react";

type ReplaceMidiDialog = { open: boolean; clipId: string | null; midiPath: string | null };

type Deps = {
    dispatch: AppDispatch;
    s: TimelineSessionSlice;
    sessionRef: React.MutableRefObject<TimelineSessionSlice>;
    replaceMidiDialog: ReplaceMidiDialog;
    setReplaceMidiDialog: React.Dispatch<React.SetStateAction<ReplaceMidiDialog>>;
    splitMidiDialog: ReplaceMidiDialog;
    setSplitMidiDialog: React.Dispatch<React.SetStateAction<ReplaceMidiDialog>>;
    t: (key: MessageKey) => string;
    setPitchMidiExportDraft: React.Dispatch<React.SetStateAction<PitchMidiExportDraft | null>>;
};

export function useTimelineMidiActions({
    dispatch,
    s,
    sessionRef,
    replaceMidiDialog,
    setReplaceMidiDialog,
    splitMidiDialog,
    setSplitMidiDialog,
    t,
    setPitchMidiExportDraft,
}: Deps) {
    // ── Replace MIDI ──
    const handleReplaceMidiImport = React.useCallback(
        (args: {
            trackIndices: number[];
            midiPath: string;
            clipboardGuid?: string;
            options: {
                closeLeadingGap: boolean;
                noteBpmMode: string;
                specifiedBpm?: number;
            };
        }) => {
            const clipId = replaceMidiDialog.clipId;
            if (!clipId) return;
            if (hostMode() === "plugin") {
                void webApi.replaceMidiAsHostTake(
                    clipId,
                    args.midiPath,
                    args.trackIndices,
                    args.clipboardGuid,
                    args.options.noteBpmMode,
                    args.options.specifiedBpm,
                    false,
                    args.options.closeLeadingGap,
                );
                setReplaceMidiDialog({ open: false, clipId: null, midiPath: null });
                return;
            }
            const target = sessionRef.current.clips.find((clip) => clip.id === clipId);
            if (target?.midiContentKind === "midi_take") {
                void paramsApi
                    .replaceMidiTake({
                        clipId,
                        midiPath: args.midiPath,
                        trackIndices: args.trackIndices,
                        noteBpmMode: args.options.noteBpmMode,
                        specifiedBpm: args.options.specifiedBpm,
                        importMidiBpmAsProject: false,
                        clipboardGuid: args.clipboardGuid,
                        closeLeadingGap: args.options.closeLeadingGap,
                    })
                    .then(() => void dispatch(fetchTimeline()));
                setReplaceMidiDialog({ open: false, clipId: null, midiPath: null });
                return;
            }
            void dispatch(
                replaceMidiClipDataRemote({
                    clipId,
                    midiPath: args.midiPath,
                    trackIndices: args.trackIndices,
                    noteBpmMode: args.options.noteBpmMode,
                    specifiedBpm: args.options.specifiedBpm,
                    importMidiBpmAsProject: false,
                    closeLeadingGap: args.options.closeLeadingGap,
                }),
            );
            setReplaceMidiDialog({ open: false, clipId: null, midiPath: null });
        },
        [dispatch, replaceMidiDialog.clipId, sessionRef, setReplaceMidiDialog],
    );

    // ── Split MIDI by tracks ──
    const handleSplitMidiTracks = React.useCallback(
        (args: { trackIndices: number[]; sourceClipId?: string | null }) => {
            const clipId = args.sourceClipId ?? splitMidiDialog.clipId;
            if (!clipId || args.trackIndices.length === 0) return;
            void paramsApi
                .splitMidiClipTracks(clipId, args.trackIndices)
                .then((result) => {
                    if (!result?.ok) {
                        notifyPanel(t("midi_split_tracks_failed"), {
                            tone: "danger",
                            holdMs: 0,
                            detail: String(result?.error ?? ""),
                        });
                        return;
                    }
                    return dispatch(fetchTimeline());
                })
                .finally(() => setSplitMidiDialog({ open: false, clipId: null, midiPath: null }));
        },
        [dispatch, splitMidiDialog.clipId, setSplitMidiDialog, t],
    );

    const openSplitMidiForClip = React.useCallback(
        (clipId: string) => {
            const clip = sessionRef.current.clips.find((item) => item.id === clipId);
            const midiPath = resolveMidiClipSourcePath(clip);
            if (!midiPath) {
                notifyPanel(t("midi_split_tracks_failed"), {
                    tone: "danger",
                    holdMs: 0,
                    detail: "midi_split_source_missing",
                });
                return;
            }
            setSplitMidiDialog({ open: true, clipId, midiPath });
        },
        [sessionRef, setSplitMidiDialog, t],
    );

    /**
     * **没有对话框**的 MIDI 导入（拖放 / 菜单 / 文件浏览器的默认路径）。
     *
     * 旧流程要先回答五个问题才肯落下一个片段。现在默认值全部集中在
     * `MIDI_DIRECT_IMPORT`，轨道集取"文件里所有含音符的轨道"，角色是
     * `midi_take` —— 角色是一个**内容**属性，随时可以在片段右键菜单里改。
     *
     * 【为什么导入后**不**打开 MIDI 编辑器】导入的反馈是"片段出现在时间轴上"。
     * 自动打开会丢掉用户当前的布局与焦点，而用户并没有要求编辑 —— REAPER 导入
     * MIDI 也不会打开编辑器。想编辑就双击那条片段。
     *
     * @returns 是否真的导入了（文件里没有音符时 false，不会建出空片段）。
     */
    const handleDirectMidiImport = React.useCallback(
        async (midiPath: string, trackId: string | null, startSec: number) => {
            const result = await dispatch(
                importMidiDirectRemote({ midiPath, trackId, startSec }),
            ).unwrap();
            return result.ok;
        },
        [dispatch],
    );

    const openReplaceMidiForClip = React.useCallback(
        async (clipId: string) => {
            const picked = await webApi.openMidiDialog();
            if (!picked.ok || picked.canceled || !picked.path) return;
            setReplaceMidiDialog({ open: true, clipId, midiPath: picked.path });
        },
        [setReplaceMidiDialog],
    );

    const midiClipRootTrackComposeEnabled = React.useMemo(() => {
        const trackId = s.selectedTrackId;
        if (!trackId) return true;
        const rootId = resolveRootTrackId(s.tracks, trackId);
        if (!rootId) return true;
        const rootTrack = s.tracks.find((t) => t.id === rootId);
        return rootTrack?.composeEnabled ?? true;
    }, [s.selectedTrackId, s.tracks]);

    const handleRequestEnableCompose = React.useCallback(() => {
        const trackId = s.selectedTrackId;
        if (!trackId) return;
        const rootId = resolveRootTrackId(s.tracks, trackId);
        if (!rootId) return;
        dispatch(
            setTrackStateRemote({
                trackId: rootId,
                composeEnabled: true,
            }),
        );
    }, [dispatch, s.selectedTrackId, s.tracks]);

    const handleExportMidi = React.useCallback(
        async (clipIds: string[]) => {
            const s = sessionRef.current;
            const single = clipIds.length === 1 ? s.clips.find((c) => c.id === clipIds[0]) : null;
            // 【插件里也要能导出】MIDI Take 的导出是纯数据变换（读音符 → 写 .mid），
            // 不碰宿主任何写接口，因此保留直接导出，不进入音高线导出弹窗。
            if (single && clipHasMidiTake(single)) {
                const saveResult = await coreApi.pickMidiOutputPath();
                if (!saveResult.ok || saveResult.canceled || !saveResult.path) return;
                const midiTake = resolveActiveMidiTake(single);
                if (midiTake && single.activeTakeId !== midiTake.id) {
                    await dispatch(
                        setClipActiveTakeRemote({ clipId: single.id, takeId: midiTake.id }),
                    );
                }
                await paramsApi.exportMidiTake(single.id, saveResult.path);
                return;
            }

            const draft = buildPitchMidiExportDraftFromClips(s, clipIds);
            if (!draft) return;
            setPitchMidiExportDraft(draft);
        },
        [dispatch, sessionRef, setPitchMidiExportDraft],
    );

    return {
        handleDirectMidiImport,
        handleReplaceMidiImport,
        handleSplitMidiTracks,
        openReplaceMidiForClip,
        openSplitMidiForClip,
        midiClipRootTrackComposeEnabled,
        handleRequestEnableCompose,
        handleExportMidi,
    };
}
