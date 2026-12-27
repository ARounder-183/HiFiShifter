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
import { SCALE_NOTES } from "../../../../utils/musicalScales";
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
            const saveResult = await coreApi.pickMidiOutputPath();
            if (!saveResult.ok || saveResult.canceled || !saveResult.path) return;

            const s = sessionRef.current;
            const single = clipIds.length === 1 ? s.clips.find((c) => c.id === clipIds[0]) : null;
            // 【插件里也要能导出】MIDI Take 的导出是纯数据变换（读音符 → 写 .mid），
            // 不碰宿主任何写接口；此前按 `!isPluginMode()` 整段跳过，于是插件里点
            // 「导出 MIDI」会落到"音高曲线导出"那条路，而 MIDI Take 没有可压平的
            // 曲线 —— 结果是一个空文件或一条错误。
            /*
             * 【判据是"这条 Clip 里有没有 MIDI Take"】混合 Take 的 Clip 在 active 是
             * 音频时，旧判据会落到"按音高曲线导出"那条路 —— 用户点的是「导出 MIDI」，
             * 拿到的却是一段曲线（或者空文件）。
             *
             * 【为什么要先切 active】内核的 `export_midi_take` 读的是 Clip 上的
             * MIDI Take（= active 的那一条），没有"按 takeId 导出"的入口。因此这里
             * 先把要导出的 MIDI Take 切成 active —— 与用户手动切一次完全同一条路径，
             * 同样是一条可撤销的编辑。
             */
            if (single && clipHasMidiTake(single)) {
                const midiTake = resolveActiveMidiTake(single);
                if (midiTake && single.activeTakeId !== midiTake.id) {
                    await dispatch(
                        setClipActiveTakeRemote({ clipId: single.id, takeId: midiTake.id }),
                    );
                }
                await paramsApi.exportMidiTake(single.id, saveResult.path);
                return;
            }
            const clipsMap = new Map(s.clips.map((c) => [c.id, c]));
            const trackMap = new Map(s.tracks.map((t) => [t.id, t]));

            const entries: Array<{
                trackId: string;
                rootTrackId: string;
                name: string;
                startSec: number;
                endSec: number;
                clipId?: string;
            }> = [];
            const seenComposeRoots = new Set<string>();

            for (const id of clipIds) {
                const clip = clipsMap.get(id);
                if (!clip) continue;
                const rootId = resolveRootTrackId(s.tracks, clip.trackId);
                if (!rootId) continue;
                const rootTrack = trackMap.get(rootId);
                const isComposeEnabled = rootTrack?.composeEnabled ?? false;

                if (isComposeEnabled) {
                    // Compose 轨道：按 rootTrackId 去重（共享 track 级音高数据）
                    if (seenComposeRoots.has(rootId)) continue;
                    seenComposeRoots.add(rootId);
                }

                const track = trackMap.get(clip.trackId);
                entries.push({
                    trackId: clip.trackId,
                    rootTrackId: rootId,
                    name: track?.name ?? clip.name,
                    startSec: clip.startSec,
                    endSec: clip.startSec + clip.lengthSec,
                    ...(isComposeEnabled ? {} : { clipId: clip.id }),
                });
            }

            if (entries.length === 0) return;

            const scaleNotes =
                SCALE_NOTES[(s.project?.baseScale as keyof typeof SCALE_NOTES) ?? "C"] ??
                SCALE_NOTES.C;

            await paramsApi.exportPitchToMidi({
                outputPath: saveResult.path,
                tracks: entries,
                bpm: s.bpm,
                beatsPerBar: s.project?.beatsPerBar ?? 4,
                baseScale: s.project?.baseScale ?? "C",
                projectScaleNotes: scaleNotes,
            });
        },
        [dispatch, sessionRef],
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
