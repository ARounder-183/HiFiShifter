// 时间轴 MIDI 导入 / 替换 / 导出与 Compose 联动。拆自 TimelinePanel。
import {
    setTrackStateRemote,
    importMidiAsClip,
    replaceMidiClipDataRemote,
    fetchTimeline,
    setMidiEditorBinding,
    importMidiDirectRemote,
} from "../../../../features/session/sessionSlice";
import { webApi } from "../../../../services/webviewApi";
import { hostMode } from "../../../../services/hostCapabilities";
import { coreApi } from "../../../../services/api/core";
import { paramsApi } from "../../../../services/api/params";
import { resolveRootTrackId } from "../../../../features/session/trackUtils";
import { isMidiTakeClip } from "../../../../utils/clipContentKind";
import { SCALE_NOTES } from "../../../../utils/musicalScales";
import type { TimelineSessionSlice } from "./useTimelineState";
import type { AppDispatch } from "../../../../app/store";
import React from "react";

type ReplaceMidiDialog = { open: boolean; clipId: string | null; midiPath: string | null };

type Deps = {
    dispatch: AppDispatch;
    s: TimelineSessionSlice;
    sessionRef: React.MutableRefObject<TimelineSessionSlice>;
    midiClipTrackId: string | null;
    midiClipStartSec: number;
    replaceMidiDialog: ReplaceMidiDialog;
    setReplaceMidiDialog: React.Dispatch<React.SetStateAction<ReplaceMidiDialog>>;
};

export function useTimelineMidiActions({
    dispatch,
    s,
    sessionRef,
    midiClipTrackId,
    midiClipStartSec,
    replaceMidiDialog,
    setReplaceMidiDialog,
}: Deps) {
    const handleMidiClipImport = React.useCallback(
        (result: {
            trackIndices: number[];
            notesCount: number;
            midiPath: string;
            fillGaps: boolean;
            multiTrackMerge?: boolean;
            noteBpmMode?: string;
            specifiedBpm?: number;
            importBpmAsProject?: boolean;
            clipboardGuid?: string;
            closeLeadingGap?: boolean;
            importAsTempoMap?: boolean;
            importTempo?: boolean;
            importTimeSignature?: boolean;
            importKeySignature?: boolean;
            midiRole?: "midi_take" | "pitch_reference";
        }) => {
            if (hostMode() === "plugin" && result.midiRole != null) {
                void webApi.importMidiAsHostTake(
                    result.midiPath,
                    result.trackIndices,
                    midiClipTrackId ?? undefined,
                    midiClipStartSec,
                    result.multiTrackMerge,
                    result.noteBpmMode,
                    result.specifiedBpm,
                    result.importBpmAsProject,
                    result.clipboardGuid,
                    result.closeLeadingGap,
                    result.midiRole,
                );
                return;
            }
            void dispatch(
                importMidiAsClip({
                    midiPath: result.midiPath,
                    trackIndices: result.trackIndices,
                    trackId: midiClipTrackId,
                    startSec: midiClipStartSec,
                    fillGaps: result.fillGaps || undefined,
                    multiTrackMerge: result.multiTrackMerge,
                    noteBpmMode: result.noteBpmMode,
                    specifiedBpm: result.specifiedBpm,
                    importBpmAsProject: result.importBpmAsProject,
                    clipboardGuid: result.clipboardGuid,
                    closeLeadingGap: result.closeLeadingGap,
                    importAsTempoMap: result.importAsTempoMap,
                    importTempo: result.importTempo,
                    importTimeSignature: result.importTimeSignature,
                    importKeySignature: result.importKeySignature,
                    midiRole: result.midiRole,
                }),
            );
        },
        [dispatch, midiClipTrackId, midiClipStartSec],
    );

    // ── Replace MIDI ──
    const handleReplaceMidiImport = React.useCallback(
        (result: {
            trackIndices: number[];
            notesCount: number;
            midiPath: string;
            fillGaps: boolean;
            multiTrackMerge?: boolean;
            noteBpmMode?: string;
            specifiedBpm?: number;
            importBpmAsProject?: boolean;
            closeLeadingGap?: boolean;
            clipboardGuid?: string;
        }) => {
            const clipId = replaceMidiDialog.clipId;
            if (!clipId) return;
            if (hostMode() === "plugin") {
                void webApi.replaceMidiAsHostTake(
                    clipId,
                    result.midiPath,
                    result.trackIndices,
                    result.clipboardGuid,
                    result.noteBpmMode,
                    result.specifiedBpm,
                    result.importBpmAsProject,
                    result.closeLeadingGap,
                );
                setReplaceMidiDialog({ open: false, clipId: null, midiPath: null });
                return;
            }
            const target = sessionRef.current.clips.find((clip) => clip.id === clipId);
            if (target?.midiRole === "midi_take") {
                void paramsApi
                    .replaceMidiTake({
                        clipId,
                        midiPath: result.midiPath,
                        trackIndices: result.trackIndices,
                        noteBpmMode: result.noteBpmMode,
                        specifiedBpm: result.specifiedBpm,
                        importMidiBpmAsProject: result.importBpmAsProject,
                        clipboardGuid: result.clipboardGuid,
                        closeLeadingGap: result.closeLeadingGap,
                    })
                    .then(() => void dispatch(fetchTimeline()));
                setReplaceMidiDialog({ open: false, clipId: null, midiPath: null });
                return;
            }
            void dispatch(
                replaceMidiClipDataRemote({
                    clipId,
                    midiPath: result.midiPath,
                    trackIndices: result.trackIndices,
                    fillGaps: result.fillGaps || undefined,
                    noteBpmMode: result.noteBpmMode,
                    specifiedBpm: result.specifiedBpm,
                    importMidiBpmAsProject: result.importBpmAsProject,
                    closeLeadingGap: result.closeLeadingGap,
                }),
            );
            setReplaceMidiDialog({ open: false, clipId: null, midiPath: null });
        },
        [dispatch, replaceMidiDialog.clipId, sessionRef, setReplaceMidiDialog],
    );

    /**
     * **没有对话框**的 MIDI 导入（拖放 / 菜单 / 文件浏览器的默认路径）。
     *
     * 旧流程要先回答五个问题才肯落下一个片段。现在默认值全部集中在
     * `MIDI_DIRECT_IMPORT`，轨道集取"文件里所有含音符的轨道"，角色是
     * `midi_take` —— 角色是一个**内容**属性，随时可以在片段右键菜单里改。
     *
     * @returns 是否真的导入了（文件里没有音符时 false，不会建出空片段）。
     */
    const handleDirectMidiImport = React.useCallback(
        async (midiPath: string, trackId: string | null, startSec: number) => {
            const result = await dispatch(
                importMidiDirectRemote({ midiPath, trackId, startSec }),
            ).unwrap();
            /*
             * 导入之后**自动打开 MIDI 编辑器**：用户拖一个 .mid 进来的目的就是编辑它。
             * 片段已经被 fulfilled reducer 选中（`selectedClipId`），这里只补绑定。
             */
            if (result.clipId)
                dispatch(setMidiEditorBinding({ clipId: result.clipId, takeId: null }));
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
        if (!midiClipTrackId) return true;
        const rootId = resolveRootTrackId(s.tracks, midiClipTrackId);
        if (!rootId) return true;
        const rootTrack = s.tracks.find((t) => t.id === rootId);
        return rootTrack?.composeEnabled ?? true;
    }, [midiClipTrackId, s.tracks]);

    const handleRequestEnableCompose = React.useCallback(() => {
        if (!midiClipTrackId) return;
        const rootId = resolveRootTrackId(s.tracks, midiClipTrackId);
        if (!rootId) return;
        dispatch(
            setTrackStateRemote({
                trackId: rootId,
                composeEnabled: true,
            }),
        );
    }, [dispatch, midiClipTrackId, s.tracks]);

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
            if (single && isMidiTakeClip(single)) {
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
        [sessionRef],
    );

    return {
        handleMidiClipImport,
        handleDirectMidiImport,
        handleReplaceMidiImport,
        openReplaceMidiForClip,
        midiClipRootTrackComposeEnabled,
        handleRequestEnableCompose,
        handleExportMidi,
    };
}
