// 时间轴 MIDI 导入 / 替换 / 导出与 Compose 联动。拆自 TimelinePanel。
import {
    setTrackStateRemote,
    importMidiAsClip,
    replaceMidiClipDataRemote,
    fetchTimeline,
    importMidiDirectRemote,
} from "../../../../features/session/sessionSlice";
import { openMidiEditor } from "../../../../features/midiEditor/openMidiEditor";
import { publishMidiNotice } from "../../../../features/timeline/midiImportNotice";
import { webApi } from "../../../../services/webviewApi";
import { hostMode } from "../../../../services/hostCapabilities";
import { coreApi } from "../../../../services/api/core";
import { paramsApi } from "../../../../services/api/params";
import { resolveRootTrackId } from "../../../../features/session/trackUtils";
import { isMidiTakeClip } from "../../../../utils/clipContentKind";
import { SCALE_NOTES } from "../../../../utils/musicalScales";
import type { TimelineSessionSlice } from "./useTimelineState";
import type { AppDispatch, RootState } from "../../../../app/store";
import React from "react";

type ReplaceMidiDialog = { open: boolean; clipId: string | null; midiPath: string | null };

type Deps = {
    dispatch: AppDispatch;
    /** 打开面板需要读 dock 的活动表单（与双击片段同一条三步路径）。 */
    getState: () => RootState;
    s: TimelineSessionSlice;
    sessionRef: React.MutableRefObject<TimelineSessionSlice>;
    midiClipTrackId: string | null;
    replaceMidiDialog: ReplaceMidiDialog;
    setReplaceMidiDialog: React.Dispatch<React.SetStateAction<ReplaceMidiDialog>>;
    splitMidiDialog: ReplaceMidiDialog;
    setSplitMidiDialog: React.Dispatch<React.SetStateAction<ReplaceMidiDialog>>;
};

export function useTimelineMidiActions({
    dispatch,
    getState,
    s,
    sessionRef,
    midiClipTrackId,
    replaceMidiDialog,
    setReplaceMidiDialog,
    splitMidiDialog,
    setSplitMidiDialog,
}: Deps) {
    const handleMidiClipImport = React.useCallback(
        (args: {
            trackIndices: number[];
            midiPath: string;
            clipboardGuid?: string;
            target: { trackId: string | null; startSec: number };
            options: {
                multiTrackMerge: boolean;
                closeLeadingGap: boolean;
                noteBpmMode: string;
                specifiedBpm?: number;
            };
        }) => {
            if (hostMode() === "plugin") {
                void webApi.importMidiAsHostTake(
                    args.midiPath,
                    args.trackIndices,
                    args.target.trackId ?? undefined,
                    args.target.startSec,
                    args.options.multiTrackMerge,
                    args.options.noteBpmMode,
                    args.options.specifiedBpm,
                    false,
                    args.clipboardGuid,
                    args.options.closeLeadingGap,
                    false,
                );
                return;
            }
            void dispatch(
                importMidiAsClip({
                    midiPath: args.midiPath,
                    trackIndices: args.trackIndices,
                    trackId: args.target.trackId,
                    startSec: args.target.startSec,
                    multiTrackMerge: args.options.multiTrackMerge,
                    noteBpmMode: args.options.noteBpmMode,
                    specifiedBpm: args.options.specifiedBpm,
                    clipboardGuid: args.clipboardGuid,
                    closeLeadingGap: args.options.closeLeadingGap,
                    asMidiTake: true,
                    midiPitchSource: false,
                }),
            );
        },
        [dispatch],
    );

    // ── Replace MIDI ──
    const handleReplaceMidiImport = React.useCallback(
        (args: {
            trackIndices: number[];
            midiPath: string;
            clipboardGuid?: string;
            options: {
                multiTrackMerge: boolean;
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
                    if (!result?.ok) return;
                    publishMidiNotice({ kind: "split", count: args.trackIndices.length });
                    return dispatch(fetchTimeline());
                })
                .finally(() => setSplitMidiDialog({ open: false, clipId: null, midiPath: null }));
        },
        [dispatch, splitMidiDialog.clipId, setSplitMidiDialog],
    );

    const openSplitMidiForClip = React.useCallback(
        (clipId: string) => {
            const clip = sessionRef.current.clips.find((item) => item.id === clipId);
            const midiPath = clip?.midiSourcePath ?? null;
            if (!midiPath) return;
            setSplitMidiDialog({ open: true, clipId, midiPath });
        },
        [sessionRef, setSplitMidiDialog],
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
            if (!result.ok) return false;
            /*
             * 导入之后**自动打开 MIDI 编辑器**：用户拖一个 .mid 进来的目的就是编辑它。
             * 走 `openMidiEditor` 的三步（写绑定 → openPanel → focusForm），与双击
             * 片段是同一条路径 —— 只写绑定不会让面板出现。
             */
            if (result.clipId) openMidiEditor(dispatch, getState, result.clipId);
            /*
             * 状态栏只报事实：导入了多少轨、多少音符。想再改主意 —— 角色转换、
             * 按轨道拆分 —— 都在片段自己的右键菜单里，不需要在导入后弹一张卡。
             */
            publishMidiNotice({
                kind: "import",
                tracks: result.trackCount,
                notes: result.notesCount,
            });
            return true;
        },
        [dispatch, getState],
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
        handleSplitMidiTracks,
        openReplaceMidiForClip,
        openSplitMidiForClip,
        midiClipRootTrackComposeEnabled,
        handleRequestEnableCompose,
        handleExportMidi,
    };
}
