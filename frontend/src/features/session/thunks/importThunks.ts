import { createAsyncThunk } from "@reduxjs/toolkit";
import { webApi } from "../../../services/webviewApi";
import { fileBrowserApi } from "../../../services/api";
import { isVideoFilePath } from "../../../components/layout/timeline/dnd";
import {
    checkpointHistory,
    applyTimelinePayload,
    importPendingAdded,
    importReady,
    setAudioPath,
    type SessionState,
} from "../sessionSlice";

import { addTrackRemote, setClipStateRemote } from "./timelineThunks";
import {
    currentImportGeneration,
    isImportCancelled,
    registerImportRun,
} from "./importCancellation";
import {
    autoFadeSnapshot,
    computeAutoCrossfadeFromPayload,
    persistAutoFadeUpdates,
} from "../../../components/layout/timeline/hooks/autoCrossfade";
import { computeClipNormalizationGain } from "../clipNormalization";
import { trackNameForMedia } from "../mediaTrackName";
import { waveformMipmapStore } from "../../../utils/waveformMipmapStore";
import {
    canCreateLocalMidi,
    hostMode,
    isPluginMode,
    midiTarget,
} from "../../../services/hostCapabilities";
import { paramsApi } from "../../../services/api/params";
import {
    MIDI_DIRECT_IMPORT,
    planMidiDirectImport,
    type MidiDirectImportOptions,
} from "../../timeline/midiImport";
import { getPluginHost } from "../../../services/pluginHost";
import { reportFrontendError } from "../../../services/frontendErrorLog";
import type { TimelineResult } from "../../../types/api";
import { setFolderImportProgress } from "../interactionSlice";

/**
 * finally 里收尾 undo 组：主结果（成功返回或 rejectWithValue）已经定了，
 * 收尾失败不能再向上传播顶掉它 —— 但 `void` 直接丢弃会让 rejection 变成
 * unhandledrejection（只剩一条控制台噪音，undo 组可能真的没关上）。
 * 统一上报到前端错误日志，既保留"不吞主结果"的语义，又让失败可见。
 */
function endUndoGroupQuietly(): void {
    void webApi.endUndoGroup().catch((err) => {
        reportFrontendError("end_undo_group_failed", err);
    });
}

/** 插件多文件依原GUI模式导入；每次确认宿主ARA返回的确切new clip，不按位置猜目标。 */
async function importHostBatch(args: {
    inputs: Array<string | File>;
    mode: "across-time" | "across-tracks";
    trackId?: string | null;
    startSec: number;
    getSession: () => SessionState;
    publish: (timeline: TimelineResult) => void;
    cancelled: () => boolean;
}) {
    if (args.inputs.length > 512) throw new Error("Host import batch exceeds 512 clips");
    const roots = args.getSession().tracks.filter((track) => !track.parentId);
    const first = args.trackId
        ? Math.max(
              0,
              roots.findIndex((track) => track.id === args.trackId),
          )
        : 0;
    let track: string | null | undefined = args.trackId;
    let cursor = args.startSec;
    let last: TimelineResult | undefined;
    const newClipIds: string[] = [];
    await webApi.beginUndoGroup("import_media");
    try {
        for (let i = 0; i < args.inputs.length; i++) {
            if (args.cancelled()) break;
            if (args.mode === "across-tracks")
                track = args.trackId === null ? null : (roots[first + i]?.id ?? null);
            if (i === 0 && roots.length === 0 && track === null) track = undefined;
            const input = args.inputs[i];
            const before = new Set(args.getSession().clips.map((clip) => clip.id));
            const timeline =
                typeof input === "string"
                    ? await webApi.importAudioItem(input, track, cursor)
                    : await getPluginHost()!.invoke<TimelineResult>(
                          "import_native_audio_file",
                          { trackId: track, startSec: cursor },
                          [input],
                      );
            if (!timeline.ok) throw new Error("host audio import failed");
            const exact = (timeline as TimelineResult & { imported_clip_id?: string })
                .imported_clip_id;
            const clip = timeline.clips?.find((clip) =>
                exact ? clip.id === exact : !before.has(clip.id),
            );
            if (!clip) throw new Error("host import returned no matching clip");
            newClipIds.push(clip.id);
            last = timeline;
            args.publish(timeline);
            if (args.mode === "across-time") {
                track = clip.track_id;
                cursor = clip.start_sec + clip.length_sec;
            }
        }
    } finally {
        // 【不能 await】主循环的失败才是要上报的主结果；end_undo_group 若在此刻
        // 拒绝（终端会话 / IPC 断开），await 会把它顶到调用方，把真正的失败原因
        // 换成收尾噪声 —— 与本文件 `endUndoGroupQuietly` 的语义对齐（其余 thunk
        // 全部走它，只有这一处漏了）。
        endUndoGroupQuietly();
    }
    return args.cancelled()
        ? { ok: true, canceled: true, newClipIds }
        : { ok: true, imported: last, newClipIds, preservePlayhead: true };
}

type RawTimelineClip = {
    id?: string;
    track_id?: string;
    start_sec?: number;
    length_sec?: number;
    fade_in_sec?: number;
    fade_out_sec?: number;
};

/** `addTrackRemote` 的返回形状（只取"解析新轨道 id"需要的字段）。 */
interface AddedTrackResult {
    tracks: Array<{ id: string }>;
    selected_track_id?: string | null;
}

/** `createTrackForImport` 需要的派发能力（与既有 thunk 内部 dispatch 的用法一致）。 */
type TrackDispatch = (action: ReturnType<typeof addTrackRemote>) => {
    unwrap: () => Promise<AddedTrackResult>;
};

/**
 * 从"调用前后的 track id 差集"里解析出真正新建的那条轨道的 id。
 *
 * 三级回落与各处既有写法一致：差集 → 后端选中的新轨道 → 列表末位。
 */
function resolveCreatedTrackId(
    added: AddedTrackResult,
    beforeIds: ReadonlySet<string>,
): string | null {
    return (
        added.tracks.find((track) => !beforeIds.has(track.id))?.id ??
        added.selected_track_id ??
        added.tracks[added.tracks.length - 1]?.id ??
        null
    );
}

/**
 * 为一次**媒体文件导入**新建一条根轨道。
 *
 * 【为什么命名在这里】需求：导入媒体文件需要新建轨道时，轨道名 = 落到这条轨道上的
 * **第一个**媒体文件的主名（去扩展名）。把命名收进这个辅助函数，六处建轨点就
 * 不可能各写各的（此前一律 `name: undefined`，落成后端的 "Track"）。
 *
 * 【为什么只服务导入】工程里其它建轨行为（Ctrl+T、时间轴「新建轨道」、轨道复制、
 * clip 拖拽到空白处新建、粘贴、MIDI 导入）不经过这里，仍沿用后端的 "Track"。
 *
 * @param nameFromFile 落到这条轨道上的第一个媒体文件的路径或裸文件名；缺省时
 *   沿用后端默认名（目前只有不需要命名的路径会这样调）。
 * @returns 新轨道的 id；派发失败或拿不到 id 时为 `null`（由调用方决定拒绝还是跳过）。
 */
async function createTrackForImport(args: {
    dispatch: TrackDispatch;
    getState: () => unknown;
    nameFromFile?: string | null;
}): Promise<string | null> {
    const { dispatch, getState, nameFromFile } = args;
    const beforeIds = new Set(
        (getState() as { session: SessionState }).session.tracks.map((track) => track.id),
    );
    try {
        const added = await dispatch(
            addTrackRemote({
                name: nameFromFile ? trackNameForMedia(nameFromFile) : undefined,
                parentTrackId: null,
            }),
        ).unwrap();
        return resolveCreatedTrackId(added, beforeIds);
    } catch {
        return null;
    }
}

async function syncAutoCrossfadeFromLatestTimeline(args: {
    dispatch: (action: unknown) => Promise<unknown> & { unwrap: () => Promise<unknown> };
    getState: () => unknown;
    newClipIds: string[];
    /**
     * 已经取到、且**确实包含**本次导入那几条 clip 的一份快照。
     *
     * 【为什么要有这一格】待定转正那条路在调这里之前刚取过一次时间线（那一刻才有
     * `source_path`）。不传就等于同一次转正里连取两次同一份快照 —— 多一次往返，
     * 也可能让两次取到的东西不一样（转正本身就在改图）。立即成功那条路**不传**:
     * 回执里的 `clips` 是"导入请求的回声"，不是"现在的时间线"，不能当它用。
     */
    latest?: unknown;
}) {
    const { dispatch, getState, newClipIds } = args;
    if (newClipIds.length === 0) {
        return null;
    }

    const session = (getState() as { session: SessionState }).session;
    if (!session.autoCrossfadeEnabled) {
        return null;
    }

    // 【善后不许反咬导入本体】走到这里时媒体已经落到后端，本函数只是锦上添花的
    // 自动交叉淡化。时间线重取的任何失败（IPC 出错、旧后端 / 错误形态的回执缺
    // `clips` 字段）都不能让 thunk 在导入成功之后拒绝 —— 用户会看到「导入失败」，
    // 而片段明明已经在时间轴上。整段用 try/catch 收口：失败返回 null，调用方的
    // `latestTimeline ?? imported` 回退会接管（淡化已由 setClipStateRemote 各自
    // 应用，UI 最多短暂显示淡化前状态，等下一次后端回声自然对齐）。
    try {
        const latestTimeline = args.latest ?? (await webApi.getTimelineState());
        const allClips = (latestTimeline as { clips?: RawTimelineClip[] }).clips ?? [];
        // 插件导入回执已确认新item；不能用更早的读快照把它从GUI再次删掉。
        if (isPluginMode() && newClipIds.some((id) => !allClips.some((clip) => clip.id === id)))
            return null;
        const fadeUpdates = computeAutoCrossfadeFromPayload(allClips, newClipIds);
        if (fadeUpdates.length > 0) {
            // 导入后的自动交叉淡化同样**整批一次写回**（见 persistAutoFadeUpdates）。
            await persistAutoFadeUpdates(fadeUpdates, dispatch as never, {
                checkpoint: false,
                previous: autoFadeSnapshot(
                    session,
                    fadeUpdates.map((u) => u.clipId),
                ),
            });
            // 淡化更新完成后再重新拉取：上面这份 latestTimeline 是淡化前的
            // 快照，若直接返回，fulfilled reducer 会把刚应用的自动淡化从
            // UI 上回滚掉（后端仍保留，前后端就此分叉）。重取失败同样不反咬
            // 导入：回退到旧快照；`clips` 缺失按空列表处理（与首次取快照的
            // `?? []` 同一口径，不在这里抛 TypeError）。
            const refreshed = await webApi.getTimelineState().catch(() => null);
            const refreshedClips = (refreshed as { clips?: RawTimelineClip[] } | null)?.clips ?? [];
            return isPluginMode() &&
                newClipIds.some((id) => !refreshedClips.some((clip) => clip.id === id))
                ? latestTimeline
                : (refreshed ?? latestTimeline);
        }
        return latestTimeline;
    } catch {
        return null;
    }
}

/** `normalizeImportedClips` 需要的派发形状（与既有 thunk 内部 dispatch 的用法一致）。 */
type NormalizeDispatch = (action: unknown) => Promise<unknown> & {
    unwrap: () => Promise<unknown>;
};

/**
 * 给刚导入的 clip 做一次「导入后规格化」。
 *
 * 【为什么抽成函数】同一步要在两个时刻跑：回执里已经能拿到源音频时（普通导入），
 * 以及待定导入转正之后（`import_ready`，那一刻 clip 才有 `source_path`）。抄两份必然
 * 漂移，而这里的判据（拿不到源就跳过）正是「勾了规格化却什么也没发生」的成因。
 */
async function normalizeImportedClips(args: {
    dispatch: NormalizeDispatch;
    timeline: unknown;
    clipIds: string[];
    cancelled: () => boolean;
}) {
    const { dispatch, clipIds, cancelled } = args;
    let latest: unknown = args.timeline;
    const clips = (
        args.timeline as {
            clips?: Array<{
                id?: string;
                source_path?: string;
                duration_sec?: number;
                length_sec?: number;
                source_start_sec?: number;
                source_end_sec?: number;
                playback_rate?: number;
                gain?: number;
            }>;
        }
    )?.clips;
    for (const clipId of clipIds) {
        if (cancelled()) break;
        const clip = clips?.find((entry) => entry.id === clipId);
        if (!clip) continue;
        const gain = computeClipNormalizationGain(
            {
                sourcePath: clip.source_path,
                durationSec: Number(clip.duration_sec ?? 0) || undefined,
                lengthSec: Math.max(0, Number(clip.length_sec ?? 0) || 0),
                sourceStartSec: Number(clip.source_start_sec ?? 0) || 0,
                sourceEndSec: Number(clip.source_end_sec ?? 0) || 0,
                playbackRate: Number(clip.playback_rate ?? 1) || 1,
                takeGain: Number(clip.gain ?? 1),
            },
            {
                getInterleavedSlice: (sourcePath, _channel, sourceStartSec, sourceSpanSec) =>
                    waveformMipmapStore.getInterleavedSlice(
                        sourcePath,
                        0,
                        sourceStartSec,
                        sourceSpanSec,
                    ),
                releaseInterleaved: (data) =>
                    waveformMipmapStore.releaseInterleaved(data as Float32Array),
            },
        );
        if (gain == null) continue;
        // 【写 item 层，与菜单里的"规格化"同一层】`normalizeClips` 走
        // `itemGainChange`：clip header 的旋钮读的就是 item 层（`clip_gain`），
        // 写 take 层会让"勾了导入后规格化"的 clip 音量变小而旋钮停在 0 dB。
        latest = await dispatch(
            setClipStateRemote({
                clipId,
                itemGain: gain,
                checkpoint: false,
            }),
        ).unwrap();
    }
    return latest;
}

export const normalizePlacedClips = createAsyncThunk(
    "session/normalizePlacedClips",
    async (timeline: TimelineResult, { dispatch }) => {
        const generation = currentImportGeneration();
        const clipIds = timeline.created_clip_ids ?? [];
        const paths = timeline.clips.flatMap((clip) =>
            clipIds.includes(clip.id) && clip.source_path ? [clip.source_path] : [],
        );
        if (!paths.length) return;
        await Promise.all([...new Set(paths)].map((path) => waveformMipmapStore.preload(path)));
        await normalizeImportedClips({
            dispatch: dispatch as unknown as NormalizeDispatch,
            timeline,
            clipIds,
            cancelled: () => isImportCancelled(generation),
        });
    },
);

/** `runPostImportPipeline` 需要的派发形状：两种后处理共用同一份。 */
type PostImportDispatch = NormalizeDispatch;

/**
 * 导入之后要做的**全部**事情，只有这一处。
 *
 * 【为什么必须是一个具名函数】导入有两条路：**立即成功**（回执里已经有 clip）与
 * **待定→转正**（`import_pending` → `import_ready`）。此前"导入后处理"是散在两条路上的：
 * 立即路挂着自动交叉淡化 + 规格化，转正路只补了规格化。于是第三个后处理（自动交叉淡化）
 * 静默地只属于一条路 —— 而 REAPER 的导入 **100% 走转正那条**（现场 `after_ms=101/107`）。
 * 两条路各自"差一点"，差的又正好互补，却没有任何一处把它们合起来。
 *
 * 顺序本身有意义：
 * 1. **自动交叉淡化**（`syncAutoCrossfadeFromLatestTimeline`）—— 它读的是**几何**
 *    （两条 clip 是否重叠），而几何在导入回执那一刻就已经有了（`clipIds` 就是它）；
 *    它会在写回后重取一次时间线，所以必须排在规格化**之前**，否则规格化读到的是
 *    淡化前的 `length_sec`。
 * 2. **导入后规格化**（`normalizeImportedClips`）—— 它需要 `source_path`，因此只能在
 *    "这条 clip 已经带源"之后跑：立即路天然满足，转正路要等 `import_ready`。
 *
 * 将来再加一步后处理，只要加在这里，两条路同时得到。
 *
 * @param args.clipIds 本次导入**新出现**的 clip（回执或 `import_ready` 给出的 id）。
 * @param args.timeline 基线快照：立即路是回执时间线，转正路是刚取的那份。
 * @param args.latest 已经确认比 `timeline` 新、且包含本次 clip 的快照（转正路）；
 *   给了就不再重取一次时间线。
 */
async function runPostImportPipeline(args: {
    dispatch: PostImportDispatch;
    getState: () => unknown;
    clipIds: string[];
    timeline: unknown;
    latest?: unknown;
    normalize: boolean;
    cancelled: () => boolean;
}): Promise<unknown> {
    const { dispatch, getState, clipIds, normalize, cancelled } = args;
    let current: unknown = args.latest ?? args.timeline;
    const crossfaded = await syncAutoCrossfadeFromLatestTimeline({
        dispatch: dispatch as unknown as (
            action: unknown,
        ) => Promise<unknown> & { unwrap: () => Promise<unknown> },
        getState,
        newClipIds: clipIds,
        latest: args.latest,
    });
    if (cancelled()) return current;
    if (crossfaded) current = crossfaded;
    if (normalize && clipIds.length > 0) {
        current = await normalizeImportedClips({
            dispatch,
            timeline: current,
            clipIds,
            cancelled,
        });
    }
    return current;
}

/**
 * 宿主终于认领了那条待定导入：清账、重取时间线、补做延后的规格化。
 *
 * 【为什么必须重取】这一刻 clip 才第一次带 `source_path`（波形与规格化都要它）。
 * 事件本身只带 id，不携带时间线 —— 让后端推一份整图会把「一次事件」变成「一次全量
 * 往返」，而这次重取本来就已经在 `plugin_host_changed` 的路径上发生过。
 */
export const completePendingImport = createAsyncThunk(
    "session/completePendingImport",
    async (payload: { item: string; clipId?: string }, { dispatch, getState }) => {
        const session = (getState() as { session: SessionState }).session;
        const record = session.pendingImports.find((entry) => entry.item === payload.item);
        const clipId = payload.clipId ?? record?.clipId;
        const timeline = await webApi.getTimelineState().catch(() => null);
        if (timeline?.ok) {
            dispatch(applyTimelinePayload(timeline));
        }
        if (clipId) {
            // 【与立即成功那条路**同一份**后处理】这里此前只补了规格化，于是"导入后
            // 自动交叉淡化"在 REAPER 的每一次导入里都缺席（它 100% 走这条路）。
            // `latest` 传的就是上面刚取的那份：不要为同一次转正取两遍同一份快照。
            const latest = await runPostImportPipeline({
                dispatch: dispatch as unknown as PostImportDispatch,
                getState,
                clipIds: [clipId],
                timeline: timeline ?? undefined,
                latest: timeline ?? undefined,
                normalize: record?.normalizeAfterImport === true,
                cancelled: () => false,
            });
            // 【为什么还要再套一次】管线会写回淡化/增益并**重取**一次时间线；那份快照
            // 比上面 apply 过的新。直接返回它给 reducer 才能让 UI 与后端同一步，
            // 否则淡化的回声要等下一次 full-refresh 才追上。
            if (latest && latest !== timeline && (latest as { ok?: boolean }).ok) {
                dispatch(applyTimelinePayload(latest as TimelineResult));
            }
        }
        dispatch(importReady({ item: payload.item, clipId }));
        return { ok: true, clipId };
    },
);

export const importAudioFromDialog = createAsyncThunk(
    "session/importAudioFromDialog",
    async (_, { dispatch, rejectWithValue, getState }) => {
        const picked = await webApi.openAudioDialogMultiple();
        if (!picked.ok) {
            return rejectWithValue("open_audio_dialog_failed");
        }
        const pickedPaths = Array.isArray(picked.paths)
            ? picked.paths.filter((p): p is string => Boolean(p))
            : [];
        if (picked.canceled || pickedPaths.length === 0) {
            return { ok: true, canceled: true };
        }

        // Use current playhead position as import start and preserve playhead.
        const state = getState() as { session: SessionState };
        const startSec = state.session.playheadSec ?? 0;
        // 【`?? undefined` 而不是 `?? null`】"没有选中轨"是**未指定**，不是"给我新建
        // 一条轨"。`null` 在这条链上已经专指"显式新建"（见 `importAudioAtPosition`）。
        const trackId = state.session.selectedTrackId ?? undefined;
        const firstPath = pickedPaths[0];

        dispatch(setAudioPath(firstPath));

        if (pickedPaths.length > 1) {
            return {
                ok: true,
                canceled: false,
                path: firstPath,
                requiresModeChoice: true,
                audioPaths: pickedPaths,
                trackId,
                startSec,
            };
        }

        // 多音轨视频：让用户在“文件”菜单导入流程中选择要抽取的音轨。
        if (isVideoFilePath(firstPath)) {
            try {
                const streams = await fileBrowserApi.getMediaAudioStreams(firstPath);
                if (Array.isArray(streams) && streams.length > 1) {
                    return {
                        ok: true,
                        canceled: false,
                        path: firstPath,
                        requiresStreamChoice: true,
                        mediaAudioStreams: streams,
                        trackId,
                        startSec,
                    };
                }
            } catch {
                // 流枚举失败时退回默认音轨导入。
            }
        }

        // Delegate to importAudioAtPosition so imported clips start at playhead
        // and selection/undo handling is consistent with other import flows.
        try {
            const res = (await dispatch(
                importAudioAtPosition({
                    audioPath: firstPath,
                    trackId,
                    startSec,
                }),
            ).unwrap()) as {
                canceled?: boolean;
                imported?: unknown;
                newClipIds?: string[];
            };
            // 被委托的位置导入若因撤销 / 工程切换而取消，必须原样上报取消 ——
            // 否则会被当成"导入失败"写进状态栏（见 importAudioAtPosition）。
            if (res.canceled) {
                return { ok: true, canceled: true };
            }
            return {
                ok: true,
                canceled: false,
                path: firstPath,
                imported: res.imported ?? res,
                newClipIds: res.newClipIds,
            };
        } catch (err) {
            return rejectWithValue(err instanceof Error ? err.message : "import_audio_item_failed");
        }
    },
);

export const importAudioFromPath = createAsyncThunk(
    "session/importAudioFromPath",
    async (audioPath: string, { dispatch, rejectWithValue, getState }) => {
        // 取消闸门：撤销 / 跳转历史 / 打开工程后，在途的导入命令落地时后端
        // 可能凭空造出 Track（见 importCancellation）。登记在途直到收尾，
        // 历史跳转前会等它（见 registerImportRun）。
        const importGen = currentImportGeneration();
        const importRun = registerImportRun();
        try {
            dispatch(setAudioPath(audioPath));
            // 在发起导入前捕获现有 clip id 集合：await 期间其他 thunk 的
            // fulfilled 可能已把新 clip 写进 state，事后取差集会得到空集。
            const beforeClipIds = new Set(
                (getState() as { session: SessionState }).session.clips.map((c) => c.id),
            );
            const imported = await webApi.importAudioItem(audioPath);
            if (isImportCancelled(importGen)) {
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }
            if (!(imported as { ok?: boolean }).ok) {
                const failure = imported as {
                    error?: { message?: string };
                    missing_files?: string[];
                };
                return rejectWithValue(
                    failure.error?.message ??
                        failure.missing_files?.[0] ??
                        "import_audio_item_failed",
                );
            }
            const result = imported as { clips?: Array<{ id?: string }> };
            const newClipIds = (result.clips ?? [])
                .map((c) => c.id)
                .filter((id): id is string => !!id && !beforeClipIds.has(id));
            return {
                ok: true,
                path: audioPath,
                imported,
                newClipIds,
            };
        } finally {
            importRun.finish();
        }
    },
);

export const importAudioAtPosition = createAsyncThunk(
    "session/importAudioAtPosition",
    async (
        payload: {
            audioPath: string;
            trackId?: string | null;
            startSec?: number;
            normalizeAfterImport?: boolean;
            mediaAudioStreamIndex?: number;
        },
        { dispatch, rejectWithValue, getState },
    ) => {
        dispatch(setAudioPath(payload.audioPath));

        // 取消闸门：撤销 / 跳转历史 / 打开工程后，在途的建轨 / 导入命令落地时
        // 后端可能凭空造出 Track（见 importCancellation）。
        const importGen = currentImportGeneration();
        await webApi.beginUndoGroup("import_media");
        const importRun = registerImportRun();
        try {
            if (isImportCancelled(importGen)) {
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }
            // 【三态必须原样透传，谁也不许改写谁】`trackId` 在这条链上有**三个**意思，
            // 而且三层（业务 → `invoke` → 后端）必须对同一个词给出同一个结论：
            //   * `undefined` = **未指定** ⇒ 载荷里不出现 `trackId` 键 ⇒ 后端用"当前轨"
            //     （插件里就是本实例所在的 FX 轨；独立 App 里是选中轨 / 首轨）；
            //   * `null` = **显式新建** ⇒ 插件由宿主建一条轨并由插件采纳它；独立 App
            //     在下面先建本地轨，再把它的**具体 id** 发出去；
            //   * `string` = 指定轨道。
            //
            // 【为什么这是一处真实缺陷而不是洁癖】旧实现把插件模式下的 `null` 改写成
            // `null`（"交给插件决定"），而后端把它读成"新建一条宿主轨"：于是"文件 →
            // 导入音频"每次都建轨，那条轨还没被采纳 ⇒ 它的 item 永远进不了清单，时间线上
            // 反而多出一行没有 region 的 sequence。让同一个值在三层有两个意思，迟早还有
            // 第四处会踩。
            let targetTrackId: string | null | undefined;
            if (payload.trackId === null && !isPluginMode()) {
                // "插入到新轨道"：新轨道以这个文件命名。
                const createdId = await createTrackForImport({
                    dispatch: dispatch as unknown as TrackDispatch,
                    getState,
                    nameFromFile: payload.audioPath,
                });
                if (!createdId) {
                    return rejectWithValue("add_track_failed");
                }
                targetTrackId = createdId;
            } else {
                targetTrackId = payload.trackId;
            }
            // 建轨在途期间被撤销：不要继续往即将消失的轨道上灌 clip。
            if (isImportCancelled(importGen)) {
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }

            const beforeClipIds = new Set(
                (getState() as { session: SessionState }).session.clips.map((c) => c.id),
            );

            const imported = await webApi.importAudioItem(
                payload.audioPath,
                targetTrackId,
                payload.startSec,
                payload.mediaAudioStreamIndex,
            );
            if (isImportCancelled(importGen)) {
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }
            if (!(imported as { ok?: boolean }).ok) {
                const failure = imported as {
                    error?: { message?: string };
                    missing_files?: string[];
                };
                return rejectWithValue(
                    failure.error?.message ??
                        failure.missing_files?.[0] ??
                        "import_audio_item_failed",
                );
            }

            // 【宿主已建 item、ARA 还没认领】回执照旧成功，只是这一条要等一条事件。
            const pendingReply = imported as {
                import_pending?: boolean;
                imported_item?: string;
                imported_clip_id?: string;
            };
            const importPending = pendingReply.import_pending === true;

            const result = imported as { clips?: Array<{ id?: string }> };
            const newClipIds = (result.clips ?? [])
                .map((c) => c.id)
                .filter((id): id is string => !!id && !beforeClipIds.has(id));

            if (importPending && pendingReply.imported_item) {
                // 【为什么要登记而不是就地等一下】宿主的 ARA 图什么时候发布不由我们决定
                // （现场 212~299 ms，且只发生在它自己的编辑会话边界上）。把这条记进会话
                // 状态，规格化就能等到 `import_ready` 那一刻再做 —— 那时 clip 才有
                // `source_path`，而"拿不到源就静默跳过"正是用户勾了规格化却什么也没发生的成因。
                dispatch(
                    importPendingAdded({
                        item: pendingReply.imported_item,
                        clipId: pendingReply.imported_clip_id,
                        normalizeAfterImport: payload.normalizeAfterImport === true,
                        sourcePath: payload.audioPath,
                    }),
                );
            }

            // 【待定时不跑后处理】这一刻时间线里还没有这条 clip（回执只是"宿主已经建了
            // item"），自动交叉淡化会算在空集合上、规格化拿不到 `source_path`。硬跑
            // 等于把"导入前 + 一个占位"那份快照当成最终结果带回去 —— 那正是两条路
            // 语义分叉的起点。转正时 `completePendingImport` 会跑**同一条**管线。
            const latestTimeline = importPending
                ? null
                : await runPostImportPipeline({
                      dispatch: dispatch as unknown as PostImportDispatch,
                      getState,
                      clipIds: newClipIds,
                      timeline: imported,
                      normalize: payload.normalizeAfterImport === true,
                      cancelled: () => isImportCancelled(importGen),
                  });
            // 后处理在途期间被撤销：不得把快照带回去。
            if (isImportCancelled(importGen)) {
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }

            // 导入后将光标定位到第一个音频块的起始位置。必须以独立字段交给
            // reducer 显式采纳：playhead_sec 是传输层字段，全量快照应用默认
            // 不采纳（防播放中编辑的光标跳变），塞进 imported 里会被静默丢弃。
            const importedResult = latestTimeline ?? imported;

            return {
                ok: true,
                imported: importedResult,
                newClipIds,
                // 待定的那一条要等 `import_ready`：前端据此显示「等待宿主提供音频」
                // 而不是红色错误条（回执本身是成功的）。只在为真时出现，
                // 老调用点（单测）不必为了一个布尔补字段。
                ...(importPending ? { pending: true as const } : {}),
                playheadSec:
                    !isPluginMode() && typeof payload.startSec === "number"
                        ? payload.startSec
                        : undefined,
            };
        } finally {
            importRun.finish();
            endUndoGroupQuietly();
        }
    },
);

export const importAudioFileAtPosition = createAsyncThunk(
    "session/importAudioFileAtPosition",
    async (
        payload: { file: File; trackId?: string | null; startSec?: number },
        { dispatch, rejectWithValue, getState },
    ) => {
        // 取消闸门：撤销 / 跳转历史 / 打开工程后，在途的建轨 / 导入命令落地时
        // 后端可能凭空造出 Track（见 importCancellation）。
        const importGen = currentImportGeneration();
        await webApi.beginUndoGroup("import_media");
        const importRun = registerImportRun();
        try {
            if (isImportCancelled(importGen)) {
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }
            let targetTrackId: string | null | undefined;
            if (payload.trackId === null && !isPluginMode()) {
                // "插入到新轨道"：新轨道以这个文件命名。
                const createdId = await createTrackForImport({
                    dispatch: dispatch as unknown as TrackDispatch,
                    getState,
                    nameFromFile: payload.file.name,
                });
                if (!createdId) {
                    return rejectWithValue("add_track_failed");
                }
                targetTrackId = createdId;
            } else {
                targetTrackId =
                    isPluginMode() &&
                    payload.trackId === null &&
                    (getState() as { session: SessionState }).session.tracks.length > 0
                        ? null
                        : (payload.trackId ?? undefined);
            }
            // 建轨在途期间被撤销：不要继续往即将消失的轨道上灌 clip。
            if (isImportCancelled(importGen)) {
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }

            const beforeClipIds = new Set(
                (getState() as { session: SessionState }).session.clips.map((c) => c.id),
            );

            const fileName = String(payload.file.name ?? "dropped-audio");
            const host = getPluginHost();
            const dataUrl = host
                ? null
                : await new Promise<string>((resolve, reject) => {
                      const reader = new FileReader();
                      reader.onerror = () => reject(new Error("read_failed"));
                      reader.onload = () => resolve(String(reader.result ?? ""));
                      reader.readAsDataURL(payload.file);
                  });

            const commaIdx = dataUrl?.indexOf(",") ?? -1;
            const base64 = dataUrl
                ? commaIdx !== -1
                    ? dataUrl.substring(commaIdx + 1)
                    : dataUrl
                : "";

            const imported = host
                ? await host.invoke<TimelineResult>(
                      "import_native_audio_file",
                      { trackId: targetTrackId, startSec: payload.startSec },
                      [payload.file],
                  )
                : await webApi.importAudioBytes(fileName, base64, targetTrackId, payload.startSec);
            if (isImportCancelled(importGen)) {
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }
            if (!(imported as { ok?: boolean }).ok) {
                return rejectWithValue(
                    (imported as { error?: { message?: string } }).error?.message ??
                        "import_audio_bytes_failed",
                );
            }

            const result = imported as { clips?: Array<{ id?: string }> };
            const newClipIds = (result.clips ?? [])
                .map((c) => c.id)
                .filter((id): id is string => !!id && !beforeClipIds.has(id));

            const latestTimeline = await syncAutoCrossfadeFromLatestTimeline({
                dispatch: dispatch as unknown as (
                    action: unknown,
                ) => Promise<unknown> & { unwrap: () => Promise<unknown> },
                getState,
                newClipIds,
            });
            // 自动交叉淡化 / 重取时间线在途期间被撤销：不得把快照带回去。
            if (isImportCancelled(importGen)) {
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }

            // 导入后将光标定位到第一个音频块的起始位置（经独立字段交 reducer 采纳）。
            const importedResult = latestTimeline ?? imported;

            return {
                ok: true,
                imported: importedResult,
                newClipIds,
                playheadSec:
                    !isPluginMode() && typeof payload.startSec === "number"
                        ? payload.startSec
                        : undefined,
            };
        } catch (err) {
            return rejectWithValue(
                err instanceof Error ? err.message : "import_audio_bytes_failed",
            );
        } finally {
            importRun.finish();
            endUndoGroupQuietly();
        }
    },
);

/**
 * 多文件导入，支持三种模式:
 * - "across-time": 在同一轨道依次排列（按顺序首尾相连）
 * - "across-tracks": 每个文件分配到不同的新轨道，起始位置相同
 * - "as-takes": 所有文件合并为一个 Clip 的多个 Take，长度取最长媒体
 */
export const importMultipleAudioAtPosition = createAsyncThunk(
    "session/importMultipleAudioAtPosition",
    async (
        payload: {
            audioPaths: string[];
            mode: "across-time" | "across-tracks" | "as-takes";
            trackId?: string | null;
            startSec?: number;
        },
        { dispatch, rejectWithValue, getState },
    ) => {
        const { audioPaths, mode, startSec = 0 } = payload;
        if (audioPaths.length === 0) return { ok: true };
        if (isPluginMode()) {
            if (mode === "as-takes")
                return rejectWithValue(
                    "Alternative take batch import is not implemented in plugin mode",
                );
            const generation = currentImportGeneration();
            const run = registerImportRun();
            try {
                return await importHostBatch({
                    inputs: audioPaths,
                    mode,
                    trackId: payload.trackId,
                    startSec,
                    getSession: () => (getState() as { session: SessionState }).session,
                    publish: (timeline) => {
                        dispatch(applyTimelinePayload(timeline));
                    },
                    cancelled: () => isImportCancelled(generation),
                });
            } catch (error) {
                return rejectWithValue(
                    error instanceof Error ? error.message : "host batch import failed",
                );
            } finally {
                run.finish();
            }
        }

        // Single file → delegate to importAudioAtPosition
        if (audioPaths.length === 1) {
            return dispatch(
                importAudioAtPosition({
                    audioPath: audioPaths[0],
                    trackId: payload.trackId,
                    startSec,
                }),
            ).unwrap();
        }

        // Create a single undo checkpoint for the entire batch
        dispatch(checkpointHistory());

        // 取消闸门的代际必须**先**捕获（与 importAudioAtPosition /
        // importAudioFileAtPosition 等兄弟 thunk 同一口径）：若历史跳转在下面
        // beginUndoGroup 的往返期间发生，事后取的代际已是跳转后的新值 —— 导入
        // 不会被判定为已取消，从而把媒体写进刚刚被撤销掉的时间线上。
        const importGen = currentImportGeneration();
        // 登记这次导入：历史跳转前会等它收尾（见 registerImportRun）。
        const importRun = registerImportRun();
        await webApi.beginUndoGroup("import_media");
        try {
            const beforeClipIds = new Set(
                (getState() as { session: SessionState }).session.clips.map((c) => c.id),
            );

            let lastImported: unknown = null;
            const accumulatedNewClipIds: string[] = [];
            // across-time 逐文件认领新建片段用的差集（见循环内的说明）。
            const claimedClipIds = new Set<string>();

            if (mode === "as-takes") {
                const imported = await webApi.importMediaFilesAsTakes({
                    paths: audioPaths,
                    trackId: payload.trackId,
                    startSec,
                });
                if ((imported as { ok?: boolean }).ok) {
                    lastImported = imported;
                    const result = imported as { clips?: Array<{ id?: string }> };
                    for (const c of result.clips ?? []) {
                        if (c.id) accumulatedNewClipIds.push(c.id);
                    }
                } else {
                    // 单次全有全无调用：失败必须显式拒绝而不是返回 ok:true
                    // 的空结果（missing_files 携带后端给出的具体原因）。
                    const missing = (imported as { missing_files?: string[] }).missing_files;
                    return rejectWithValue(
                        missing?.join("; ") || "import_media_files_as_takes_failed",
                    );
                }
            } else if (mode === "across-time") {
                // Import files sequentially on the same track
                let cursor = startSec;
                let targetTrackId: string | undefined;

                if (payload.trackId === null) {
                    // 整批落在同一条新轨道上 → 以**这批的第一个**文件命名。
                    const createdId = await createTrackForImport({
                        dispatch: dispatch as unknown as TrackDispatch,
                        getState,
                        nameFromFile: audioPaths[0],
                    });
                    if (!createdId) {
                        return rejectWithValue("add_track_failed");
                    }
                    targetTrackId = createdId;
                } else {
                    targetTrackId = payload.trackId ?? undefined;
                }

                for (const audioPath of audioPaths) {
                    if (isImportCancelled(importGen)) break;
                    const imported = await webApi.importAudioItem(audioPath, targetTrackId, cursor);
                    if (!(imported as { ok?: boolean }).ok) continue;
                    lastImported = imported;
                    const result = imported as {
                        clips?: Array<{
                            id?: string;
                            start_sec?: number;
                            length_sec?: number;
                        }>;
                    };
                    const allClips = result.clips ?? [];
                    // 【游标推进必须认**新建**的片段】`allClips` 是后端的**全量**片段
                    // 表（含既有片段）：按"start 与游标差 < 10ms"挑选会把恰好停在
                    // 落点上的旧片段当成新片段（播放头 / 点击后常停在既有片段起点
                    // 上），游标按错误的长度推进，后续文件全部错位；反过来后端把
                    // 落点钳制 / 吸附到别处时旧写法找不到片段，游标不动，余下文件
                    // 全部叠在同一点。用 before-id 差集认领真正新建的片段（与
                    // `importHostBatch` 的处理同一思路），并把游标推进到它的**实际
                    // 右缘**（start + length）：落点被钳制时按请求位置累加会与真实
                    // 落点漂移。找不到可认领的新片段时游标原地不动 —— 至少不会把
                    // 后续文件推进到未知区域。
                    const newClips = allClips.filter(
                        (c) =>
                            typeof c.id === "string" &&
                            !beforeClipIds.has(c.id) &&
                            !claimedClipIds.has(c.id as string),
                    );
                    for (const c of newClips) {
                        // 【不得写回 beforeClipIds】循环结束后的
                        // `accumulatedNewClipIds.filter(… !beforeClipIds.has(id))`
                        // 靠原样的 before 集合把新片段认出来；把新 id 写回去会把
                        // 本批导入全部从 newClipIds 里剔除。已认领的记入独立的
                        // claimed 集合，防止下一轮迭代把上一轮的片段再认领一遍。
                        claimedClipIds.add(c.id as string);
                        accumulatedNewClipIds.push(c.id as string);
                    }
                    let newEnd = cursor;
                    for (const c of newClips) {
                        const end = (c.start_sec ?? cursor) + (c.length_sec ?? 0);
                        if (end > newEnd) newEnd = end;
                    }
                    cursor = newEnd;
                }
            } else {
                // "across-tracks" — start from current track, then use subsequent existing tracks,
                // only creating new tracks when we run out of existing ones.
                const state = getState() as { session: SessionState };
                // Get root-level tracks sorted by order/index
                const rootTracks = state.session.tracks
                    .filter((t) => !t.parentId)
                    .sort((a, b) => {
                        // Use the index in the tracks array as order proxy
                        const ai = state.session.tracks.indexOf(a);
                        const bi = state.session.tracks.indexOf(b);
                        return ai - bi;
                    });

                // Find the starting index: the track the user dropped onto
                let startIdx = 0;
                if (payload.trackId) {
                    const idx = rootTracks.findIndex((t) => t.id === payload.trackId);
                    if (idx >= 0) startIdx = idx;
                }

                for (let i = 0; i < audioPaths.length; i++) {
                    if (isImportCancelled(importGen)) break;
                    const audioPath = audioPaths[i];
                    const trackIdx = startIdx + i;
                    let targetTrackId: string | undefined;

                    if (trackIdx < rootTracks.length) {
                        // Use existing track
                        targetTrackId = rootTracks[trackIdx].id;
                    } else {
                        // 需要新建轨道：across-tracks 下每条新轨道各自以**它承载的
                        // 那个文件**命名（不是这批的第一个）—— 循环变量 `audioPath` 就是它。
                        const createdId = await createTrackForImport({
                            dispatch: dispatch as unknown as TrackDispatch,
                            getState,
                            nameFromFile: audioPath,
                        });
                        if (!createdId) continue;
                        targetTrackId = createdId;
                    }

                    try {
                        const imported = await webApi.importAudioItem(
                            audioPath,
                            targetTrackId,
                            startSec,
                        );
                        if ((imported as { ok?: boolean }).ok) {
                            lastImported = imported;
                            const result = imported as {
                                clips?: Array<{
                                    id?: string;
                                    start_sec?: number;
                                    length_sec?: number;
                                }>;
                            };
                            for (const c of result.clips ?? []) {
                                if (c.id) accumulatedNewClipIds.push(c.id);
                            }
                        }
                    } catch {
                        // Continue with remaining files
                    }
                }
            }

            // 用户撤销 / 跳转历史 → 循环提前退出。**不带**时间线快照：带回去会把
            // 用户刚撤销掉的东西又画回来（`imported: null` 让 reducer 跳过套用）。
            if (isImportCancelled(importGen)) {
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }

            // Detect new clips from all import responses
            const newClipIds = accumulatedNewClipIds.filter((id) => !!id && !beforeClipIds.has(id));

            const latestTimeline = await syncAutoCrossfadeFromLatestTimeline({
                dispatch: dispatch as unknown as (
                    action: unknown,
                ) => Promise<unknown> & { unwrap: () => Promise<unknown> },
                getState,
                newClipIds,
            });

            // 导入后将光标定位到起始位置（经独立字段交 reducer 采纳，
            // 塞进 imported.playhead_sec 会被快照应用静默丢弃）。
            const importedResult = latestTimeline ?? lastImported;

            return { ok: true, imported: importedResult, newClipIds, playheadSec: startSec };
        } finally {
            importRun.finish();
            endUndoGroupQuietly();
        }
    },
);

/** 目录导入计划里的一棵子树（`FolderImportPlanNode` 去掉 `dir`：导入不需要它）。 */
export interface FolderImportTreeNode {
    /** 轨道名（目录名的最后一段）。 */
    name: string;
    /** 该目录**直属**的媒体文件（已排序）。 */
    files: string[];
    children: FolderImportTreeNode[];
}

export interface ImportFolderAtPositionPayload {
    /** 目录树（仅"创建轨道组"模式需要）。 */
    roots: FolderImportTreeNode[];
    /** 直接拖入的散文件（不属于任何目录）。 */
    looseFiles: string[];
    /** 扁平文件顺序（其余三种落位方式用）。 */
    orderedFiles: string[];
    mode: "across-time" | "across-tracks" | "as-takes";
    /** 为每个文件夹创建轨道组（仅 `across-tracks` 有效）。 */
    createFolderTracks: boolean;
    trackId?: string | null;
    startSec?: number;
    /** 新建根轨道的落点（根级下标）。 */
    insertIndex?: number | null;
}

/**
 * 目录导入进度条的出现阈值（文件数）。
 *
 * 【为什么需要阈值】单个文件导入几十毫秒，为一个 3 个文件的目录闪一下状态栏只是噪音。
 * 超过这个量级才值得让用户看到"还要多久"。
 */
const FOLDER_IMPORT_PROGRESS_THRESHOLD = 12;

/**
 * 目录导入。
 *
 * 【与 `importMultipleAudioAtPosition` 的关系】不创建轨道组时**直接委托**给它 ——
 * 目录的贡献就是"它里面的媒体文件"，三种排布方式的语义、撤销分组、自动交叉淡化
 * 全部照旧，一行都不用重写。只有"创建轨道组"是一条新路径。
 *
 * 【为什么"创建轨道组"必须自己走一遍】它要求：每个文件夹一条**空白**的根轨道、
 * 每个媒体文件一条挂在它下面的子轨道。这与 `across-tracks` 的"复用已有轨道、
 * 不够才新建"是相反的语义（用户明确要求"必定新建，不要利用旧轨道"），没法用
 * 参数表达，只能另写。
 */
export const importFolderAtPosition = createAsyncThunk(
    "session/importFolderAtPosition",
    async (payload: ImportFolderAtPositionPayload, { dispatch, rejectWithValue, getState }) => {
        const { roots, looseFiles, orderedFiles, mode, createFolderTracks, startSec = 0 } = payload;
        const useFolderTracks = mode === "across-tracks" && createFolderTracks && roots.length > 0;

        if (!useFolderTracks) {
            return dispatch(
                importMultipleAudioAtPosition({
                    audioPaths: orderedFiles,
                    mode,
                    trackId: payload.trackId,
                    startSec,
                }),
            ).unwrap();
        }

        // 展平成"父在子前"的下标序列（`add_track_tree` 的要求）。
        interface TreeSpec {
            name: string;
            parentIndex: number | null;
            files: string[];
        }
        const specs: TreeSpec[] = [];
        const walk = (node: FolderImportTreeNode, parentIndex: number | null) => {
            const index = specs.length;
            // 文件夹轨道自身**空白** —— 它代表这个文件夹，媒体文件挂在它的子轨道上。
            specs.push({ name: node.name, parentIndex, files: [] });
            // 子目录整棵在前，然后才是本目录的媒体文件：与文件浏览器的
            // `foldersFirst` 默认一致（列表里看到的顺序就是导入后的顺序）。
            for (const child of node.children) walk(child, index);
            for (const file of node.files) {
                specs.push({ name: trackNameForMedia(file), parentIndex: index, files: [file] });
            }
        };
        for (const root of roots) walk(root, null);
        // 散文件各建一条根轨道：与"每个目录一条根轨道"同构，不引入第三种规则。
        for (const file of looseFiles) {
            specs.push({ name: trackNameForMedia(file), parentIndex: null, files: [file] });
        }

        // 没有任何可建的轨道（既无目录也无散文件）：没什么可做。
        if (specs.length === 0) {
            return { ok: true, imported: null, newClipIds: [] as string[], playheadSec: startSec };
        }

        dispatch(checkpointHistory());
        // 进度：逐个文件导入，含上千个文件的目录会有肉眼可见的等待。低于阈值时不显示，
        // 免得为一次 200ms 的操作闪一下状态栏。状态放在 interaction 切片，
        // 独立窗口的进度才能经 detachBridge 复制到主窗口状态栏。
        const totalFiles = specs.reduce((count, spec) => count + spec.files.length, 0);
        let processed = 0;
        const reportProgress = (active: boolean) =>
            dispatch(
                setFolderImportProgress({
                    active: active && totalFiles >= FOLDER_IMPORT_PROGRESS_THRESHOLD,
                    done: processed,
                    total: totalFiles,
                }),
            );
        reportProgress(true);
        // 取消闸门：用户在本循环进行中撤销 / 跳转历史 / 打开别的工程时，下一轮就退出。
        const importGen = currentImportGeneration();
        // 登记这次导入：历史跳转前会等它收尾（见 registerImportRun）。
        const importRun = registerImportRun();
        try {
            const beforeClipIds = new Set(
                (getState() as { session: SessionState }).session.clips.map((c) => c.id),
            );

            /*
             * 打点在**建树之前**：整个导入（轨道组 + 全部 clip）是一个不可分割的
             * 用户操作，一次撤销就该把它整体撤掉。
             *
             * 【为什么不放在建树之后】放在建树之后时，撤销的落点是"有轨道树、无
             * clip"——用户按一次 Ctrl+Z 只撤掉文件，因导入新建的轨道还留在时间线上，
             * 与"我撤销了这次导入"的直觉不符（用户明确要求：撤销导入必须连轨道一起撤）。
             * 放在建树之前，落点就是导入前的那个状态；配合下面的取消闸门，循环不会
             * 再往已消失的 trackId 上灌 clip（那正是撤销栈被写坏的根因）。
             */
            await webApi.beginUndoGroup("import_folder");
            if (isImportCancelled(importGen)) {
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }

            const created = await webApi.addTrackTree({
                nodes: specs.map((spec) => ({
                    name: spec.name,
                    parentIndex: spec.parentIndex,
                })),
                insertIndex: payload.insertIndex ?? null,
            });
            const trackIds = created.createdTrackIds ?? [];
            if (trackIds.length !== specs.length) {
                // 轨道树没建全就继续导入，会把 clip 落到错误的轨道上 —— 宁可不导。
                return rejectWithValue("add_track_tree_failed");
            }
            if (isImportCancelled(importGen)) {
                // 撤销恰好落在"建树在途"的那几毫秒里：`notifyHistoryJump` 会等这一步
                // 收尾之后才真正跳转历史，因此这棵树随后会被那次撤销一并还原 ——
                // 这里只需停止继续导入。
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }
            // 轨道树先落地：即使随后一个文件都没导成（全部不可解码），用户也该看到
            // 自己刚建出来的轨道组，而不是一片空白。
            if (created.timeline) {
                dispatch(applyTimelinePayload(created.timeline));
            }

            const accumulatedNewClipIds: string[] = [];
            const failedFiles: string[] = [];
            let attempted = 0;
            let lastImported: unknown = null;
            for (let index = 0; index < specs.length; index += 1) {
                const trackId = trackIds[index];
                for (const file of specs[index].files) {
                    // 每一轮先问一句"我还在被期待吗"：用户撤销后时间线已回到导入前
                    // （轨道组也没了），继续灌只会把撤销栈写坏。
                    if (isImportCancelled(importGen)) break;
                    attempted += 1;
                    try {
                        const imported = await webApi.importAudioItem(file, trackId, startSec);
                        if (!(imported as { ok?: boolean }).ok) {
                            // 不可解码 / 文件已消失：记下来汇总报告，不中断整批。
                            failedFiles.push(file);
                            continue;
                        }
                        lastImported = imported;
                        const result = imported as { clips?: Array<{ id?: string }> };
                        for (const clip of result.clips ?? []) {
                            if (clip.id) accumulatedNewClipIds.push(clip.id);
                        }
                    } catch {
                        failedFiles.push(file);
                    } finally {
                        processed += 1;
                        reportProgress(true);
                    }
                }
                if (isImportCancelled(importGen)) break;
            }

            if (isImportCancelled(importGen)) {
                // 取消：**不带**时间线快照 —— 用户的撤销已经让后端回到导入前，
                // 带回去只会把刚撤销掉的东西又画回来。复用既有取消语义
                // （`sessionSlice` 翻成"已取消导入"），不走 rejectWithValue
                // （那会把状态栏写成"导入失败"，而用户做的是撤销）。
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }

            const newClipIds = accumulatedNewClipIds.filter((id) => !!id && !beforeClipIds.has(id));
            const latestTimeline = await syncAutoCrossfadeFromLatestTimeline({
                dispatch: dispatch as unknown as (
                    action: unknown,
                ) => Promise<unknown> & { unwrap: () => Promise<unknown> },
                getState,
                newClipIds,
            });

            return {
                ok: true,
                imported: latestTimeline ?? lastImported,
                newClipIds,
                playheadSec: startSec,
                /** 未成功导入的文件（汇总报告用；空数组表示全部成功）。 */
                failedFiles,
                /** 尝试导入的媒体文件总数（成功数 = 它减去失败数）。 */
                attempted,
            };
        } finally {
            reportProgress(false);
            importRun.finish();
            endUndoGroupQuietly();
        }
    },
);

export const importMultipleAudioFilesAtPosition = createAsyncThunk(
    "session/importMultipleAudioFilesAtPosition",
    async (
        payload: {
            files: File[];
            mode: "across-time" | "across-tracks";
            trackId?: string | null;
            startSec?: number;
        },
        { dispatch, rejectWithValue, getState },
    ) => {
        const { files, mode, startSec = 0 } = payload;
        if (!files || files.length === 0) return { ok: true };
        if (isPluginMode()) {
            const generation = currentImportGeneration();
            const run = registerImportRun();
            try {
                return await importHostBatch({
                    inputs: files,
                    mode,
                    trackId: payload.trackId,
                    startSec,
                    getSession: () => (getState() as { session: SessionState }).session,
                    publish: (timeline) => {
                        dispatch(applyTimelinePayload(timeline));
                    },
                    cancelled: () => isImportCancelled(generation),
                });
            } catch (error) {
                return rejectWithValue(
                    error instanceof Error ? error.message : "host File batch import failed",
                );
            } finally {
                run.finish();
            }
        }

        // Single file → delegate to importAudioFileAtPosition
        if (files.length === 1) {
            return dispatch(
                importAudioFileAtPosition({ file: files[0], trackId: payload.trackId, startSec }),
            ).unwrap();
        }

        // ── 多文件、无本地路径 ──────────────────────────────────────────────
        //
        // 【为什么这里只剩一条委派】时间轴的拖放只有两条通道：带本地路径的（Tauri
        // 原生拖放 / dataTransfer 里的 path）走 importMultipleAudioAtPosition，不带
        // 路径的 File 兜底分支每次只取 dt.files[0]（见 useTimelineFileDrop）。插件
        // 形态则由上面那条 importHostBatch 接手。于是这里原本那两段
        // "读文件 → base64 → importAudioBytes" 的循环是**不可达的重复实现**：它们
        // 与单文件路径做同一件事，却各自维护一份落点、错误文案与取消闸门。
        //
        // 现在退化成逐个委派：真有一天多文件从别的入口进来，行为也仍然是"每个文件
        // 各导入一个 clip"，只是落点与错误处理只有单文件那一处实现。
        // 取消闸门要在第一批 await 之前捕获：每个被委派的单文件 thunk 各自
        // 读代际，若历史跳转发生在首次 beginUndoGroup 的往返里，后面的文件会
        // 读到"跳转后"的新代际，继续把媒体写进刚被撤销的时间线。
        const importGen = currentImportGeneration();
        let lastResult: unknown = null;
        // 与 importFolderAtPosition.fulfilled 的汇总契约一致：failedFiles 是
        // **文件名数组**，状态栏靠 length 求失败数。这里必须用 File.name，
        // 才能在部分文件解码失败时给出可核对的清单，也不让数字伪装成数组。
        const failedFiles: string[] = [];
        let attempted = 0;
        let accumulatedClipIds: string[] = [];
        for (const file of files) {
            if (isImportCancelled(importGen)) break;
            attempted += 1;
            try {
                const result = (await dispatch(
                    importAudioFileAtPosition({ file, trackId: payload.trackId, startSec }),
                ).unwrap()) as { imported?: unknown; newClipIds?: string[] };
                lastResult = result.imported ?? null;
                accumulatedClipIds = accumulatedClipIds.concat(result.newClipIds ?? []);
            } catch {
                // 单个文件解码/读取失败只跳过该文件（与 importMultipleAudioAtPosition
                // 跨时循环的失败语义一致）：中止整个批次会把已导入的 clip 报成
                // "导入失败"，而它们其实已经在时间线上。
                failedFiles.push(file.name);
                continue;
            }
        }
        // 历史跳转已在途：回报取消而不带时间线快照（带回去会把撤销画面画回来）。
        if (isImportCancelled(importGen)) {
            return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
        }
        return {
            ok: true,
            imported: lastResult,
            newClipIds: accumulatedClipIds,
            playheadSec: startSec,
            failedFiles,
            attempted,
        };
    },
);

export const importMidiAsClip = createAsyncThunk(
    "session/importMidiAsClip",
    async (
        payload: {
            midiPath: string;
            trackIndices: number[];
            trackId?: string | null;
            startSec?: number;
            fillGaps?: boolean;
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
            /** 走"MIDI Take"导入路径（否则走旧音高线导入）。 */
            asMidiTake?: boolean;
            /** 导入后是否作为音高来源。 */
            midiPitchSource?: boolean;
        },
        { dispatch, rejectWithValue, getState },
    ) => {
        // 取消闸门：撤销 / 跳转历史 / 打开工程后，在途的建轨 / 导入命令落地时
        // 后端可能凭空造出 Track（见 importCancellation）。
        const importGen = currentImportGeneration();
        await webApi.beginUndoGroup("import_midi");
        const importRun = registerImportRun();
        try {
            if (isImportCancelled(importGen)) {
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }
            // 必须在发起导入前捕获现有 clip id 集合（契约见 openVocalShifterFromDialog）：
            // await 期间其他 thunk 的 fulfilled 可能已把新 clip 写进 state，
            // 事后取差集会漏掉真正新增的 clip。
            const beforeClipIds = new Set(
                (getState() as { session: SessionState }).session.clips.map((c) => c.id),
            );
            let targetTrackId: string | undefined;
            if (!isPluginMode() && (payload.trackId === null || payload.trackId === undefined)) {
                const state = getState() as { session: SessionState };
                const beforeIds = new Set(state.session.tracks.map((t) => t.id));
                const added = await dispatch(
                    addTrackRemote({ name: undefined, parentTrackId: null }),
                ).unwrap();
                targetTrackId =
                    added.tracks.find((t) => !beforeIds.has(t.id))?.id ??
                    added.selected_track_id ??
                    added.tracks[added.tracks.length - 1]?.id ??
                    undefined;
            } else {
                // 插件（Capture 本地片段）：没有 `add_track` 命令；trackId 为空时由
                // 后端自建一条 `capture-midi-track-*`（见 import_midi_as_take 的本地实现）。
                targetTrackId = payload.trackId ?? undefined;
            }
            // 建轨在途期间被撤销：不要继续往即将消失的轨道上灌 clip。
            if (isImportCancelled(importGen)) {
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }

            const imported = payload.asMidiTake
                ? await webApi.importMidiAsTake(
                      payload.midiPath,
                      payload.trackIndices,
                      targetTrackId,
                      payload.startSec ?? 0,
                      payload.multiTrackMerge,
                      payload.noteBpmMode,
                      payload.specifiedBpm,
                      payload.importBpmAsProject,
                      payload.clipboardGuid,
                      payload.closeLeadingGap,
                      payload.midiPitchSource ?? false,
                      payload.importAsTempoMap,
                      payload.importTempo,
                      payload.importTimeSignature,
                      payload.importKeySignature,
                  )
                : await webApi.importMidiAsClip(
                      payload.midiPath,
                      payload.trackIndices,
                      targetTrackId,
                      payload.startSec ?? 0,
                      payload.fillGaps,
                      payload.multiTrackMerge,
                      payload.noteBpmMode,
                      payload.specifiedBpm,
                      payload.importBpmAsProject,
                      payload.clipboardGuid,
                      payload.closeLeadingGap,
                      payload.importAsTempoMap,
                      payload.importTempo,
                      payload.importTimeSignature,
                      payload.importKeySignature,
                  );
            if (isImportCancelled(importGen)) {
                return { ok: true, canceled: true, imported: null, newClipIds: [] as string[] };
            }
            if (!(imported as { ok?: boolean }).ok) {
                // 【不要把所有失败都说成同一个码】后端把原因放在 `error` 字段
                // （`missing_files` 只是旧协议的名字）。此前只读 `missing_files`，
                // 于是「宿主 tempo map 只读」这类结构化拒绝全被折叠成
                // `import_midi_clip_failed` —— 用户看不到下一步。
                const failure = imported as { error?: string; missing_files?: string[] };
                const errMsg =
                    failure.missing_files?.[0] ?? failure.error ?? "import_midi_clip_failed";
                return rejectWithValue(errMsg);
            }
            const result = imported as { clips?: Array<{ id?: string }> };
            const newClipIds = (result.clips ?? [])
                .map((c) => c.id)
                .filter((id): id is string => !!id && !beforeClipIds.has(id));
            return { ok: true, imported, newClipIds };
        } catch (err) {
            return rejectWithValue(err instanceof Error ? err.message : "import_midi_clip_failed");
        } finally {
            importRun.finish();
            endUndoGroupQuietly();
        }
    },
);

/**
 * **没有对话框**的 MIDI 导入（拖放 / 文件菜单 / 文件浏览器的默认路径）。
 *
 * 旧流程要先回答五个问题（哪条轨道 / 导到哪里 / 用什么角色 / 用什么 BPM /
 * 要不要顺带导 tempo map）才肯落下一个片段 —— 而用户拖一个 .mid 进来时想的是
 * "放下它"。默认值集中在 `MIDI_DIRECT_IMPORT`，轨道集取"文件里所有含音符的轨道"。
 *
 * 角色是 `midi_take`：**音高参考是一个内容角色，不是导入目标**。想改随时可以在
 * 片段右键菜单里转，不需要在导入前决定。
 *
 * @returns `clipId` —— 这次导入新建的那一条。独立 App 由回包里的 clip 列表算出；
 * 插件用宿主回执的 `imported_clip_id`（宿主自己造 item，身份只有它知道）。调用方
 * **不得**拿它去改写 MIDI 编辑器的绑定：导入是数据操作，不是「打开某物」。
 */
export const importMidiDirectRemote = createAsyncThunk(
    "session/importMidiDirectRemote",
    async (payload: MidiDirectImportOptions, { dispatch }) => {
        const listed = await paramsApi.getMidiTracks(payload.midiPath);
        const plan = listed.ok
            ? planMidiDirectImport({
                  midiPath: payload.midiPath,
                  tracks: listed.tracks ?? [],
                  trackId: payload.trackId,
                  startSec: payload.startSec,
              })
            : null;
        // 文件里一个音符都没有：不建空片段。
        if (!plan) {
            return { ok: false as const, clipId: null, trackCount: 0, notesCount: 0 };
        }

        // 速度映射只是「同一个导入 + 写 map」：三个开关直接透传（未给 = 不写）。
        const tempo = payload.tempoMap;
        const importAsTempoMap = tempo != null;
        const importTempo = tempo?.tempo;
        const importTimeSignature = tempo?.timeSignature;
        const importKeySignature = tempo?.keySignature;

        if (hostMode() === "plugin") {
            const target =
                payload.asLocalClip && canCreateLocalMidi() ? "local_clip" : midiTarget();
            if (target === "host_item") {
                const created = await webApi.importMidiAsHostTake(
                    plan.midiPath,
                    plan.trackIndices,
                    plan.trackId ?? undefined,
                    plan.startSec,
                    MIDI_DIRECT_IMPORT.multiTrackMerge,
                    MIDI_DIRECT_IMPORT.noteBpmMode,
                    undefined,
                    false,
                    undefined,
                    MIDI_DIRECT_IMPORT.closeLeadingGap,
                    MIDI_DIRECT_IMPORT.midiPitchSource,
                    importAsTempoMap,
                    importTempo,
                    importTimeSignature,
                    importKeySignature,
                );
                /*
                 * 【只带回身份，不碰工作台】宿主已经在自己的工程里造出了 item，并会
                 * 把新清单推给我们（这条命令在宿主侧会追加一次 `get_timeline_state`）。
                 * 这里只把「新建的是哪一条」如实交出去 —— 打开编辑器是用户的动作
                 * （双击片段），不是导入的副作用（产品决定：导入不自动打开编辑器）。
                 */
                const createdClipId = (created as { imported_clip_id?: string }).imported_clip_id;
                return {
                    ok: true as const,
                    clipId: createdClipId ?? null,
                    trackCount: plan.trackIndices.length,
                    notesCount: plan.notesCount,
                };
            }
            if (target === "local_clip") {
                // Capture：宿主没有 MIDI item 概念，落到插件自有的本地 MIDI 片段
                // （`CaptureEdits.midi_clips`）—— 与独立 App 走同一个 thunk。
                const result = await dispatch(
                    importMidiAsClip({
                        midiPath: plan.midiPath,
                        trackIndices: plan.trackIndices,
                        trackId: plan.trackId,
                        startSec: plan.startSec,
                        fillGaps: MIDI_DIRECT_IMPORT.fillGaps,
                        multiTrackMerge: MIDI_DIRECT_IMPORT.multiTrackMerge,
                        noteBpmMode: MIDI_DIRECT_IMPORT.noteBpmMode,
                        closeLeadingGap: MIDI_DIRECT_IMPORT.closeLeadingGap,
                        asMidiTake: MIDI_DIRECT_IMPORT.asMidiTake,
                        midiPitchSource: MIDI_DIRECT_IMPORT.midiPitchSource,
                        importAsTempoMap,
                        importTempo,
                        importTimeSignature,
                        importKeySignature,
                    }),
                ).unwrap();
                const clipId =
                    (result as { newClipIds?: string[] } | null)?.newClipIds?.[0] ?? null;
                return {
                    ok: true as const,
                    clipId,
                    trackCount: plan.trackIndices.length,
                    notesCount: plan.notesCount,
                };
            }
            // 两种落点都没有（旧宿主 / 无 MIDI 能力的 ARA-only）：显式失败，不再
            // 静默走一条必失败的命令。
            return {
                ok: false as const,
                clipId: null,
                trackCount: 0,
                notesCount: 0,
                error: "midi_import_unavailable" as const,
            };
        }

        const result = await dispatch(
            importMidiAsClip({
                midiPath: plan.midiPath,
                trackIndices: plan.trackIndices,
                trackId: plan.trackId,
                startSec: plan.startSec,
                fillGaps: MIDI_DIRECT_IMPORT.fillGaps,
                multiTrackMerge: MIDI_DIRECT_IMPORT.multiTrackMerge,
                noteBpmMode: MIDI_DIRECT_IMPORT.noteBpmMode,
                closeLeadingGap: MIDI_DIRECT_IMPORT.closeLeadingGap,
                asMidiTake: MIDI_DIRECT_IMPORT.asMidiTake,
                midiPitchSource: MIDI_DIRECT_IMPORT.midiPitchSource,
                importAsTempoMap,
                importTempo,
                importTimeSignature,
                importKeySignature,
            }),
        ).unwrap();
        const clipId = (result as { newClipIds?: string[] } | null)?.newClipIds?.[0] ?? null;
        return {
            ok: true as const,
            clipId,
            trackCount: plan.trackIndices.length,
            notesCount: plan.notesCount,
        };
    },
);

/**
 * **统一 MIDI 直接导入入口**：`文件 → 导入 MIDI` 与 `文件 → 从 MIDI 导入速度映射`
 * 共用这一条（唯一差别是后者多带 `tempoMap` 三个开关）。
 *
 * 【为什么两个菜单必须同一条】此前「速度映射」走旧的 `import_midi_as_clip`，与
 * 「导入 MIDI」的 `import_midi_as_take` 是两条实现 —— 前者建的是旧式音高参考块，
 * 插件里更是根本没有那条命令（`import_midi_clip_failed`）。
 */
export const runMidiDirectImport = createAsyncThunk(
    "session/runMidiDirectImport",
    async (payload: MidiDirectImportOptions, { dispatch }) => {
        return await dispatch(importMidiDirectRemote(payload)).unwrap();
    },
);

/**
 * 插件 DOM 拖放的 MIDI `File` 对象（WebView2 的 File 没有磁盘 path）。
 *
 * 平台桥（`editor/gui/windows.rs`）从 WebView2 的 `AdditionalObjects` 取真实路径，
 * 再按能力路由到宿主 MIDI item 或 Capture 本地片段。
 */
export const importMidiFileObject = createAsyncThunk(
    "session/importMidiFileObject",
    async (
        payload: { file: File; trackId: string | null; startSec: number },
        { dispatch, rejectWithValue },
    ) => {
        const host = getPluginHost();
        if (!host) return rejectWithValue("midi_file_import_unavailable");
        try {
            const result = await host.invoke<TimelineResult & { ok?: boolean; error?: string }>(
                "import_native_midi_file",
                {
                    trackId: payload.trackId,
                    startSec: payload.startSec,
                    multiTrackMerge: MIDI_DIRECT_IMPORT.multiTrackMerge,
                    noteBpmMode: MIDI_DIRECT_IMPORT.noteBpmMode,
                    closeLeadingGap: MIDI_DIRECT_IMPORT.closeLeadingGap,
                    midiPitchSource: MIDI_DIRECT_IMPORT.midiPitchSource,
                },
                [payload.file],
            );
            if ((result as { ok?: boolean }).ok === false) {
                return rejectWithValue(
                    String((result as { error?: string }).error ?? "midi_import_failed"),
                );
            }
            dispatch(applyTimelinePayload(result));
            return result;
        } catch (err) {
            return rejectWithValue(err instanceof Error ? err.message : "midi_import_failed");
        }
    },
);
