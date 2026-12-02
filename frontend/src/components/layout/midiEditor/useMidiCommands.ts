/**
 * MIDI 编辑命令（菜单 / 快捷键 / 菜单栏共用的一条入口）。
 *
 * # 为什么单独成文件
 *
 * 命令层是"用户意图 → 一条编辑补丁"的全部逻辑：复制 / 粘贴 / 量化 / 移调 /
 * 连奏 / 人性化 / 反向 / 删重叠 / 选择 / 缩放 / 角色 / 导出 / 宿主编辑器。
 * 它与指针手势是**两件事**：手势回答"这一下点到了什么"，命令回答"要改什么"。
 * 混在一个 3800 行的 hook 里时，任何一条命令的依赖数组都看不出它真正依赖什么。
 *
 * # 一次操作 = 一个撤销单元
 *
 * 所有写入最终都落到 `commitOps`（一条 `update_notes` / `replace_notes`），
 * 因此菜单、快捷键、对话框提交产生的撤销步完全一致。
 */
import React from "react";

import type { AppDispatch } from "../../../app/store";
import {
    fetchTimeline,
    persistUiSettings,
    setMidiEditorSettings,
    setTimelineSnapSettings,
} from "../../../features/session/sessionSlice";
import type { ClipInfo, GridSize } from "../../../features/session/sessionTypes";
import type { MessageKey } from "../../../i18n/messages";
import type { MidiDialogsApi } from "./midiDialogs";
import {
    readNoteClipboardNotes,
    writeNoteClipboard,
} from "../../../features/midiEditor/noteClipboard";
import { coreApi } from "../../../services/api/core";
import { paramsApi } from "../../../services/api/params";
import {
    copyNotesRelative,
    duplicateNotes,
    joinNotes,
    nudgeNotes,
    pasteNotesRelative,
    projectToSource,
    splitNotesAt,
} from "../../../features/midiEditor/midiEditorModel";
import type { MidiEditorSettings, MidiLaneKind } from "../../../features/midiEditor/settings";
import {
    normalizeMidiTakeSnapshot,
    toBackendExpression,
    toBackendNote,
    type MidiEditOp,
    type MidiExpressionEvent,
    type MidiNote,
    type MidiPreviewSettings,
    type MidiTakeSnapshot,
} from "../../../features/midiEditor/types";
import {
    toBackendMidiPitchReference,
    type MidiPitchReferenceOptions,
} from "../../../features/midiEditor/pitchReference";
import {
    applyMidiOpsLocally,
    buildOpsForNextNotes,
    indicesByChannel,
    indicesByPitch,
    invertIndices,
    minNoteLengthSec,
    planDrawNote,
    planVelocity,
    removeOverlaps,
    reverseNotes,
} from "./midiEditorState";
import {
    applyStroke,
    movePoint,
    removePoints,
    snapExpressionTime,
    type MidiExpressionSource,
} from "./midiExpressionEdit";
import { boundsChanged, clampNotesToBounds } from "./midiItemBounds";
import { handleAt, type MidiNoteHandle } from "./midiNoteIdentity";
import { latchSnap, type MidiSnapLatch } from "./midiSnapLatch";
import { stretchNotes, type MidiTimeStretchAnchor } from "./midiTimeStretch";
import type { MidiEditCommand } from "./midiMenuModel";
import type { MidiLaneMenuContext } from "./midiLaneContextMenu";
import { isMidiLaneCommand } from "./midiLaneCommands";
import { midiNoteNavigationOrder, nextMidiNavigationIndex } from "./midiNoteNavigation";
import type { MidiEditorViewportApi } from "./useMidiViewportState";
import { pitchToY, type MidiViewport } from "./midiViewport";

/** 方向键在无选区时的滚动步长（CSS px）。 */
const MIDI_ARROW_SCROLL_PX = 40;

/** 命令层需要的面板上下文（全部由 `useMidiEditorModel` 装配）。 */
export interface MidiCommandsContext {
    readonly clip: ClipInfo | null;
    readonly takeId: string;
    readonly snapshotRef: React.MutableRefObject<MidiTakeSnapshot | null>;
    readonly pendingRef: React.MutableRefObject<
        import("./useMidiEditorModel").MidiPendingEdit | null
    >;
    readonly notesRef: React.MutableRefObject<MidiNote[]>;
    readonly previewDraft: MidiPreviewSettings | null;
    readonly setPreviewDraft: React.Dispatch<React.SetStateAction<MidiPreviewSettings | null>>;
    readonly playheadSecRef: React.MutableRefObject<number>;
    readonly viewportRef: React.MutableRefObject<MidiEditorViewportApi>;
    readonly readViewport: () => MidiViewport;
    readonly menuPointerRef: React.MutableRefObject<{ sec: number; pitch: number }>;
    /** 控制器行右键菜单的上下文（见 `midiLaneContextMenu`）。 */
    readonly laneMenuRef: React.MutableRefObject<MidiLaneMenuContext | null>;
    /** 控制器事件的当前表（draft 优先，与 lane 画布同一入口）。 */
    readonly expressionEventsRef: React.MutableRefObject<readonly MidiExpressionEvent[]>;
    /** 当前 lane 画的是哪个源（弯音 / 某个 CC 号）。 */
    readonly expressionSource: MidiExpressionSource;
    /** 新点写进哪个通道。 */
    readonly expressionEditChannel: number;
    /** 控制器行是否只读（往返能力位决定）。 */
    readonly laneReadonly: boolean;

    readonly selectionRef: React.MutableRefObject<ReadonlySet<MidiNoteHandle>>;
    readonly midiSettings: MidiEditorSettings;
    readonly timelineSnap: { readonly showMidiNotesInParamEditor: boolean };
    readonly gridSec: number;
    readonly noteLengthSec: number;
    readonly lengthSec: number;
    /** take 的音乐 BPM（SMF 往返的 fallback）。 */
    readonly editorBpm: number;
    readonly snapEnabled: boolean;
    readonly showGhosts: boolean;
    /** 音阶吸附：把音高吸到当前音阶（±1 半音内才修正）。 */
    readonly snapPitch: (pitch: number) => number;
    readonly commitOps: (
        ops: MidiEditOp[],
        keepKeys?: ReadonlySet<MidiNoteHandle> | null,
    ) => Promise<boolean>;
    readonly baseNotes: () => readonly MidiNote[];
    readonly selectedIndices: () => number[];
    readonly applySelectionIndices: (indices: readonly number[], intentional: boolean) => void;
    readonly refreshTake: (options?: {
        readonly silent?: boolean;
        readonly centerOnFirstOpen?: boolean;
    }) => Promise<void>;
    readonly reportFailure: (cause: unknown) => void;
    readonly showError: (text: string, detail?: string) => void;
    readonly showNotice: (text: string) => void;
    /** 对话框联合：命令只负责"打开哪一个"，草稿与提交都在对话框里。 */
    readonly dialogs: MidiDialogsApi;
    /** 音符检查器右轨（它不是对话框，见 `midiDialogs` 头注）。 */
    readonly openInspector: () => void;
    readonly dispatch: AppDispatch;
    readonly t: (key: MessageKey) => string;
}

/** 命令层的返回值（视图层用到的全部命令入口）。 */
export interface MidiCommandsApi {
    readonly pasteAnchorSec: () => number;
    readonly insertNotesAt: (notes: readonly MidiNote[]) => Promise<void>;
    readonly deleteSelected: () => Promise<void>;
    readonly copySelected: () => void;
    readonly cutSelected: () => Promise<void>;
    readonly duplicateSelected: () => Promise<void>;
    readonly commitNextNotes: (
        next: readonly MidiNote[],
        indices: readonly number[],
    ) => Promise<void>;
    readonly nudgeSelected: (deltaSec: number, deltaPitch: number) => Promise<void>;
    readonly changeVelocity: (delta: number) => Promise<void>;
    readonly setVelocityFixed: (value: number) => Promise<void>;
    readonly toggleMuteSelected: () => Promise<void>;
    readonly splitAtPlayhead: () => Promise<void>;
    readonly joinSelected: () => Promise<void>;
    readonly changeRole: (
        role: "midi_take" | "pitch_reference",
        pitchReference?: MidiPitchReferenceOptions,
    ) => Promise<void>;
    /** 只改音高参考选项（角色保持不变）。 */
    readonly setPitchReferenceOptions: (options: MidiPitchReferenceOptions) => Promise<void>;
    readonly applyPreview: (patch: MidiPreviewSettings) => Promise<void>;
    readonly patchPreview: (
        patch:
            | Partial<MidiPreviewSettings>
            | ((current: MidiPreviewSettings) => Partial<MidiPreviewSettings>),
    ) => void;
    readonly copyMidiToClipboard: () => Promise<void>;
    readonly exportMidi: () => Promise<void>;
    readonly openHostEditor: () => Promise<void>;
    readonly zoomToFit: () => void;
    readonly zoomToSelection: () => void;
    readonly patchMidiSettings: (patch: Partial<MidiEditorSettings>) => void;
    readonly setLane: (lane: MidiLaneKind) => void;
    readonly setLaneVisible: (next: boolean) => void;
    readonly toggleChannelFilter: () => void;
    readonly createNoteAt: (
        sec: number,
        pitch: number,
        endSec?: number,
        latch?: MidiSnapLatch,
    ) => MidiNote;
    /** 把选区时间伸缩到 `percent`（10–400）。 */
    readonly stretchSelection: (percent: number, anchor: MidiTimeStretchAnchor) => Promise<void>;
    /** 把片段长度收口到内容的最后结束时间。 */
    readonly fitLengthToContent: () => Promise<void>;
    /** 复制选区为 SMF（系统剪贴板）。 */
    readonly copySelectionAsSmf: () => Promise<void>;
    /** 从系统剪贴板粘贴 SMF。 */
    readonly pasteFromSmf: () => Promise<void>;
    readonly runCommand: (command: MidiEditCommand, payload?: string | number) => void;
}

export function useMidiCommands(ctx: MidiCommandsContext): MidiCommandsApi {
    const {
        clip,
        takeId,
        snapshotRef,
        pendingRef,
        notesRef,
        previewDraft,
        setPreviewDraft,
        playheadSecRef,
        viewportRef,
        readViewport,
        menuPointerRef,
        laneMenuRef,
        expressionEventsRef,
        expressionSource,
        expressionEditChannel,
        laneReadonly,
        snapPitch,
        selectionRef,
        midiSettings,
        timelineSnap,
        gridSec,
        noteLengthSec,
        lengthSec,
        editorBpm,
        snapEnabled,
        showGhosts,
        commitOps,
        baseNotes,
        selectedIndices,
        applySelectionIndices,
        refreshTake,
        reportFailure,
        showError,
        showNotice,
        dialogs,
        openInspector,
        dispatch,
        t,
    } = ctx;

    const pasteAnchorSec = React.useCallback(() => {
        if (clip) {
            const source = projectToSource(clip, playheadSecRef.current);
            if (source != null) return Math.max(0, source);
        }
        const view = readViewport();
        return Math.max(0, view.scrollLeftPx / view.pxPerSec);
    }, [clip, playheadSecRef, readViewport]);

    /**
     * 插入一组音符（粘贴 / 复制移动 / 单击创建共用）。
     *
     * 【两条纪律】
     * 1. **片段长度不自动增长**：`length_sec` 是编辑边界，不是"内容长度"。此前这里
     *    会顺手补一条 `set_length` 把片段撑到最大结束时间 —— 于是"画到外面"永远
     *    不会截断，片段还会越画越长。
     * 2. **越界部分被截掉**（整枚落在界外则丢弃），并给一条 notice 告诉用户发生了什么。
     */
    const insertNotesAt = React.useCallback(
        async (inserted: readonly MidiNote[]) => {
            const current = snapshotRef.current;
            if (inserted.length === 0 || !current) return;
            const bounds = {
                endSec: current.data.lengthSec,
                minLengthSec: minNoteLengthSec(gridSec),
            };
            const clamped = clampNotesToBounds(inserted, bounds.endSec, bounds.minLengthSec);
            if (clamped.length === 0) {
                showNotice(t("midi_notice_beyond_item"));
                return;
            }
            if (boundsChanged(inserted, clamped)) showNotice(t("midi_notice_truncated"));
            const ops: MidiEditOp[] = [{ type: "insert_notes", notes: clamped.map(toBackendNote) }];
            const after = applyMidiOpsLocally(pendingRef.current?.after ?? notesRef.current, ops);
            const keep = new Set<MidiNoteHandle>();
            if (after) {
                const from = after.length - clamped.length;
                for (let index = from; index < after.length; index += 1) {
                    const handle = handleAt(after, index);
                    if (handle) keep.add(handle);
                }
            }
            await commitOps(ops, keep);
        },
        [commitOps, gridSec, notesRef, pendingRef, showNotice, snapshotRef, t],
    );

    const deleteSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        await commitOps([{ type: "remove_notes", indices }], new Set());
    }, [commitOps, selectedIndices]);

    const copySelected = React.useCallback(() => {
        const clipboard = copyNotesRelative(baseNotes(), selectedIndices());
        if (clipboard.length === 0) return;
        /*
         * 【为什么写到模块级单例】剪贴板天然是进程内唯一的：两块 MIDI 面板必须共享，
         * 面板卸载也不该丢（见 `features/midiEditor/noteClipboard`）。
         */
        writeNoteClipboard({ notes: clipboard, sourceTakeId: snapshotRef.current?.takeId ?? null });
        showNotice(t("midi_copied"));
    }, [baseNotes, selectedIndices, showNotice, snapshotRef, t]);

    const cutSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        copySelected();
        await commitOps([{ type: "remove_notes", indices }], new Set());
    }, [commitOps, copySelected, selectedIndices]);

    const duplicateSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        const base = baseNotes();
        const picked = indices
            .map((index) => base[index])
            .filter((note): note is MidiNote => note != null);
        if (picked.length === 0) return;
        const span =
            Math.max(...picked.map((note) => note.endSec)) -
            Math.min(...picked.map((note) => note.startSec));
        await insertNotesAt(duplicateNotes(base, indices, span > 1e-6 ? span : gridSec));
    }, [baseNotes, gridSec, insertNotesAt, selectedIndices]);

    /** 用“改完之后的整份表”提交，并把选区保持在改后的那些音符上。 */
    const commitNextNotes = React.useCallback(
        async (next: readonly MidiNote[], indices: readonly number[]) => {
            const ops = buildOpsForNextNotes(baseNotes(), next);
            if (ops.length === 0) return;
            const keep = new Set<MidiNoteHandle>();
            for (const index of indices) {
                const handle = handleAt(next, index);
                if (handle) keep.add(handle);
            }
            await commitOps(ops, keep);
        },
        [baseNotes, commitOps],
    );

    /** 选区时间伸缩（对话框提交）。 */
    const stretchSelection = React.useCallback(
        async (percent: number, anchor: MidiTimeStretchAnchor) => {
            const indices = selectedIndices();
            if (indices.length === 0) return;
            const next = stretchNotes({
                notes: baseNotes(),
                indices,
                factor: percent / 100,
                anchor,
                gridSec,
            });
            if (!next) return;
            await commitNextNotes(next, indices);
        },
        [baseNotes, commitNextNotes, gridSec, selectedIndices],
    );

    /** 把 `length_sec` 设为内容的最后结束时间（显式收口动作）。 */
    const fitLengthToContent = React.useCallback(async () => {
        const base = baseNotes();
        const maxEnd = base.reduce((max, note) => Math.max(max, note.endSec), 0);
        if (!(maxEnd > 0)) return;
        await commitOps([{ type: "set_length", lengthSec: Math.ceil(maxEnd * 1000) / 1000 }]);
    }, [baseNotes, commitOps]);

    /** 复制选区为 SMF（系统剪贴板，与应用内剪贴板并存）。 */
    const copySelectionAsSmf = React.useCallback(async () => {
        const clipId = clip?.id;
        const indices = selectedIndices();
        if (!clipId || indices.length === 0) {
            showNotice(t("midi_smf_empty"));
            return;
        }
        const result = await paramsApi.copyMidiNotes(clipId, takeId || null, indices);
        if (!result?.ok) {
            showNotice(t("midi_smf_empty"));
            return;
        }
        showNotice(t("midi_copy_smf"));
    }, [clip?.id, selectedIndices, showNotice, t, takeId]);

    /** 从系统剪贴板粘贴 SMF。 */
    const pasteFromSmf = React.useCallback(async () => {
        const result = await paramsApi.pasteMidiNotes(editorBpm);
        if (!result?.ok || !result.data) {
            if (result?.error === "midi_smf_empty") showNotice(t("midi_smf_empty"));
            else if (result?.error) showError(t("midi_smf_empty"), result.error);
            return;
        }
        const snapshot = normalizeMidiTakeSnapshot({
            clipId: clip?.id ?? "",
            takeId,
            role: "midi_take",
            contentHash: "",
            data: result.data,
        });
        await insertNotesAt(pasteNotesRelative(snapshot.data.notes, pasteAnchorSec()));
    }, [clip?.id, editorBpm, insertNotesAt, pasteAnchorSec, showError, showNotice, t, takeId]);

    const nudgeSelected = React.useCallback(
        async (deltaSec: number, deltaPitch: number) => {
            const indices = selectedIndices();
            if (indices.length === 0) return;
            const base = baseNotes();
            /*
             * 音阶吸附也覆盖 ↑/↓ 的 nudge。
             *
             * 【为什么只处理 ±1 半音】八度 nudge（±12）永远是 ±12：音阶里的八度
             * 就是 12 个半音，把它"吸到音级"只会让它变成 11 或 13。而 ±1 半音
             * 的 nudge 在开启音阶吸附后应当落到**相邻音级**上 —— 否则用户看到的是
             * "吸附开了，但键盘仍然把它移到半音上"。
             *
             * 【为什么按主音符算位移】与拖动同一条规则：整组沿用同一个位移，
             * 和弦形状不变（见 `planMoveNotes` 的 `snapPitch`）。
             */
            let pitchDelta = deltaPitch;
            if (Math.abs(deltaPitch) === 1) {
                const primary = base[indices[0]!];
                if (primary) {
                    const from = Math.round(primary.note);
                    const to = Math.round(snapPitch(from + deltaPitch));
                    pitchDelta = to - from;
                }
            }
            const next = nudgeNotes(base, indices, deltaSec, pitchDelta);
            if (!next) {
                showError(t("midi_transpose_out_of_range"));
                return;
            }
            await commitNextNotes(next, indices);
        },
        [baseNotes, commitNextNotes, selectedIndices, showError, snapPitch, t],
    );

    const changeVelocity = React.useCallback(
        async (delta: number) => {
            const indices = selectedIndices();
            if (indices.length === 0) return;
            const base = baseNotes();
            const next = base.map((note, index) =>
                indices.includes(index)
                    ? {
                          ...note,
                          velocity: Math.max(0, Math.min(127, Math.round(note.velocity + delta))),
                      }
                    : note,
            );
            await commitNextNotes(next, indices);
        },
        [baseNotes, commitNextNotes, selectedIndices],
    );

    const setVelocityFixed = React.useCallback(
        async (value: number) => {
            const indices = selectedIndices();
            if (indices.length === 0) return;
            const next = planVelocity({
                base: baseNotes(),
                indices,
                primaryIndex: indices[0]!,
                value,
                relative: false,
            });
            await commitNextNotes(next, indices);
        },
        [baseNotes, commitNextNotes, selectedIndices],
    );

    const toggleMuteSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length === 0) return;
        const base = baseNotes();
        const allMuted = indices.every((index) => base[index]?.muted === true);
        const next = base.map((note, index) =>
            indices.includes(index) ? { ...note, muted: !allMuted } : note,
        );
        await commitNextNotes(next, indices);
    }, [baseNotes, commitNextNotes, selectedIndices]);

    const splitAtPlayhead = React.useCallback(async () => {
        const indices = selectedIndices();
        const current = snapshotRef.current;
        if (indices.length === 0 || !clip || !current) return;
        const at = projectToSource(clip, playheadSecRef.current);
        // 播放头不在本片段内 = 这个命令此刻无意义。菜单里它已经是灰的，
        // 快捷键走到这里则**静默不动** —— 不弹一句解释，也不遮挡画布。
        if (at == null) return;
        const base = baseNotes();
        const { updates, inserts } = splitNotesAt(base, indices, at);
        if (updates.length === 0) return;
        const ops: MidiEditOp[] = [
            {
                type: "update_notes",
                updates: updates.map((entry) => ({
                    index: entry.index,
                    note: toBackendNote(entry.note),
                })),
            },
        ];
        if (inserts.length > 0) {
            ops.push({ type: "insert_notes", notes: inserts.map(toBackendNote) });
        }
        const keep = new Set<MidiNoteHandle>();
        for (const entry of updates) {
            const after = applyMidiOpsLocally(base, [
                {
                    type: "update_notes",
                    updates: [{ index: entry.index, note: toBackendNote(entry.note) }],
                },
            ]);
            if (after) {
                const handle = handleAt(after, entry.index);
                if (handle) keep.add(handle);
            }
        }
        await commitOps(ops, keep);
    }, [baseNotes, clip, commitOps, playheadSecRef, selectedIndices, snapshotRef]);

    const joinSelected = React.useCallback(async () => {
        const indices = selectedIndices();
        if (indices.length < 2) return;
        const merged = joinNotes(baseNotes(), indices);
        // 同上：选区里音高不一致时“连接音符”无意义，菜单里灰着，快捷键静默不动。
        if (!merged) return;
        const first = merged.selection[0]!;
        await commitOps(
            [{ type: "replace_notes", notes: merged.notes.map(toBackendNote) }],
            new Set(
                [handleAt(merged.notes, first)].filter(
                    (entry): entry is MidiNoteHandle => entry != null,
                ),
            ),
        );
    }, [baseNotes, commitOps, selectedIndices]);

    const changeRole = React.useCallback(
        async (
            role: "midi_take" | "pitch_reference",
            pitchReference?: MidiPitchReferenceOptions,
        ) => {
            if (!clip) return;
            await paramsApi.setMidiTakeRole(
                clip.id,
                takeId || null,
                role,
                pitchReference ? toBackendMidiPitchReference(pitchReference) : undefined,
            );
            await dispatch(fetchTimeline());
            await refreshTake({ silent: true });
        },
        [clip, dispatch, refreshTake, takeId],
    );

    /**
     * 只改音高参考选项。
     *
     * 【为什么仍然走 set_midi_take_role】后端把"角色 + 选项"放在同一条命令上：
     * 一次操作一个撤销单元。角色取当前值，因此这里等价于"只改选项"。
     */
    const setPitchReferenceOptions = React.useCallback(
        async (options: MidiPitchReferenceOptions) => {
            const role = snapshotRef.current?.role ?? "midi_take";
            await changeRole(role, options);
        },
        [changeRole, snapshotRef],
    );

    const applyPreview = React.useCallback(
        async (patch: MidiPreviewSettings) => {
            if (!clip) return;
            setPreviewDraft(patch);
            await paramsApi.setMidiPreview(
                clip.id,
                takeId || null,
                patch.enabled,
                patch.gainDb,
                patch.timbre,
                patch.polyphony,
                patch.channels,
            );
            await dispatch(fetchTimeline());
            await refreshTake({ silent: true });
        },
        [clip, dispatch, refreshTake, setPreviewDraft, takeId],
    );

    const patchPreview = React.useCallback(
        (
            patch:
                | Partial<MidiPreviewSettings>
                | ((current: MidiPreviewSettings) => Partial<MidiPreviewSettings>),
        ) => {
            const base = previewDraft ?? snapshotRef.current?.data.preview;
            if (!base) return;
            const delta = typeof patch === "function" ? patch(base) : patch;
            void applyPreview({ ...base, ...delta });
        },
        [applyPreview, previewDraft, snapshotRef],
    );

    const copyMidiToClipboard = React.useCallback(async () => {
        if (!clip) return;
        const result = await paramsApi.copyMidiTake(clip.id, takeId || null);
        if (result && result.ok === false) {
            reportFailure(result.error ?? "midi_copy_failed");
            return;
        }
        showNotice(t("midi_copied"));
    }, [clip, reportFailure, showNotice, t, takeId]);

    const exportMidi = React.useCallback(async () => {
        if (!clip) return;
        const picked = await coreApi.pickMidiOutputPath();
        if (!picked.ok || picked.canceled || !picked.path) return;
        const result = await paramsApi.exportMidiTake(clip.id, picked.path);
        if (result && result.ok === false) showError(t("midi_export_failed"));
    }, [clip, showError, t]);

    const openHostEditor = React.useCallback(async () => {
        if (!clip) return;
        const result = await paramsApi.openHostMidiEditor(clip.id);
        if (result && result.ok === false) reportFailure(result.error ?? "");
    }, [clip, reportFailure]);

    const zoomToFit = React.useCallback(() => {
        viewportRef.current.zoomToRange(0, lengthSec);
        const pitches = baseNotes().map((note) => note.note);
        if (pitches.length > 0) {
            viewportRef.current.zoomToPitchRange(Math.min(...pitches), Math.max(...pitches));
        }
    }, [baseNotes, lengthSec, viewportRef]);

    const zoomToSelection = React.useCallback(() => {
        const indices = selectedIndices();
        const base = baseNotes();
        const picked = indices.map((index) => base[index]).filter(Boolean) as MidiNote[];
        if (picked.length === 0) return;
        viewportRef.current.zoomToRange(
            Math.min(...picked.map((note) => note.startSec)),
            Math.max(...picked.map((note) => note.endSec)),
        );
        viewportRef.current.zoomToPitchRange(
            Math.min(...picked.map((note) => note.note)),
            Math.max(...picked.map((note) => note.note)),
        );
    }, [baseNotes, selectedIndices, viewportRef]);

    /**
     * MIDI 设置片的**唯一**写入口。
     *
     * 【为什么顺手 persistUiSettings】设置要跨重启保留；散在各处 dispatch 的写法
     * 迟早会漏一处（漏掉的那一项表现为“改完重开就回到默认”）。
     */
    const patchMidiSettings = React.useCallback(
        (patch: Partial<MidiEditorSettings>) => {
            dispatch(setMidiEditorSettings(patch));
            void dispatch(persistUiSettings());
        },
        [dispatch],
    );

    /**
     * 控制器行的类型与显隐 —— **两个正交字段**，都落在设置片上。
     *
     * 【为什么不再是一个三态 state】"隐藏"不是一种 lane。合成一个字段时，菜单里就
     * 必须有一项「隐藏」，工具条按钮的左键也只能是"打开菜单"（用户报告的两条）。
     * 拆开之后：左键 = 显隐，右键 = 选哪条，各管一件事。
     *
     * 【为什么要持久化】用户上次看的是哪条 lane 是**工作上下文**，重开面板就该回到
     * 那一条（与 `SearchTranslitToggle` 关掉再打开回到上次的宽严同一条理由）。
     */
    const setLane = React.useCallback(
        (next: MidiLaneKind) => {
            patchMidiSettings({ lane: next, laneVisible: true });
        },
        [patchMidiSettings],
    );
    const setLaneVisible = React.useCallback(
        (next: boolean) => {
            patchMidiSettings({ laneVisible: next });
        },
        [patchMidiSettings],
    );

    /*
     * 控制器行**是否只读**（以及原因）。
     *
     * 【为什么由模型回答】同一句话要在三个地方出现：lane 左侧标签的锁图标、工具条按钮的
     * tooltip、菜单里那一项的标注。三处各判一次必然分叉 —— 尤其当"只读"不再是"lane 是
     * 控制器行"的同义词之后（可写之后它只由往返能力位决定）。
     */
    /**
     * 试听通道过滤按钮的**左键**：全部 ↔ 上次的掩码。
     *
     * 【为什么左键不是"打开矩阵"】通道过滤在 DAW 里是"临时独听某条通道"，最高频的动作
     * 是"全开 ↔ 回到我上次那组"。把它藏在两层菜单后面，等于让用户为了切回来点四次。
     * 右键仍然是完整矩阵（16 位逐位开关）。
     *
     * 【从来没有设过掩码时】左键 = "只留当前选中音符用到的通道" —— 那是用户此刻唯一
     * 能表达"我想听这几个音"的方式；没有选区时**不动**，只给一条提示（静默什么都不做
     * 会让按钮看起来坏了）。
     */
    const toggleChannelFilter = React.useCallback(() => {
        const current = (previewDraft ?? snapshotRef.current?.data.preview)?.channels ?? 0xffff;
        if (current !== 0xffff) {
            // 关掉过滤：记住这一组，下次左键直接回到它。
            patchMidiSettings({ channelMask: current & 0xffff });
            patchPreview({ channels: 0xffff });
            return;
        }
        const remembered = midiSettings.channelMask & 0xffff;
        if (remembered !== 0xffff && remembered !== 0) {
            patchPreview({ channels: remembered });
            return;
        }
        const base = baseNotes();
        let mask = 0;
        for (const index of selectedIndices()) {
            const note = base[index];
            if (note) mask |= 1 << (Math.round(note.channel) & 15);
        }
        if (mask === 0) {
            showNotice(t("midi_channel_filter_no_selection"));
            return;
        }
        patchPreview({ channels: mask });
    }, [
        baseNotes,
        midiSettings.channelMask,
        snapshotRef,
        patchMidiSettings,
        patchPreview,
        previewDraft,
        selectedIndices,
        showNotice,
        t,
    ]);

    /** 按当前 MIDI 设置新建一枚音符（绘制 / 菜单“在此新建”共用）。 */
    const createNoteAt = React.useCallback(
        (
            sec: number,
            pitch: number,
            endSec?: number,
            /** 按下时冻结的吸附判定；缺省时按当前设置现取（菜单 / 双击路径）。 */
            latch?: MidiSnapLatch,
        ): MidiNote => {
            const anchorLatch = latch ?? latchSnap({ gridSec, snapEnabled, noSnapModifier: false });
            return planDrawNote({
                anchorSec: sec,
                anchorLatch,
                endSec,
                endLatch: anchorLatch,
                pitch,
                gridSec,
                lengthSec: noteLengthSec,
                velocity: midiSettings.defaultVelocity,
                channel: midiSettings.defaultChannel,
                snapPitch: ctx.snapPitch,
                // 片段末端是硬边界：新建音符在预览里就已经被截。
                itemEndSec: lengthSec,
            });
        },
        [
            ctx.snapPitch,
            gridSec,
            lengthSec,
            midiSettings.defaultChannel,
            midiSettings.defaultVelocity,
            noteLengthSec,
            snapEnabled,
        ],
    );

    /**
     * 控制器行右键菜单的九条命令。
     *
     * 【为什么都在这里】菜单只有一个派发入口（`runCommand`），lane 菜单的条目也是
     * `MidiMenuEntry`。给它们单开一条派发路径，等于让"菜单能做、快捷键不能"这类
     * 分叉重新长回来。
     */
    const runLaneCommand = React.useCallback(
        (command: MidiEditCommand, payload?: string | number): boolean => {
            const context = laneMenuRef.current;
            /*
             * 没有 lane 上下文，或者这根本不是 lane 命令 ⇒ 交回主开关处理。
             *
             * 此前这里只看上下文并返回 true（"已处理"），于是 lane 菜单关着时
             * 所有菜单命令（角色 / 复制 / 量化 / 删除…）都被这一层吞掉 —— 菜单
             * 看起来能点，实际什么也没发生。true 只属于"确实是 lane 命令并已处理"。
             */
            if (!context || !isMidiLaneCommand(command)) return false;
            const base = baseNotes();
            switch (command) {
                case "laneSetVelocity": {
                    const value = typeof payload === "number" ? payload : Number(payload);
                    if (!Number.isFinite(value)) return true;
                    const indices = context.barIndices;
                    if (indices.length === 0) return true;
                    const next = base.map((note, index) =>
                        indices.includes(index)
                            ? { ...note, velocity: Math.max(0, Math.min(127, Math.round(value))) }
                            : note,
                    );
                    void commitNextNotes(next, [...indices]);
                    return true;
                }
                case "laneMuteNotes": {
                    const indices = context.barIndices;
                    if (indices.length === 0) return true;
                    const muted = !context.muted;
                    const next = base.map((note, index) =>
                        indices.includes(index) ? { ...note, muted } : note,
                    );
                    void commitNextNotes(next, [...indices]);
                    return true;
                }
                case "laneSelectNotes": {
                    if (context.barIndices.length === 0) return true;
                    applySelectionIndices([...context.barIndices], true);
                    return true;
                }
                case "laneDeleteNotes": {
                    if (context.barIndices.length === 0) return true;
                    void commitOps(
                        [{ type: "remove_notes", indices: [...context.barIndices] }],
                        new Set(),
                    );
                    return true;
                }
                case "laneSelectAllNotes": {
                    applySelectionIndices(
                        base.map((_note, index) => index),
                        false,
                    );
                    return true;
                }
                case "laneInsertPoint": {
                    if (laneReadonly) return true;
                    const events = expressionEventsRef.current;
                    const channel = expressionEditChannel;
                    const next = applyStroke({
                        events,
                        source: expressionSource,
                        channel,
                        samples: [{ timeSec: context.timeSec, value: context.value }],
                    });
                    void commitOps(
                        [{ type: "set_expression", expression: next.map(toBackendExpression) }],
                        null,
                    );
                    return true;
                }
                case "laneDeletePoint": {
                    if (laneReadonly || context.pointIndex < 0) return true;
                    const events = expressionEventsRef.current;
                    void commitOps(
                        [
                            {
                                type: "set_expression",
                                expression: removePoints({
                                    events,
                                    indices: [context.pointIndex],
                                }).map(toBackendExpression),
                            },
                        ],
                        null,
                    );
                    return true;
                }
                case "laneSnapPoint": {
                    if (laneReadonly || context.pointIndex < 0) return true;
                    const events = expressionEventsRef.current;
                    const event = events[context.pointIndex];
                    if (!event) return true;
                    const snapped = snapExpressionTime({
                        timeSec: event.timeSec,
                        gridSec,
                        snapEnabled,
                        noSnap: false,
                        lengthSec,
                    });
                    const next = movePoint({
                        events,
                        index: context.pointIndex,
                        timeSec: snapped,
                        value:
                            event.kind.type === "pitch_bend" || event.kind.type === "control_change"
                                ? event.kind.value
                                : 0,
                        lengthSec,
                    });
                    void commitOps(
                        [{ type: "set_expression", expression: next.map(toBackendExpression) }],
                        null,
                    );
                    return true;
                }
                case "laneClearController": {
                    if (laneReadonly) return true;
                    const events = expressionEventsRef.current;
                    // 只删当前 lane 的源（同 kind + 同控制器号），别的控制器原样保留。
                    const kept = events.filter((entry) => {
                        if (expressionSource.kind === "pitch_bend") {
                            return entry.kind.type !== "pitch_bend";
                        }
                        return !(
                            entry.kind.type === "control_change" &&
                            entry.kind.controller === expressionSource.controller
                        );
                    });
                    void commitOps(
                        [{ type: "set_expression", expression: kept.map(toBackendExpression) }],
                        null,
                    );
                    return true;
                }
                default:
                    return false;
            }
        },
        [
            applySelectionIndices,
            baseNotes,
            commitNextNotes,
            commitOps,
            expressionEditChannel,
            expressionEventsRef,
            expressionSource,
            gridSec,
            laneMenuRef,
            laneReadonly,
            lengthSec,
            snapEnabled,
        ],
    );

    /**
     * 片段内音符导航：按 (startSec, pitch, channel, 原下标) 排序，循环选中。
     *
     * 【为什么不是 Tab】Tab 是焦点导航键；把音符导航放进去会破坏键盘可达性。
     * 目标只**选中**、不移动，并把它的起点 / 音高滚进视口。
     */
    const selectAdjacentNote = React.useCallback(
        (direction: 1 | -1) => {
            const base = baseNotes();
            if (base.length === 0) return;
            const order = midiNoteNavigationOrder(base);
            const index = nextMidiNavigationIndex(order, new Set(selectedIndices()), direction);
            if (index == null) return;
            applySelectionIndices([index], true);
            const view = readViewport();
            const note = base[index]!;
            const targetX = note.startSec * view.pxPerSec;
            const margin = Math.min(48, view.viewportWidthPx * 0.1);
            if (
                targetX < view.scrollLeftPx + margin ||
                targetX > view.scrollLeftPx + view.viewportWidthPx - margin
            ) {
                viewportRef.current.scrollToPx(Math.max(0, targetX - margin), view.scrollTopPx);
            }
            const targetY = pitchToY(view, note.note);
            if (targetY < 0 || targetY > view.viewportHeightPx) {
                viewportRef.current.centerOnPitch(note.note);
            }
        },
        [applySelectionIndices, baseNotes, readViewport, selectedIndices, viewportRef],
    );

    /** 命令入口（菜单 / 快捷键共用）。 */
    const runCommand = React.useCallback(
        (command: MidiEditCommand, payload?: string | number) => {
            // 控制器行的命令先走自己的分支：它们读的是 `laneMenuRef` 的指针上下文。
            if (runLaneCommand(command, payload)) return;
            switch (command) {
                case "copy":
                    copySelected();
                    return;
                case "cut":
                    void cutSelected();
                    return;
                case "paste":
                case "pasteAtPointer": {
                    const anchor =
                        command === "pasteAtPointer"
                            ? Math.max(0, menuPointerRef.current.sec)
                            : pasteAnchorSec();
                    void insertNotesAt(pasteNotesRelative(readNoteClipboardNotes(), anchor));
                    return;
                }
                case "duplicate":
                    void duplicateSelected();
                    return;
                case "delete":
                    void deleteSelected();
                    return;
                case "selectAll":
                    applySelectionIndices(
                        baseNotes().map((_note, index) => index),
                        // 【为什么不算“用户显式选择”】全选是动作填充：抓住其中一个拖动
                        // 应当只移动它（与 Clip 的 shouldCollapseStaleSelectionOnDrag 同判据）。
                        false,
                    );
                    return;
                case "deselect":
                    applySelectionIndices([], false);
                    return;
                /*
                 * 三条选择命令都算**用户显式选择**（intentional = true）：
                 * 抓住其中一枚拖动时整组一起动 —— 这正是"选同音高"之后用户要做的事。
                 */
                case "selectSamePitch": {
                    const base = baseNotes();
                    const indices = selectedIndices();
                    if (indices.length === 0) return;
                    const pitches = new Set(indices.map((index) => base[index]!.note));
                    applySelectionIndices(indicesByPitch(base, pitches), true);
                    return;
                }
                case "selectChannel": {
                    const base = baseNotes();
                    const indices = selectedIndices();
                    if (indices.length === 0) return;
                    const channels = new Set(indices.map((index) => base[index]!.channel));
                    applySelectionIndices(indicesByChannel(base, channels), true);
                    return;
                }
                case "selectPreviousNote":
                    selectAdjacentNote(-1);
                    return;
                case "selectNextNote":
                    selectAdjacentNote(1);
                    return;
                case "invertSelection": {
                    const base = baseNotes();
                    applySelectionIndices(invertIndices(base.length, selectedIndices()), true);
                    return;
                }
                case "quantize":
                    dialogs.open("quantize");
                    return;
                case "transpose":
                    dialogs.open("transpose");
                    return;
                case "legato":
                    dialogs.open("legato");
                    return;
                case "humanize":
                    dialogs.open("humanize");
                    return;
                case "reverse": {
                    const base = baseNotes();
                    const indices = selectedIndices();
                    if (indices.length === 0) return;
                    const picked = indices
                        .map((index) => base[index])
                        .filter((note): note is MidiNote => note != null);
                    if (picked.length === 0) return;
                    const next = reverseNotes(base, indices, {
                        startSec: Math.min(...picked.map((note) => note.startSec)),
                        endSec: Math.max(...picked.map((note) => note.endSec)),
                    });
                    void commitNextNotes(next, indices);
                    return;
                }
                case "timeStretch":
                    dialogs.open("timeStretch");
                    return;
                case "fitLength":
                    void fitLengthToContent();
                    return;
                case "copySmf":
                    void copySelectionAsSmf();
                    return;
                case "pasteSmf":
                    void pasteFromSmf();
                    return;
                case "removeOverlaps": {
                    const base = baseNotes();
                    const indices = selectedIndices();
                    if (indices.length === 0) return;
                    void commitNextNotes(removeOverlaps(base, indices), indices);
                    return;
                }
                case "split":
                    void splitAtPlayhead();
                    return;
                case "join":
                    void joinSelected();
                    return;
                /*
                 * 方向键：**有选区 = 微移音符，无选区 = 滚动视图**。
                 *
                 * 全局 window keydown 捕获先命中 midiEditor.nudge* 并
                 * stopPropagation，滚动容器的 onKeyDown 永远收不到方向键。
                 * “无选区时滚动”因此必须由命令自己完成。
                 */
                case "nudgeLeft":
                    if (selectionRef.current.size === 0) {
                        viewportRef.current.scrollBy(-MIDI_ARROW_SCROLL_PX, 0);
                        return;
                    }
                    void nudgeSelected(-gridSec, 0);
                    return;
                case "nudgeRight":
                    if (selectionRef.current.size === 0) {
                        viewportRef.current.scrollBy(MIDI_ARROW_SCROLL_PX, 0);
                        return;
                    }
                    void nudgeSelected(gridSec, 0);
                    return;
                case "nudgeUp":
                    if (selectionRef.current.size === 0) {
                        viewportRef.current.scrollBy(0, -MIDI_ARROW_SCROLL_PX);
                        return;
                    }
                    void nudgeSelected(0, 1);
                    return;
                case "nudgeDown":
                    if (selectionRef.current.size === 0) {
                        viewportRef.current.scrollBy(0, MIDI_ARROW_SCROLL_PX);
                        return;
                    }
                    void nudgeSelected(0, -1);
                    return;
                case "nudgeOctaveUp":
                    if (selectionRef.current.size === 0) return;
                    void nudgeSelected(0, 12);
                    return;
                case "nudgeOctaveDown":
                    if (selectionRef.current.size === 0) return;
                    void nudgeSelected(0, -12);
                    return;
                case "velocityUp":
                    void changeVelocity(10);
                    return;
                case "velocityDown":
                    void changeVelocity(-10);
                    return;
                case "velocityFixed":
                    dialogs.open("velocityFixed");
                    return;
                case "mute":
                    void toggleMuteSelected();
                    return;
                case "noteProperties":
                    openInspector();
                    return;
                case "zoomIn":
                    viewportRef.current.zoomBy(1.25);
                    return;
                case "zoomOut":
                    viewportRef.current.zoomBy(1 / 1.25);
                    return;
                case "zoomToFit":
                    zoomToFit();
                    return;
                case "zoomToSelection":
                    zoomToSelection();
                    return;
                case "toggleGhosts":
                    patchMidiSettings({ showGhosts: !showGhosts });
                    return;
                case "toggleMidiLayer":
                    dispatch(
                        setTimelineSnapSettings({
                            showMidiNotesInParamEditor: !timelineSnap.showMidiNotesInParamEditor,
                        }),
                    );
                    return;
                case "setGrid":
                    // 【写本地设置，不写全局 session.grid】改 MIDI 网格不该改时间轴网格。
                    if (typeof payload === "string")
                        patchMidiSettings({ grid: payload as GridSize });
                    return;
                case "toggleMidiSnap":
                    patchMidiSettings({ snapEnabled: !snapEnabled });
                    return;
                case "setMidiSnapGrid":
                    if (typeof payload === "string") {
                        patchMidiSettings({ grid: payload as GridSize, snapEnabled: true });
                    }
                    return;
                case "setLane":
                    if (payload === "velocity" || payload === "expression") {
                        setLane(payload);
                    }
                    return;
                case "setChannel": {
                    const channel = typeof payload === "number" ? payload : Number(payload);
                    if (!Number.isInteger(channel)) return;
                    const indices = selectedIndices();
                    if (indices.length === 0) return;
                    const base = baseNotes();
                    const next = base.map((note, index) =>
                        indices.includes(index) ? { ...note, channel } : note,
                    );
                    void commitNextNotes(next, indices);
                    return;
                }
                case "togglePreview": {
                    const current = snapshotRef.current;
                    if (!clip || !current) return;
                    void paramsApi
                        .setMidiPreview(clip.id, takeId || null, !current.data.preview.enabled)
                        .then(() => refreshTake({ silent: true }));
                    return;
                }
                case "previewSettings":
                    dialogs.open("preview");
                    return;
                case "pitchReferenceSettings":
                    dialogs.open("pitchReference");
                    return;
                case "roleMidiTake":
                    void changeRole("midi_take");
                    return;
                case "rolePitchReference":
                    void changeRole("pitch_reference");
                    return;
                case "copyMidiToClipboard":
                    void copyMidiToClipboard();
                    return;
                case "exportMidi":
                    void exportMidi();
                    return;
                case "openHostEditor":
                    void openHostEditor();
                    return;
                case "midiInfo":
                    dialogs.open("info");
                    return;
                case "newNoteHere": {
                    if (menuPointerRef.current.sec >= lengthSec) {
                        showNotice(t("midi_notice_beyond_item"));
                        return;
                    }
                    const created = createNoteAt(
                        menuPointerRef.current.sec,
                        menuPointerRef.current.pitch,
                    );
                    void insertNotesAt([created]);
                    return;
                }
                default:
                    return;
            }
        },
        [
            applySelectionIndices,
            baseNotes,
            menuPointerRef,
            selectionRef,
            dialogs,
            openInspector,
            snapshotRef,
            viewportRef,
            changeRole,
            changeVelocity,
            clip,
            commitNextNotes,
            copyMidiToClipboard,
            copySelected,
            copySelectionAsSmf,
            createNoteAt,
            cutSelected,
            deleteSelected,
            dispatch,
            duplicateSelected,
            exportMidi,
            fitLengthToContent,
            gridSec,
            insertNotesAt,
            joinSelected,
            lengthSec,
            nudgeSelected,
            openHostEditor,
            pasteAnchorSec,
            pasteFromSmf,
            patchMidiSettings,
            refreshTake,
            runLaneCommand,
            selectAdjacentNote,
            selectedIndices,
            setLane,
            showGhosts,
            showNotice,
            snapEnabled,
            splitAtPlayhead,
            t,
            takeId,
            timelineSnap.showMidiNotesInParamEditor,
            toggleMuteSelected,
            zoomToFit,
            zoomToSelection,
        ],
    );

    return {
        pasteAnchorSec,
        insertNotesAt,
        deleteSelected,
        copySelected,
        cutSelected,
        duplicateSelected,
        commitNextNotes,
        nudgeSelected,
        changeVelocity,
        setVelocityFixed,
        toggleMuteSelected,
        splitAtPlayhead,
        joinSelected,
        changeRole,
        setPitchReferenceOptions,
        applyPreview,
        patchPreview,
        copyMidiToClipboard,
        exportMidi,
        openHostEditor,
        zoomToFit,
        zoomToSelection,
        patchMidiSettings,
        setLane,
        setLaneVisible,
        toggleChannelFilter,
        createNoteAt,
        stretchSelection,
        fitLengthToContent,
        copySelectionAsSmf,
        pasteFromSmf,
        runCommand,
    };
}
