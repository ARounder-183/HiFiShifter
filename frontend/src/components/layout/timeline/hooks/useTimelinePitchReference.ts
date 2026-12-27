/**
 * 时间轴侧的音高参考：开关、设置窗口、从 MIDI 片段取参考（先设置后提交）。
 *
 * 所有写入都在这里统一收口：检查 `result.ok`、失败用 `notifyPanel` 说明、成功不
 * 发言（菜单勾选 / 横幅 / 派生线已经是反馈）。设置窗口的草稿与音符读取也归这里，
 * 因为「通道计数来自真实音符」需要一次 `get_midi_take`。
 */
import React from "react";

import type { AppDispatch } from "../../../../app/store";
import type { TimelineSessionSlice } from "./useTimelineState";
import type { MessageKey } from "../../../../i18n/messages";
import { fetchTimeline } from "../../../../features/session/sessionSlice";
import { paramsApi } from "../../../../services/api/params";
import { notifyPanel } from "../../../../utils/appNoticeBus";
import { resolveRootTrackId } from "../../../../features/session/trackUtils";
import {
    DEFAULT_MIDI_PITCH_SOURCE,
    normalizePitchSourceState,
    toBackendPitchSource,
    toBackendPitchSourceUpdate,
    type MidiPitchSourceOptions,
} from "../../../../features/midiEditor/pitchSource";
import { normalizeMidiTakeSnapshot, type MidiNote } from "../../../../features/midiEditor/types";
import {
    resolveMidiClipPitchSourceTarget,
    resolveMidiClipSourcePath,
} from "../../../../features/midiEditor/pitchSourceTarget";
import type { ClipInfo } from "../../../../features/session/sessionTypes";

/** 时间轴「音高参考」窗口的两种模式（自身来源 / 取自 MIDI 片段）。 */
export type TimelinePitchReferenceDialog =
    | {
          readonly mode: "options";
          readonly clipId: string;
          readonly takeId: string | null;
          readonly options: MidiPitchSourceOptions;
          readonly notes: readonly MidiNote[] | null;
          readonly scopeLabel: string | null;
          readonly error: string | null;
      }
    | {
          readonly mode: "attach";
          readonly clipId: string;
          readonly sourceClipId: string;
          readonly sourceTakeId: string | null;
          readonly sourceName: string;
          readonly options: MidiPitchSourceOptions;
          readonly notes: readonly MidiNote[] | null;
          readonly sourceLabel: string;
          readonly targetLabel: string;
          readonly hint: string;
          readonly error: string | null;
      };

interface Args {
    readonly dispatch: AppDispatch;
    readonly sessionRef: React.MutableRefObject<TimelineSessionSlice>;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}

function activeTake(clip: ClipInfo | undefined) {
    if (!clip) return null;
    const takes = clip.takes ?? [];
    if (takes.length === 0) return null;
    return (
        (clip.activeTakeId != null ? takes.find((take) => take.id === clip.activeTakeId) : null) ??
        takes[0] ??
        null
    );
}

export function useTimelinePitchReference({ dispatch, sessionRef, t, tVars }: Args) {
    const [dialog, setDialog] = React.useState<TimelinePitchReferenceDialog | null>(null);
    const [busy, setBusy] = React.useState(false);
    /** 读取音符的请求序号：切换目标 / 关窗口后迟到的回包必须被丢弃。 */
    const seqRef = React.useRef(0);

    const close = React.useCallback(() => {
        seqRef.current += 1;
        setBusy(false);
        setDialog(null);
    }, []);

    const reportFailure = React.useCallback(
        (code: string) => {
            const text = t(
                code === "midi_pitch_source_stale"
                    ? "midi_pitch_source_stale"
                    : "midi_pitch_source_failed",
            );
            notifyPanel(text, { tone: "danger", holdMs: 0, detail: code });
            return text;
        },
        [t],
    );

    /** 当前根轨名：自身来源只进入同一根轨组的 `pitch_orig`。 */
    const scopeLabelFor = React.useCallback(
        (clip: ClipInfo): string | null => {
            const tracks = sessionRef.current.tracks;
            const rootId = resolveRootTrackId(tracks, clip.trackId);
            const name = tracks.find((track) => track.id === rootId)?.name?.trim() || rootId;
            return name ? tVars("midi_pitch_source_scope", { name }) : null;
        },
        [sessionRef, tVars],
    );

    /** 从 store 里能直接拿到的音符（避免窗口先闪一下 loading）；拿不到返回 null。 */
    const storeNotesFor = (
        clip: ClipInfo | undefined,
        takeId: string | null,
    ): MidiNote[] | null => {
        if (!clip) return null;
        const takes = clip.takes ?? [];
        if (takes.length === 0) return null;
        const take =
            takeId == null
                ? activeTake(clip)
                : (takes.find((entry) => entry.id === takeId) ?? null);
        const notes = take?.midiTakeNoteData;
        if (!Array.isArray(notes)) return null;
        return notes.map((note) => ({
            ...note,
            muted: note.muted === true,
            releaseVelocity: note.releaseVelocity ?? 0,
        }));
    };

    const loadNotes = React.useCallback(
        (seq: number, clipId: string, takeId: string | null, mode: "options" | "attach") => {
            void (async () => {
                try {
                    const result = await paramsApi.getMidiTake(clipId, takeId);
                    if (seqRef.current !== seq) return;
                    if (!result?.ok || !result.snapshot) {
                        const text = reportFailure(String(result?.error ?? ""));
                        setDialog((prev) =>
                            prev && seqRef.current === seq
                                ? { ...prev, notes: [], error: text }
                                : prev,
                        );
                        return;
                    }
                    const snapshot = normalizeMidiTakeSnapshot(result.snapshot);
                    if (seqRef.current !== seq) return;
                    setDialog((prev) =>
                        prev && prev.mode === mode && seqRef.current === seq
                            ? { ...prev, notes: snapshot.data.notes, error: null }
                            : prev,
                    );
                } catch (cause) {
                    if (seqRef.current !== seq) return;
                    const text = reportFailure(
                        String((cause as { message?: string })?.message ?? ""),
                    );
                    setDialog((prev) =>
                        prev && seqRef.current === seq ? { ...prev, notes: [], error: text } : prev,
                    );
                }
            })();
        },
        [reportFailure],
    );

    /** 打开「音高参考设置...」（来源关闭时也可进入；确定即启用）。 */
    const openOptions = React.useCallback(
        (clipId: string) => {
            const clip = sessionRef.current.clips.find((entry) => entry.id === clipId);
            if (!clip) return;
            const target = resolveMidiClipPitchSourceTarget(clip);
            if (!target || target.legacyOnly) return;
            seqRef.current += 1;
            const seq = seqRef.current;
            const notes = storeNotesFor(clip, target.takeId);
            setDialog({
                mode: "options",
                clipId,
                takeId: target.takeId,
                options: target.options,
                notes,
                scopeLabel: scopeLabelFor(clip),
                error: null,
            });
            if (notes == null) loadNotes(seq, clipId, target.takeId, "options");
        },
        [loadNotes, scopeLabelFor, sessionRef],
    );

    /**
     * 选中一个「取自 MIDI 片段」候选：**先开设置窗口**，不立即 attach。
     *
     * 候选的源 Take id 是显式传进来的（不再是 null 赌 active）；确认时才把
     * `sourceTakeId + options` 一次交给 `attach_midi_pitch_source`。
     */
    const openAttach = React.useCallback(
        (clipId: string, sourceClipId: string, sourceTakeId: string | null) => {
            const session = sessionRef.current;
            const clip = session.clips.find((entry) => entry.id === clipId);
            const source = session.clips.find((entry) => entry.id === sourceClipId);
            if (!clip || !source) return;
            const targetTake = activeTake(clip);
            const sourceTake =
                sourceTakeId == null
                    ? activeTake(source)
                    : (source.takes?.find((take) => take.id === sourceTakeId) ?? null);
            const sourceClipName = source.name || source.id;
            const sourceTakeName = sourceTake?.name?.trim() || sourceTake?.id || sourceClipName;
            const targetTakeName =
                targetTake?.name?.trim() || targetTake?.id || clip.name || clip.id;
            // 预填目标 Take 当前的 options（目标没有 MIDI 状态时用默认值）。
            const options = targetTake
                ? normalizePitchSourceState(targetTake.midiPitchSource).options
                : DEFAULT_MIDI_PITCH_SOURCE;
            seqRef.current += 1;
            const seq = seqRef.current;
            const notes = storeNotesFor(source, sourceTake?.id ?? sourceTakeId);
            setDialog({
                mode: "attach",
                clipId,
                sourceClipId,
                sourceTakeId: sourceTake?.id ?? sourceTakeId,
                sourceName: sourceClipName,
                options,
                notes,
                sourceLabel: tVars("midi_pitch_reference_source", {
                    clip: sourceClipName,
                    take: sourceTakeName,
                }),
                targetLabel: tVars("midi_pitch_reference_target", { name: targetTakeName }),
                hint: t("midi_reference_attach_copy_hint"),
                error: null,
            });
            if (notes == null) {
                loadNotes(seq, sourceClipId, sourceTake?.id ?? sourceTakeId, "attach");
            }
        },
        [loadNotes, sessionRef, t, tVars],
    );

    /** 开关：只翻 enabled，options 原样保留。成功不弹通知，失败 notifyPanel。 */
    const toggle = React.useCallback(
        async (clipId: string, takeId: string | null, enabled: boolean) => {
            try {
                const result = await paramsApi.setMidiPitchSource(clipId, takeId, { enabled });
                if (result && result.ok === false) {
                    reportFailure(String(result.error ?? ""));
                    return;
                }
                await dispatch(fetchTimeline());
            } catch (cause) {
                reportFailure(String((cause as { message?: string })?.message ?? ""));
            }
        },
        [dispatch, reportFailure],
    );

    /** 设置窗口的确定：一次提交（options + enabled:true / attach）。 */
    const confirm = React.useCallback(
        async (options: MidiPitchSourceOptions) => {
            const current = dialog;
            if (!current || busy) return;
            setBusy(true);
            try {
                const result =
                    current.mode === "attach"
                        ? await paramsApi.attachMidiPitchSource(
                              current.clipId,
                              current.sourceClipId,
                              current.sourceTakeId,
                              toBackendPitchSource(options),
                          )
                        : await paramsApi.setMidiPitchSource(
                              current.clipId,
                              current.takeId,
                              toBackendPitchSourceUpdate({ enabled: true, options }),
                          );
                if (result && result.ok === false) {
                    const text = reportFailure(String(result.error ?? ""));
                    setDialog((prev) => (prev ? { ...prev, error: text } : prev));
                    return;
                }
                await dispatch(fetchTimeline());
                seqRef.current += 1;
                setDialog(null);
            } catch (cause) {
                const text = reportFailure(String((cause as { message?: string })?.message ?? ""));
                setDialog((prev) => (prev ? { ...prev, error: text } : prev));
            } finally {
                setBusy(false);
            }
        },
        [busy, dialog, dispatch, reportFailure],
    );

    const setOptions = React.useCallback((options: MidiPitchSourceOptions) => {
        setDialog((prev) => (prev ? { ...prev, options, error: null } : prev));
    }, []);

    /** 「按轨道拆分」的源路径（无路径时由调用方报可见错误，不静默 return）。 */
    const splitSourcePathFor = React.useCallback(
        (clipId: string) =>
            resolveMidiClipSourcePath(
                sessionRef.current.clips.find((entry) => entry.id === clipId),
            ),
        [sessionRef],
    );

    return {
        dialog,
        busy,
        toggle,
        openOptions,
        openAttach,
        confirm,
        setOptions,
        close,
        splitSourcePathFor,
    };
}
