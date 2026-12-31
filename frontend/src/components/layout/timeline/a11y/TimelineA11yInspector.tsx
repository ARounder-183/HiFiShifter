/**
 * Exact-edit inspector for the hidden timeline semantics.
 *
 * Screen-reader users and Computer Use agents can select a track or clip in the
 * tree, then use ordinary inputs instead of reproducing drag gestures from pixel
 * coordinates. Every field routes through the same store actions / thunks as the
 * canvas; no second project state is kept here.
 */
import { useEffect, useRef, useState } from "react";
import { useAppDispatch, useAppSelector } from "../../../../app/hooks";
import {
    moveClipRemote,
    seekPlayhead,
    setClipStateRemote,
    setPlayheadSec,
} from "../../../../features/session/sessionSlice";
import type { ClipInfo, TrackInfo } from "../../../../features/session/sessionTypes";
import { useI18n } from "../../../../i18n/I18nProvider";
import { canEditTrackVolume, isPluginMode } from "../../../../services/hostCapabilities";
import { dbOrFloor, parseGainDbInput } from "../../../../utils/gainDb";
import { resolveTrimSnapOffset, resolveTrimSourceWindow } from "../trimSourceWindow";

function formatSeconds(value: number): string {
    if (!Number.isFinite(value)) return "0";
    return String(Number(value.toFixed(3)));
}

function formatGainDbField(db: number): string {
    return String(Number(db.toFixed(1)));
}

function parseFiniteNumber(text: string): number | null {
    const value = Number(text);
    return Number.isFinite(value) ? value : null;
}

type NumberFieldProps = {
    id: string;
    label: string;
    value: number;
    format: (value: number) => string;
    parse: (text: string) => number | null;
    onCommit: (value: number) => void;
    min?: number;
    max?: number;
    disabled?: boolean;
};

function NumberField({
    id,
    label,
    value,
    format,
    parse,
    onCommit,
    min,
    max,
    disabled = false,
}: NumberFieldProps) {
    const [draft, setDraft] = useState(() => format(value));
    const focusedRef = useRef(false);
    const skipBlurCommitRef = useRef(false);
    // 已提交、但 props 还没回响的值。
    //
    // 【为什么需要】一次精确输入可能因焦点弹回触发第二次 onBlur（与
    // ParamA11yLayer 的同一问题）：第二次提交时 `value` 还是旧值，「等于当前值」
    // 的短路不成立，于是同一次编辑发出两条命令、留下两个撤销步。提交过的值在
    // 这里留到 props 追上（或改值）为止，重复提交同一个值直接吞掉。
    const submittedValueRef = useRef<number | null>(null);

    useEffect(() => {
        if (!focusedRef.current) setDraft(format(value));
        submittedValueRef.current = null;
    }, [format, value]);

    const commit = () => {
        const parsed = parse(draft);
        if (parsed === null) {
            setDraft(format(value));
            return;
        }
        let next = parsed;
        if (min !== undefined) next = Math.max(min, next);
        if (max !== undefined) next = Math.min(max, next);
        if (Object.is(next, value) || Math.abs(next - value) < 1e-9) {
            setDraft(format(value));
            return;
        }
        if (
            submittedValueRef.current !== null &&
            Math.abs(next - submittedValueRef.current) < 1e-9
        ) {
            setDraft(format(next));
            return;
        }
        submittedValueRef.current = next;
        onCommit(next);
        setDraft(format(next));
    };

    return (
        <span className="block">
            <label htmlFor={id} className="block">
                {label}
            </label>
            <input
                id={id}
                type="number"
                inputMode="decimal"
                step="any"
                min={min}
                max={max}
                disabled={disabled}
                value={draft}
                onChange={(event) => setDraft(event.target.value)}
                onFocus={(event) => {
                    focusedRef.current = true;
                    event.currentTarget.select();
                }}
                onBlur={() => {
                    focusedRef.current = false;
                    if (skipBlurCommitRef.current) {
                        skipBlurCommitRef.current = false;
                        return;
                    }
                    commit();
                }}
                onKeyDown={(event) => {
                    if (event.key === "Enter") {
                        event.preventDefault();
                        commit();
                        skipBlurCommitRef.current = true;
                        event.currentTarget.blur();
                    } else if (event.key === "Escape") {
                        event.preventDefault();
                        setDraft(format(value));
                        skipBlurCommitRef.current = true;
                        event.currentTarget.blur();
                    }
                }}
                className="mt-0.5 w-32 rounded border border-qt-border bg-qt-base px-1 py-0.5"
            />
        </span>
    );
}

function buildRightTrimPayload(clip: ClipInfo, newLengthSec: number) {
    const lengthSec = Math.max(0.01, newLengthSec);
    const deltaSec = lengthSec - clip.lengthSec;
    const source = resolveTrimSourceWindow({
        edge: "right",
        reversed: clip.reversed,
        loopEnabled: clip.loopEnabled,
        deltaSec,
        rate: clip.playbackRate,
        mediaDurationSec: clip.loopPeriodSec ?? clip.durationSec ?? 0,
        sourceStartSec: clip.sourceStartSec,
        sourceEndSec: clip.sourceEndSec,
    });
    const snapOffsetSec = resolveTrimSnapOffset({
        edge: "right",
        deltaSec,
        snapOffsetSec: clip.snapOffsetSec ?? 0,
        newLengthSec: lengthSec,
    });
    return {
        clipId: clip.id,
        lengthSec,
        ...(source ?? {}),
        snapOffsetSec,
        checkpoint: true,
    };
}

function trackNameOf(track: TrackInfo): string {
    return track.name.trim() || track.id;
}

/**
 * Small keyboard-focusable panel. It is visually hidden until a field receives
 * focus, matching the other semantic layers (no default-layout footprint).
 */
export function TimelineA11yInspector() {
    const dispatch = useAppDispatch();
    const { t } = useI18n();
    const playheadSec = useAppSelector((state) => state.session.playheadSec);
    const tracks = useAppSelector((state) => state.session.tracks);
    const clips = useAppSelector((state) => state.session.clips);
    const selection = useAppSelector((state) => state.session.clipSelection);
    const selectedClipIdState = useAppSelector((state) => state.session.selectedClipId);
    const selectedTrackIdState = useAppSelector((state) => state.session.selectedTrackId);

    const selectedClipId = selection.primaryId ?? selection.ids[0] ?? selectedClipIdState ?? null;
    const selectedClip = selectedClipId
        ? (clips.find((clip) => clip.id === selectedClipId) ?? null)
        : null;
    const selectedTrackId = selectedTrackIdState ?? selectedClip?.trackId ?? null;
    const selectedTrack = selectedTrackId
        ? (tracks.find((track) => track.id === selectedTrackId) ?? null)
        : null;

    const [trackNameDraft, setTrackNameDraft] = useState(() =>
        selectedTrack ? trackNameOf(selectedTrack) : "",
    );
    const trackNameFocusedRef = useRef(false);
    const trackNameSkipBlurRef = useRef(false);
    // 与 NumberField 的 submittedValueRef 同一条防线：焦点弹回后的第二次 onBlur
    // 在 props 还没追上时会把同一个名字再发一遍（→ 两个撤销步）。
    const submittedTrackNameRef = useRef<string | null>(null);
    useEffect(() => {
        if (!trackNameFocusedRef.current && selectedTrack) {
            setTrackNameDraft(trackNameOf(selectedTrack));
        }
        submittedTrackNameRef.current = null;
    }, [selectedTrack]);

    const commitTrackName = () => {
        if (!selectedTrack) return;
        const next = trackNameDraft.trim();
        if (!next || next === selectedTrack.name) {
            setTrackNameDraft(trackNameOf(selectedTrack));
            return;
        }
        if (submittedTrackNameRef.current === next) {
            setTrackNameDraft(next);
            return;
        }
        submittedTrackNameRef.current = next;
        window.dispatchEvent(
            new CustomEvent("hifi:setTrackName", {
                detail: { trackId: selectedTrack.id, name: next },
            }),
        );
        setTrackNameDraft(next);
    };

    return (
        <div
            role="group"
            aria-label={t("a11y_selection_editor")}
            data-hs-a11y="selection-editor"
            className="pointer-events-none absolute left-0 top-0 z-30 h-px w-px overflow-visible"
        >
            <div className="sr-only focus-within:not-sr-only focus-within:pointer-events-auto focus-within:absolute focus-within:left-2 focus-within:top-2 focus-within:z-50 focus-within:block focus-within:rounded focus-within:border focus-within:border-qt-highlight focus-within:bg-qt-window focus-within:p-2 focus-within:text-qt-xs focus-within:text-qt-text">
                <p>{t("a11y_edit_field_description")}</p>
                <NumberField
                    id="hs-a11y-playhead-sec"
                    label={t("a11y_playhead_sec_label")}
                    value={playheadSec}
                    format={formatSeconds}
                    parse={parseFiniteNumber}
                    min={0}
                    onCommit={(sec) => {
                        dispatch(setPlayheadSec(sec));
                        void dispatch(seekPlayhead(sec));
                    }}
                />
                {selectedClip ? (
                    <div role="group" aria-label={t("a11y_selected_clip")} className="mt-1">
                        <NumberField
                            id="hs-a11y-clip-start"
                            label={t("a11y_clip_start_label")}
                            value={selectedClip.startSec}
                            format={formatSeconds}
                            parse={parseFiniteNumber}
                            min={0}
                            onCommit={(startSec) => {
                                void dispatch(
                                    moveClipRemote({ clipId: selectedClip.id, startSec }),
                                );
                            }}
                        />
                        <NumberField
                            id="hs-a11y-clip-length"
                            label={t("a11y_clip_length_label")}
                            value={selectedClip.lengthSec}
                            format={formatSeconds}
                            parse={parseFiniteNumber}
                            min={0.01}
                            onCommit={(lengthSec) => {
                                void dispatch(
                                    setClipStateRemote(
                                        buildRightTrimPayload(selectedClip, lengthSec),
                                    ),
                                );
                            }}
                        />
                        <button
                            id="hs-a11y-split-selection"
                            type="button"
                            className="mt-1 mr-1 rounded border border-qt-border px-1.5 py-0.5"
                            onClick={() => {
                                window.dispatchEvent(
                                    new CustomEvent("hifi:timelineEditOp", {
                                        detail: { op: "split" },
                                    }),
                                );
                            }}
                        >
                            {t("a11y_clip_split_action")}
                        </button>
                        <button
                            id="hs-a11y-delete-selection"
                            type="button"
                            className="mt-1 rounded border border-qt-border px-1.5 py-0.5"
                            onClick={() => {
                                window.dispatchEvent(
                                    new CustomEvent("hifi:timelineEditOp", {
                                        detail: { op: "delete" },
                                    }),
                                );
                            }}
                        >
                            {t("a11y_clip_delete_action")}
                        </button>
                    </div>
                ) : null}
                {selectedTrack ? (
                    <div role="group" aria-label={t("a11y_selected_track")} className="mt-1">
                        <span className="block">
                            <label htmlFor="hs-a11y-track-name" className="block">
                                {t("a11y_track_name_label")}
                            </label>
                            <input
                                id="hs-a11y-track-name"
                                type="text"
                                disabled={isPluginMode()}
                                value={trackNameDraft}
                                onChange={(event) => setTrackNameDraft(event.target.value)}
                                onFocus={(event) => {
                                    trackNameFocusedRef.current = true;
                                    event.currentTarget.select();
                                }}
                                onBlur={() => {
                                    trackNameFocusedRef.current = false;
                                    if (trackNameSkipBlurRef.current) {
                                        trackNameSkipBlurRef.current = false;
                                        return;
                                    }
                                    commitTrackName();
                                }}
                                onKeyDown={(event) => {
                                    if (event.key === "Enter") {
                                        event.preventDefault();
                                        commitTrackName();
                                        trackNameSkipBlurRef.current = true;
                                        event.currentTarget.blur();
                                    } else if (event.key === "Escape") {
                                        event.preventDefault();
                                        setTrackNameDraft(trackNameOf(selectedTrack));
                                        trackNameSkipBlurRef.current = true;
                                        event.currentTarget.blur();
                                    }
                                }}
                                className="mt-0.5 w-40 rounded border border-qt-border bg-qt-base px-1 py-0.5"
                            />
                        </span>
                        <NumberField
                            id="hs-a11y-track-gain-db"
                            label={t("a11y_track_gain_label")}
                            value={dbOrFloor(selectedTrack.volume)}
                            format={formatGainDbField}
                            parse={parseGainDbInput}
                            min={-150}
                            max={24.08}
                            disabled={!canEditTrackVolume()}
                            onCommit={(db) => {
                                window.dispatchEvent(
                                    new CustomEvent("hifi:setTrackGainDb", {
                                        detail: { trackId: selectedTrack.id, db },
                                    }),
                                );
                            }}
                        />
                    </div>
                ) : null}
            </div>
        </div>
    );
}
