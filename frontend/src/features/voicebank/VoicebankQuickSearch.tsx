import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { MagnifyingGlassIcon } from "@radix-ui/react-icons";
import { useAppDispatch, useAppSelector, useAppStore } from "../../app/hooks";
import { QuickSearchPopup } from "../../components/layout/QuickSearchPopup";
import { useI18n } from "../../i18n/I18nProvider";
import { fileBrowserApi } from "../../services/api/fileBrowser";
import { reportFrontendError } from "../../services/frontendErrorLog";
import { voicebankApi } from "../../services/api/voicebank";
import { isPluginMode } from "../../services/hostCapabilities";
import { useShortcutSuppression } from "../../ui/shortcutScope";
import { AppSelect } from "../../ui";
import { pianoKeySound } from "../../utils/PianoKeySound";
import { matchesAnyKeybinding, selectMergedKeybindings } from "../keybindings";
import {
    applyTimelinePayload,
    checkpointHistory,
    toggleQuickSearchAutoNormalize,
} from "../session/sessionSlice";
import { normalizePlacedClips } from "../session/thunks/importThunks";
import { persistUiSettings } from "../session/thunks/runtimeThunks";
import { openCalibration, openVoicebank, useVoicebank } from "./library";
import {
    kindLabels,
    noteName,
    phraseWavRel,
    reviewLabels,
    searchLibrary,
    type Candidate,
} from "./model";
import { candidateDuration, nearestVoicebankGridLine, placementParts } from "./placement";
import { phrasePreview } from "./preview";
import "./voicebank.css";

export function VoicebankQuickSearch({ open, onClose }: { open: boolean; onClose: () => void }) {
    const { t } = useI18n();
    const [mode, setMode] = useState<"files" | "voicebank">(() =>
        localStorage.getItem("voicebank.searchMode") === "files" ? "files" : "voicebank",
    );
    if (!open) return null;
    if (isPluginMode()) return <QuickSearchPopup open onClose={onClose} />;
    const switchMode = () => {
        const next = mode === "files" ? "voicebank" : "files";
        setMode(next);
        localStorage.setItem("voicebank.searchMode", next);
    };
    return mode === "files" ? (
        <QuickSearchPopup
            open
            onClose={onClose}
            modeSwitchLabel={t("vb_switch_sound_search")}
            onSwitchMode={switchMode}
        />
    ) : (
        <SoundSearch onClose={onClose} onSwitch={switchMode} />
    );
}

function PitchControl({
    value,
    onChange,
    onPointerDone,
    onAudition,
    disabled,
}: {
    value: number | undefined;
    onChange: (pitch: number | undefined) => void;
    onPointerDone: () => void;
    onAudition: () => void;
    disabled: boolean;
}) {
    const { t } = useI18n();
    const drag = useRef<{
        id: number;
        y: number;
        pitch: number | undefined;
        moved: boolean;
    } | null>(null);
    const activeNote = useRef<number>(undefined);
    const releaseTimer = useRef<ReturnType<typeof setTimeout>>(undefined);
    const silence = useCallback(() => {
        clearTimeout(releaseTimer.current);
        releaseTimer.current = undefined;
        if (activeNote.current !== undefined) pianoKeySound.stop(activeNote.current);
        activeNote.current = undefined;
    }, []);
    useEffect(() => silence, [silence]);
    const soundNote = (note: number) => {
        if (note === activeNote.current && releaseTimer.current === undefined) return;
        silence();
        onAudition();
        pianoKeySound.play(note, 0.25);
        activeNote.current = note;
    };
    const releaseNote = () => {
        clearTimeout(releaseTimer.current);
        releaseTimer.current = setTimeout(silence, 130);
    };
    const clampPitch = (pitch: number) => Math.min(127, Math.max(0, pitch));
    const changeFromPointer = (e: PointerEvent<HTMLButtonElement>, finish = false) => {
        const start = drag.current;
        if (!start || start.id !== e.pointerId) return;
        const steps = Math.trunc((start.y - e.clientY) / 8);
        if (steps) start.moved = true;
        const note = clampPitch((start.pitch ?? 60) + steps);
        soundNote(note);
        onChange(
            start.moved
                ? note
                : finish
                  ? start.pitch === undefined
                      ? 60
                      : undefined
                  : start.pitch,
        );
        if (finish) {
            drag.current = null;
            releaseNote();
            onPointerDone();
        }
    };

    return (
        <button
            type="button"
            className="vb-pitch-control"
            disabled={disabled}
            aria-label={`${t("vb_pitch_preference")} · ${value === undefined ? t("vb_pitch_any") : noteName(value)}`}
            aria-pressed={value !== undefined}
            title={t("vb_pitch_drag_hint")}
            onPointerDown={(e) => {
                if (e.button !== 0) return;
                drag.current = { id: e.pointerId, y: e.clientY, pitch: value, moved: false };
                e.currentTarget.setPointerCapture(e.pointerId);
                soundNote(value ?? 60);
            }}
            onPointerMove={(e) => changeFromPointer(e)}
            onPointerUp={(e) => changeFromPointer(e, true)}
            onLostPointerCapture={() => {
                if (!drag.current) return;
                onChange(drag.current.pitch);
                drag.current = null;
                silence();
            }}
            onClick={(e) => {
                if (e.detail !== 0) return;
                soundNote(value ?? 60);
                releaseNote();
                onChange(value === undefined ? 60 : undefined);
            }}
            onKeyDown={(e) => {
                if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
                e.preventDefault();
                const note = clampPitch((value ?? 60) + (e.key === "ArrowUp" ? 1 : -1));
                soundNote(note);
                releaseNote();
                onChange(note);
            }}
        >
            <span aria-hidden="true">↕</span>{" "}
            {value === undefined ? t("vb_pitch_any") : noteName(value)}
        </button>
    );
}

function SoundSearch({ onClose, onSwitch }: { onClose: () => void; onSwitch: () => void }) {
    const { t, tVars } = useI18n();
    const dispatch = useAppDispatch();
    const store = useAppStore();
    const library = useVoicebank();
    const keybindings = useAppSelector(selectMergedKeybindings);
    const playhead = useAppSelector((s) => s.session.playheadSec);
    const bpm = useAppSelector((s) => s.session.bpm);
    const beats = useAppSelector((s) => s.session.beats);
    const grid = useAppSelector((s) => s.session.grid);
    const tempoMap = useAppSelector((s) => s.session.tempoMap);
    const timelineSnap = useAppSelector((s) => s.session.timelineSnap);
    const normalizeAfterPlacement = useAppSelector(
        (s) => s.session.quickSearchAutoNormalizeEnabled,
    );
    const [query, setQuery] = useState("");
    const [pitch, setPitch] = useState<number>();
    const [combinationsOnly, setCombinationsOnly] = useState(false);
    const [allowUnconfirmedAuto, setAllowUnconfirmedAuto] = useState(
        () => localStorage.getItem("voicebank.allowAutoDraft") === "1",
    );
    const [first, setFirst] = useState<{
        candidate: Candidate;
        query: string;
        results: Candidate[];
    }>();
    const left = first?.candidate;
    const [alignGrid, setAlignGrid] = useState(false);
    const [index, setIndex] = useState(0);
    const [error, setError] = useState("");
    const [busy, setBusy] = useState(false);
    const [playingId, setPlayingId] = useState<string>();
    const [audition, setAudition] = useState<"cut" | "context" | "vowel" | "onset">("cut");
    const input = useRef<HTMLInputElement>(null);
    const list = useRef<HTMLDivElement>(null);
    const inFlight = useRef(false);
    const mounted = useRef(false);
    const previewRequest = useRef(0);
    const previousClip = useRef<string>(undefined);
    useShortcutSuppression(true);

    useEffect(() => {
        mounted.current = true;
        const before = document.activeElement as HTMLElement | null;
        input.current?.focus();
        return () => {
            mounted.current = false;
            phrasePreview.stop();
            before?.focus();
        };
    }, []);
    useEffect(() => {
        if (library) return;
        const directory = localStorage.getItem("voicebank.directory");
        if (directory) void openVoicebank(directory).catch((e) => setError(String(e)));
    }, [library]);

    const results = useMemo(
        () =>
            left || query.trim() || pitch !== undefined
                ? searchLibrary(library?.files ?? [], query, {
                      pitch,
                      combinationsOnly,
                      left,
                      allowUnconfirmedAuto,
                  })
                : [],
        [library, query, pitch, combinationsOnly, left, allowUnconfirmedAuto],
    );
    const selectedIndex = Math.min(index, Math.max(0, results.length - 1));
    const selected = results[selectedIndex];
    useEffect(() => {
        list.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" });
    }, [selectedIndex, selected?.id]);

    const stop = () => {
        previewRequest.current++;
        phrasePreview.stop();
        setPlayingId(undefined);
    };
    const close = () => {
        if (inFlight.current) return;
        stop();
        onClose();
    };
    const choose = async () => {
        if (inFlight.current) return;
        inFlight.current = true;
        setBusy(true);
        setError("");
        stop();
        try {
            const p = await fileBrowserApi.pickDirectory();
            if (p.path) {
                await openVoicebank(p.path);
                setFirst(undefined);
                setIndex(0);
            }
        } catch (e) {
            setError(String(e));
        } finally {
            inFlight.current = false;
            if (mounted.current) {
                setBusy(false);
                input.current?.focus();
            }
        }
    };
    const preview = async (c: Candidate) => {
        const request = ++previewRequest.current;
        let parts = c.parts;
        const vowel = c.parts.at(-1)!;
        if (audition === "context") {
            parts = [
                {
                    path: c.phrase.wav_path,
                    start: Math.max(0, c.start - 0.2),
                    end: Math.min(c.phrase.document!.duration_sec, c.end + 0.2),
                    offset: 0,
                    fadeIn: 0.003,
                    fadeOut: 0.005,
                },
            ];
        } else if (audition === "vowel" && !c.join) {
            parts = [{ ...vowel, start: Math.max(vowel.start, c.anchor), offset: 0 }];
        } else if (audition === "onset" && !c.join) {
            parts = c.composition?.consonant.parts ?? [
                { ...vowel, end: Math.min(vowel.end, c.anchor + 0.015) },
            ];
        }
        setError("");
        setPlayingId(undefined);
        try {
            await phrasePreview.play(
                parts.filter((p) => p.start < p.end),
                {
                    onEnd: () => {
                        if (mounted.current && previewRequest.current === request)
                            setPlayingId(undefined);
                    },
                },
            );
            if (mounted.current && previewRequest.current === request && phrasePreview.isPlaying())
                setPlayingId(c.id);
        } catch (e) {
            if (mounted.current && previewRequest.current === request) setError(String(e));
        }
    };
    const place = async (c: Candidate, keepOpen = false) => {
        if (inFlight.current) return;
        const session = store.getState().session;
        const { selectedTrackId, playheadSec } = session;
        if (!selectedTrackId) return;
        inFlight.current = true;
        setBusy(true);
        setError("");
        stop();
        try {
            const target = alignGrid ? nearestVoicebankGridLine(playheadSec, session) : playheadSec;
            const parts = placementParts(c.parts, target);
            if (!parts.length) throw new Error(t("vb_place_failed"));
            const payload = await voicebankApi.import(
                parts,
                selectedTrackId,
                target,
                keepOpen,
                alignGrid ? undefined : previousClip.current,
            );
            if (!payload.ok) throw new Error(t("vb_place_failed"));
            dispatch(checkpointHistory());
            dispatch(applyTimelinePayload(payload));
            previousClip.current =
                payload.created_clip_ids?.length === 1 ? payload.created_clip_ids[0] : undefined;
            if (session.quickSearchAutoNormalizeEnabled) {
                await dispatch(normalizePlacedClips(payload))
                    .unwrap()
                    .catch((e) => {
                        reportFrontendError(`[voicebank] ${String(e)}`);
                    });
            }
            if (!keepOpen) onClose();
            else {
                if (left) setFirst(undefined);
                input.current?.focus();
                input.current?.select();
            }
        } catch (e) {
            setError(String(e));
        } finally {
            inFlight.current = false;
            if (mounted.current) setBusy(false);
        }
    };
    const move = (delta: number) => {
        const next = Math.min(Math.max(0, selectedIndex + delta), results.length - 1);
        if (next < 0 || next === selectedIndex) return;
        setIndex(next);
        void preview(results[next]);
    };
    const resetSelection = () => {
        stop();
        setIndex(0);
    };
    const emptyMessage = !library
        ? t("vb_open_library_search_hint")
        : left || query.trim() || pitch !== undefined
          ? t(left ? "vb_no_join_candidates" : "vb_no_candidates")
          : t("vb_sound_search_placeholder");
    const setFirstSound = () => {
        if (!selected || (!selected.component && !selected.composition) || left) return;
        setFirst({ candidate: selected, query, results });
        setQuery(selected.composition ? `*${selected.composition.vowel}` : "");
        setAudition("cut");
        resetSelection();
        input.current?.focus();
    };
    const returnToFirstSound = () => {
        if (!first) return;
        stop();
        const restored = searchLibrary(library?.files ?? [], first.query, {
            pitch,
            combinationsOnly,
            allowUnconfirmedAuto,
        });
        setQuery(first.query);
        setIndex(
            Math.max(
                0,
                restored.findIndex((c) => c.id === first.candidate.id),
            ),
        );
        setFirst(undefined);
        input.current?.focus();
    };

    const target = alignGrid
        ? nearestVoicebankGridLine(playhead, { bpm, beats, grid, tempoMap, timelineSnap })
        : playhead;

    return (
        <div
            className="vb-search-backdrop"
            onMouseDown={(e) => {
                if (e.target === e.currentTarget) close();
            }}
        >
            <div
                role="dialog"
                aria-label={t("vb_sound_search")}
                className="vb-search"
                onKeyDown={(e) => {
                    if (e.nativeEvent.isComposing || e.defaultPrevented) return;
                    const match = (action: keyof typeof keybindings) =>
                        matchesAnyKeybinding(e.nativeEvent, keybindings[action]);
                    if (match("quickSearch.close")) {
                        e.preventDefault();
                        close();
                    } else if (e.target === input.current && !inFlight.current) {
                        const plainArrow = !e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey;
                        if (plainArrow && e.key === "ArrowLeft" && left) {
                            e.preventDefault();
                            if (!e.repeat) returnToFirstSound();
                        } else if (
                            plainArrow &&
                            e.key === "ArrowRight" &&
                            !left &&
                            (selected?.component || selected?.composition)
                        ) {
                            e.preventDefault();
                            if (!e.repeat) setFirstSound();
                        } else if (match("quickSearch.navigate.down")) {
                            e.preventDefault();
                            move(1);
                        } else if (match("quickSearch.navigate.up")) {
                            e.preventDefault();
                            move(-1);
                        } else if (selected && match("quickSearch.preview")) {
                            e.preventDefault();
                            void preview(selected);
                        } else if (selected && match("quickSearch.confirmContinue")) {
                            e.preventDefault();
                            void place(selected, true);
                        } else if (selected && match("quickSearch.confirm")) {
                            e.preventDefault();
                            void place(selected);
                        }
                    }
                }}
            >
                <div className="vb-search-input">
                    <MagnifyingGlassIcon width="14" height="14" aria-hidden="true" />
                    <input
                        ref={input}
                        role="combobox"
                        aria-label={t("vb_sound_or_tag")}
                        aria-controls="vb-results"
                        aria-expanded={!!results.length}
                        aria-activedescendant={selected ? `vb-result-${selectedIndex}` : undefined}
                        placeholder={t(
                            left
                                ? left.component === "vowel"
                                    ? "vb_join_consonant"
                                    : "vb_join_vowel"
                                : "vb_sound_search_placeholder",
                        )}
                        value={query}
                        autoComplete="off"
                        spellCheck={false}
                        onChange={(e) => {
                            setQuery(e.target.value);
                            resetSelection();
                        }}
                    />
                    <PitchControl
                        value={pitch}
                        onPointerDone={() => input.current?.focus()}
                        onAudition={stop}
                        onChange={(value) => {
                            if (value === pitch) return;
                            setPitch(value);
                            resetSelection();
                        }}
                        disabled={busy}
                    />
                </div>
                {error || library?.errors.length ? (
                    <p className="vb-error" role="alert">
                        {error || library?.errors.join("；")}
                    </p>
                ) : null}
                <div className="vb-search-columns">
                    {first && (
                        <aside className="vb-search-first" aria-label={t("vb_first_sound_choices")}>
                            <button
                                onClick={returnToFirstSound}
                                disabled={busy}
                                aria-keyshortcuts="ArrowLeft"
                            >
                                {t("vb_clear_first_sound")} · {first.query}
                            </button>
                            <div className="vb-search-first-list">
                                {first.results
                                    .filter((c) => c.component || c.composition)
                                    .map((c) => (
                                        <button
                                            key={c.id}
                                            aria-pressed={c.id === first.candidate.id}
                                            disabled={busy}
                                            title={phraseWavRel(c.phrase)}
                                            onClick={() => {
                                                setFirst({ ...first, candidate: c });
                                                resetSelection();
                                                input.current?.focus();
                                            }}
                                        >
                                            <strong>{c.label}</strong>
                                            <span className="vb-ellipsis">{c.context}</span>
                                            {c.id === first.candidate.id && (
                                                <span aria-hidden="true">›</span>
                                            )}
                                        </button>
                                    ))}
                            </div>
                        </aside>
                    )}
                    <div
                        id="vb-results"
                        ref={list}
                        role="listbox"
                        aria-label={t("vb_candidates")}
                        className="vb-results"
                    >
                        {results.map((c, i) => {
                            const context = tVars("vb_candidate_neighbors", {
                                before: c.previous || "–",
                                sound: c.context,
                                after: c.next || "–",
                            });
                            const donor =
                                c.donor &&
                                tVars("vb_consonant_source", {
                                    donor: `${c.donor.label} · ${c.donor.file}`,
                                });
                            const join = c.join && `${c.join.leftFile} → ${c.join.rightFile}`;
                            return (
                                <div
                                    key={c.id}
                                    id={`vb-result-${i}`}
                                    role="option"
                                    aria-selected={i === selectedIndex}
                                    className={`vb-result ${i === selectedIndex ? "selected" : ""}`}
                                    onMouseMove={() => setIndex(i)}
                                    onClick={() => void place(c)}
                                    title={[
                                        `${phraseWavRel(c.phrase)} · ${c.start.toFixed(3)}–${c.end.toFixed(3)}s`,
                                        context,
                                        donor,
                                        join,
                                    ]
                                        .filter(Boolean)
                                        .join("\n")}
                                >
                                    <strong>{c.label}</strong>
                                    <span className="vb-ellipsis">{context}</span>
                                    <span className="vb-ellipsis vb-result-source">
                                        {t(kindLabels[c.kind])}
                                        {join
                                            ? ` · ${join}`
                                            : c.donor
                                              ? ` · ${c.donor.label} → ${c.context}`
                                              : ` · ${phraseWavRel(c.phrase)}`}
                                        {c.tags.length > 0 &&
                                            ` · ${c.tags.map((tag) => `#${tag}`).join(" ")}`}
                                        {c.review_state !== "confirmed" &&
                                            ` · ${t(reviewLabels[c.review_state])}`}
                                    </span>
                                    <span className="vb-result-length">
                                        {c.pitch != null ? noteName(c.pitch) : "–"} ·{" "}
                                        {candidateDuration(c.parts).toFixed(2)}s
                                    </span>
                                    <span aria-hidden="true" className="vb-result-playing">
                                        {playingId === c.id ? "♫" : ""}
                                    </span>
                                </div>
                            );
                        })}
                        {!results.length && <p className="vb-search-empty">{emptyMessage}</p>}
                    </div>
                </div>
                <div className="vb-search-toolbar">
                    <label>
                        <input
                            type="checkbox"
                            checked={normalizeAfterPlacement}
                            onChange={() => {
                                dispatch(toggleQuickSearchAutoNormalize());
                                void dispatch(persistUiSettings());
                                input.current?.focus();
                            }}
                        />
                        {t("qs_auto_normalize")}
                    </label>
                    <label>
                        <input
                            type="checkbox"
                            checked={alignGrid}
                            onChange={(e) => {
                                setAlignGrid(e.target.checked);
                                input.current?.focus();
                            }}
                        />
                        {t("vb_align_vowel_to_grid")}
                    </label>
                    <label>
                        <input
                            type="checkbox"
                            checked={allowUnconfirmedAuto}
                            onChange={(e) => {
                                setAllowUnconfirmedAuto(e.target.checked);
                                localStorage.setItem(
                                    "voicebank.allowAutoDraft",
                                    e.target.checked ? "1" : "0",
                                );
                                resetSelection();
                                input.current?.focus();
                            }}
                        />
                        {t("vb_allow_auto_draft")}
                    </label>
                    {!left && (
                        <label title={t("vb_combinations_help")}>
                            <input
                                type="checkbox"
                                checked={combinationsOnly}
                                onChange={(e) => {
                                    setCombinationsOnly(e.target.checked);
                                    resetSelection();
                                    input.current?.focus();
                                }}
                            />
                            {t("vb_combinations_only")}
                        </label>
                    )}
                    <span className="vb-search-count" title={library?.directory}>
                        {selected
                            ? tVars("vb_candidate_count_alignment", {
                                  count: results.length,
                                  plus: results.length === 500 ? "+" : "",
                                  time: target.toFixed(3),
                              })
                            : ""}
                    </span>
                    <AppSelect
                        disabled={!!left}
                        ariaLabel={t("vb_audition_method")}
                        density="compact"
                        fullWidth={false}
                        value={audition}
                        onValueChange={(value) => setAudition(value as typeof audition)}
                        options={[
                            { value: "cut", label: t("vb_audition_cut") },
                            { value: "context", label: t("vb_audition_context") },
                            { value: "vowel", label: t("vb_vowel_body") },
                            { value: "onset", label: t("vb_audition_onset") },
                        ]}
                    />
                    <button
                        disabled={busy || !selected}
                        onClick={() => {
                            if (selected) void preview(selected);
                        }}
                    >
                        {t("vb_play")}
                    </button>
                    {!left && (selected?.component || selected?.composition) && (
                        <span>{t("vb_choose_first_sound")}</span>
                    )}
                </div>
                <div className="vb-search-toolbar">
                    <button disabled={busy} onClick={() => void choose()}>
                        {t("vb_open_library")}
                    </button>
                    <button
                        disabled={busy}
                        onClick={() => {
                            close();
                            openCalibration();
                        }}
                    >
                        {t("vb_calibration")}
                    </button>
                    <button disabled={busy} className="vb-search-mode" onClick={onSwitch}>
                        {t("vb_file_search")}
                    </button>
                </div>
            </div>
        </div>
    );
}
