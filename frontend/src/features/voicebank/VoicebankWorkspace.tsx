import { useEffect, useRef, useState } from "react";
import { fileBrowserApi } from "../../services/api/fileBrowser";
import { useShortcutSuppression } from "../../ui/shortcutScope";
import { openVoicebank, useVoicebank } from "./library";
import { labelInterval, removeTransition, updateTransition, type TransitionPatch } from "./edit";
import {
    allTagNames,
    constrainSyllableTiming,
    moveBoundary,
    noteName,
    parseSelection,
    phoneRoleLabels,
    provenanceLabels,
    reviewLabels,
    setScopeTags,
    syllableForPhone,
    syllablePhones,
    tagsAtScope,
    transitionKindLabels,
    vowelRange,
    type PhraseMarks,
    type Part,
    type PhoneRole,
    type ReviewState,
    type TagScope,
    type TransitionKind,
} from "./model";
import { PhraseAnnotationSurface } from "./PhraseAnnotationSurface";
import { phrasePreview } from "./preview";
import { useMarksEditor } from "./useMarksEditor";
import { AppSelect } from "../../ui";
import { useI18n } from "../../i18n/I18nProvider";
import { primaryModifierLabel } from "../../i18n/format";
import "./voicebank.css";

export function VoicebankWorkspace() {
    const [open, setOpen] = useState(false);
    useEffect(() => {
        const show = () => setOpen(true);
        window.addEventListener("voicebank:calibrate", show);
        return () => window.removeEventListener("voicebank:calibrate", show);
    }, []);
    return open ? <Calibration onClose={() => setOpen(false)} /> : null;
}

function Calibration({ onClose }: { onClose: () => void }) {
    const { t, tVars } = useI18n();
    const library = useVoicebank();
    const editor = useMarksEditor(library?.directory ?? "");
    const [phraseId, setPhraseId] = useState("");
    const [selected, setSelected] = useState<string | null>(null);
    const [filter, setFilter] = useState("");
    const [reviewFilter, setReviewFilter] = useState("all");
    const [error, setError] = useState("");
    const [busy, setBusy] = useState(false);
    const [head, setHead] = useState(0);
    const [playing, setPlaying] = useState(false);
    const [scope, setScope] = useState("selection");
    const reviewOptions = (["auto_draft", "needs_review", "confirmed", "disabled"] as const).map(
        (value) => ({
            value,
            label: t(reviewLabels[value]),
        }),
    );
    const root = useRef<HTMLDivElement>(null);
    const doc = editor.doc,
        phrase = library?.files.find((f) => f.index.phrase_id === phraseId);
    useShortcutSuppression(true);
    useEffect(() => {
        const previous = document.activeElement as HTMLElement | null;
        root.current?.focus();
        return () => {
            phrasePreview.stop();
            previous?.focus();
        };
    }, []);
    useEffect(() => {
        let frame = 0;
        const tick = () => {
            const p = phrasePreview.position();
            if (p !== null) setHead(p);
            setPlaying(phrasePreview.isPlaying());
            frame = requestAnimationFrame(tick);
        };
        frame = requestAnimationFrame(tick);
        return () => cancelAnimationFrame(frame);
    }, []);
    const choose = async () => {
        if (!(await editor.save())) return;
        setBusy(true);
        setError("");
        try {
            const picked = await fileBrowserApi.pickDirectory();
            if (picked.path) {
                phrasePreview.stop();
                await openVoicebank(picked.path);
                setPhraseId("");
                setSelected(null);
            }
        } catch (e) {
            setError(String(e));
        } finally {
            setBusy(false);
        }
    };
    const load = async (id: string) => {
        const file = library?.files.find((f) => f.index.phrase_id === id);
        if (!file) return;
        if (await editor.load(file)) {
            phrasePreview.stop();
            setPhraseId(id);
            setSelected(null);
            setHead(0);
        }
    };
    const close = async () => {
        if (await editor.save()) {
            phrasePreview.stop();
            onClose();
        }
    };
    const edit = (mutate: (next: PhraseMarks) => void) => {
        if (!doc) return;
        const next = structuredClone(doc);
        mutate(next);
        editor.change(next, doc);
    };
    const applyDocument = (next: PhraseMarks | null) => {
        if (!doc || !next || next === doc) return;
        editor.change(next, doc);
    };
    const selection = parseSelection(selected);
    const phone =
        selection?.kind === "phone" && doc
            ? doc.phones.find((p) => p.id === selection.id)
            : undefined;
    const transition =
        selection?.kind === "transition" && doc
            ? doc.transitions.find((tr) => tr.id === selection.id)
            : undefined;
    const explicitSyllable =
        selection?.kind === "syllable" && doc
            ? doc.syllables.find((s) => s.id === selection.id)
            : undefined;
    const ownerSyllable = phone && doc ? syllableForPhone(doc, phone.id) : undefined;
    const syllable = explicitSyllable ?? ownerSyllable;
    const setPhoneBoundary = (edge: "start" | "end", value: number) => {
        if (!doc || !phone || !Number.isFinite(value)) return;
        const index = doc.phones.findIndex((p) => p.id === phone.id);
        if (index < 0) return;
        editor.change(moveBoundary(doc, index, edge, value), doc);
    };
    const range: [number, number] = !doc
        ? [0, 0]
        : transition
          ? [transition.start_sec, transition.end_sec]
          : phone
            ? [phone.start_sec, phone.end_sec]
            : explicitSyllable
              ? [explicitSyllable.start_sec, explicitSyllable.end_sec]
              : doc.phones.length
                ? [
                      Math.min(...doc.phones.map((p) => p.start_sec)),
                      Math.max(...doc.phones.map((p) => p.end_sec)),
                  ]
                : [0, doc.duration_sec];
    const play = async (mode: "whole" | "selection" | "boundary" | "context" | "head") => {
        if (!phrase || !doc) return;
        let [start, end] =
            mode === "whole"
                ? [0, doc.duration_sec]
                : mode === "head"
                  ? [head, doc.duration_sec]
                  : range;
        if (mode === "boundary") {
            start = Math.max(0, range[0] - 0.12);
            end = Math.min(doc.duration_sec, range[0] + 0.18);
        }
        if (mode === "context") {
            start = Math.max(0, start - 0.25);
            end = Math.min(doc.duration_sec, end + 0.25);
        }
        if (end - start < 0.005) return;
        const part: Part = {
            path: phrase.wav_path,
            start,
            end,
            offset: 0,
            fadeIn: 0.003,
            fadeOut: 0.005,
        };
        setError("");
        try {
            await phrasePreview.play([part], { loop: mode === "boundary" });
        } catch (e) {
            setError(String(e));
        }
    };
    const tagScope: TagScope = !doc
        ? { kind: "phrase" }
        : scope === "phrase"
          ? { kind: "phrase" }
          : transition
            ? {
                  kind: "span",
                  start_sec: transition.start_sec,
                  end_sec: transition.end_sec,
              }
            : explicitSyllable
              ? { kind: "syllable", syllable_id: explicitSyllable.id }
              : phone
                ? { kind: "span", start_sec: phone.start_sec, end_sec: phone.end_sec }
                : syllable
                  ? { kind: "syllable", syllable_id: syllable.id }
                  : { kind: "phrase" };
    const scopedTags = doc ? tagsAtScope(doc, tagScope) : [];
    const reviewTarget =
        scope === "phrase"
            ? doc
            : transition
              ? transition
              : explicitSyllable
                ? explicitSyllable
                : phone
                  ? ownerSyllable
                  : syllable
                    ? syllable
                    : doc;
    const updateTags = (tags: string[]) => {
        if (!doc) return;
        edit((next) => {
            const updated = setScopeTags(next, tagScope, tags, "manual");
            next.tags = updated.tags;
        });
    };
    const updateReview = (state: ReviewState) => {
        if (!doc) return;
        edit((next) => {
            if (scope === "phrase" || (!transition && !explicitSyllable && !phone && !syllable)) {
                next.review_state = state;
                return;
            }
            if (transition) {
                const target = next.transitions.find((tr) => tr.id === transition.id);
                if (target) target.review_state = state;
                return;
            }
            const target = next.syllables.find(
                (s) => s.id === (explicitSyllable?.id ?? ownerSyllable?.id),
            );
            if (target) target.review_state = state;
        });
    };
    const touchSyllable = (next: PhraseMarks, id: string) => {
        const target = next.syllables.find((s) => s.id === id);
        if (!target) return;
        constrainSyllableTiming(next, target);
        target.provenance = "manual";
        if (target.review_state !== "disabled") target.review_state = "needs_review";
        if (next.review_state !== "disabled") next.review_state = "needs_review";
    };
    const updateSyllableAnchor = (id: string, value: number | undefined) => {
        edit((next) => {
            const target = next.syllables.find((s) => s.id === id);
            if (!target) return;
            if (value === undefined) delete target.vowel_onset_sec;
            else target.vowel_onset_sec = value;
            touchSyllable(next, id);
        });
    };
    const updateStableRegion = (
        id: string,
        index: number,
        edge: "start" | "end",
        value: number,
    ) => {
        if (!Number.isFinite(value)) return;
        edit((next) => {
            const target = next.syllables.find((s) => s.id === id);
            if (!target) return;
            const regions = (target.stable_vowel_regions_sec ?? []).map(
                ([start, end]) => [start, end] as [number, number],
            );
            if (!regions[index]) return;
            regions[index][edge === "start" ? 0 : 1] = value;
            target.stable_vowel_regions_sec = regions;
            touchSyllable(next, id);
        });
    };
    const addStableRegion = (id: string) => {
        if (!doc) return;
        const target = doc.syllables.find((s) => s.id === id);
        if (!target) return;
        const [low, high] = vowelRange(doc, target);
        if (high - low < 0.01) return;
        edit((next) => {
            const syllable = next.syllables.find((s) => s.id === id);
            if (!syllable) return;
            syllable.stable_vowel_regions_sec = [
                ...(syllable.stable_vowel_regions_sec ?? []),
                [low, high],
            ];
            touchSyllable(next, id);
        });
    };
    const removeStableRegion = (id: string, index: number) => {
        edit((next) => {
            const target = next.syllables.find((s) => s.id === id);
            if (!target) return;
            target.stable_vowel_regions_sec = (target.stable_vowel_regions_sec ?? []).filter(
                (_, i) => i !== index,
            );
            touchSyllable(next, id);
        });
    };
    const patchTransition = (id: string, patch: TransitionPatch) => {
        if (!doc) return;
        applyDocument(updateTransition(doc, id, patch));
    };
    const visible =
        library?.files.filter((f) => {
            const state = f.document?.review_state ?? f.index.review_state;
            const matchesReview =
                reviewFilter === "all" ||
                state === reviewFilter ||
                (reviewFilter === "issues" &&
                    (!f.document ||
                        !!f.error ||
                        state === "needs_review" ||
                        state === "auto_draft"));
            const haystack = [
                f.index.phrase_id,
                f.index.wav_rel_path,
                f.index.marks_rel_path,
                f.document?.lyric ?? f.index.lyric_summary ?? "",
                f.document?.language ?? "",
                ...(f.document?.syllables.map((s) => s.reading) ?? []),
                ...(f.document?.phones.map((p) => p.label) ?? []),
                ...(f.document?.tags.map((tag) => tag.tag) ?? f.index.tags),
            ]
                .join(" ")
                .toLowerCase();
            return matchesReview && haystack.includes(filter.toLowerCase().replace(/^#/, ""));
        }) ?? [];
    const next = async () => {
        if (!doc) return;
        edit((n) => {
            n.review_state = "confirmed";
            n.syllables.forEach((s) => {
                if (s.review_state !== "disabled") s.review_state = "confirmed";
            });
            n.transitions.forEach((tr) => {
                if (tr.review_state !== "disabled") tr.review_state = "confirmed";
            });
        });
        if (await editor.save()) {
            const files = library?.files ?? [],
                index = files.findIndex((f) => f.index.phrase_id === phraseId);
            const following = [...files.slice(index + 1), ...files.slice(0, index)].find((f) => {
                const state = f.document?.review_state ?? f.index.review_state;
                return f.document && state !== "confirmed" && state !== "disabled";
            });
            if (following) await load(following.index.phrase_id);
        }
    };
    const selectedProvenance =
        phone?.provenance ?? explicitSyllable?.provenance ?? transition?.provenance;
    const tagSuggestions = [
        ...new Set(
            library?.files.flatMap((f) => (f.document ? allTagNames(f.document) : f.index.tags)) ??
                [],
        ),
    ];
    const transitionFrom = transition
        ? doc?.syllables.find((s) => s.id === transition.from_syllable_id)?.reading
        : undefined;
    const transitionTo = transition
        ? transition.to_syllable_id
            ? doc?.syllables.find((s) => s.id === transition.to_syllable_id)?.reading
            : undefined
        : undefined;
    const activeReviewState = reviewTarget?.review_state ?? doc?.review_state ?? "auto_draft";
    return (
        <div className="vb-backdrop">
            <div
                ref={root}
                tabIndex={-1}
                role="dialog"
                aria-modal="true"
                aria-label={t("vb_calibration")}
                className="vb-workspace"
                onKeyDown={(e) => {
                    if (e.key === "Tab") {
                        const items = root.current?.querySelectorAll<HTMLElement>(
                            'button:not(:disabled),input,select,textarea,[tabindex="0"]',
                        );
                        if (items?.length) {
                            const first = items[0],
                                last = items[items.length - 1];
                            if (e.shiftKey && document.activeElement === first) {
                                e.preventDefault();
                                last.focus();
                            } else if (!e.shiftKey && document.activeElement === last) {
                                e.preventDefault();
                                first.focus();
                            }
                        }
                    }
                    if (e.key === "Escape") {
                        e.preventDefault();
                        if (phrasePreview.isPlaying()) phrasePreview.stop();
                        else {
                            (e.target as HTMLElement).blur();
                            void close();
                        }
                    }
                    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
                        e.preventDefault();
                        if ((e.target as HTMLElement).matches("input")) root.current?.focus();
                        void editor.save();
                    }
                    const input = (e.target as HTMLElement).matches("input,textarea,select");
                    if (!input && (e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
                        e.preventDefault();
                        if (e.shiftKey) editor.redo();
                        else editor.undo();
                    }
                    if (!input && !e.repeat && e.code === "Space") {
                        e.preventDefault();
                        if (phrasePreview.isPlaying()) phrasePreview.stop();
                        else void play("head");
                    }
                }}
            >
                <header className="vb-toolbar">
                    <strong>{t("vb_calibration")}</strong>
                    <span className="vb-grow vb-ellipsis" title={library?.directory}>
                        {library?.manifest
                            ? `${library.manifest.name} · ${library.manifest.library_id}`
                            : (library?.directory ?? t("vb_open_prepared_library"))}
                    </span>
                    <button disabled={busy} onClick={() => void choose()}>
                        {t("vb_open_library")}
                    </button>
                    <button onClick={() => void close()}>{t("vb_save_close")}</button>
                </header>
                {(error || editor.error) && (
                    <div className="vb-error" role="alert">
                        {error || editor.error}
                        <button onClick={() => void editor.save()}>{t("vb_retry_save")}</button>
                    </div>
                )}
                <div className="vb-workspace-body">
                    <aside className="vb-files">
                        <input
                            aria-label={t("vb_filter_files")}
                            placeholder={t("vb_filter_files_placeholder")}
                            value={filter}
                            onChange={(e) => setFilter(e.target.value)}
                        />
                        <AppSelect
                            ariaLabel={t("vb_filter_review_status")}
                            value={reviewFilter}
                            onValueChange={setReviewFilter}
                            options={[
                                {
                                    value: "all",
                                    label: tVars("vb_filter_all_files", {
                                        count: library?.files.length ?? 0,
                                    }),
                                },
                                { value: "issues", label: t("vb_filter_issues") },
                                ...reviewOptions,
                            ]}
                        />
                        <div className="vb-file-list">
                            {visible.map((f) => {
                                const state = f.document?.review_state ?? f.index.review_state;
                                const tags = f.document ? allTagNames(f.document) : f.index.tags;
                                return (
                                    <button
                                        key={f.index.phrase_id}
                                        className={phraseId === f.index.phrase_id ? "selected" : ""}
                                        title={`${f.index.phrase_id} · ${f.index.wav_rel_path}`}
                                        onClick={() => void load(f.index.phrase_id)}
                                    >
                                        <b>{f.index.phrase_id}</b>
                                        <span>
                                            {f.document?.lyric ??
                                                f.index.lyric_summary ??
                                                t("vb_unmarked")}
                                        </span>
                                        <small>
                                            {tVars("vb_file_details", {
                                                status: t(reviewLabels[state]),
                                                duration: f.index.duration_sec.toFixed(2),
                                            })}
                                        </small>
                                        <small className="vb-ellipsis">
                                            {tags.map((tag) => `#${tag}`).join(" ")}
                                        </small>
                                    </button>
                                );
                            })}
                        </div>
                    </aside>
                    <main className="vb-editor">
                        {!doc || !phrase ? (
                            <div className="vb-empty">
                                <h2>
                                    {phrase && !doc
                                        ? t("vb_unmarked")
                                        : t("vb_select_phrase_to_calibrate")}
                                </h2>
                                <p>
                                    {phrase && !doc
                                        ? t("vb_generate_marks")
                                        : t("vb_open_library_hint")}
                                </p>
                                <p>{t("vb_auto_tag_hint")}</p>
                                {phrase?.error && <p className="vb-error">{phrase.error}</p>}
                                {library?.errors.map((e) => (
                                    <p key={e} className="vb-error">
                                        {e}
                                    </p>
                                ))}
                            </div>
                        ) : (
                            <>
                                <div className="vb-toolbar">
                                    <strong className="vb-grow vb-ellipsis">
                                        {phrase.index.phrase_id}
                                    </strong>
                                    <button onClick={() => void next()}>
                                        {t("vb_confirm_next")}
                                    </button>
                                </div>
                                {phrase.error && <p className="vb-warning">{phrase.error}</p>}
                                <div className="vb-transcript">
                                    <label>
                                        {t("vb_lyrics_romanization")}{" "}
                                        <input
                                            value={doc.lyric ?? ""}
                                            onChange={(e) =>
                                                edit((n) => {
                                                    n.lyric = e.target.value || null;
                                                    if (n.review_state !== "disabled")
                                                        n.review_state = "needs_review";
                                                })
                                            }
                                        />
                                    </label>
                                    <label>
                                        {t("vb_language")}{" "}
                                        <input
                                            key={`${phraseId}:language:${doc.language}`}
                                            defaultValue={doc.language}
                                            onBlur={(e) => {
                                                const value = e.target.value.trim();
                                                if (!value || value === doc.language) return;
                                                edit((n) => {
                                                    n.language = value;
                                                    if (n.review_state !== "disabled")
                                                        n.review_state = "needs_review";
                                                });
                                            }}
                                        />
                                    </label>
                                </div>
                                <PhraseAnnotationSurface
                                    key={phraseId}
                                    path={phrase.wav_path}
                                    document={doc}
                                    selected={selected}
                                    onSelect={setSelected}
                                    onChange={editor.preview}
                                    onCommit={editor.commit}
                                    onUndo={editor.undo}
                                    onRedo={editor.redo}
                                    playhead={head}
                                    onSeek={(t) => {
                                        phrasePreview.stop();
                                        setHead(t);
                                    }}
                                />
                                <div className="vb-toolbar">
                                    <button onClick={() => void play("whole")}>
                                        ▶ {t("vb_whole_phrase")}
                                    </button>
                                    <button onClick={() => void play("selection")}>
                                        ▶ {t("vb_play_selection")}
                                    </button>
                                    <button onClick={() => void play("boundary")}>
                                        ↻ {t("vb_play_boundary")}
                                    </button>
                                    <button onClick={() => void play("context")}>
                                        ▶ {t("vb_context")}
                                    </button>
                                    <button onClick={() => void play("head")}>
                                        ▶ {t("vb_from_playhead")}
                                    </button>
                                    <button onClick={() => phrasePreview.stop()}>
                                        ■ {t("vb_stop")}
                                    </button>
                                    <span>
                                        {playing ? `${t("vb_playing")} · ` : ""}
                                        {head.toFixed(3)}s
                                    </span>
                                </div>
                                <details className="vb-properties">
                                    <summary>{t("vb_annotation_details")}</summary>
                                    <strong className="vb-selection-summary">
                                        {phone
                                            ? tVars("vb_phone_label", { label: phone.label })
                                            : explicitSyllable
                                              ? tVars("vb_syllable_label", {
                                                    label: explicitSyllable.reading,
                                                })
                                              : transition
                                                ? tVars("vb_transition_label", {
                                                      label: transition.reading,
                                                  })
                                                : t("vb_whole_phrase")}{" "}
                                        · {range[0].toFixed(3)}–{range[1].toFixed(3)}s
                                        {selectedProvenance && (
                                            <>
                                                {" "}
                                                · {t("vb_provenance")}:{" "}
                                                {t(provenanceLabels[selectedProvenance])}
                                            </>
                                        )}
                                    </strong>
                                    {phone && (
                                        <div className="vb-property-row">
                                            <span className="vb-property-name">
                                                {t("vb_phone_role")}
                                            </span>
                                            <AppSelect
                                                ariaLabel={t("vb_phone_role")}
                                                value={phone.role}
                                                fullWidth={false}
                                                minWidth={140}
                                                onValueChange={(value) => {
                                                    const nextLabel =
                                                        value === "breath" && !phone.label.trim()
                                                            ? "br"
                                                            : phone.label;
                                                    editor.change(
                                                        labelInterval(
                                                            doc,
                                                            phone.id,
                                                            nextLabel,
                                                            value as PhoneRole,
                                                        ),
                                                        doc,
                                                    );
                                                }}
                                                options={(
                                                    [
                                                        "onset",
                                                        "nucleus",
                                                        "coda",
                                                        "silence",
                                                        "breath",
                                                    ] as const
                                                ).map((value) => ({
                                                    value,
                                                    label: t(phoneRoleLabels[value]),
                                                }))}
                                            />
                                            <label>
                                                {t("vb_interval_start")}{" "}
                                                <input
                                                    key={phone.id + ":start:" + phone.start_sec}
                                                    aria-label={t("vb_interval_start")}
                                                    type="number"
                                                    step="0.001"
                                                    disabled={doc.phones[0]?.id === phone.id}
                                                    defaultValue={phone.start_sec.toFixed(3)}
                                                    onBlur={(e) =>
                                                        setPhoneBoundary(
                                                            "start",
                                                            Number(e.target.value),
                                                        )
                                                    }
                                                />
                                            </label>
                                            <label>
                                                {t("vb_interval_end")}{" "}
                                                <input
                                                    key={phone.id + ":end:" + phone.end_sec}
                                                    aria-label={t("vb_interval_end")}
                                                    type="number"
                                                    step="0.001"
                                                    disabled={doc.phones.at(-1)?.id === phone.id}
                                                    defaultValue={phone.end_sec.toFixed(3)}
                                                    onBlur={(e) =>
                                                        setPhoneBoundary(
                                                            "end",
                                                            Number(e.target.value),
                                                        )
                                                    }
                                                />
                                            </label>
                                        </div>
                                    )}
                                    {syllable &&
                                        doc &&
                                        syllablePhones(doc, syllable).some(
                                            (p) => p.role === "nucleus",
                                        ) && (
                                            <div className="vb-property-row">
                                                <span>
                                                    {tVars("vb_vowel_pitch", {
                                                        pitch:
                                                            syllable.f0_median_midi == null
                                                                ? t("vb_unknown_pitch")
                                                                : noteName(syllable.f0_median_midi),
                                                    })}
                                                </span>
                                                <label>
                                                    {tVars("vb_vowel_anchor", {
                                                        label: syllable.reading,
                                                    })}
                                                    <input
                                                        key={`${syllable.id}:vowel_onset:${syllable.vowel_onset_sec ?? ""}`}
                                                        type="number"
                                                        step="0.001"
                                                        defaultValue={
                                                            syllable.vowel_onset_sec?.toFixed(3) ??
                                                            ""
                                                        }
                                                        onBlur={(e) => {
                                                            const raw = e.target.value.trim();
                                                            if (raw === "") {
                                                                if (
                                                                    syllable.vowel_onset_sec == null
                                                                )
                                                                    return;
                                                                updateSyllableAnchor(
                                                                    syllable.id,
                                                                    undefined,
                                                                );
                                                                return;
                                                            }
                                                            const value = Number(raw);
                                                            if (
                                                                !Number.isFinite(value) ||
                                                                value === syllable.vowel_onset_sec
                                                            )
                                                                return;
                                                            updateSyllableAnchor(
                                                                syllable.id,
                                                                value,
                                                            );
                                                        }}
                                                    />
                                                </label>
                                            </div>
                                        )}
                                    {syllable &&
                                        doc &&
                                        syllablePhones(doc, syllable).some(
                                            (p) => p.role === "nucleus",
                                        ) && (
                                            <div className="vb-property-row">
                                                <span className="vb-property-name">
                                                    {t("vb_stable_regions")}
                                                </span>
                                                {(syllable.stable_vowel_regions_sec ?? []).map(
                                                    ([start, end], index) => {
                                                        const label = `${syllable.reading} #${index + 1}`;
                                                        return (
                                                            <span
                                                                key={`${syllable.id}:stable:${index}:${start}:${end}`}
                                                                className="vb-stable-region-editor"
                                                            >
                                                                <label>
                                                                    {tVars("vb_stable_start", {
                                                                        label,
                                                                    })}
                                                                    <input
                                                                        type="number"
                                                                        step="0.001"
                                                                        defaultValue={start.toFixed(
                                                                            3,
                                                                        )}
                                                                        onBlur={(e) =>
                                                                            updateStableRegion(
                                                                                syllable.id,
                                                                                index,
                                                                                "start",
                                                                                Number(
                                                                                    e.target.value,
                                                                                ),
                                                                            )
                                                                        }
                                                                    />
                                                                </label>
                                                                <label>
                                                                    {tVars("vb_stable_end", {
                                                                        label,
                                                                    })}
                                                                    <input
                                                                        type="number"
                                                                        step="0.001"
                                                                        defaultValue={end.toFixed(
                                                                            3,
                                                                        )}
                                                                        onBlur={(e) =>
                                                                            updateStableRegion(
                                                                                syllable.id,
                                                                                index,
                                                                                "end",
                                                                                Number(
                                                                                    e.target.value,
                                                                                ),
                                                                            )
                                                                        }
                                                                    />
                                                                </label>
                                                                <button
                                                                    aria-label={t(
                                                                        "vb_remove_stable_region",
                                                                    )}
                                                                    onClick={() =>
                                                                        removeStableRegion(
                                                                            syllable.id,
                                                                            index,
                                                                        )
                                                                    }
                                                                >
                                                                    ×
                                                                </button>
                                                            </span>
                                                        );
                                                    },
                                                )}
                                                <button
                                                    onClick={() => addStableRegion(syllable.id)}
                                                >
                                                    {t("vb_add_stable_region")}
                                                </button>
                                            </div>
                                        )}
                                    {transition && (
                                        <div className="vb-property-row">
                                            <label>
                                                {t("vb_transition_reading")}{" "}
                                                <input
                                                    key={`${transition.id}:reading:${transition.reading}`}
                                                    defaultValue={transition.reading}
                                                    onBlur={(e) => {
                                                        const value = e.target.value.trim();
                                                        if (!value || value === transition.reading)
                                                            return;
                                                        patchTransition(transition.id, {
                                                            reading: value,
                                                        });
                                                    }}
                                                />
                                            </label>
                                            <label>
                                                {t("vb_transition_kind")}{" "}
                                                <AppSelect
                                                    ariaLabel={t("vb_transition_kind")}
                                                    value={transition.kind}
                                                    fullWidth={false}
                                                    minWidth={160}
                                                    onValueChange={(value) =>
                                                        patchTransition(transition.id, {
                                                            kind: value as TransitionKind,
                                                        })
                                                    }
                                                    options={(
                                                        [
                                                            "cross_syllable_vc",
                                                            "intra_syllable_vc",
                                                            "vv",
                                                        ] as const
                                                    ).map((kind) => ({
                                                        value: kind,
                                                        label: t(transitionKindLabels[kind]),
                                                    }))}
                                                />
                                            </label>
                                            <span className="vb-property-name">
                                                {t("vb_transition_from")}:{" "}
                                                {transitionFrom ?? transition.from_syllable_id}
                                                {" · "}
                                                {t("vb_transition_to")}: {transitionTo ?? "–"}
                                            </span>
                                            <label>
                                                {t("vb_transition_start")}{" "}
                                                <input
                                                    key={`${transition.id}:start:${transition.start_sec}`}
                                                    type="number"
                                                    step="0.001"
                                                    defaultValue={transition.start_sec.toFixed(3)}
                                                    onBlur={(e) =>
                                                        patchTransition(transition.id, {
                                                            start_sec: Number(e.target.value),
                                                        })
                                                    }
                                                />
                                            </label>
                                            <label>
                                                {t("vb_transition_boundary")}{" "}
                                                <input
                                                    key={`${transition.id}:boundary:${transition.boundary_sec}`}
                                                    type="number"
                                                    step="0.001"
                                                    defaultValue={transition.boundary_sec.toFixed(
                                                        3,
                                                    )}
                                                    onBlur={(e) =>
                                                        patchTransition(transition.id, {
                                                            boundary_sec: Number(e.target.value),
                                                        })
                                                    }
                                                />
                                            </label>
                                            <label>
                                                {t("vb_transition_end")}{" "}
                                                <input
                                                    key={`${transition.id}:end:${transition.end_sec}`}
                                                    type="number"
                                                    step="0.001"
                                                    defaultValue={transition.end_sec.toFixed(3)}
                                                    onBlur={(e) =>
                                                        patchTransition(transition.id, {
                                                            end_sec: Number(e.target.value),
                                                        })
                                                    }
                                                />
                                            </label>
                                            <button
                                                onClick={() =>
                                                    applyDocument(
                                                        removeTransition(doc, transition.id),
                                                    )
                                                }
                                            >
                                                {t("vb_remove_transition")}
                                            </button>
                                        </div>
                                    )}
                                    <div className="vb-property-row vb-tag-row">
                                        <span className="vb-property-name">
                                            {t("vb_tag_applies_to")}
                                        </span>
                                        <AppSelect
                                            ariaLabel={t("vb_tag_scope")}
                                            value={scope}
                                            fullWidth={false}
                                            minWidth={140}
                                            onValueChange={setScope}
                                            options={[
                                                {
                                                    value: "selection",
                                                    label: t("vb_current_selection"),
                                                },
                                                {
                                                    value: "phrase",
                                                    label: t("vb_whole_phrase"),
                                                },
                                            ]}
                                        />
                                        <span className="vb-property-name">
                                            {t("vb_review_status")}
                                        </span>
                                        <AppSelect
                                            ariaLabel={t("vb_review_status")}
                                            value={activeReviewState}
                                            fullWidth={false}
                                            minWidth={140}
                                            disabled={!reviewTarget}
                                            onValueChange={(value) =>
                                                updateReview(value as ReviewState)
                                            }
                                            options={reviewOptions}
                                        />
                                    </div>
                                    <div className="vb-property-row vb-custom-tags-row">
                                        <span className="vb-property-name">
                                            {t("vb_custom_tags_hint")}
                                        </span>
                                        <input
                                            key={`${phraseId}:${selected ?? "none"}:${scope}:${scopedTags.join(" ")}`}
                                            list="vb-tags"
                                            defaultValue={scopedTags.join(" ")}
                                            onBlur={(e) =>
                                                updateTags(
                                                    e.target.value
                                                        .replace(/#/g, "")
                                                        .split(/[\s,，]+/)
                                                        .filter(Boolean),
                                                )
                                            }
                                        />
                                    </div>
                                    <datalist id="vb-tags">
                                        {tagSuggestions.map((tag) => (
                                            <option key={tag} value={tag} />
                                        ))}
                                    </datalist>
                                </details>
                            </>
                        )}
                    </main>
                </div>
                <footer className="vb-toolbar">
                    <span className="vb-grow">
                        {tVars("vb_editor_shortcuts", {
                            modifier: primaryModifierLabel(),
                            status: t(
                                (
                                    {
                                        saved: "vb_status_saved",
                                        unsaved: "vb_status_unsaved",
                                        saving: "vb_status_saving",
                                        failed: "vb_status_failed",
                                    } as const
                                )[editor.status],
                            ),
                        })}
                    </span>
                    <button disabled={!editor.canUndo} onClick={editor.undo}>
                        {t("vb_undo")}
                    </button>
                    <button disabled={!editor.canRedo} onClick={editor.redo}>
                        {t("vb_redo")}
                    </button>
                </footer>
            </div>
        </div>
    );
}
