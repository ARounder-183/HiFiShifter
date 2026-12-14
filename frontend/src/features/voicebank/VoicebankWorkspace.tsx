import { useEffect, useRef, useState } from "react";
import { fileBrowserApi } from "../../services/api/fileBrowser";
import { useShortcutSuppression } from "../../ui/shortcutScope";
import { openVoicebank, useVoicebank } from "./library";
import { labelInterval } from "./edit";
import {
    constrainSyllableTiming,
    moveBoundary,
    noteName,
    reviewLabels,
    syllablePhones,
    type Marks,
    type Part,
    type ReviewState,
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
    const [relative, setRelative] = useState("");
    const [selected, setSelected] = useState<string | null>(null);
    const [filter, setFilter] = useState("");
    const [reviewFilter, setReviewFilter] = useState("all");
    const [error, setError] = useState("");
    const [busy, setBusy] = useState(false);
    const [head, setHead] = useState(0);
    const [playing, setPlaying] = useState(false);
    const [scope, setScope] = useState("selection");
    const reviewOptions = (["draft", "confirmed", "review", "disabled"] as const).map((value) => ({
        value,
        label: t(reviewLabels[value]),
    }));
    const root = useRef<HTMLDivElement>(null);
    const doc = editor.doc,
        phrase = library?.files.find((f) => f.relative === relative);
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
                setRelative("");
                setSelected(null);
            }
        } catch (e) {
            setError(String(e));
        } finally {
            setBusy(false);
        }
    };
    const load = async (r: string) => {
        const f = library?.files.find((f) => f.relative === r);
        if (!f) return;
        if (await editor.load(f)) {
            phrasePreview.stop();
            setRelative(r);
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
    const edit = (mutate: (next: Marks) => void) => {
        if (!doc) return;
        const next = structuredClone(doc);
        mutate(next);
        next.source = "manual";
        editor.change(next, doc);
    };
    const setPhoneBoundary = (edge: "start" | "end", value: number) => {
        if (!doc || !phone || !Number.isFinite(value)) return;
        editor.change(
            moveBoundary(
                doc,
                doc.phones.findIndex((p) => p.id === phone.id),
                edge,
                value,
            ),
            doc,
        );
    };
    const phone = doc?.phones.find((p) => p.id === selected);
    const syllable = doc?.syllables.find(
        (s) => s.id === selected || `vc:${s.id}` === selected || s.phones.includes(selected ?? ""),
    );
    const vcIndex = doc?.syllables.findIndex((s) => `vc:${s.id}` === selected) ?? -1;
    const members = doc
        ? vcIndex >= 0
            ? [
                  ...syllablePhones(doc, doc.syllables[vcIndex]).filter(
                      (p) => p.role === "nucleus",
                  ),
                  ...syllablePhones(doc, doc.syllables[vcIndex + 1]).filter(
                      (p) => p.role === "onset",
                  ),
              ]
            : phone
              ? [phone]
              : syllable
                ? syllablePhones(doc, syllable)
                : doc.phones
        : [];
    const range = members.length
        ? [
              vcIndex >= 0
                  ? Math.max(
                        members[0].start,
                        Math.min(
                            syllable?.stableEnd ??
                                members[0].start + (members[0].end - members[0].start) * 0.65,
                            members[0].end - 0.01,
                        ),
                    )
                  : members[0].start,
              members.at(-1)!.end,
          ]
        : [0, doc?.duration ?? 0];
    const play = async (mode: "whole" | "selection" | "boundary" | "context" | "head") => {
        if (!phrase || !doc) return;
        let [start, end] =
            mode === "whole" ? [0, doc.duration] : mode === "head" ? [head, doc.duration] : range;
        if (mode === "boundary") {
            start = Math.max(0, range[0] - 0.12);
            end = Math.min(doc.duration, range[0] + 0.18);
        }
        if (mode === "context") {
            start = Math.max(0, start - 0.25);
            end = Math.min(doc.duration, end + 0.25);
        }
        if (end - start < 0.005) return;
        const part: Part = {
            path: phrase.path,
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
    const scoped =
        scope === "phrase" ? doc : vcIndex >= 0 ? members[0] : (phone ?? syllable ?? doc);
    const updateScope = (tags?: string[], review?: ReviewState) =>
        edit((next) => {
            const targets =
                scope !== "phrase" && vcIndex >= 0
                    ? next.phones.filter((p) => members.some((m) => m.id === p.id))
                    : [
                          scope === "phrase"
                              ? next
                              : (next.phones.find((p) => p.id === selected) ??
                                next.syllables.find((s) => s.id === selected) ??
                                next),
                      ];
            for (const target of targets) {
                if (tags) target.tags = tags;
                if (review) target.review = review;
            }
        });
    const visible =
        library?.files.filter((f) => {
            const d = f.document;
            return (
                (reviewFilter === "all" ||
                    d?.review === reviewFilter ||
                    (reviewFilter === "issues" &&
                        (!d || d.warnings?.length || d.review === "review"))) &&
                `${f.relative} ${d?.text} ${d?.tags.join(" ")} ${d?.phones.map((p) => `${p.label} ${p.tags.join(" ")}`).join(" ")} ${d?.syllables.flatMap((s) => s.tags).join(" ")}`
                    .toLowerCase()
                    .includes(filter.toLowerCase().replace(/^#/, ""))
            );
        }) ?? [];
    const next = async () => {
        if (!doc) return;
        edit((n) => {
            n.review = "confirmed";
            n.phones.forEach((p) => {
                if (p.review !== "disabled") p.review = "confirmed";
            });
            n.syllables.forEach((s) => {
                if (s.review !== "disabled") s.review = "confirmed";
            });
        });
        if (await editor.save()) {
            const files = library?.files ?? [],
                index = files.findIndex((f) => f.relative === relative);
            const following = [...files.slice(index + 1), ...files.slice(0, index)].find(
                (f) =>
                    f.document &&
                    f.document.review !== "confirmed" &&
                    f.document.review !== "disabled",
            );
            if (following) await load(following.relative);
        }
    };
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
                    <span className="vb-grow vb-ellipsis">
                        {library?.directory ?? t("vb_open_prepared_library")}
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
                            {visible.map((f) => (
                                <button
                                    key={f.relative}
                                    className={relative === f.relative ? "selected" : ""}
                                    onClick={() => void load(f.relative)}
                                >
                                    <b>{f.relative}</b>
                                    <span>{f.document?.text ?? t("vb_unmarked")}</span>
                                    <small>
                                        {f.document
                                            ? tVars("vb_file_details", {
                                                  status: t(reviewLabels[f.document.review]),
                                                  duration: f.document.duration.toFixed(2),
                                                  count: f.document.warnings?.length ?? 0,
                                              })
                                            : t("vb_generate_marks")}
                                    </small>
                                    <small>{f.document?.tags.map((t) => `#${t}`).join(" ")}</small>
                                </button>
                            ))}
                        </div>
                    </aside>
                    <main className="vb-editor">
                        {!doc || !phrase ? (
                            <div className="vb-empty">
                                <h2>{t("vb_select_phrase_to_calibrate")}</h2>
                                <p>{t("vb_open_library_hint")}</p>
                                <p>{t("vb_auto_tag_hint")}</p>
                                {library?.errors.map((e) => (
                                    <p key={e} className="vb-error">
                                        {e}
                                    </p>
                                ))}
                            </div>
                        ) : (
                            <>
                                <div className="vb-toolbar">
                                    <strong className="vb-grow">{relative}</strong>
                                    <button onClick={() => void next()}>
                                        {t("vb_confirm_next")}
                                    </button>
                                </div>
                                <label className="vb-transcript">
                                    {t("vb_lyrics_romanization")}{" "}
                                    <input
                                        value={doc.text}
                                        onChange={(e) =>
                                            edit((n) => {
                                                n.text = e.target.value;
                                                n.review = "review";
                                            })
                                        }
                                    />
                                </label>
                                <PhraseAnnotationSurface
                                    key={relative}
                                    path={phrase.path}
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
                                            : syllable
                                              ? tVars("vb_syllable_label", {
                                                    label: syllable.label,
                                                })
                                              : t("vb_whole_phrase")}{" "}
                                        · {range[0].toFixed(3)}–{range[1].toFixed(3)}s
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
                                                onValueChange={(value) =>
                                                    editor.change(
                                                        labelInterval(
                                                            doc,
                                                            phone.id,
                                                            value === "breath" ? "br" : phone.label,
                                                            value as typeof phone.role,
                                                        ),
                                                        doc,
                                                    )
                                                }
                                                options={[
                                                    { value: "onset", label: t("vb_onset") },
                                                    { value: "nucleus", label: t("vb_vowel_body") },
                                                    { value: "coda", label: t("vb_coda") },
                                                    { value: "breath", label: t("vb_breath") },
                                                ]}
                                            />
                                            <label>
                                                {t("vb_interval_start")}{" "}
                                                <input
                                                    key={phone.id + ":start:" + phone.start}
                                                    aria-label={t("vb_interval_start")}
                                                    type="number"
                                                    step="0.001"
                                                    disabled={doc.phones[0].id === phone.id}
                                                    defaultValue={phone.start.toFixed(3)}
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
                                                    key={phone.id + ":end:" + phone.end}
                                                    aria-label={t("vb_interval_end")}
                                                    type="number"
                                                    step="0.001"
                                                    disabled={doc.phones.at(-1)!.id === phone.id}
                                                    defaultValue={phone.end.toFixed(3)}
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
                                    {syllable && members.some((p) => p.role === "nucleus") && (
                                        <div className="vb-property-row">
                                            <span>
                                                {tVars("vb_vowel_pitch", {
                                                    pitch:
                                                        syllable.pitch == null
                                                            ? t("vb_unknown_pitch")
                                                            : noteName(syllable.pitch),
                                                })}
                                            </span>
                                            {(
                                                ["vowelAnchor", "stableStart", "stableEnd"] as const
                                            ).map((field) => (
                                                <label key={field}>
                                                    {tVars(
                                                        (
                                                            {
                                                                vowelAnchor: "vb_vowel_anchor",
                                                                stableStart: "vb_stable_start",
                                                                stableEnd: "vb_stable_end",
                                                            } as const
                                                        )[field],
                                                        { label: syllable.label },
                                                    )}
                                                    <input
                                                        key={`${syllable.id}:${field}:${syllable[field]}`}
                                                        type="number"
                                                        step="0.001"
                                                        defaultValue={
                                                            syllable[field]?.toFixed(3) ?? ""
                                                        }
                                                        onBlur={(e) => {
                                                            const value =
                                                                e.target.value === ""
                                                                    ? undefined
                                                                    : Number(e.target.value);
                                                            if (
                                                                value === syllable[field] ||
                                                                (value !== undefined &&
                                                                    !Number.isFinite(value)) ||
                                                                (field === "vowelAnchor" &&
                                                                    value === undefined)
                                                            )
                                                                return;
                                                            edit((n) => {
                                                                const target = n.syllables.find(
                                                                    (s) => s.id === syllable.id,
                                                                )!;
                                                                if (value === undefined) {
                                                                    if (field !== "vowelAnchor")
                                                                        delete target[field];
                                                                } else target[field] = value;
                                                                constrainSyllableTiming(n, target);
                                                                target.review = "review";
                                                                n.review = "review";
                                                            });
                                                        }}
                                                    />
                                                </label>
                                            ))}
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
                                            value={scoped?.review ?? "draft"}
                                            fullWidth={false}
                                            minWidth={140}
                                            onValueChange={(value) =>
                                                updateScope(undefined, value as ReviewState)
                                            }
                                            options={reviewOptions}
                                        />
                                    </div>
                                    <div className="vb-property-row vb-custom-tags-row">
                                        <span className="vb-property-name">
                                            {t("vb_custom_tags_hint")}
                                        </span>
                                        <input
                                            key={`${relative}:${selected}:${scope}:${doc.revision}`}
                                            list="vb-tags"
                                            defaultValue={scoped?.tags.join(" ") ?? ""}
                                            onBlur={(e) =>
                                                updateScope([
                                                    ...new Set(
                                                        e.target.value
                                                            .replace(/#/g, "")
                                                            .split(/[\s,，]+/)
                                                            .filter(Boolean),
                                                    ),
                                                ])
                                            }
                                        />
                                    </div>
                                    <datalist id="vb-tags">
                                        {[
                                            ...new Set(
                                                library?.files.flatMap((f) =>
                                                    f.document
                                                        ? [
                                                              ...f.document.tags,
                                                              ...f.document.phones.flatMap(
                                                                  (p) => p.tags,
                                                              ),
                                                              ...f.document.syllables.flatMap(
                                                                  (s) => s.tags,
                                                              ),
                                                          ]
                                                        : [],
                                                ),
                                            ),
                                        ].map((t) => (
                                            <option key={t} value={t} />
                                        ))}
                                    </datalist>
                                    {doc.warnings?.map((w) => (
                                        <p key={w} className="vb-warning">
                                            {w}
                                        </p>
                                    ))}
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
                    <button
                        disabled={!doc?.automatic}
                        onClick={() => {
                            if (doc?.automatic)
                                edit((n) => {
                                    const phoneState = new Map(
                                        n.phones.map((p) => [
                                            p.id,
                                            { tags: p.tags, review: p.review },
                                        ]),
                                    );
                                    const syllableState = new Map(
                                        n.syllables.map((s) => [
                                            s.id,
                                            { tags: s.tags, review: s.review },
                                        ]),
                                    );
                                    n.phones = structuredClone(doc.automatic!.phones).map((p) => ({
                                        ...p,
                                        ...(phoneState.has(p.id) ? phoneState.get(p.id) : {}),
                                    }));
                                    n.syllables = structuredClone(doc.automatic!.syllables).map(
                                        (s) => ({
                                            ...s,
                                            ...(syllableState.has(s.id)
                                                ? syllableState.get(s.id)
                                                : {}),
                                        }),
                                    );
                                    n.review = "draft";
                                });
                        }}
                    >
                        {t("vb_restore_automatic_boundaries")}
                    </button>
                </footer>
            </div>
        </div>
    );
}
