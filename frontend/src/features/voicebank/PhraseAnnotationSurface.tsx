import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent } from "react";
import {
    completeTimeline,
    labelInterval,
    removeBoundary,
    splitBoundary,
    type BoundaryEdit,
} from "./edit";
import {
    moveBoundary,
    parseSelection,
    provenanceLabels,
    reviewLabels,
    selectionKey,
    syllableForPhone,
    transitionKindLabels,
    type PhraseMarks,
    type ReviewState,
} from "./model";
import { phrasePreview } from "./preview";
import { useI18n } from "../../i18n/I18nProvider";

interface Props {
    path: string;
    document: PhraseMarks;
    selected: string | null;
    onSelect: (key: string) => void;
    onChange: (doc: PhraseMarks) => void;
    onCommit: (before: PhraseMarks) => void;
    onUndo?: () => void;
    onRedo?: () => void;
    playhead: number;
    onSeek: (time: number) => void;
}
type Drag =
    | {
          kind: "boundary";
          id: string;
          before: PhraseMarks;
          x: number;
          pointerId: number;
          moved: boolean;
      }
    | { kind: "pan"; x: number; left: number; pointerId: number }
    | { kind: "seek"; pointerId: number }
    | null;
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const MAX_ZOOM = 512;
const reviewGlyph: Record<ReviewState, string> = {
    confirmed: "✓",
    auto_draft: "○",
    needs_review: "!",
    disabled: "×",
};

export function PhraseAnnotationSurface({
    path,
    document: doc,
    selected,
    onSelect,
    onChange,
    onCommit,
    onUndo,
    onRedo,
    playhead,
    onSeek,
}: Props) {
    const { t, tVars, shortcut } = useI18n();
    const [buffer, setBuffer] = useState<AudioBuffer | null>(null);
    const [error, setError] = useState("");
    const [zoom, setZoom] = useState(1);
    const zoomRef = useRef(1);
    const zoomAnchor = useRef<{ ratio: number; x: number } | null>(null);
    const [boundaryId, setBoundaryId] = useState<string | null>(null);
    const canvas = useRef<HTMLCanvasElement>(null);
    const scroll = useRef<HTMLDivElement>(null);
    const surface = useRef<HTMLDivElement>(null);
    const labels = useRef(new Map<string, HTMLInputElement>());
    const labelBefore = useRef<PhraseMarks | null>(null);
    const preserveViewForFocus = useRef<string | null>(null);
    const drag = useRef<Drag>(null);
    const [width, setWidth] = useState(900);
    const [viewLeft, setViewLeft] = useState(0);
    const selection = parseSelection(selected);
    const selectedPhoneId = selection?.kind === "phone" ? selection.id : null;
    const selectedSyllableId = selection?.kind === "syllable" ? selection.id : null;
    const selectedTransitionId = selection?.kind === "transition" ? selection.id : null;
    const selectedPhone = doc.phones.find((p) => p.id === selectedPhoneId);
    const selectedSyllable = doc.syllables.find((s) => s.id === selectedSyllableId);
    const selectedTransition = doc.transitions.find((tr) => tr.id === selectedTransitionId);
    const ownerSyllable = selectedPhoneId ? syllableForPhone(doc, selectedPhoneId) : undefined;
    const boundaryIndex = doc.phones.findIndex((p) => p.id === boundaryId);
    const pct = (time: number) => `${(time / doc.duration_sec) * 100}%`;

    useEffect(() => {
        let cancelled = false;
        setBuffer(null);
        setError("");
        void phrasePreview
            .buffer(path)
            .then((b) => {
                if (!cancelled) setBuffer(b);
            })
            .catch((e) => {
                if (!cancelled) setError(String(e));
            });
        return () => {
            cancelled = true;
        };
    }, [path]);
    useEffect(() => {
        const node = scroll.current;
        if (!node) return;
        const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
        observer.observe(node);
        return () => observer.disconnect();
    }, []);

    // React wheel listeners are passive. The editor owns the wheel while hovered,
    // so attach a native listener to keep the modal still while zooming at the cursor.
    useEffect(() => {
        const node = scroll.current;
        if (!node) return;
        const wheel = (e: WheelEvent) => {
            e.preventDefault();
            const old = zoomRef.current;
            const next = clamp(old * Math.exp(-clamp(e.deltaY, -300, 300) * 0.002), 1, MAX_ZOOM);
            const x = e.clientX - node.getBoundingClientRect().left;
            const ratio = (x + node.scrollLeft) / (width * old);
            zoomAnchor.current = { ratio, x };
            zoomRef.current = next;
            setZoom(next);
        };
        node.addEventListener("wheel", wheel, { passive: false });
        return () => node.removeEventListener("wheel", wheel);
    }, [width]);

    // Restore the cursor's time only after React has expanded the scroll content.
    // A requestAnimationFrame from the wheel handler can run before that commit.
    useLayoutEffect(() => {
        const anchor = zoomAnchor.current;
        if (anchor && scroll.current) {
            scroll.current.scrollLeft = anchor.ratio * width * zoom - anchor.x;
            zoomAnchor.current = null;
        }
    }, [zoom, width]);

    useEffect(() => {
        const c = canvas.current,
            ctx = c?.getContext("2d");
        if (!c || !ctx || !buffer) return;
        // Draw only the visible samples; deep zoom must not allocate a huge canvas.
        const w = Math.max(1, Math.ceil(width)),
            h = 220,
            dpr = window.devicePixelRatio || 1;
        c.width = w * dpr;
        c.height = h * dpr;
        c.style.width = `${w}px`;
        c.style.height = `${h}px`;
        c.style.left = `${viewLeft}px`;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);
        const samples = buffer.getChannelData(0);
        ctx.strokeStyle =
            getComputedStyle(c).getPropertyValue("--vb-wave-color").trim() || "#8bb9cc";
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let x = 0; x < w; x += 1) {
            const a = Math.floor(((x + viewLeft) / (width * zoom)) * samples.length),
                b = Math.min(
                    samples.length,
                    Math.max(
                        a + 1,
                        Math.floor(((x + viewLeft + 1) / (width * zoom)) * samples.length),
                    ),
                );
            let min = 0,
                max = 0;
            for (let i = a; i < b; i += 1) {
                min = Math.min(min, samples[i]);
                max = Math.max(max, samples[i]);
            }
            ctx.moveTo(x + 0.5, h / 2 - max * 96);
            ctx.lineTo(x + 0.5, h / 2 - min * 96);
        }
        ctx.stroke();
    }, [buffer, width, zoom, viewLeft]);

    useEffect(() => {
        const node = scroll.current;
        if (!phrasePreview.isPlaying() || !node) return;
        const x = (playhead / doc.duration_sec) * width * zoom;
        if (x < node.scrollLeft || x > node.scrollLeft + width - 20)
            node.scrollLeft = Math.max(0, x - width / 4);
    }, [playhead, doc.duration_sec, width, zoom]);

    const timeAt = (clientX: number) => {
        const r = surface.current!.getBoundingClientRect();
        return clamp(((clientX - r.left) / r.width) * doc.duration_sec, 0, doc.duration_sec);
    };
    const revealLabel = (input: HTMLInputElement) => {
        const cell = input.parentElement!;
        const next = clamp(
            (zoomRef.current * 72) / Math.max(1, cell.offsetWidth),
            zoomRef.current,
            MAX_ZOOM,
        );
        if (next > zoomRef.current) {
            zoomAnchor.current = { ratio: cell.offsetLeft / surface.current!.offsetWidth, x: 24 };
            zoomRef.current = next;
            setZoom(next);
        } else input.scrollIntoView({ block: "nearest", inline: "nearest" });
    };
    const focusLabel = (id: string, preserveView = false) =>
        requestAnimationFrame(() => {
            const input = labels.current.get(id);
            const alreadyFocused = input === window.document.activeElement;
            if (preserveView) preserveViewForFocus.current = id;
            input?.focus({ preventScroll: true });
            input?.select();
            if (preserveView) preserveViewForFocus.current = null;
            else if (input && alreadyFocused) revealLabel(input);
        });
    const apply = (result: BoundaryEdit | null, preserveView = false) => {
        if (!result) return;
        onChange(result.document);
        onCommit(doc);
        onSelect(selectionKey("phone", result.id));
        setBoundaryId(null);
        focusLabel(result.id, preserveView);
    };
    const finish = (cancel = false) => {
        const d = drag.current;
        if (!d) return;
        drag.current = null;
        if (d.kind === "boundary" && d.moved) {
            if (cancel) onChange(d.before);
            else onCommit(d.before);
        }
        if (surface.current?.hasPointerCapture(d.pointerId))
            surface.current.releasePointerCapture(d.pointerId);
    };
    const beginPan = (e: PointerEvent) => {
        if (e.button !== 1) return;
        e.preventDefault();
        e.stopPropagation();
        drag.current = {
            kind: "pan",
            x: e.clientX,
            left: scroll.current?.scrollLeft ?? 0,
            pointerId: e.pointerId,
        };
        surface.current?.setPointerCapture(e.pointerId);
    };
    const beginBoundary = (e: PointerEvent, id: string) => {
        if (e.button !== 0) return;
        e.preventDefault();
        e.stopPropagation();
        surface.current?.focus({ preventScroll: true });
        onSelect(selectionKey("phone", id));
        setBoundaryId(id);
        surface.current?.setPointerCapture(e.pointerId);
        drag.current = {
            kind: "boundary",
            id,
            before: structuredClone(doc),
            x: e.clientX,
            pointerId: e.pointerId,
            moved: false,
        };
    };
    const move = (e: PointerEvent) => {
        const d = drag.current;
        if (!d) return;
        if (d.kind === "pan") {
            if (scroll.current) scroll.current.scrollLeft = d.left - (e.clientX - d.x);
        } else if (d.kind === "seek") onSeek(timeAt(e.clientX));
        else {
            if (!d.moved && Math.abs(e.clientX - d.x) < 2) return;
            d.moved = true;
            const index = d.before.phones.findIndex((p) => p.id === d.id);
            if (index < 0) return;
            const delta =
                ((e.clientX - d.x) / surface.current!.getBoundingClientRect().width) *
                doc.duration_sec;
            onChange(
                moveBoundary(d.before, index, "start", d.before.phones[index].start_sec + delta),
            );
        }
    };
    const fillSilence = () => {
        const next = completeTimeline(doc);
        if (next === doc) return;
        onChange(next);
        onCommit(doc);
    };
    const reviewBadge = (state: ReviewState) => (
        <span
            className="vb-review-badge"
            data-review-state={state}
            title={`${t("vb_review_status")}: ${t(reviewLabels[state])}`}
            aria-label={`${t("vb_review_status")}: ${t(reviewLabels[state])}`}
        >
            {reviewGlyph[state]}
        </span>
    );
    const idealStep = doc.duration_sec / zoom / 8;
    const tickBase = 10 ** Math.floor(Math.log10(idealStep));
    const tickStep = [1, 2, 5, 10].find((n) => n * tickBase >= idealStep)! * tickBase;
    const tickDecimals = Math.max(0, -Math.floor(Math.log10(tickStep)));
    const firstTick = Math.floor(((viewLeft / (width * zoom)) * doc.duration_sec) / tickStep);
    const lastTick = Math.min(
        Math.floor(doc.duration_sec / tickStep),
        Math.ceil((((viewLeft + width) / (width * zoom)) * doc.duration_sec) / tickStep),
    );
    const ticks = Array.from(
        { length: Math.max(0, lastTick - firstTick + 1) },
        (_, i) => (firstTick + i) * tickStep,
    );

    return (
        <section className="vb-annotation">
            <div className="vb-toolbar vb-annotation-toolbar">
                <button onClick={() => apply(splitBoundary(doc, playhead), true)}>
                    ＋ {t("vb_insert_boundary")}
                </button>
                <button
                    disabled={boundaryIndex <= 0}
                    onClick={() => apply(removeBoundary(doc, boundaryId!))}
                >
                    {t("vb_remove_boundary")}
                </button>
                <button
                    disabled={!selectedPhone}
                    className={selectedPhone?.role === "breath" ? "selected" : ""}
                    onClick={() => {
                        if (!selectedPhone) return;
                        onChange(labelInterval(doc, selectedPhone.id, "br", "breath"));
                        onCommit(doc);
                        setBoundaryId(null);
                        focusLabel(selectedPhone.id);
                    }}
                >
                    ◌ {t("vb_mark_breath")}
                </button>
                <button onClick={fillSilence}>{t("vb_fill_silence")}</button>
                <span className="vb-grow" />
                <span className="vb-zoom-readout">{Math.round(zoom * 100)}%</span>
                <button
                    onClick={() => {
                        zoomRef.current = 1;
                        setZoom(1);
                        if (scroll.current) scroll.current.scrollLeft = 0;
                    }}
                >
                    {t("vb_fit_view")}
                </button>
            </div>
            <p className="vb-timeline-hint">{shortcut("vb_boundary_hint")}</p>
            {error && (
                <p className="vb-error" role="alert">
                    {t("vb_waveform_load_failed")}: {error}
                </p>
            )}
            <div
                className="vb-wave-scroll"
                ref={scroll}
                onScroll={(e) => setViewLeft(e.currentTarget.scrollLeft)}
            >
                <div
                    ref={surface}
                    className="vb-boundary-surface"
                    tabIndex={0}
                    aria-label={t("vb_boundary_editor")}
                    style={{ width: `${zoom * 100}%` }}
                    onPointerDownCapture={beginPan}
                    onPointerDown={(e) => {
                        if (e.button !== 0) return;
                        e.preventDefault();
                        surface.current?.focus({ preventScroll: true });
                        setBoundaryId(null);
                        const time = timeAt(e.clientX);
                        const interval = doc.phones.find(
                            (p) => time >= p.start_sec && time < p.end_sec,
                        );
                        if (interval) onSelect(selectionKey("phone", interval.id));
                        onSeek(time);
                        drag.current = { kind: "seek", pointerId: e.pointerId };
                        surface.current?.setPointerCapture(e.pointerId);
                    }}
                    onPointerMove={move}
                    onPointerUp={(e) => {
                        // Fast drags may release beyond the last delivered move event.
                        move(e);
                        finish();
                    }}
                    onPointerCancel={() => finish(true)}
                    onLostPointerCapture={() => finish()}
                    onDoubleClick={(e) => {
                        e.preventDefault();
                        apply(splitBoundary(doc, timeAt(e.clientX)), true);
                    }}
                    onKeyDown={(e) => {
                        if ((e.target as HTMLElement).matches("input")) {
                            const input = e.target as HTMLInputElement;
                            const before = labelBefore.current;
                            const inputId = [...labels.current.entries()].find(
                                ([, node]) => node === input,
                            )?.[0];
                            const unchangedSinceFocus =
                                !!before &&
                                before.phones.find((p) => p.id === inputId)?.label === input.value;
                            if (
                                unchangedSinceFocus &&
                                (e.ctrlKey || e.metaKey) &&
                                e.key.toLowerCase() === "z"
                            ) {
                                e.preventDefault();
                                if (e.shiftKey) onRedo?.();
                                else onUndo?.();
                            }
                            return;
                        }
                        if (e.key === "Escape" && drag.current) {
                            e.preventDefault();
                            e.stopPropagation();
                            finish(true);
                        } else if (
                            (e.key === "Delete" || e.key === "Backspace") &&
                            boundaryIndex > 0
                        ) {
                            e.preventDefault();
                            e.stopPropagation();
                            apply(removeBoundary(doc, boundaryId!));
                        } else if (
                            boundaryIndex > 0 &&
                            (e.key === "ArrowLeft" || e.key === "ArrowRight")
                        ) {
                            e.preventDefault();
                            e.stopPropagation();
                            const step = e.altKey ? 0.001 : e.shiftKey ? 0.02 : 0.005;
                            onChange(
                                moveBoundary(
                                    doc,
                                    boundaryIndex,
                                    "start",
                                    doc.phones[boundaryIndex].start_sec +
                                        (e.key === "ArrowLeft" ? -step : step),
                                ),
                            );
                            onCommit(doc);
                        } else if (e.key === "Insert") {
                            e.preventDefault();
                            apply(splitBoundary(doc, playhead), true);
                        } else if (
                            e.key.toLowerCase() === "s" &&
                            !e.ctrlKey &&
                            !e.metaKey &&
                            !e.altKey
                        ) {
                            e.preventDefault();
                            apply(splitBoundary(doc, playhead), true);
                        }
                    }}
                >
                    <div className="vb-boundary-ruler">
                        {ticks.map((time) => (
                            <span key={time} style={{ left: pct(time) }}>
                                {time.toFixed(tickDecimals)}s
                            </span>
                        ))}
                    </div>
                    <div className="vb-boundary-wave">
                        <canvas ref={canvas} aria-hidden="true" />
                        {doc.syllables.flatMap((s) =>
                            (s.stable_vowel_regions_sec ?? []).map(([start, end], index) => (
                                <div
                                    key={`stable:${s.id}:${index}`}
                                    className="vb-stable-region"
                                    style={{
                                        left: pct(start),
                                        width: pct(end - start),
                                    }}
                                    title={`${t("vb_stable_regions")} · ${s.reading}`}
                                    aria-label={`${t("vb_stable_regions")} · ${s.reading}`}
                                />
                            )),
                        )}
                        {doc.syllables.map((s) =>
                            s.vowel_onset_sec != null ? (
                                <button
                                    type="button"
                                    key={`anchor:${s.id}`}
                                    className={`vb-vowel-anchor ${
                                        selectedSyllableId === s.id ? "selected" : ""
                                    }`}
                                    style={{ left: pct(s.vowel_onset_sec) }}
                                    title={tVars("vb_vowel_anchor", { label: s.reading })}
                                    aria-label={tVars("vb_vowel_anchor", { label: s.reading })}
                                    onPointerDown={(e) => {
                                        e.preventDefault();
                                        e.stopPropagation();
                                        onSelect(selectionKey("syllable", s.id));
                                    }}
                                >
                                    <span aria-hidden="true">A</span>
                                </button>
                            ) : null,
                        )}
                        {!buffer && !error && <span>{t("vb_loading_waveform")}</span>}
                    </div>
                    {doc.phones.map((p) => (
                        <div
                            key={`shade:${p.id}`}
                            className={`vb-interval-shade ${
                                selectedPhoneId === p.id ? "selected" : ""
                            } ${p.role === "breath" ? "breath" : ""} ${
                                p.role === "silence" ? "silence" : ""
                            }`}
                            style={{
                                left: pct(p.start_sec),
                                width: pct(p.end_sec - p.start_sec),
                            }}
                        />
                    ))}
                    <div className="vb-boundary-labels">
                        {doc.phones.map((p, i) => (
                            <div
                                key={p.id}
                                className={`vb-interval-label ${
                                    p.role === "breath" ? "breath" : ""
                                } ${p.role === "silence" ? "silence" : ""} ${
                                    selectedPhoneId === p.id ? "selected" : ""
                                }`}
                                style={{
                                    left: pct(p.start_sec),
                                    width: pct(p.end_sec - p.start_sec),
                                }}
                                data-provenance={p.provenance ?? "auto"}
                            >
                                <input
                                    ref={(node) => {
                                        if (node) labels.current.set(p.id, node);
                                        else labels.current.delete(p.id);
                                    }}
                                    value={p.label}
                                    aria-label={tVars("vb_interval_name", { index: i + 1 })}
                                    placeholder={t("vb_sound_name")}
                                    title={t(provenanceLabels[p.provenance ?? "auto"])}
                                    onFocus={(e) => {
                                        labelBefore.current = structuredClone(doc);
                                        onSelect(selectionKey("phone", p.id));
                                        setBoundaryId(null);
                                        if (preserveViewForFocus.current === p.id)
                                            preserveViewForFocus.current = null;
                                        else revealLabel(e.currentTarget);
                                    }}
                                    onChange={(e) =>
                                        onChange(labelInterval(doc, p.id, e.target.value))
                                    }
                                    onBlur={() => {
                                        const before = labelBefore.current;
                                        if (
                                            before &&
                                            before.phones.find((x) => x.id === p.id)?.label !==
                                                p.label
                                        )
                                            onCommit(before);
                                        labelBefore.current = null;
                                    }}
                                    onPointerDown={(e) => e.stopPropagation()}
                                    onDoubleClick={(e) => e.stopPropagation()}
                                    onKeyDown={(e) => {
                                        if (e.key === "Enter") {
                                            e.preventDefault();
                                            const next = doc.phones[i + (e.shiftKey ? -1 : 1)];
                                            if (next) focusLabel(next.id);
                                            else {
                                                e.currentTarget.blur();
                                                surface.current?.focus();
                                            }
                                        }
                                    }}
                                />
                                <small>
                                    {p.role === "breath"
                                        ? t("vb_breath")
                                        : p.role === "silence"
                                          ? t("vb_silence")
                                          : `${Math.round((p.end_sec - p.start_sec) * 1000)} ms`}
                                </small>
                            </div>
                        ))}
                    </div>
                    <div
                        className="vb-layer-row vb-syllable-row"
                        role="group"
                        aria-label={t("vb_syllables")}
                    >
                        {doc.syllables.map((s) => {
                            const tags = doc.tags
                                .filter(
                                    (tag) =>
                                        tag.scope.kind === "syllable" &&
                                        tag.scope.syllable_id === s.id,
                                )
                                .map((tag) => tag.tag);
                            const title = [
                                s.reading,
                                t(reviewLabels[s.review_state]),
                                ...tags.map((tag) => `#${tag}`),
                            ].join(" · ");
                            return (
                                <button
                                    type="button"
                                    key={s.id}
                                    className={`vb-syllable-chip ${
                                        selectedSyllableId === s.id ? "selected" : ""
                                    } ${ownerSyllable?.id === s.id ? "owner" : ""}`}
                                    style={{
                                        left: pct(s.start_sec),
                                        width: pct(s.end_sec - s.start_sec),
                                    }}
                                    title={title}
                                    onPointerDown={(e) => {
                                        e.preventDefault();
                                        e.stopPropagation();
                                        onSelect(selectionKey("syllable", s.id));
                                    }}
                                >
                                    <span>{s.reading || "…"}</span>
                                    {reviewBadge(s.review_state)}
                                </button>
                            );
                        })}
                    </div>
                    <div
                        className="vb-layer-row vb-transition-row"
                        role="group"
                        aria-label={t("vb_transitions")}
                    >
                        {doc.transitions.map((tr) => {
                            const tags = doc.tags
                                .filter(
                                    (tag) =>
                                        tag.scope.kind === "span" &&
                                        tag.scope.start_sec < tr.end_sec &&
                                        tag.scope.end_sec > tr.start_sec,
                                )
                                .map((tag) => tag.tag);
                            const title = [
                                tr.reading,
                                t(transitionKindLabels[tr.kind]),
                                t(reviewLabels[tr.review_state]),
                                ...tags.map((tag) => `#${tag}`),
                            ].join(" · ");
                            return (
                                <button
                                    type="button"
                                    key={tr.id}
                                    className={`vb-transition-chip ${
                                        selectedTransitionId === tr.id ? "selected" : ""
                                    }`}
                                    style={{
                                        left: pct(tr.start_sec),
                                        width: pct(tr.end_sec - tr.start_sec),
                                    }}
                                    title={title}
                                    onPointerDown={(e) => {
                                        e.preventDefault();
                                        e.stopPropagation();
                                        onSelect(selectionKey("transition", tr.id));
                                    }}
                                >
                                    <span>{tr.reading || "…"}</span>
                                    <small>{t(transitionKindLabels[tr.kind])}</small>
                                    {reviewBadge(tr.review_state)}
                                </button>
                            );
                        })}
                    </div>
                    <div
                        className="vb-layer-row vb-tag-lane"
                        role="group"
                        aria-label={t("vb_tags")}
                    >
                        {doc.tags.map((tag, index) => {
                            const scope = tag.scope;
                            let style: { left: string; width?: string } = { left: "0%" };
                            if (scope.kind === "syllable") {
                                const syllable = doc.syllables.find(
                                    (s) => s.id === scope.syllable_id,
                                );
                                if (!syllable) return null;
                                style = {
                                    left: pct(syllable.start_sec),
                                    width: pct(syllable.end_sec - syllable.start_sec),
                                };
                            } else if (scope.kind === "span") {
                                style = {
                                    left: pct(scope.start_sec),
                                    width: pct(scope.end_sec - scope.start_sec),
                                };
                            }
                            return (
                                <span
                                    key={`${index}:${tag.tag}:${scope.kind}`}
                                    className={`vb-tag-chip ${scope.kind}`}
                                    style={style}
                                    title={`#${tag.tag} · ${t(
                                        provenanceLabels[tag.provenance ?? "auto"],
                                    )}`}
                                >
                                    {tag.tag}
                                </span>
                            );
                        })}
                    </div>
                    {doc.phones.slice(1).map((p, i) => (
                        <button
                            key={`line:${p.id}`}
                            className={`vb-boundary-line ${boundaryId === p.id ? "selected" : ""}`}
                            style={{ left: pct(p.start_sec) }}
                            aria-label={tVars("vb_boundary_at", {
                                index: i + 1,
                                time: p.start_sec.toFixed(3),
                            })}
                            title={tVars("vb_boundary_at", {
                                index: i + 1,
                                time: p.start_sec.toFixed(3),
                            })}
                            onPointerDown={(e) => beginBoundary(e, p.id)}
                            onFocus={() => {
                                onSelect(selectionKey("phone", p.id));
                                setBoundaryId(p.id);
                            }}
                            onDoubleClick={(e) => e.stopPropagation()}
                        >
                            <span>{p.start_sec.toFixed(3)}</span>
                        </button>
                    ))}
                    <div className="vb-boundary-playhead" style={{ left: pct(playhead) }}>
                        <i />
                    </div>
                </div>
            </div>
            <div className="vb-timeline-status">
                <span>
                    {boundaryIndex > 0
                        ? tVars("vb_selected_boundary", {
                              time: doc.phones[boundaryIndex].start_sec.toFixed(3),
                          })
                        : selectedPhone
                          ? tVars("vb_selected_interval", {
                                start: selectedPhone.start_sec.toFixed(3),
                                end: selectedPhone.end_sec.toFixed(3),
                            })
                          : selectedSyllable
                            ? `${tVars("vb_syllable_label", {
                                  label: selectedSyllable.reading,
                              })} · ${selectedSyllable.start_sec.toFixed(3)}–${selectedSyllable.end_sec.toFixed(3)}s`
                            : selectedTransition
                              ? `${tVars("vb_transition_label", {
                                    label: selectedTransition.reading,
                                })} · ${selectedTransition.start_sec.toFixed(3)}–${selectedTransition.end_sec.toFixed(3)}s`
                              : t("vb_click_to_seek")}
                </span>
                <span>{t("vb_label_hint")}</span>
            </div>
        </section>
    );
}
