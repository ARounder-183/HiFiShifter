import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent } from "react";
import { labelInterval, removeBoundary, splitBoundary, type BoundaryEdit } from "./edit";
import { moveBoundary, type Marks } from "./model";
import { phrasePreview } from "./preview";
import { useI18n } from "../../i18n/I18nProvider";

interface Props {
    path: string;
    document: Marks;
    selected: string | null;
    onSelect: (id: string) => void;
    onChange: (doc: Marks) => void;
    onCommit: (before: Marks) => void;
    onUndo?: () => void;
    onRedo?: () => void;
    playhead: number;
    onSeek: (time: number) => void;
}
type Drag =
    | { kind: "boundary"; id: string; before: Marks; x: number; pointerId: number; moved: boolean }
    | { kind: "pan"; x: number; left: number; pointerId: number }
    | { kind: "seek"; pointerId: number }
    | null;
const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v));
const MAX_ZOOM = 512;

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
    const labelBefore = useRef<Marks | null>(null);
    const preserveViewForFocus = useRef<string | null>(null);
    const drag = useRef<Drag>(null);
    const [width, setWidth] = useState(900);
    const [viewLeft, setViewLeft] = useState(0);
    const selectedPhone = doc.phones.find((p) => p.id === selected);
    const boundaryIndex = doc.phones.findIndex((p) => p.id === boundaryId);
    const pct = (time: number) => `${(time / doc.duration) * 100}%`;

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
        const x = (playhead / doc.duration) * width * zoom;
        if (x < node.scrollLeft || x > node.scrollLeft + width - 20)
            node.scrollLeft = Math.max(0, x - width / 4);
    }, [playhead, doc.duration, width, zoom]);

    const timeAt = (clientX: number) => {
        const r = surface.current!.getBoundingClientRect();
        return clamp(((clientX - r.left) / r.width) * doc.duration, 0, doc.duration);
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
        onSelect(result.id);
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
        onSelect(id);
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
            const delta =
                ((e.clientX - d.x) / surface.current!.getBoundingClientRect().width) * doc.duration;
            onChange(moveBoundary(d.before, index, "start", d.before.phones[index].start + delta));
        }
    };
    const idealStep = doc.duration / zoom / 8;
    const tickBase = 10 ** Math.floor(Math.log10(idealStep));
    const tickStep = [1, 2, 5, 10].find((n) => n * tickBase >= idealStep)! * tickBase;
    const tickDecimals = Math.max(0, -Math.floor(Math.log10(tickStep)));
    const firstTick = Math.floor(((viewLeft / (width * zoom)) * doc.duration) / tickStep);
    const lastTick = Math.min(
        Math.floor(doc.duration / tickStep),
        Math.ceil((((viewLeft + width) / (width * zoom)) * doc.duration) / tickStep),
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
                        const interval = doc.phones.find((p) => time >= p.start && time < p.end);
                        if (interval) onSelect(interval.id);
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
                            const unchangedSinceFocus =
                                !!before &&
                                before.phones.find((p) => p.id === selected)?.label === input.value;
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
                                    doc.phones[boundaryIndex].start +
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
                        <canvas ref={canvas} />
                        {!buffer && !error && <span>{t("vb_loading_waveform")}</span>}
                    </div>
                    {doc.phones.map((p) => (
                        <div
                            key={`shade:${p.id}`}
                            className={`vb-interval-shade ${selected === p.id ? "selected" : ""} ${p.role === "breath" ? "breath" : ""}`}
                            style={{ left: pct(p.start), width: pct(p.end - p.start) }}
                        />
                    ))}
                    <div className="vb-boundary-labels">
                        {doc.phones.map((p, i) => (
                            <div
                                key={p.id}
                                className={`vb-interval-label ${p.role === "breath" ? "breath" : ""} ${selected === p.id ? "selected" : ""}`}
                                style={{ left: pct(p.start), width: pct(p.end - p.start) }}
                            >
                                <input
                                    ref={(node) => {
                                        if (node) labels.current.set(p.id, node);
                                        else labels.current.delete(p.id);
                                    }}
                                    value={p.label}
                                    aria-label={tVars("vb_interval_name", { index: i + 1 })}
                                    placeholder={t("vb_sound_name")}
                                    onFocus={(e) => {
                                        labelBefore.current = structuredClone(doc);
                                        onSelect(p.id);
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
                                        : `${Math.round((p.end - p.start) * 1000)} ms`}
                                </small>
                            </div>
                        ))}
                    </div>
                    {doc.phones.slice(1).map((p, i) => (
                        <button
                            key={`line:${p.id}`}
                            className={`vb-boundary-line ${boundaryId === p.id ? "selected" : ""}`}
                            style={{ left: pct(p.start) }}
                            aria-label={tVars("vb_boundary_at", {
                                index: i + 1,
                                time: p.start.toFixed(3),
                            })}
                            title={tVars("vb_boundary_at", {
                                index: i + 1,
                                time: p.start.toFixed(3),
                            })}
                            onPointerDown={(e) => beginBoundary(e, p.id)}
                            onFocus={() => {
                                onSelect(p.id);
                                setBoundaryId(p.id);
                            }}
                            onDoubleClick={(e) => e.stopPropagation()}
                        >
                            <span>{p.start.toFixed(3)}</span>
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
                              time: doc.phones[boundaryIndex].start.toFixed(3),
                          })
                        : selectedPhone
                          ? tVars("vb_selected_interval", {
                                start: selectedPhone.start.toFixed(3),
                                end: selectedPhone.end.toFixed(3),
                            })
                          : t("vb_click_to_seek")}
                </span>
                <span>{t("vb_label_hint")}</span>
            </div>
        </section>
    );
}
