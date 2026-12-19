/**
 * Hidden semantic tree for the timeline canvas. Every node is a standard
 * `treeitem`; keyboard focus is roving (one Tab stop for the whole tree), and
 * selection is still owned by Redux. The layer never guesses coordinates and
 * never reads pixels.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { useAppDispatch, useAppSelector } from "../../../../app/hooks";
import {
    selectClipRemote,
    selectTrackRemote,
    setClipActiveTakeRemote,
    setClipSelection,
} from "../../../../features/session/sessionSlice";
import {
    selectClipRange,
    selectOnlyClip,
    toggleClipInSelection,
    type ClipSelectionSnapshot,
} from "../../../../features/selection/clipSelectionModel";
import { useI18n } from "../../../../i18n/I18nProvider";
import {
    buildTimelineA11yModel,
    windowTimelineA11yNodes,
    type TimelineA11yNode,
} from "./timelineA11yModel";
import { TimelineA11yInspector } from "./TimelineA11yInspector";

const WINDOW_LIMIT = 80;

function domIdForKey(key: string): string {
    return `hs-a11y-${key.replaceAll(":", "-")}`;
}

export function TimelineA11yLayer() {
    const dispatch = useAppDispatch();
    const { tVars } = useI18n();
    const tracks = useAppSelector((state) => state.session.tracks);
    const clips = useAppSelector((state) => state.session.clips);
    const selection = useAppSelector((state) => state.session.clipSelection);
    const selectedTrackId = useAppSelector((state) => state.session.selectedTrackId);
    const showAllTakes = useAppSelector((state) => state.session.showAllTakes);
    const translate = useMemo(
        () => (key: string, vars?: Record<string, string | number>) =>
            tVars(key as Parameters<typeof tVars>[0], vars ?? {}),
        [tVars],
    );
    const model = useMemo(
        () =>
            buildTimelineA11yModel({
                tracks,
                clips,
                selection,
                selectedTrackId,
                showAllTakes,
                translate,
            }),
        [tracks, clips, selection, selectedTrackId, showAllTakes, translate],
    );

    const [activeKey, setActiveKey] = useState<string | null>(null);
    const activeNode = model.nodes.find((node) => node.key === activeKey);
    useEffect(() => {
        if (activeKey && model.nodes.some((node) => node.key === activeKey)) return;
        const selectedId = selection.primaryId ?? selection.ids[0] ?? null;
        const preferred = selectedId ? `clip:${selectedId}` : null;
        setActiveKey(
            (preferred && model.nodes.some((node) => node.key === preferred) ? preferred : null) ??
                model.nodes[0]?.key ??
                null,
        );
    }, [activeKey, model.nodes, selection.ids, selection.primaryId]);

    const windowed = useMemo(
        () => windowTimelineA11yNodes(model.nodes, activeNode?.key ?? activeKey, WINDOW_LIMIT),
        [model.nodes, activeNode?.key, activeKey],
    );
    const listRef = useRef<HTMLDivElement | null>(null);
    const shouldFocusRef = useRef(false);
    const anchorClipIdRef = useRef<string | null>(null);

    const focusNode = (key: string | null) => {
        if (!key) return;
        shouldFocusRef.current = true;
        setActiveKey(key);
    };

    useEffect(() => {
        if (!shouldFocusRef.current || !activeKey) return;
        const element = document.getElementById(domIdForKey(activeKey));
        if (element) {
            shouldFocusRef.current = false;
            element.focus({ preventScroll: true });
        }
    }, [activeKey, windowed]);

    const clipOrder = useMemo(
        () => model.nodes.filter((node) => node.kind === "clip").map((node) => node.entityId),
        [model.nodes],
    );

    const selectClip = (clipId: string, mode: "only" | "toggle" | "range") => {
        let next: ClipSelectionSnapshot;
        if (mode === "toggle") {
            next = toggleClipInSelection(selection, clipId);
        } else if (mode === "range" && anchorClipIdRef.current) {
            const a = clipOrder.indexOf(anchorClipIdRef.current);
            const b = clipOrder.indexOf(clipId);
            const [from, to] = a <= b ? [a, b] : [b, a];
            next = selectClipRange(clipOrder.slice(Math.max(0, from), to + 1), clipId);
        } else {
            next = selectOnlyClip(clipId);
            anchorClipIdRef.current = clipId;
        }
        dispatch(setClipSelection(next));
        // Backend selected-clip authority follows the primary target. Multi-select
        // keeps the primary at the last toggled clip (same reducer contract as a click).
        void dispatch(selectClipRemote(next.primaryId));
    };

    const activateNode = (node: TimelineA11yNode, toggle: boolean) => {
        if (node.kind === "clip") {
            selectClip(node.entityId, toggle ? "toggle" : "only");
            return;
        }
        if (node.kind === "track") {
            void dispatch(selectTrackRemote({ trackId: node.entityId, applySelectedClip: false }));
            return;
        }
        if (node.takeId && node.clipId) {
            void dispatch(setClipActiveTakeRemote({ clipId: node.clipId, takeId: node.takeId }));
        }
    };

    const runTimelineOp = (op: string) => {
        window.dispatchEvent(new CustomEvent("hifi:timelineEditOp", { detail: { op } }));
    };

    const onKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
        if (event.altKey || event.ctrlKey || event.metaKey) {
            // Let the global keybinding dispatcher handle copy/cut/paste/undo
            // through the same action registry as mouse-visible commands.
            if (event.key === "c" || event.key === "x" || event.key === "v") {
                const node = activeNode;
                if (node?.kind !== "clip") return;
                if (!selection.ids.includes(node.entityId)) selectClip(node.entityId, "only");
                event.preventDefault();
                event.stopPropagation();
                runTimelineOp(event.key === "c" ? "copy" : event.key === "x" ? "cut" : "paste");
            }
            return;
        }
        const nodes = model.nodes;
        const currentIndex = Math.max(
            0,
            nodes.findIndex((node) => node.key === activeKey),
        );
        const current = nodes[currentIndex];
        if (!current) return;

        if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            const delta = event.key === "ArrowDown" ? 1 : -1;
            const next = nodes[Math.max(0, Math.min(nodes.length - 1, currentIndex + delta))];
            if (next) focusNode(next.key);
            return;
        }
        if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
            event.preventDefault();
            if (current.kind === "clip") {
                const trackClips = nodes.filter(
                    (node) => node.kind === "clip" && node.trackId === current.trackId,
                );
                const index = trackClips.findIndex((node) => node.key === current.key);
                const next =
                    trackClips[
                        Math.max(
                            0,
                            Math.min(
                                trackClips.length - 1,
                                index + (event.key === "ArrowRight" ? 1 : -1),
                            ),
                        )
                    ];
                if (next) focusNode(next.key);
            }
            return;
        }
        if (event.key === "Home" || event.key === "End") {
            event.preventDefault();
            const next = event.key === "Home" ? nodes[0] : nodes[nodes.length - 1];
            if (next) focusNode(next.key);
            return;
        }
        if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            if (current.kind === "clip" && event.shiftKey) {
                selectClip(current.entityId, "range");
            } else {
                activateNode(current, current.kind === "clip" && event.key === " " ? true : false);
            }
            return;
        }
        if (event.key === "F2" && current.kind === "clip") {
            event.preventDefault();
            window.dispatchEvent(
                new CustomEvent("hifi:beginClipInlineEdit", {
                    detail: { clipId: current.entityId },
                }),
            );
            return;
        }
        if (event.key === "F2" && current.kind === "track") {
            event.preventDefault();
            window.dispatchEvent(
                new CustomEvent("hifi:beginTrackInlineEdit", {
                    detail: { trackId: current.entityId },
                }),
            );
            return;
        }
        if (event.key === "Delete" || event.key === "Backspace") {
            if (current.kind !== "clip") return;
            event.preventDefault();
            if (!selection.ids.includes(current.entityId)) selectClip(current.entityId, "only");
            runTimelineOp("delete");
            return;
        }
        if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) {
            if (current.kind !== "clip") return;
            event.preventDefault();
            if (!selection.ids.includes(current.entityId)) selectClip(current.entityId, "only");
            window.dispatchEvent(
                new CustomEvent("hifi:openClipContextMenu", {
                    detail: { clipId: current.entityId },
                }),
            );
        }
    };

    if (model.nodes.length === 0) {
        return (
            <>
                <div
                    role="tree"
                    aria-label={model.label}
                    aria-describedby="hs-a11y-timeline-help"
                    data-hs-a11y="timeline"
                    className="pointer-events-none absolute left-0 top-0 z-30 h-px w-px overflow-visible"
                >
                    <span id="hs-a11y-timeline-help" className="sr-only">
                        {model.help}
                    </span>
                    <div role="note" className="sr-only">
                        {translate("a11y_timeline_empty_hint")}
                    </div>
                </div>
                <TimelineA11yInspector />
            </>
        );
    }

    return (
        <>
            <div
                ref={listRef}
                role="tree"
                aria-label={model.label}
                aria-multiselectable="true"
                aria-describedby="hs-a11y-timeline-help"
                data-hs-a11y="timeline"
                data-hs-a11y-focus-owner="timeline"
                className="pointer-events-none absolute left-0 top-0 z-30 h-px w-px overflow-visible"
                onKeyDown={onKeyDown}
                onFocus={() => {
                    anchorClipIdRef.current =
                        activeNode?.kind === "clip" ? activeNode.entityId : null;
                    const clip = activeNode?.kind === "clip" ? activeNode.clipId : null;
                    if (clip) {
                        const found = clips.find((entry) => entry.id === clip);
                        if (found) {
                            window.dispatchEvent(
                                new CustomEvent("hifi:revealTimelineSec", {
                                    detail: { startSec: found.startSec },
                                }),
                            );
                        }
                    }
                }}
            >
                <span id="hs-a11y-timeline-help" className="sr-only">
                    {model.help}
                </span>
                {windowed.map((node) => {
                    const domId = domIdForKey(node.key);
                    const isActive = node.key === activeNode?.key;
                    return (
                        <div
                            key={node.key}
                            id={domId}
                            role="treeitem"
                            aria-level={node.level}
                            aria-posinset={node.posInSet}
                            aria-setsize={node.setSize}
                            aria-selected={node.selected}
                            aria-expanded={node.expanded}
                            aria-current={node.active ? "true" : undefined}
                            aria-describedby={`${domId}-desc`}
                            tabIndex={isActive ? 0 : -1}
                            data-hs-a11y-node={node.kind}
                            onFocus={() => setActiveKey(node.key)}
                            onClick={() => {
                                if (node.kind === "clip") selectClip(node.entityId, "only");
                                else activateNode(node, false);
                            }}
                            className="pointer-events-none sr-only focus:pointer-events-auto focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:block focus:h-auto focus:w-auto focus:overflow-visible focus:rounded focus:border focus:border-qt-highlight focus:bg-qt-window focus:px-2 focus:py-1 focus:text-qt-xs focus:text-qt-text"
                        >
                            {node.name}
                            <span id={`${domId}-desc`} className="sr-only">
                                {" "}
                                {node.description}
                            </span>
                        </div>
                    );
                })}
            </div>
            <TimelineA11yInspector />
        </>
    );
}
