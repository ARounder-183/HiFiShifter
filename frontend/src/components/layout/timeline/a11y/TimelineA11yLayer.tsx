/**
 * Hidden semantic tree for the timeline canvas. Every node is a standard
 * `treeitem`; selection is owned by Redux. The layer is a semantic projection,
 * not a keyboard widget: it installs no key handler, no roving tabindex and no
 * `aria-activedescendant`. The application keymap stays authoritative — Space
 * plays or pauses, Enter stops, arrow keys seek / select tracks — and the tree
 * container is a single Tab stop that puts keyboard focus into the timeline
 * surface so the shortcut dispatcher routes exactly as after a canvas click.
 */
import { useMemo } from "react";
import { useAppDispatch, useAppSelector } from "../../../../app/hooks";
import {
    selectClipRemote,
    selectTrackRemote,
    setClipActiveTakeRemote,
    setClipSelection,
} from "../../../../features/session/sessionSlice";
import { selectOnlyClip } from "../../../../features/selection/clipSelectionModel";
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

    const anchorKey = selection.primaryId
        ? `clip:${selection.primaryId}`
        : selection.ids[0]
          ? `clip:${selection.ids[0]}`
          : null;
    const windowed = useMemo(
        () => windowTimelineA11yNodes(model.nodes, anchorKey, WINDOW_LIMIT),
        [model.nodes, anchorKey],
    );

    const revealSelectedClip = () => {
        const clipId = selection.primaryId ?? selection.ids[0] ?? null;
        const clip = clipId ? clips.find((entry) => entry.id === clipId) : undefined;
        if (clip) {
            window.dispatchEvent(
                new CustomEvent("hifi:revealTimelineSec", {
                    detail: { startSec: clip.startSec },
                }),
            );
        }
    };

    const selectClip = (clipId: string) => {
        const next = selectOnlyClip(clipId);
        dispatch(setClipSelection(next));
        // Backend selected-clip authority follows the primary target.
        void dispatch(selectClipRemote(next.primaryId));
    };

    const activateNode = (node: TimelineA11yNode) => {
        if (node.kind === "clip") {
            selectClip(node.entityId);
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
            <span id="hs-a11y-timeline-help" className="sr-only">
                {model.help}
            </span>
            <div
                role="tree"
                aria-label={model.label}
                aria-multiselectable="true"
                aria-describedby="hs-a11y-timeline-help"
                data-hs-a11y="timeline"
                tabIndex={0}
                onFocus={revealSelectedClip}
                className="pointer-events-none absolute left-0 top-0 z-30 sr-only focus:pointer-events-auto focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-50 focus:block focus:max-h-64 focus:w-auto focus:overflow-auto hs-scroll-gutter focus:rounded focus:border focus:border-qt-highlight focus:bg-qt-window focus:p-1 focus:text-qt-xs focus:text-qt-text"
            >
                {windowed.map((node) => {
                    const domId = domIdForKey(node.key);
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
                            data-hs-a11y-node={node.kind}
                            onClick={() => activateNode(node)}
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
