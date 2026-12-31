/**
 * Pure semantic projection of the timeline canvas.
 *
 * The model is built from the same `TrackInfo` / `ClipInfo` and selection snapshot
 * that the canvas renders. It never measures the DOM and never keeps a second
 * selection state. The React layer only maps these nodes to ARIA attributes and
 * routes keyboard intent back to the existing store actions.
 */
import type { ClipInfo, TrackInfo } from "../../../../features/session/sessionTypes";
import type { ClipSelectionSnapshot } from "../../../../features/selection/clipSelectionModel";
import { gainToDb } from "../../../../utils/gainDb";
import { formatSecondsCursor } from "../timeFormat";

export type TimelineA11yTranslate = (key: string, vars?: Record<string, string | number>) => string;

export interface TimelineA11yNode {
    readonly key: string;
    readonly kind: "track" | "clip" | "take";
    readonly entityId: string;
    readonly trackId: string;
    readonly clipId?: string;
    readonly takeId?: string;
    readonly level: number;
    readonly posInSet: number;
    readonly setSize: number;
    readonly selected: boolean;
    readonly active?: boolean;
    readonly name: string;
    readonly description: string;
    readonly expanded?: boolean;
}

export interface BuildTimelineA11yModelArgs {
    readonly tracks: readonly TrackInfo[];
    readonly clips: readonly ClipInfo[];
    readonly selection: ClipSelectionSnapshot;
    readonly selectedTrackId: string | null;
    readonly showAllTakes?: boolean;
    readonly expandedTrackIds?: ReadonlySet<string>;
    readonly translate: TimelineA11yTranslate;
}

export interface TimelineA11yModel {
    readonly nodes: readonly TimelineA11yNode[];
    readonly label: string;
    readonly empty: boolean;
    readonly help: string;
}

export function trackNameOf(
    track: TrackInfo,
    index: number,
    translate: TimelineA11yTranslate,
): string {
    const name = track.name.trim();
    return name || translate("a11y_timeline_track_unnamed", { index: index + 1 });
}

export function buildTimelineA11yModel(args: BuildTimelineA11yModelArgs): TimelineA11yModel {
    const { tracks, clips, selection, selectedTrackId, translate } = args;
    const nodes: TimelineA11yNode[] = [];
    const clipsByTrack = new Map<string, ClipInfo[]>();
    for (const clip of clips) {
        const list = clipsByTrack.get(clip.trackId);
        if (list) list.push(clip);
        else clipsByTrack.set(clip.trackId, [clip]);
    }
    for (const list of clipsByTrack.values()) {
        list.sort((a, b) => a.startSec - b.startSec || a.id.localeCompare(b.id));
    }

    const depthCache = new Map<string, number>();
    const depthOf = (track: TrackInfo): number => {
        const cached = depthCache.get(track.id);
        if (cached !== undefined) return cached;
        const explicit = track.depth;
        const computed = (() => {
            let depth = 0;
            let parent = track.parentId ?? null;
            const seen = new Set([track.id]);
            while (parent && !seen.has(parent)) {
                seen.add(parent);
                depth += 1;
                parent = tracks.find((candidate) => candidate.id === parent)?.parentId ?? null;
            }
            return depth;
        })();
        const value = Math.max(0, explicit ?? computed);
        depthCache.set(track.id, value);
        return value;
    };

    for (let trackIndex = 0; trackIndex < tracks.length; trackIndex += 1) {
        const track = tracks[trackIndex]!;
        const name = trackNameOf(track, trackIndex, translate);
        const level = depthOf(track) + 1;
        const trackClips = clipsByTrack.get(track.id) ?? [];
        const state = track.solo
            ? translate("a11y_timeline_state_solo")
            : track.muted
              ? translate("a11y_timeline_state_muted")
              : translate("a11y_timeline_state_normal");
        nodes.push({
            key: `track:${track.id}`,
            kind: "track",
            entityId: track.id,
            trackId: track.id,
            level,
            posInSet: trackIndex + 1,
            setSize: tracks.length,
            selected: selectedTrackId === track.id,
            name: track.name.trim()
                ? translate("a11y_timeline_track", { index: trackIndex + 1, name })
                : name,
            description: translate("a11y_timeline_track_description", {
                index: trackIndex + 1,
                state,
            }),
            expanded: trackClips.length > 0 ? true : undefined,
        });

        for (let clipIndex = 0; clipIndex < trackClips.length; clipIndex += 1) {
            const clip = trackClips[clipIndex]!;
            const clipName =
                clip.name.trim() ||
                translate("a11y_timeline_clip_unnamed", { index: clipIndex + 1 });
            const start = formatSecondsCursor(clip.startSec);
            const end = formatSecondsCursor(clip.startSec + clip.lengthSec);
            const takes = clip.takes ?? [];
            const count = takes.length > 0 ? takes.length : 1;
            const gainDb = gainToDb(clip.clip_gain ?? clip.gain ?? 1);
            const stateText = clip.muted ? translate("a11y_timeline_clip_muted") : "";
            nodes.push({
                key: `clip:${clip.id}`,
                kind: "clip",
                entityId: clip.id,
                trackId: track.id,
                clipId: clip.id,
                level: level + 1,
                posInSet: clipIndex + 1,
                setSize: trackClips.length,
                selected: selection.ids.includes(clip.id),
                name: translate("a11y_timeline_clip_name", {
                    track: name,
                    clip: clipName,
                    start,
                    end,
                }),
                description: translate("a11y_timeline_clip_description", {
                    start,
                    length: formatSecondsCursor(clip.lengthSec),
                    gain: Number.isFinite(gainDb) ? gainDb.toFixed(1) : "-inf",
                    count,
                    state: stateText,
                }),
            });

            const expandTakes =
                args.showAllTakes === true ||
                (args.expandedTrackIds?.has(track.id) === true && takes.length > 1);
            if (!expandTakes) continue;
            for (let takeIndex = 0; takeIndex < takes.length; takeIndex += 1) {
                const take = takes[takeIndex]!;
                const active = take.id === clip.activeTakeId;
                const takeLabel = take.name.trim() || `${takeIndex + 1}`;
                nodes.push({
                    key: `take:${clip.id}:${take.id}`,
                    kind: "take",
                    entityId: take.id,
                    trackId: track.id,
                    clipId: clip.id,
                    takeId: take.id,
                    level: level + 2,
                    posInSet: takeIndex + 1,
                    setSize: takes.length,
                    selected: active,
                    active,
                    name: translate("a11y_timeline_take_name", {
                        track: name,
                        clip: clipName,
                        take: takeLabel,
                    }),
                    description: translate("a11y_timeline_take_description", {
                        index: takeIndex + 1,
                        count: takes.length,
                        active: active ? translate("a11y_timeline_take_active") : "",
                    }),
                });
            }
        }
    }

    return {
        nodes,
        label: nodes.length === 0 ? translate("a11y_timeline_empty") : translate("a11y_timeline"),
        empty: nodes.length === 0,
        help: translate("a11y_timeline_help"),
    };
}

/**
 * Keeps DOM size bounded on very large projects. `aria-posinset` / `aria-setsize`
 * on every node still describes the full tree, so a screen reader can report
 * "clip 1203 of 9500" even though only a window exists in the DOM.
 */
export function windowTimelineA11yNodes<T extends { key: string }>(
    nodes: readonly T[],
    activeKey: string | null,
    limit = 80,
): readonly T[] {
    if (nodes.length <= limit) return nodes;
    const found = activeKey ? nodes.findIndex((node) => node.key === activeKey) : -1;
    const anchor = found < 0 ? 0 : found;
    const start = Math.max(0, Math.min(anchor - Math.floor(limit / 2), nodes.length - limit));
    return nodes.slice(start, start + limit);
}
