import { useEffect } from "react";
import { useAppDispatch, useAppStore } from "../app/hooks";
import { fetchTimeline, seekPlayhead } from "../features/session/thunks/transportThunks";
import {
    bumpParamsEpoch,
    setEditParam,
    setPlayheadSec,
    setSelectedClip,
    setToolMode,
    setVisibleReferenceRootTrackIds,
} from "../features/session/sessionSlice";
import { selectTrackRemote } from "../features/session/thunks/timelineThunks";
import type { EditParam } from "../features/session/sessionSlice";
import type { ToolMode } from "../features/session/sessionTypes";
import { mcpApi } from "../services/api/mcp";
import { isPluginMode } from "../services/hostCapabilities";
import { listen } from "../services/hostEvents";

/** Wait one animation frame, but never hang in a hidden window or test env. */
function nextFrame(): Promise<void> {
    return new Promise<void>((resolve) => {
        let settled = false;
        const finish = () => {
            if (settled) return;
            settled = true;
            resolve();
        };
        const timer = setTimeout(finish, 200);
        requestAnimationFrame(() => {
            clearTimeout(timer);
            finish();
        });
    });
}

/** MCP edits use the ordinary backend timeline reducer and parameter refresh path. */
export function useMcpProjectEvents(): void {
    const dispatch = useAppDispatch();
    const store = useAppStore();
    useEffect(() => {
        const pluginMode = isPluginMode();
        let disposed = false;
        let dirty = false;
        let running = false;
        let unlisten: (() => void) | undefined;
        const projectSignature = () => {
            const project = store.getState().session.project;
            return `${project?.path ?? ""}\u0000${project?.name ?? ""}`;
        };
        let observedProject = projectSignature();
        const timelineRevision = () => store.getState().session.timelineRevision;
        let observedTimelineRevision = timelineRevision();
        let unlistenView: (() => void) | undefined;
        let viewChain = Promise.resolve();
        async function refresh() {
            // The App-only get_mcp_view/acknowledge path refreshes a backend-owned
            // timeline. In the plug-in the ordinary host event path already does
            // that; only mcp_view_request replies are handled below.
            if (pluginMode) return;
            dirty = true;
            if (running) return;
            running = true;
            try {
                while (dirty && !disposed) {
                    if (store.getState().session._interactionLockCount > 0) break;
                    dirty = false;
                    const view = await mcpApi.view();
                    if (disposed || !view.ok) break;
                    if (store.getState().session._interactionLockCount > 0) {
                        dirty = true;
                        break;
                    }
                    dispatch(fetchTimeline.fulfilled(view.timeline, "mcp-refresh", undefined));
                    dispatch(bumpParamsEpoch());
                    await nextFrame();
                    if (!disposed) await mcpApi.acknowledgeView(view.revision);
                }
            } catch {
                // Browser/dev pages have no native MCP service. Do not disrupt normal editing.
            } finally {
                running = false;
            }
        }
        const unsubscribeStore = store.subscribe(() => {
            // Project load/reload and background timeline refreshes (for example
            // the channel scan folding takes) change the authoritative timeline
            // without an MCP edit event. Re-acknowledge so hfs_wait_ready(gui_view)
            // does not stay pending after a user opens a different project.
            const nextProject = projectSignature();
            const nextTimelineRevision = timelineRevision();
            if (
                nextProject !== observedProject ||
                nextTimelineRevision !== observedTimelineRevision
            ) {
                observedProject = nextProject;
                observedTimelineRevision = nextTimelineRevision;
                dirty = true;
            }
            if (
                dirty &&
                !running &&
                !disposed &&
                store.getState().session._interactionLockCount === 0
            )
                void refresh();
        });
        void listen("mcp_project_changed", () => void refresh())
            .then((stop) => {
                if (disposed) stop();
                else {
                    unlisten = stop;
                    void refresh();
                }
            })
            .catch(() => undefined);
        type ViewCommand = {
            request_id: string;
            request: {
                selected_track_id?: string;
                selected_clip_id?: string;
                active_param?: string;
                reference_root_track_ids?: string[];
                tool_mode?: ToolMode;
                focus_start_sec?: number;
                focus_end_sec?: number;
                seek_playhead?: boolean;
            };
        };
        void listen<ViewCommand>("mcp_view_request", (event) => {
            viewChain = viewChain
                .then(async () => {
                    if (disposed) return;
                    const { request_id, request } = event.payload;
                    // Every request must receive exactly one reply — otherwise the
                    // backend's 5 s view wait times out and later view requests queue
                    // behind this one forever (hidden window, no rAF, exceptions).
                    let replied = false;
                    const reply = async (result: Record<string, unknown>) => {
                        if (replied) return;
                        replied = true;
                        try {
                            await mcpApi.replyView(request_id, result);
                        } catch {
                            // The request may already be gone; nothing else to do.
                        }
                    };
                    const handle = (async () => {
                        try {
                            if (store.getState().session._interactionLockCount > 0) {
                                await reply({ ok: false, code: "VIEW_BUSY" });
                                return;
                            }
                            if (request.selected_track_id)
                                await dispatch(
                                    selectTrackRemote(request.selected_track_id),
                                ).unwrap();
                            if (request.selected_clip_id)
                                dispatch(setSelectedClip(request.selected_clip_id));
                            if (request.active_param)
                                dispatch(setEditParam(request.active_param as EditParam));
                            if (request.reference_root_track_ids)
                                dispatch(
                                    setVisibleReferenceRootTrackIds(
                                        request.reference_root_track_ids,
                                    ),
                                );
                            if (request.tool_mode) dispatch(setToolMode(request.tool_mode));
                            if (
                                request.focus_start_sec !== undefined ||
                                request.focus_end_sec !== undefined
                            ) {
                                window.dispatchEvent(
                                    new CustomEvent("hifi:focusTimelineRange", {
                                        detail: {
                                            startSec: request.focus_start_sec,
                                            endSec: request.focus_end_sec,
                                        },
                                    }),
                                );
                            }
                            if (request.seek_playhead && request.focus_start_sec !== undefined) {
                                dispatch(setPlayheadSec(request.focus_start_sec));
                                await dispatch(seekPlayhead(request.focus_start_sec));
                            }
                            await nextFrame();
                            if (disposed) return;
                            const s = store.getState().session;
                            await reply({
                                ok: true,
                                selected_track_id: s.selectedTrackId,
                                selected_clip_id: s.selectedClipId,
                                active_param: s.editParam,
                                reference_root_track_ids: s.visibleReferenceRootTrackIds,
                                tool_mode: s.toolMode,
                                playhead_sec: s.playheadSec,
                                focus_start_sec: request.focus_start_sec ?? null,
                                focus_end_sec: request.focus_end_sec ?? null,
                            });
                        } catch (error) {
                            await reply({
                                ok: false,
                                code: "VIEW_UPDATE_FAILED",
                                message: String(error),
                            });
                        }
                    })();
                    let timer: ReturnType<typeof setTimeout> | undefined;
                    const timedOut = await Promise.race([
                        handle.then(() => false),
                        new Promise<boolean>((resolve) => {
                            timer = setTimeout(() => resolve(true), 2500);
                        }),
                    ]);
                    if (timer) clearTimeout(timer);
                    if (timedOut) {
                        await reply({
                            ok: false,
                            code: "VIEW_TIMEOUT",
                            message: "The editor did not acknowledge the request in time",
                        });
                    }
                })
                .catch(() => undefined);
        })
            .then((stop) => {
                if (disposed) stop();
                else unlistenView = stop;
            })
            .catch(() => undefined);
        return () => {
            disposed = true;
            unsubscribeStore();
            unlisten?.();
            unlistenView?.();
        };
    }, [dispatch, store]);
}
