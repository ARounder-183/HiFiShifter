/**
 * Single source of truth for Agent MCP status, shared by the activity
 * indicator and the Agent MCP dialog.
 *
 * One subscription to the host events, one status fetch, one serial mutation
 * queue. Components read a normalized `AgentAccessView` and never call the raw
 * status APIs themselves; surface differences live in `agentAccessClient`.
 */
import { useSyncExternalStore } from "react";

import { isPluginMode } from "../../services/hostCapabilities";
import { listen } from "../../services/hostEvents";
import {
    type McpActivity,
    type McpConnectionTest,
    type McpGuideInfo,
    type McpStatus,
    type PluginMcpStatus,
} from "../../services/api/mcp";
import {
    createAppAgentAccessClient,
    createPluginAgentAccessClient,
    type AgentAccessClient,
} from "./agentAccessClient";
import {
    errorText,
    mergeAgentAccessSelection,
    toAgentAccessView,
    type AgentAccessPermissionsPatch,
    type AgentAccessPreferencesPatch,
    type AgentAccessView,
} from "./agentAccessModel";

export interface AgentAccessEditEvent {
    label?: string | null;
    revision?: string | null;
    session_id?: string;
    history_backend?: string | null;
}

export interface AgentAccessSnapshot {
    view: AgentAccessView | null;
    loaded: boolean;
    error: string | null;
    lastAgentEdit: AgentAccessEditEvent | null;
    lastAgentEditId: number;
}

export interface AgentAccessMutationResult {
    ok: boolean;
    message?: string;
}

const EMPTY_SNAPSHOT: AgentAccessSnapshot = {
    view: null,
    loaded: false,
    error: null,
    lastAgentEdit: null,
    lastAgentEditId: 0,
};

let snapshot: AgentAccessSnapshot = EMPTY_SNAPSHOT;
const listeners = new Set<() => void>();
let generation = 0;
let started = false;
let client: AgentAccessClient | null = null;
let guide: McpGuideInfo | null = null;
let stopFns: Array<() => void> = [];
let mutationChain: Promise<unknown> = Promise.resolve();
let inflight: Promise<void> | null = null;

function getClient(): AgentAccessClient {
    if (!client) {
        client = isPluginMode() ? createPluginAgentAccessClient() : createAppAgentAccessClient();
    }
    return client;
}

function publish(next: AgentAccessSnapshot): void {
    snapshot = next;
    for (const listener of [...listeners]) listener();
}

function applyStatus(next: McpStatus | PluginMcpStatus): AgentAccessMutationResult {
    if (next.ok === false) {
        const message = next.message ?? next.code ?? null;
        // A failed mutation is not a status snapshot: keep the last good view.
        publish({ ...snapshot, loaded: true, error: message });
        return { ok: false, message: message ?? undefined };
    }
    const view = toAgentAccessView(getClient().surface, next, guide);
    const merged = mergeAgentAccessSelection(view, snapshot.view?.selectedTargetId ?? null);
    publish({
        ...snapshot,
        loaded: true,
        error: null,
        view: merged,
    });
    return { ok: true };
}

async function doLoad(): Promise<void> {
    const token = generation;
    const activeClient = getClient();
    try {
        const [status, guideInfo] = await Promise.all([
            activeClient.status(),
            activeClient.guideInfo().catch(() => null),
        ]);
        if (token !== generation) return;
        guide = guideInfo;
        applyStatus(status);
    } catch (error) {
        if (token !== generation) return;
        publish({ ...snapshot, loaded: true, error: errorText(error) });
    }
}

function load(): Promise<void> {
    if (inflight) return inflight;
    inflight = doLoad().finally(() => {
        inflight = null;
    });
    return inflight;
}

function handleStatusEvent(payload: McpStatus | PluginMcpStatus | undefined): void {
    if (!payload) return;
    const failure = payload as { code?: string; message?: string };
    if (failure.code === "MCP_SERVER_FAILED") {
        publish({
            ...snapshot,
            error: failure.message ?? "MCP_SERVER_FAILED",
            view: snapshot.view
                ? { ...snapshot.view, enabled: false, phase: "idle", connectedSessions: 0 }
                : snapshot.view,
        });
        return;
    }
    applyStatus(payload);
}

function handleActivityEvent(activity: McpActivity | undefined): void {
    if (!activity || !snapshot.view) return;
    publish({
        ...snapshot,
        view: {
            ...snapshot.view,
            phase: activity.phase,
            connectedSessions: activity.connected_sessions,
        },
    });
}

function handleAgentEditEvent(payload: AgentAccessEditEvent | undefined): void {
    if (!payload) return;
    publish({
        ...snapshot,
        lastAgentEdit: payload,
        lastAgentEditId: snapshot.lastAgentEditId + 1,
    });
}

function registerListeners(token: number): void {
    const keep = (stop: () => void) => {
        if (token === generation) stopFns.push(stop);
        else stop();
    };
    void listen<McpStatus | PluginMcpStatus>("mcp_status_changed", (event) => {
        if (token === generation) handleStatusEvent(event.payload);
    })
        .then(keep)
        .catch(() => undefined);
    void listen<McpActivity>("mcp_activity_changed", (event) => {
        if (token === generation) handleActivityEvent(event.payload);
    })
        .then(keep)
        .catch(() => undefined);
    void listen<AgentAccessEditEvent>("mcp_agent_edit_applied", (event) => {
        if (token === generation) handleAgentEditEvent(event.payload);
    })
        .then(keep)
        .catch(() => undefined);
}

function start(): void {
    if (started) return;
    started = true;
    getClient();
    registerListeners(generation);
    void load();
}

function subscribeAgentAccess(listener: () => void): () => void {
    listeners.add(listener);
    start();
    return () => {
        listeners.delete(listener);
    };
}

export function getAgentAccessSnapshot(): AgentAccessSnapshot {
    return snapshot;
}

/** Subscribe a component to the one normalized Agent access snapshot. */
export function useAgentAccess(): AgentAccessSnapshot {
    return useSyncExternalStore(
        subscribeAgentAccess,
        getAgentAccessSnapshot,
        getAgentAccessSnapshot,
    );
}

/** Fetch once on first use; repeated calls share the in-flight request. */
export function refreshAgentAccess(): Promise<void> {
    if (!started) start();
    return load();
}

/** Select the target whose permissions the dialog edits. */
export function selectAgentAccessTarget(targetId: string | null): void {
    if (!snapshot.view) return;
    publish({
        ...snapshot,
        view: mergeAgentAccessSelection(snapshot.view, targetId),
    });
}

function enqueue<T>(task: () => Promise<T>): Promise<T> {
    const run = mutationChain.then(task, task);
    mutationChain = run.then(
        () => undefined,
        () => undefined,
    );
    return run;
}

export function setAgentAccessEnabled(enabled: boolean): Promise<AgentAccessMutationResult> {
    return enqueue(async () => {
        try {
            return applyStatus(await getClient().setEnabled(enabled));
        } catch (error) {
            return { ok: false, message: errorText(error) };
        }
    });
}

export function setAgentAccessPreferences(
    patch: AgentAccessPreferencesPatch,
): Promise<AgentAccessMutationResult> {
    return enqueue(async () => {
        try {
            return applyStatus(await getClient().setPreferences(patch));
        } catch (error) {
            return { ok: false, message: errorText(error) };
        }
    });
}

export function setAgentAccessPermissions(
    targetId: string | null,
    patch: AgentAccessPermissionsPatch,
): Promise<AgentAccessMutationResult> {
    return enqueue(async () => {
        try {
            const id = targetId ?? snapshot.view?.selectedTargetId ?? null;
            return applyStatus(await getClient().setPermissions(id, patch));
        } catch (error) {
            return { ok: false, message: errorText(error) };
        }
    });
}

export function addAgentAccessFolder(targetId: string | null): Promise<AgentAccessMutationResult> {
    return enqueue(async () => {
        try {
            const picked = await getClient().pickDirectory();
            if (!picked.ok || !picked.path) return { ok: true };
            const view = snapshot.view;
            if (!view) return { ok: false };
            const target =
                view.targets.find((entry) => entry.id === (targetId ?? view.selectedTargetId)) ??
                null;
            if (!target) return { ok: false };
            if (target.permissions.fileRoots.includes(picked.path)) return { ok: true };
            return applyStatus(
                await getClient().setPermissions(target.id, {
                    fileRoots: [...target.permissions.fileRoots, picked.path],
                }),
            );
        } catch (error) {
            return { ok: false, message: errorText(error) };
        }
    });
}

export function testAgentAccessConnection(): Promise<McpConnectionTest> {
    return getClient().testConnection();
}

export async function openAgentAccessDocs(docPath: string | null): Promise<boolean> {
    return getClient().openDocs(docPath);
}

export function undoLastAgentEdit(): Promise<AgentAccessMutationResult> {
    return enqueue(async () => {
        try {
            const result = await getClient().undoLastAgentEdit();
            if (!result.ok) return { ok: false, message: result.message };
            await load();
            return { ok: true };
        } catch (error) {
            return { ok: false, message: errorText(error) };
        }
    });
}

/** Test-only: drop subscriptions and state between test files/cases. */
export function resetAgentAccessStoreForTests(): void {
    generation += 1;
    started = false;
    client = null;
    guide = null;
    for (const stop of stopFns) stop();
    stopFns = [];
    mutationChain = Promise.resolve();
    inflight = null;
    snapshot = EMPTY_SNAPSHOT;
    listeners.clear();
}
