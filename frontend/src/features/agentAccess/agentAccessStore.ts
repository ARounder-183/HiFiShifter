/**
 * Single source of truth for Agent MCP status, shared by the activity
 * indicator and the Agent MCP dialog.
 *
 * One subscription to the host events, one status fetch, one serial mutation
 * queue. Components read a normalized `AgentAccessView` and never call the raw
 * status APIs themselves.
 */
import { useSyncExternalStore } from "react";

import { isPluginMode } from "../../services/hostCapabilities";
import { listen } from "../../services/hostEvents";
import {
    mcpApi,
    pluginMcpApi,
    type McpActivity,
    type McpConnectionTest,
    type McpGuideInfo,
    type McpStatus,
    type PluginMcpStatus,
} from "../../services/api/mcp";
import {
    mergeAgentAccessSelection,
    toAgentAccessView,
    type AgentAccessPermissionsPatch,
    type AgentAccessPreferencesPatch,
    type AgentAccessSurface,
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
let surface: AgentAccessSurface = "app";
let guide: McpGuideInfo | null = null;
let stopFns: Array<() => void> = [];
let mutationChain: Promise<unknown> = Promise.resolve();
let inflight: Promise<void> | null = null;

function publish(next: AgentAccessSnapshot): void {
    snapshot = next;
    for (const listener of [...listeners]) listener();
}

function applyStatus(next: McpStatus | PluginMcpStatus): void {
    const view = toAgentAccessView(surface, next, guide);
    const merged = mergeAgentAccessSelection(view, snapshot.view?.selectedTargetId ?? null);
    publish({
        ...snapshot,
        loaded: true,
        error: next.ok === false ? (next.message ?? next.code ?? null) : null,
        view: merged,
    });
}

async function doLoad(): Promise<void> {
    const token = generation;
    try {
        const [status, guideInfo] = await Promise.all([
            surface === "plugin" ? pluginMcpApi.status() : mcpApi.status(),
            (surface === "plugin" ? pluginMcpApi.guideInfo() : mcpApi.guideInfo()).catch(
                () => null,
            ),
        ]);
        if (token !== generation) return;
        guide = guideInfo;
        applyStatus(status);
    } catch (error) {
        if (token !== generation) return;
        publish({ ...snapshot, loaded: true, error: String(error) });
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
    surface = isPluginMode() ? "plugin" : "app";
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

export function getAgentAccessSurface(): AgentAccessSurface {
    return surface;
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

function resultOf(next: McpStatus | PluginMcpStatus): AgentAccessMutationResult {
    if (next.ok === false) {
        return { ok: false, message: next.message ?? next.code ?? undefined };
    }
    return { ok: true };
}

export function setAgentAccessEnabled(enabled: boolean): Promise<AgentAccessMutationResult> {
    return enqueue(async () => {
        try {
            const next =
                surface === "plugin"
                    ? enabled
                        ? await pluginMcpApi.enable()
                        : await pluginMcpApi.disable()
                    : await mcpApi.setEnabled(enabled);
            applyStatus(next);
            return resultOf(next);
        } catch (error) {
            return { ok: false, message: String(error) };
        }
    });
}

export function setAgentAccessPreferences(
    patch: AgentAccessPreferencesPatch,
): Promise<AgentAccessMutationResult> {
    return enqueue(async () => {
        try {
            const next = await mcpApi.setPreferences(patch);
            applyStatus(next);
            return resultOf(next);
        } catch (error) {
            return { ok: false, message: String(error) };
        }
    });
}

async function callPermissionPatch(
    targetId: string | null,
    patch: AgentAccessPermissionsPatch,
): Promise<AgentAccessMutationResult> {
    if (surface === "plugin") {
        const id = targetId ?? snapshot.view?.selectedTargetId ?? null;
        if (!id) return { ok: false };
        const next = await pluginMcpApi.setPermissions(id, {
            ...(patch.edit !== undefined ? { edit_document: patch.edit } : {}),
            ...(patch.controlUi !== undefined ? { control_ui: patch.controlUi } : {}),
            ...(patch.overwrite !== undefined ? { allow_overwrite: patch.overwrite } : {}),
            ...(patch.fileRoots !== undefined ? { file_roots: patch.fileRoots } : {}),
        });
        applyStatus(next);
        return resultOf(next);
    }
    const next = await mcpApi.setPermissions({
        ...(patch.edit !== undefined ? { editProject: patch.edit } : {}),
        ...(patch.controlUi !== undefined ? { controlUi: patch.controlUi } : {}),
        ...(patch.overwrite !== undefined ? { allowOverwrite: patch.overwrite } : {}),
        ...(patch.fileRoots !== undefined ? { fileRoots: patch.fileRoots } : {}),
    });
    applyStatus(next);
    return resultOf(next);
}

/**
 * Send a permission patch through the one serial queue. Because every patch
 * only names the fields the user just changed, a rapid second click can no
 * longer overwrite the first with a stale full snapshot.
 */
export function setAgentAccessPermissions(
    targetId: string | null,
    patch: AgentAccessPermissionsPatch,
): Promise<AgentAccessMutationResult> {
    return enqueue(async () => {
        try {
            return await callPermissionPatch(targetId, patch);
        } catch (error) {
            return { ok: false, message: String(error) };
        }
    });
}

export function addAgentAccessFolder(targetId: string | null): Promise<AgentAccessMutationResult> {
    return enqueue(async () => {
        try {
            const picked =
                surface === "plugin"
                    ? await pluginMcpApi.pickDirectory()
                    : await mcpApi.pickDirectory();
            if (!picked.ok || !picked.path) return { ok: true };
            const view = snapshot.view;
            if (!view) return { ok: false };
            const target =
                view.targets.find((entry) => entry.id === (targetId ?? view.selectedTargetId)) ??
                null;
            if (!target) return { ok: false };
            if (target.permissions.fileRoots.includes(picked.path)) return { ok: true };
            return await callPermissionPatch(target.id, {
                fileRoots: [...target.permissions.fileRoots, picked.path],
            });
        } catch (error) {
            return { ok: false, message: String(error) };
        }
    });
}

export function testAgentAccessConnection(): Promise<McpConnectionTest> {
    return surface === "plugin" ? pluginMcpApi.testConnection() : mcpApi.testConnection();
}

/** Test-only: drop subscriptions and state between test files/cases. */
export function resetAgentAccessStoreForTests(): void {
    generation += 1;
    started = false;
    guide = null;
    for (const stop of stopFns) stop();
    stopFns = [];
    mutationChain = Promise.resolve();
    inflight = null;
    snapshot = EMPTY_SNAPSHOT;
    listeners.clear();
}
