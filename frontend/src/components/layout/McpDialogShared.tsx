/**
 * Shared display pieces for the App and plug-in Agent MCP dialogs.
 *
 * Both surfaces answer the same questions (is the service on? how do I connect a
 * client? what may the Agent do?) so the presentation lives here once. Only the
 * data source and the copy that differs stay in the owning dialog.
 */
import { useMemo, useState } from "react";

import { useI18n } from "../../i18n/I18nProvider";
import type { MessageKey } from "../../i18n/messages";
import type { McpActivity, McpActivityRecord } from "../../services/api/mcp";
import { AppButton, AppStatusChip } from "../../ui";

const CLIENT_PRESETS: { id: "cursor" | "claude" | "codex"; label: MessageKey; hint: MessageKey }[] =
    [
        { id: "cursor", label: "mcp_client_cursor", hint: "mcp_client_cursor_hint" },
        { id: "claude", label: "mcp_client_claude", hint: "mcp_client_claude_hint" },
        { id: "codex", label: "mcp_client_codex", hint: "mcp_client_codex_hint" },
    ];

function mcpPhaseKey(activity: McpActivity | undefined): MessageKey {
    switch (activity?.phase) {
        case "editing":
            return "mcp_phase_editing";
        case "rendering":
            return "mcp_phase_rendering";
        case "waiting":
            return "mcp_phase_waiting";
        case "stopping":
            return "mcp_phase_stopping";
        case "connected":
            return "mcp_phase_connected";
        default:
            return "mcp_phase_idle";
    }
}

/** Connected-session count + activity-phase chips shared by both dialogs. */
export function McpActivityChips({
    enabled,
    activity,
}: {
    enabled?: boolean;
    activity?: McpActivity;
}) {
    const { t, plural } = useI18n();
    if (!enabled) return null;
    return (
        <>
            <AppStatusChip tone="accent">
                {activity?.connected_sessions
                    ? plural("mcp_status_connected", activity.connected_sessions)
                    : t("mcp_status_no_clients")}
            </AppStatusChip>
            {activity ? (
                <AppStatusChip tone="neutral">{t(mcpPhaseKey(activity))}</AppStatusChip>
            ) : null}
        </>
    );
}

/** Client presets + Streamable HTTP / stdio config tabs. */
export function McpClientConfigSection({
    clientConfig,
    clientConfigStdio,
    httpHint,
    stdioHint,
    stdioMissing,
    stdioPlaceholder,
    note,
    defaultTab = "http",
}: {
    clientConfig?: Record<string, unknown> | null;
    clientConfigStdio?: Record<string, unknown> | null;
    httpHint: string;
    stdioHint: string;
    /** Shown instead of the stdio config when the surface could not build one. */
    stdioMissing?: string;
    /** Shown when no stdio config can be built (never a fake usable path). */
    stdioPlaceholder?: string;
    note?: string;
    defaultTab?: "http" | "stdio";
}) {
    const { t } = useI18n();
    const [tab, setTab] = useState<"http" | "stdio">(defaultTab);
    const [preset, setPreset] = useState<"cursor" | "claude" | "codex">("cursor");
    const [copied, setCopied] = useState("");
    const httpConfig = useMemo(() => JSON.stringify(clientConfig ?? {}, null, 2), [clientConfig]);
    const stdioConfig = useMemo(
        () => JSON.stringify(clientConfigStdio ?? {}, null, 2),
        [clientConfigStdio],
    );
    const stdioAvailable = Boolean(clientConfigStdio);
    const activeTab = tab;
    const configText = activeTab === "http" ? httpConfig : stdioConfig;

    async function copy() {
        try {
            await navigator.clipboard.writeText(configText);
            setCopied(t("mcp_copied"));
            window.setTimeout(() => setCopied(""), 2000);
        } catch {
            setCopied("");
        }
    }

    return (
        <section className="flex flex-col gap-2">
            <div className="flex flex-wrap gap-2">
                {CLIENT_PRESETS.map((option) => (
                    <AppButton
                        key={option.id}
                        disabled={preset === option.id}
                        onClick={() => setPreset(option.id)}
                    >
                        {t(option.label)}
                    </AppButton>
                ))}
            </div>
            <span className="hs-type-body text-qt-text-muted">
                {t(CLIENT_PRESETS.find((option) => option.id === preset)!.hint)}
            </span>
            <div className="flex gap-2">
                <AppButton disabled={activeTab === "http"} onClick={() => setTab("http")}>
                    {t("mcp_client_http")}
                </AppButton>
                <AppButton disabled={activeTab === "stdio"} onClick={() => setTab("stdio")}>
                    {t("mcp_client_stdio")}
                </AppButton>
            </div>
            <span className="hs-type-body text-qt-text-muted">
                {activeTab === "http"
                    ? httpHint
                    : stdioAvailable
                      ? stdioHint
                      : (stdioMissing ?? stdioHint)}
            </span>
            {activeTab === "stdio" && !stdioAvailable ? (
                stdioPlaceholder ? (
                    <textarea
                        readOnly
                        value={stdioPlaceholder}
                        rows={6}
                        aria-label={t("mcp_config_label")}
                        className="w-full rounded bg-qt-base p-2 font-mono text-xs select-text"
                    />
                ) : null
            ) : (
                <>
                    <textarea
                        readOnly
                        value={configText}
                        rows={9}
                        aria-label={t("mcp_config_label")}
                        className="w-full rounded bg-qt-base p-2 font-mono text-xs select-text"
                    />
                    <div className="flex flex-wrap gap-2">
                        <AppButton onClick={() => void copy()}>
                            {activeTab === "http" ? t("mcp_copy_http") : t("mcp_copy_stdio")}
                        </AppButton>
                        {copied ? (
                            <span className="hs-type-body" role="status">
                                {copied}
                            </span>
                        ) : null}
                    </div>
                </>
            )}
            {note ? <span className="hs-type-body text-qt-text-muted">{note}</span> : null}
        </section>
    );
}

/** Recent Agent tool calls; shared by the App and plug-in dialogs. */
export function McpRecentOperationsList({
    recent,
    emptyText,
}: {
    recent: McpActivityRecord[];
    emptyText: string;
}) {
    const { tVars } = useI18n();
    if (recent.length === 0) {
        return <span className="hs-type-body text-qt-text-muted">{emptyText}</span>;
    }
    return (
        <ul className="flex flex-col gap-1">
            {recent.slice(0, 5).map((entry, index) => (
                <li
                    key={`${entry.at_ms ?? 0}-${index}`}
                    className="hs-type-body flex items-center gap-2"
                >
                    <span className="font-mono">{entry.tool}</span>
                    <span className="min-w-0 flex-1 truncate">{entry.label ?? ""}</span>
                    {entry.ok === false ? (
                        <AppStatusChip tone="danger">
                            {tVars("mcp_recent_failed", {
                                code: entry.code ?? "UNKNOWN",
                            })}
                        </AppStatusChip>
                    ) : null}
                </li>
            ))}
        </ul>
    );
}

/** Authorized output folders list + add/remove actions. */
export function McpAllowedFoldersList({
    roots,
    emptyText,
    addLabel,
    removeLabel,
    onAdd,
    onRemove,
}: {
    roots: string[];
    emptyText: string;
    addLabel: string;
    removeLabel: string;
    onAdd: () => void;
    onRemove: (root: string) => void;
}) {
    return (
        <div className="flex flex-col gap-1">
            {roots.length === 0 ? (
                <span className="hs-type-caption">{emptyText}</span>
            ) : (
                <ul className="flex flex-col gap-1">
                    {roots.map((root) => (
                        <li key={root} className="flex items-center gap-2">
                            <span className="hs-type-caption min-w-0 flex-1 truncate">{root}</span>
                            <AppButton onClick={() => onRemove(root)}>{removeLabel}</AppButton>
                        </li>
                    ))}
                </ul>
            )}
            <div>
                <AppButton onClick={onAdd}>{addLabel}</AppButton>
            </div>
        </div>
    );
}
