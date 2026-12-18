import { useEffect, useRef, useState } from "react";
import { useAppDispatch } from "../../app/hooks";
import { undoRemote } from "../../features/session/sessionSlice";
import { refreshAgentAccess, useAgentAccess } from "../../features/agentAccess/agentAccessStore";
import { useI18n } from "../../i18n/I18nProvider";
import { pluginMcpApi } from "../../services/api/mcp";
import { AppStatusChip, type AppStatusTone } from "../../ui";
import { announce, announceError } from "../../a11y/announcer";

/**
 * Main-window Agent MCP status chip and “the Agent changed the project” toast.
 *
 * It reads the shared Agent access store — the same normalized snapshot the
 * settings dialog uses — instead of subscribing to host events a second time.
 */
export function McpActivityIndicator() {
    const { t, tVars } = useI18n();
    const dispatch = useAppDispatch();
    const { view, error, lastAgentEdit, lastAgentEditId } = useAgentAccess();
    const [toast, setToast] = useState("");
    const [toastUndoable, setToastUndoable] = useState(true);
    const toastTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
    const shownEditId = useRef(0);

    useEffect(() => {
        if (lastAgentEditId === shownEditId.current) return;
        shownEditId.current = lastAgentEditId;
        if (!lastAgentEdit) return;
        const label = lastAgentEdit.label?.trim();
        const hostHistory = lastAgentEdit.history_backend === "host";
        const message = hostHistory
            ? label
                ? tVars("agent_access_edit_toast_host", { label })
                : t("agent_access_edit_toast_host_untitled")
            : label
              ? tVars("mcp_agent_edit_toast", { label })
              : t("mcp_agent_edit_toast_untitled");
        setToast(message);
        setToastUndoable(!hostHistory);
        announce(message);
        if (toastTimer.current) clearTimeout(toastTimer.current);
        toastTimer.current = setTimeout(() => setToast(""), 8000);
    }, [lastAgentEditId, lastAgentEdit, t, tVars]);

    useEffect(
        () => () => {
            if (toastTimer.current) clearTimeout(toastTimer.current);
        },
        [],
    );

    if (!view) return null;
    if (!view.enabled && !error && !toast) return null;

    let tone: AppStatusTone = "neutral";
    let label = t("mcp_activity_enabled");
    if (error) {
        tone = "danger";
        label = t("mcp_activity_error");
    } else if (view.phase === "rendering" || view.phase === "editing" || view.phase === "waiting") {
        tone = "warning";
        label =
            view.phase === "rendering"
                ? t("mcp_activity_rendering")
                : view.phase === "waiting"
                  ? t("mcp_activity_waiting")
                  : t("mcp_activity_editing");
    } else if (view.connectedSessions) {
        tone = "success";
        label = t("mcp_activity_connected");
    }

    return (
        <>
            <button
                type="button"
                aria-label={t("mcp_activity_aria")}
                data-tooltip={t("mcp_activity_tooltip")}
                className="shrink-0 cursor-pointer"
                onClick={() => window.dispatchEvent(new CustomEvent("hifi:openMcpDialog"))}
            >
                <AppStatusChip tone={tone} live="polite">
                    {label}
                </AppStatusChip>
            </button>
            {toast ? (
                <div className="pointer-events-auto fixed bottom-10 right-3 z-50 flex items-center gap-2 rounded border border-qt-border bg-qt-window px-2 py-1 text-qt-xs text-qt-text shadow">
                    <span>{toast}</span>
                    {toastUndoable ? (
                        <button
                            type="button"
                            className="font-medium underline"
                            onClick={() => {
                                setToast("");
                                if (view.surface === "plugin") {
                                    void pluginMcpApi
                                        .undoLastAgentStep()
                                        .then(() => refreshAgentAccess())
                                        .catch((caught: unknown) =>
                                            announceError(
                                                tVars("agent_access_undo_failed", {
                                                    message: String(caught),
                                                }),
                                            ),
                                        );
                                } else {
                                    void dispatch(undoRemote());
                                }
                            }}
                        >
                            {t("menu_undo")}
                        </button>
                    ) : null}
                    <button
                        type="button"
                        aria-label={t("close")}
                        className="text-qt-text-muted"
                        onClick={() => setToast("")}
                    >
                        ×
                    </button>
                </div>
            ) : null}
        </>
    );
}
