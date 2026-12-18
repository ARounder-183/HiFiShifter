import { useEffect, useRef, useState } from "react";
import { useAppDispatch } from "../../app/hooks";
import { undoRemote } from "../../features/session/sessionSlice";
import { useI18n } from "../../i18n/I18nProvider";
import type { McpActivity, McpStatus, PluginMcpStatus } from "../../services/api/mcp";
import { mcpApi, pluginMcpApi } from "../../services/api/mcp";
import { listen } from "../../services/hostEvents";
import { isPluginMode } from "../../services/hostCapabilities";
import { AppStatusChip, type AppStatusTone } from "../../ui";
import { announce } from "../../a11y/announcer";

interface AgentEditEvent {
    label?: string | null;
    revision?: string | null;
    session_id?: string;
    history_backend?: string | null;
}

interface IndicatorState {
    enabled: boolean;
    activity?: McpActivity;
    error?: string;
}

/**
 * 主界面常驻的 Agent MCP 状态徽标 + 「Agent 修改了工程」提示。
 *
 * 【为什么常驻】弹窗只在打开时看得到状态；用户关掉弹窗后仍需知道
 * 「MCP 还开着」「Agent 已连接」「Agent 正在编辑」。没有这个徽标，
 * 用户唯一能感知 Agent 的途径就是工程突然变了 —— 那已经太晚。
 *
 * 插件模式复用同一组事件名与同一份 界面：状态来自 pluginMcpApi.status()，
 * 撤销按钮只在本地历史（Capture）可用时显示；宿主拥有撤销栈时提示去 DAW 撤销。
 */
export function McpActivityIndicator() {
    const { t, tVars } = useI18n();
    const dispatch = useAppDispatch();
    const [state, setState] = useState<IndicatorState>({ enabled: false });
    const [toast, setToast] = useState("");
    const [toastUndoable, setToastUndoable] = useState(true);
    const toastTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

    useEffect(() => {
        let disposed = false;
        let stopStatus: (() => void) | undefined;
        let stopActivity: (() => void) | undefined;
        let stopEdit: (() => void) | undefined;
        const plugin = isPluginMode();

        const showToast = (payload: AgentEditEvent | undefined) => {
            const label = payload?.label?.trim();
            const message = label
                ? tVars("mcp_agent_edit_toast", { label })
                : t("mcp_agent_edit_toast_untitled");
            setToast(message);
            setToastUndoable(payload?.history_backend !== "host");
            announce(message);
            if (toastTimer.current) clearTimeout(toastTimer.current);
            toastTimer.current = setTimeout(() => setToast(""), 8000);
        };

        if (plugin) {
            void pluginMcpApi
                .status()
                .then((status: PluginMcpStatus) => {
                    if (disposed) return;
                    setState({
                        enabled: Boolean(status.enabled),
                        activity: status.activity,
                        error: status.ok === false ? (status.message ?? status.code) : undefined,
                    });
                })
                .catch(() => undefined);
            void listen<PluginMcpStatus>("mcp_status_changed", (event) => {
                if (disposed) return;
                const payload = event.payload;
                if (!payload) return;
                setState({
                    enabled: Boolean(payload.enabled),
                    activity: payload.activity,
                    error: payload.ok === false ? (payload.message ?? payload.code) : undefined,
                });
            })
                .then((stop) => {
                    if (disposed) stop();
                    else stopStatus = stop;
                })
                .catch(() => undefined);
            void listen<McpActivity>("mcp_activity_changed", (event) => {
                if (disposed) return;
                setState((current) =>
                    current.enabled ? { ...current, activity: event.payload } : current,
                );
            })
                .then((stop) => {
                    if (disposed) stop();
                    else stopActivity = stop;
                })
                .catch(() => undefined);
            void listen<AgentEditEvent>("mcp_agent_edit_applied", (event) => {
                if (disposed) return;
                showToast(event.payload);
            })
                .then((stop) => {
                    if (disposed) stop();
                    else stopEdit = stop;
                })
                .catch(() => undefined);
        } else {
            void mcpApi
                .status()
                .then((status: McpStatus) => {
                    if (disposed) return;
                    setState({
                        enabled: Boolean(status.enabled),
                        activity: status.activity,
                        error: status.ok === false ? (status.message ?? status.code) : undefined,
                    });
                })
                .catch(() => undefined);
            void listen<McpStatus>("mcp_status_changed", (event) => {
                if (disposed) return;
                const payload = event.payload;
                if (!payload) return;
                if (payload.code === "MCP_SERVER_FAILED") {
                    setState({ enabled: false, error: payload.message ?? "MCP_SERVER_FAILED" });
                    return;
                }
                setState({
                    enabled: Boolean(payload.enabled),
                    activity: payload.activity,
                    error: undefined,
                });
            })
                .then((stop) => {
                    if (disposed) stop();
                    else stopStatus = stop;
                })
                .catch(() => undefined);
            void listen<McpActivity>("mcp_activity_changed", (event) => {
                if (disposed) return;
                setState((current) =>
                    current.enabled ? { ...current, activity: event.payload } : current,
                );
            })
                .then((stop) => {
                    if (disposed) stop();
                    else stopActivity = stop;
                })
                .catch(() => undefined);
            void listen<AgentEditEvent>("mcp_agent_edit_applied", (event) => {
                if (disposed) return;
                showToast(event.payload);
            })
                .then((stop) => {
                    if (disposed) stop();
                    else stopEdit = stop;
                })
                .catch(() => undefined);
        }

        return () => {
            disposed = true;
            stopStatus?.();
            stopActivity?.();
            stopEdit?.();
            if (toastTimer.current) clearTimeout(toastTimer.current);
        };
    }, [t, tVars]);

    if (!state.enabled && !state.error && !toast) return null;

    const phase = state.activity?.phase;
    let tone: AppStatusTone = "neutral";
    let label = t("mcp_activity_enabled");
    if (state.error) {
        tone = "danger";
        label = t("mcp_activity_error");
    } else if (phase === "rendering" || phase === "editing" || phase === "waiting") {
        tone = "warning";
        label =
            phase === "rendering"
                ? t("mcp_activity_rendering")
                : phase === "waiting"
                  ? t("mcp_activity_waiting")
                  : t("mcp_activity_editing");
    } else if (state.activity?.connected_sessions) {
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
                                if (isPluginMode()) void pluginMcpApi.undoLastAgentStep();
                                else void dispatch(undoRemote());
                            }}
                        >
                            {t("menu_undo")}
                        </button>
                    ) : (
                        <span className="text-qt-text-muted">{t("plugin_mcp_undo_in_daw")}</span>
                    )}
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
