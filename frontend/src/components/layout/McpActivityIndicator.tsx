import { useEffect, useRef, useState } from "react";
import { useAppDispatch } from "../../app/hooks";
import { undoRemote } from "../../features/session/sessionSlice";
import { useI18n } from "../../i18n/I18nProvider";
import type { McpActivity, McpStatus } from "../../services/api/mcp";
import { mcpApi } from "../../services/api/mcp";
import { listen } from "../../services/hostEvents";
import { isPluginMode } from "../../services/hostCapabilities";
import { AppStatusChip, type AppStatusTone } from "../../ui";
import { announce } from "../../a11y/announcer";

interface AgentEditEvent {
    label?: string | null;
    revision?: string | null;
    session_id?: string;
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
 * 【为什么不放进 Redux】这些事件频率低、只在状态变化时到达，且只有本组件
 * 消费；为它建 slice 只会让 session 状态树再多一个不参与持久化的字段。
 */
export function McpActivityIndicator() {
    const { t, tVars } = useI18n();
    const dispatch = useAppDispatch();
    const [state, setState] = useState<IndicatorState>({ enabled: false });
    const [toast, setToast] = useState("");
    const toastTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

    useEffect(() => {
        if (isPluginMode()) return;
        let disposed = false;
        let stopStatus: (() => void) | undefined;
        let stopActivity: (() => void) | undefined;
        let stopEdit: (() => void) | undefined;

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
            const label = event.payload?.label?.trim();
            const message = label
                ? tVars("mcp_agent_edit_toast", { label })
                : t("mcp_agent_edit_toast_untitled");
            setToast(message);
            announce(message);
            if (toastTimer.current) clearTimeout(toastTimer.current);
            toastTimer.current = setTimeout(() => setToast(""), 8000);
        })
            .then((stop) => {
                if (disposed) stop();
                else stopEdit = stop;
            })
            .catch(() => undefined);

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
                    <button
                        type="button"
                        className="font-medium underline"
                        onClick={() => {
                            setToast("");
                            void dispatch(undoRemote());
                        }}
                    >
                        {t("menu_undo")}
                    </button>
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
