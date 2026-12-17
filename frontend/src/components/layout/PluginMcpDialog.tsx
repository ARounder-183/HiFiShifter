/**
 * Plug-in Agent MCP dialog: enables the per-host-process Hub and shows its
 * endpoint, bearer token, document targets and read-only v1 limits.
 */
import { useCallback, useEffect, useState } from "react";

import { useI18n } from "../../i18n/I18nProvider";
import { pluginMcpApi, type PluginMcpStatus } from "../../services/api/mcp";
import { AppButton, AppDialog, AppStatusChip } from "../../ui";

export function PluginMcpDialog({
    open,
    onOpenChange,
}: {
    open: boolean;
    onOpenChange: (open: boolean) => void;
}) {
    const { tf, tVars } = useI18n();
    const [status, setStatus] = useState<PluginMcpStatus | null>(null);
    const [message, setMessage] = useState("");
    const [busy, setBusy] = useState(false);
    const [copied, setCopied] = useState(false);

    const apply = useCallback(
        (next: PluginMcpStatus) => {
            setStatus(next);
            if (!next.ok) setMessage(next.message ?? tf("plugin_mcp_error"));
        },
        [tf],
    );

    useEffect(() => {
        if (!open) return;
        let disposed = false;
        pluginMcpApi
            .status()
            .then((next) => {
                if (!disposed) apply(next);
            })
            .catch((error: unknown) => {
                if (!disposed) setMessage(String(error));
            });
        return () => {
            disposed = true;
        };
    }, [open, apply]);

    const toggle = async () => {
        if (!status || busy) return;
        setBusy(true);
        try {
            const next = status.enabled
                ? await pluginMcpApi.disable()
                : await pluginMcpApi.enable();
            apply(next);
        } catch (error) {
            setMessage(String(error));
        } finally {
            setBusy(false);
        }
    };

    const copyConfig = async () => {
        if (!status?.endpoint || !status.token) return;
        const config = JSON.stringify(
            {
                mcpServers: {
                    "hifishifter-plugin": {
                        type: "streamable-http",
                        url: status.endpoint,
                        headers: { Authorization: `Bearer ${status.token}` },
                    },
                },
            },
            null,
            2,
        );
        try {
            await navigator.clipboard.writeText(config);
            setCopied(true);
            window.setTimeout(() => setCopied(false), 2000);
        } catch {
            setMessage(tf("plugin_mcp_error"));
        }
    };

    return (
        <AppDialog
            open={open}
            onOpenChange={onOpenChange}
            title={tf("plugin_mcp_title")}
            description={tf("plugin_mcp_description")}
            size="md"
            actions={[{ id: "close", label: tf("close"), onClick: () => onOpenChange(false) }]}
        >
            <div className="flex flex-col gap-3">
                <div className="flex items-center gap-2">
                    <AppStatusChip tone={status?.enabled ? "success" : "neutral"}>
                        {status?.enabled
                            ? tVars("plugin_mcp_running", { port: status.port ?? 0 })
                            : tf("plugin_mcp_stopped")}
                    </AppStatusChip>
                    <AppButton disabled={!status || busy} onClick={() => void toggle()}>
                        {status?.enabled ? tf("plugin_mcp_disable") : tf("plugin_mcp_enable")}
                    </AppButton>
                </div>
                {status?.enabled && status.endpoint ? (
                    <div className="flex flex-col gap-1">
                        <span className="hs-type-muted">{tf("plugin_mcp_endpoint")}</span>
                        <span data-hs-selectable="true" className="hs-type-caption">
                            {status.endpoint}
                        </span>
                        <span className="hs-type-muted">{tf("plugin_mcp_token")}</span>
                        <span data-hs-selectable="true" className="hs-type-caption">
                            {status.token}
                        </span>
                        <span className="hs-type-caption">{tf("plugin_mcp_token_note")}</span>
                        <div>
                            <AppButton onClick={() => void copyConfig()}>
                                {copied ? tf("plugin_mcp_copied") : tf("plugin_mcp_copy_config")}
                            </AppButton>
                        </div>
                    </div>
                ) : null}
                <div className="flex flex-col gap-1">
                    <span className="hs-type-muted">{tf("plugin_mcp_targets")}</span>
                    {status && status.targets.length > 0 ? (
                        <ul className="flex flex-col gap-1">
                            {status.targets.map((target) => (
                                <li key={target.target_id} className="hs-type-caption">
                                    {target.name} · {target.host_kind} · {target.target_id}
                                </li>
                            ))}
                        </ul>
                    ) : (
                        <span className="hs-type-caption">{tf("plugin_mcp_no_targets")}</span>
                    )}
                    <span className="hs-type-caption">{tf("plugin_mcp_targets_note")}</span>
                </div>
                <span className="hs-type-caption">{tf("plugin_mcp_readonly_note")}</span>
                {message ? <span className="hs-type-caption">{message}</span> : null}
            </div>
        </AppDialog>
    );
}
