/**
 * Plug-in Agent MCP dialog: enables the per-host-process Hub and shows its
 * endpoint, bearer token, document targets and per-document permissions.
 */
import { useCallback, useEffect, useState } from "react";

import { useI18n } from "../../i18n/I18nProvider";
import {
    pluginMcpApi,
    type PluginMcpPermissionsPatch,
    type PluginMcpStatus,
} from "../../services/api/mcp";
import { AppButton, AppDialog, AppStatusChip, AppSwitchRow } from "../../ui";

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

    const currentTarget =
        status?.targets.find((target) => target.target_id === status.current_target_id) ?? null;

    const patchPermissions = async (patch: PluginMcpPermissionsPatch) => {
        const permissions = currentTarget?.permissions;
        if (!permissions) return;
        try {
            const next = await pluginMcpApi.setPermissions({
                edit_document: patch.edit_document ?? permissions.edit_document,
                control_ui: patch.control_ui ?? permissions.control_ui,
                allow_overwrite: patch.allow_overwrite ?? permissions.allow_overwrite,
                file_roots: patch.file_roots ?? permissions.file_roots,
            });
            if (!next.ok) {
                setMessage(tf("plugin_mcp_error"));
                return;
            }
            apply(await pluginMcpApi.status());
            setMessage(tf("plugin_mcp_permission_saved"));
        } catch (error) {
            setMessage(tVars("plugin_mcp_permissions_failed", { message: String(error) }));
        }
    };

    const addFolder = async () => {
        if (!currentTarget) return;
        try {
            const picked = await pluginMcpApi.pickDirectory();
            if (!picked.ok || !picked.path) return;
            const roots = currentTarget.permissions.file_roots;
            if (roots.includes(picked.path)) return;
            await patchPermissions({ file_roots: [...roots, picked.path] });
        } catch (error) {
            setMessage(String(error));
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
                {status?.enabled && currentTarget ? (
                    <section className="flex flex-col gap-1.5">
                        <h3 className="hs-type-label font-medium">
                            {tf("plugin_mcp_permissions")}
                        </h3>
                        <AppSwitchRow
                            control="switch"
                            label={tf("plugin_mcp_permission_edit")}
                            hint={tf("plugin_mcp_permission_edit_hint")}
                            checked={currentTarget.permissions.edit_document}
                            onCheckedChange={(checked) =>
                                void patchPermissions({ edit_document: checked })
                            }
                        />
                        <AppSwitchRow
                            control="switch"
                            label={tf("plugin_mcp_permission_ui")}
                            hint={tf("plugin_mcp_permission_ui_hint")}
                            checked={currentTarget.permissions.control_ui}
                            onCheckedChange={(checked) =>
                                void patchPermissions({ control_ui: checked })
                            }
                        />
                        <AppSwitchRow
                            control="switch"
                            label={tf("plugin_mcp_permission_overwrite")}
                            hint={tf("plugin_mcp_permission_overwrite_hint")}
                            checked={currentTarget.permissions.allow_overwrite}
                            onCheckedChange={(checked) =>
                                void patchPermissions({ allow_overwrite: checked })
                            }
                        />
                        <div className="flex flex-col gap-1">
                            <span className="hs-type-label font-medium">
                                {tf("plugin_mcp_allowed_folders")}
                            </span>
                            {currentTarget.permissions.file_roots.length === 0 ? (
                                <span className="hs-type-caption">
                                    {tf("plugin_mcp_allowed_folders_empty")}
                                </span>
                            ) : (
                                <ul className="flex flex-col gap-1">
                                    {currentTarget.permissions.file_roots.map((root) => (
                                        <li key={root} className="flex items-center gap-2">
                                            <span className="hs-type-caption min-w-0 flex-1 truncate">
                                                {root}
                                            </span>
                                            <AppButton
                                                onClick={() =>
                                                    void patchPermissions({
                                                        file_roots:
                                                            currentTarget.permissions.file_roots.filter(
                                                                (entry) => entry !== root,
                                                            ),
                                                    })
                                                }
                                            >
                                                {tf("plugin_mcp_allowed_folder_remove")}
                                            </AppButton>
                                        </li>
                                    ))}
                                </ul>
                            )}
                            <div>
                                <AppButton onClick={() => void addFolder()}>
                                    {tf("plugin_mcp_allowed_folder_add")}
                                </AppButton>
                            </div>
                        </div>
                    </section>
                ) : null}
                <span className="hs-type-caption">{tf("plugin_mcp_readonly_note")}</span>
                {message ? <span className="hs-type-caption">{message}</span> : null}
            </div>
        </AppDialog>
    );
}
