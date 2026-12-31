import type { AgentAccessView } from "../../../features/agentAccess/agentAccessModel";
import { agentAccessConnectInfo } from "../../../features/agentAccess/agentAccessModel";
import { useI18n } from "../../../i18n/I18nProvider";
import { AppButton } from "../../../ui";

function CopyRow({
    label,
    value,
    copyLabel,
    onCopy,
}: {
    label: string;
    value: string;
    copyLabel: string;
    onCopy: () => void;
}) {
    const { tVars } = useI18n();
    return (
        <div className="grid grid-cols-[88px_minmax(0,1fr)_auto] items-center gap-2">
            <span className="hs-type-label">{label}</span>
            <span
                className="hs-type-mono min-w-0 truncate"
                data-tooltip={value}
                data-hs-selectable="true"
            >
                {value}
            </span>
            <AppButton
                size="sm"
                intent="subtle"
                aria-label={tVars("agent_access_connect_copy_aria", { field: label })}
                onClick={onCopy}
            >
                {copyLabel}
            </AppButton>
        </div>
    );
}

/**
 * “How to fill the Agent’s MCP form” guide.
 *
 * Most Agents offer a visual server form (local command or URL) instead of a
 * config file. The same values come from the copy-ready client config, so the
 * guide never invents a path or port that the backend did not report.
 */
export function AgentAccessConnect({
    view,
    onCopyField,
    onCopyConfig,
    onCopyToken,
    onOpenDocs,
}: {
    view: AgentAccessView;
    onCopyField: (field: string, value: string) => void;
    onCopyConfig: () => void;
    onCopyToken: () => void;
    onOpenDocs: () => void;
}) {
    const { t } = useI18n();
    const info = agentAccessConnectInfo(view);
    const authLabel = info.authRequired
        ? t("agent_access_connect_auth_bearer")
        : t("agent_access_connect_auth_none");
    return (
        <section className="flex flex-col gap-2 rounded border border-qt-border bg-qt-base p-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="hs-type-label font-medium">{t("agent_access_connect_title")}</span>
                <div className="flex flex-wrap items-center gap-2">
                    <AppButton
                        size="sm"
                        disabled={!view.connection.clientConfig}
                        onClick={onCopyConfig}
                    >
                        {t("agent_access_copy_config")}
                    </AppButton>
                    <AppButton
                        size="sm"
                        intent="subtle"
                        disabled={!view.docs.available}
                        onClick={onOpenDocs}
                    >
                        {t("agent_access_open_docs")}
                    </AppButton>
                </div>
            </div>
            <span className="hs-type-caption">{t("agent_access_connect_hint")}</span>
            <CopyRow
                label={t("agent_access_connect_name")}
                value={info.serverName}
                copyLabel={t("agent_access_connect_copy")}
                onCopy={() => onCopyField(t("agent_access_connect_name"), info.serverName)}
            />
            {info.command || info.args ? (
                <div className="flex flex-col gap-1">
                    <span className="hs-type-caption font-medium">
                        {t("agent_access_connect_local")}
                    </span>
                    {info.command ? (
                        <CopyRow
                            label={t("agent_access_connect_command")}
                            value={info.command}
                            copyLabel={t("agent_access_connect_copy")}
                            onCopy={() =>
                                onCopyField(t("agent_access_connect_command"), info.command!)
                            }
                        />
                    ) : null}
                    {info.args ? (
                        <CopyRow
                            label={t("agent_access_connect_args")}
                            value={info.args}
                            copyLabel={t("agent_access_connect_copy")}
                            onCopy={() => onCopyField(t("agent_access_connect_args"), info.args!)}
                        />
                    ) : null}
                    <span className="hs-type-caption">{t("agent_access_connect_local_hint")}</span>
                </div>
            ) : null}
            {info.url ? (
                <div className="flex flex-col gap-1">
                    <span className="hs-type-caption font-medium">
                        {t("agent_access_connect_url")}
                    </span>
                    <CopyRow
                        label="URL"
                        value={info.url}
                        copyLabel={t("agent_access_connect_copy")}
                        onCopy={() => onCopyField("URL", info.url!)}
                    />
                    <div className="grid grid-cols-[88px_minmax(0,1fr)_auto] items-center gap-2">
                        <span className="hs-type-label">{t("agent_access_connect_auth")}</span>
                        <span className="hs-type-label">{authLabel}</span>
                        {info.authRequired ? (
                            <AppButton
                                size="sm"
                                intent="subtle"
                                aria-label={t("agent_access_connect_copy_token")}
                                onClick={onCopyToken}
                            >
                                {t("agent_access_connect_copy_token")}
                            </AppButton>
                        ) : null}
                    </div>
                    <span className="hs-type-caption">
                        {t(
                            info.authRequired
                                ? "agent_access_connect_auth_hint"
                                : "agent_access_connect_url_hint",
                        )}
                    </span>
                </div>
            ) : null}
        </section>
    );
}
