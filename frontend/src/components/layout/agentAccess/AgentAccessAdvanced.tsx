import type {
    AgentAccessPreferencesPatch,
    AgentAccessView,
} from "../../../features/agentAccess/agentAccessModel";
import { useI18n } from "../../../i18n/I18nProvider";
import { AppButton, AppField, AppNumberField, AppSwitchRow } from "../../../ui";

export function AgentAccessAdvanced({
    view,
    testing,
    testResult,
    onTestConnection,
    onPreferences,
    onCopyHttp,
    onCopyStdio,
}: {
    view: AgentAccessView;
    testing: boolean;
    testResult: string;
    onTestConnection: () => void;
    onPreferences: (patch: AgentAccessPreferencesPatch) => void;
    onCopyHttp: () => void;
    onCopyStdio: () => void;
}) {
    const { t } = useI18n();
    return (
        <div className="flex flex-col gap-3">
            {view.capabilities.tokenPreference ? (
                <AppSwitchRow
                    control="switch"
                    label={t("agent_access_token")}
                    checked={view.connection.tokenEnabled}
                    onCheckedChange={(checked) => onPreferences({ tokenEnabled: checked })}
                />
            ) : null}
            {view.capabilities.startupPreferences ? (
                <AppSwitchRow
                    control="switch"
                    label={t("agent_access_start_on_launch")}
                    checked={view.connection.startOnLaunch}
                    onCheckedChange={(checked) => onPreferences({ startOnLaunch: checked })}
                />
            ) : null}
            {view.capabilities.portPreference ? (
                <AppField label={t("agent_access_port")}>
                    <AppNumberField
                        value={view.connection.preferredPort ?? 0}
                        unit="integer"
                        min={0}
                        max={65535}
                        width={140}
                        suffix={t("agent_access_port_suffix")}
                        ariaLabel={t("agent_access_port")}
                        onCommit={(value) =>
                            onPreferences({ preferredPort: value === 0 ? null : value })
                        }
                    />
                </AppField>
            ) : null}
            <div className="flex flex-wrap items-center gap-2">
                <AppButton disabled={testing} onClick={onTestConnection}>
                    {t("agent_access_test_connection")}
                </AppButton>
                {testResult ? (
                    <span className="hs-type-body" role="status">
                        {testResult}
                    </span>
                ) : null}
            </div>
            <div className="flex flex-wrap gap-2">
                <AppButton disabled={!view.connection.clientConfig} onClick={onCopyHttp}>
                    {t("agent_access_copy_http")}
                </AppButton>
                <AppButton disabled={!view.connection.clientConfigStdio} onClick={onCopyStdio}>
                    {t("agent_access_copy_stdio")}
                </AppButton>
            </div>
        </div>
    );
}
