import type {
    AgentAccessPermissionsPatch,
    AgentAccessTarget,
} from "../../../features/agentAccess/agentAccessModel";
import { useI18n } from "../../../i18n/I18nProvider";
import { AppButton, AppSwitchRow } from "../../../ui";

export function AgentAccessPermissions({
    target,
    onPermission,
    onAddFolder,
    onRemoveFolder,
}: {
    target: AgentAccessTarget;
    onPermission: (patch: AgentAccessPermissionsPatch) => void;
    onAddFolder: () => void;
    onRemoveFolder: (root: string) => void;
}) {
    const { t } = useI18n();
    return (
        <div className="flex flex-col gap-1.5">
            <AppSwitchRow
                control="switch"
                label={t("agent_access_permission_control")}
                checked={target.permissions.controlUi}
                onCheckedChange={(checked) => onPermission({ controlUi: checked })}
            />
            <AppSwitchRow
                control="switch"
                label={t("agent_access_permission_overwrite")}
                checked={target.permissions.overwrite}
                onCheckedChange={(checked) => onPermission({ overwrite: checked })}
            />
            <div className="flex flex-col gap-1">
                <span className="hs-type-label font-medium">
                    {t("agent_access_allowed_folders")}
                </span>
                {target.permissions.fileRoots.length === 0 ? (
                    <span className="hs-type-caption">
                        {t("agent_access_allowed_folders_empty")}
                    </span>
                ) : (
                    <ul className="flex flex-col gap-1">
                        {target.permissions.fileRoots.map((folder) => (
                            <li key={folder} className="flex items-center gap-2">
                                <span className="hs-type-caption min-w-0 flex-1 truncate">
                                    {folder}
                                </span>
                                <AppButton size="sm" onClick={() => onRemoveFolder(folder)}>
                                    {t("agent_access_allowed_folder_remove")}
                                </AppButton>
                            </li>
                        ))}
                    </ul>
                )}
                <div>
                    <AppButton size="sm" onClick={onAddFolder}>
                        {t("agent_access_allowed_folder_add")}
                    </AppButton>
                </div>
            </div>
        </div>
    );
}
