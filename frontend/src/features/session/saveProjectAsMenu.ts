/**
 * 「另存为指定格式」的唯一映射表：格式 → 文案 → 快捷键动作。
 *
 * 【为什么必须只有一张表】同一件事有三个消费方：文件菜单的子项文案、子项右侧的
 * 已绑定快捷键、以及全局键盘分派。三处各写一份 `match` 的结果是"菜单里能点、
 * 快捷键没反应"这一类静默分叉；新增一种格式时也必然漏改其中一处。
 *
 * 标签统一采用完整动作句式：与「导入外部工程」子菜单的"导入 XX 工程..."相仿，
 * 中文写"另存为 XX..."。子项不附带 tooltip —— 格式的取舍已经由标签和结果表达，
 * 额外的说明只会在子菜单上叠出一层与操作无关的浮层。
 */
import type { MessageKey } from "../../i18n/messages";
import type { ProjectSaveFormat } from "../../services/api/project";
import type { ActionId } from "../keybindings/types";

export interface SaveProjectAsFormatEntry {
    /** 写入文件的格式（由后端按此参数选序列化器）。 */
    readonly format: ProjectSaveFormat;
    /** 菜单子项标签。 */
    readonly labelKey: MessageKey;
    /** 与之绑定的可配置动作（默认不占键位）。 */
    readonly actionId: ActionId;
}

/** 菜单顺序 = 默认格式优先（`.hshp` 是本应用的工程格式）。 */
export const SAVE_PROJECT_AS_FORMATS: readonly SaveProjectAsFormatEntry[] = [
    {
        format: "hshp",
        labelKey: "menu_save_project_as_hshp",
        actionId: "project.saveAsHshp",
    },
    {
        format: "json",
        labelKey: "menu_save_project_as_json",
        actionId: "project.saveAsJson",
    },
    {
        format: "zip",
        labelKey: "menu_save_project_as_zip",
        actionId: "project.saveAsZip",
    },
];

/**
 * 动作 → 格式。
 *
 * 返回 `null` 表示这个动作不是"另存为指定格式"。用 `string` 而不是 `ActionId`
 * 入参：键盘分派拿到的就是动作名，调用点不必先做一次类型断言。
 */
export function saveAsFormatForAction(actionId: string): ProjectSaveFormat | null {
    const entry = SAVE_PROJECT_AS_FORMATS.find((item) => item.actionId === actionId);
    return entry ? entry.format : null;
}
