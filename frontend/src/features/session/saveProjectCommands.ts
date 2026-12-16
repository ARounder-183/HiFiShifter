/**
 * 「另存为」各入口的调度。
 *
 * 【为什么集中在这里】同一条流程有多个入口：文件菜单的子项、三个可绑定快捷键、
 * 版本冲突里的「另存为」。让每个入口各自拼一遍派发，就会出现"某个入口忘了带格式"
 * 这一类静默分叉 —— 而格式正是「另存为指定格式」这条流程唯一的必填参数。
 *
 * 「保存 / 另存为」不再在这里拼格式：它们走 `saveProjectRemote`，由保存对话框
 * 里的文件名（以及 Windows 的过滤器下拉）决定格式，见 projectThunks。
 */
import type { AppDispatch } from "../../app/store";
import { saveProjectAsFormat } from "./thunks/projectThunks";
import { saveAsFormatForAction } from "./saveProjectAsMenu";
import type { ProjectSaveFormat } from "../../services/api/project";

/** 按指定格式另存（版本冲突重试：保留冲突时已知的格式）。 */
export function saveProjectAsWithFormat(
    dispatch: AppDispatch,
    format: ProjectSaveFormat | undefined,
): void {
    void dispatch(saveProjectAsFormat(format ?? "hshp"));
}

/** 三个「另存为某格式」动作：命中则派发并返回 `true`，未命中返回 `false`。 */
export function runSaveAsFormatAction(dispatch: AppDispatch, actionId: string): boolean {
    const format = saveAsFormatForAction(actionId);
    if (!format) return false;
    void dispatch(saveProjectAsFormat(format));
    return true;
}
