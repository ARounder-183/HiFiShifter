import type { AppDispatch, RootState } from "../../app/store";
import { focusForm, openPanel } from "../dock/dockSlice";
import { PANEL_MIDI_EDITOR, PANEL_PARAM_EDITOR } from "../../components/dock/registerBuiltinPanels";
import { setMidiEditorBinding } from "../session/sessionSlice";

/**
 * 打开 MIDI 音符编辑器，并把它**换源**到某条 MIDI Clip / Take。
 *
 * # 为什么是三步
 *
 * 1. 写绑定（`session.midiEditorBinding`）—— 内容属于工程，不属于窗口；
 * 2. 打开面板 —— 面板是**单例**，已可见时这一行只是把它带回布局；
 * 3. 聚焦它 —— 标签组切到这个窗口，用户看到"同一个窗口换了源"。
 *
 * # 为什么**只有**这三步（2026-12-10 撤回「打开即给足」）
 *
 * 这里曾经有第四步：目标窗体比 420px 矮就派发一次 `toggleMaximizeActive`。
 * 它的实际效果是**把时间轴从布局里换掉** —— 停靠系统的最大化就是「整棵树只留
 * 当前窗体」（见 `dockSlice.toggleMaximizeActive`）。于是双击一条 MIDI 片段、
 * 或者往时间轴里拖一个 .mid，用户手上正在编辑的人声就整块消失了。
 *
 * 本产品是人声编辑工具：时间轴是主表面，MIDI 编辑器是副表面。**任何「打开某物」
 * 的动作都不许改写工作台** —— 布局是用户排的，只有他能动。
 *
 * 第四步想解决的问题（面板矮到看不清音符）已经由行栈预算解决：卷帘永远拿到可
 * 分配高度的 71%，默认布局下是 13 行（见 `midiEditorGeometry`）。所以这里既
 * 不需要「向布局索取空间」，也不需要一个开关去关掉它。
 *
 * # 为什么标题不在这里写
 *
 * 窗口标题只回答"这是什么窗口"（= 面板名，由注册表与 i18n 决定），不回答"里面是谁"
 * （= 工具条左侧的"源"控件）。任何把内容写进标题的做法都必须处理改名 / 多 take /
 * 重名 / 截断 / 五语言括号，而每一个都是持久化陷阱。
 */
export function openMidiEditor(
    dispatch: AppDispatch,
    getState: () => RootState,
    clipId: string,
    takeId?: string | null,
): void {
    if (!clipId) return;
    dispatch(setMidiEditorBinding({ clipId, takeId: takeId ?? null }));
    dispatch(
        openPanel({
            panelId: PANEL_MIDI_EDITOR,
            placement: { side: "center", tabWith: PANEL_PARAM_EDITOR },
        }),
    );
    const formId = getState().dock.activeFormId;
    if (formId) dispatch(focusForm(formId));
}
