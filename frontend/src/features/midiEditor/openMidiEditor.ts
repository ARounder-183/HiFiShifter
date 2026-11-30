import type { AppDispatch, RootState } from "../../app/store";
import { focusForm, openPanel } from "../dock/dockSlice";
import { PANEL_MIDI_EDITOR, PANEL_PARAM_EDITOR } from "../../components/dock/registerBuiltinPanels";
import { setMidiEditorBinding } from "../session/sessionSlice";

/**
 * 打开 MIDI 音符编辑器，并把它**换源**到某条 MIDI Clip / Take。
 *
 * # 为什么只有三步
 *
 * 1. 写绑定（`session.midiEditorBinding`）—— 内容属于工程，不属于窗口；
 * 2. 打开面板 —— 面板是**单例**，已可见时这一行只是把它带回布局；
 * 3. 聚焦它 —— 标签组切到这个窗口，用户看到"同一个窗口换了源"。
 *
 * # 旧实现为什么是错的
 *
 * 旧版为每个 `(clipId, takeId)` 建一个窗体，并把绑定写进 `dock.forms[id].props`。
 * 于是：打开片段 A 再打开 B = 两个窗口；关掉工程再打开 = 旧窗口仍然绑着上个工程的
 * 片段；双击新片段 = 追加第 N 个窗口。现场 `app_config.json` 里积了 5 个 MIDI 窗体、
 * 其中一个标题是 `函数 · 函数`，全部是这条规则的产物。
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
