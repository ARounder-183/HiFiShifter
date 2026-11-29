import type { AppDispatch, RootState } from "../../app/store";
import { findVisibleFormForPanel } from "../dock/dockSchema";
import { focusForm, openPanel, renameForm, setFormProps } from "../dock/dockSlice";
import { PANEL_MIDI_EDITOR, PANEL_PARAM_EDITOR } from "../../components/dock/registerBuiltinPanels";

/**
 * 打开（或聚焦）绑定到某条 MIDI Clip/Take 的编辑器面板。
 *
 * # 三件事
 *
 * 1. **复用**：已有绑定同一 `(clipId, takeId)` 的窗体 → 聚焦；否则若已有一个可见的
 *    MIDI 编辑器 → 改绑 props 并聚焦（避免"开一堆"）。
 * 2. **落点**：显式传 `placement: { side: "center", tabWith: PANEL_PARAM_EDITOR }`。
 *    不依赖面板的 `defaultPlacement` —— 用户的布局里参数编辑器可能被移到别处，
 *    "跟随参数编辑器"必须**运行时**解析（`placeForm` 的 `tabWith` 就是干这个的）。
 *    参数编辑器此刻不可见时 `tabWith` 会落回主标签组，这是可接受的
 *    （用户主动关掉了同伴）。
 * 3. **标题**：写 `form.title`，多实例时标签上能一眼分辨"这是哪个片段的音符"。
 */
export function openMidiEditor(
    dispatch: AppDispatch,
    getState: () => RootState,
    clipId: string,
    takeId?: string | null,
): void {
    if (!clipId) return;
    const props = { clipId, takeId: takeId ?? null };
    const title = midiEditorTitle(getState, clipId, takeId ?? null);
    const layout = getState().dock.layout;
    for (const formId of layout.order) {
        const form = layout.forms[formId];
        if (form?.panelId !== PANEL_MIDI_EDITOR) continue;
        if (form.props?.clipId !== clipId) continue;
        if (takeId && form.props?.takeId !== takeId) continue;
        dispatch(focusForm(formId));
        dispatch(setFormProps({ formId, props }));
        if (title) dispatch(renameForm({ formId, title }));
        return;
    }
    const visible = findVisibleFormForPanel(layout, PANEL_MIDI_EDITOR);
    if (visible) {
        dispatch(setFormProps({ formId: visible, props }));
        if (title) dispatch(renameForm({ formId: visible, title }));
        dispatch(focusForm(visible));
        return;
    }
    dispatch(
        openPanel({
            panelId: PANEL_MIDI_EDITOR,
            placement: { side: "center", tabWith: PANEL_PARAM_EDITOR },
        }),
    );
    const formId = findVisibleFormForPanel(getState().dock.layout, PANEL_MIDI_EDITOR);
    if (!formId) return;
    dispatch(setFormProps({ formId, props }));
    if (title) dispatch(renameForm({ formId, title }));
    dispatch(focusForm(formId));
}

/** 标签标题："片段名"或"片段名 · take 名"。片段不存在时返回空串（沿用默认标题）。 */
function midiEditorTitle(getState: () => RootState, clipId: string, takeId: string | null): string {
    const clip = getState().session.clips.find((entry) => entry.id === clipId);
    if (!clip) return "";
    const take =
        takeId == null ? null : ((clip.takes ?? []).find((entry) => entry.id === takeId) ?? null);
    const takeName = take?.name?.trim();
    return takeName && takeName.length > 0 ? `${clip.name} · ${takeName}` : clip.name;
}
