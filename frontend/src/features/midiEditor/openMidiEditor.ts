import type { AppDispatch, RootState } from "../../app/store";
import { findVisibleFormForPanel } from "../dock/dockSchema";
import { focusForm, openPanel, setFormProps } from "../dock/dockSlice";
import { PANEL_MIDI_EDITOR } from "../../components/dock/registerBuiltinPanels";

/** 打开（或聚焦）绑定到某条 MIDI Clip/Take 的编辑器面板。 */
export function openMidiEditor(
    dispatch: AppDispatch,
    getState: () => RootState,
    clipId: string,
    takeId?: string | null,
): void {
    if (!clipId) return;
    const layout = getState().dock.layout;
    for (const formId of layout.order) {
        const form = layout.forms[formId];
        if (form?.panelId !== PANEL_MIDI_EDITOR) continue;
        if (form.props?.clipId !== clipId) continue;
        if (takeId && form.props?.takeId !== takeId) continue;
        dispatch(focusForm(formId));
        dispatch(setFormProps({ formId, props: { clipId, takeId: takeId ?? null } }));
        return;
    }
    const visible = findVisibleFormForPanel(layout, PANEL_MIDI_EDITOR);
    if (visible) {
        dispatch(setFormProps({ formId: visible, props: { clipId, takeId: takeId ?? null } }));
        dispatch(focusForm(visible));
        return;
    }
    dispatch(openPanel({ panelId: PANEL_MIDI_EDITOR }));
    const formId = findVisibleFormForPanel(getState().dock.layout, PANEL_MIDI_EDITOR);
    if (!formId) return;
    dispatch(setFormProps({ formId, props: { clipId, takeId: takeId ?? null } }));
    dispatch(focusForm(formId));
}
