/**
 * 「恢复默认设置」的确认（`MidiDialogHost` 的一支）。
 *
 * # 为什么它必须是一个对话框
 *
 * 它此前是 `MidiSettingsMenu` 里内联渲染的一个 `AppConfirmDialog` —— 于是面板里
 * 有了第二处能开模态的地方，而那一处不登记 `midiLayerStack`：Esc 关不掉确认框，
 * 被清空的却是选区（实测 `{sel:1,dialogs:1}` → `{sel:0,dialogs:1}`）。
 *
 * # 为什么确认文案要说清作用范围
 *
 * 它改的是**偏好**（网格、吸附、新音符默认值、显示），不是工作区 —— 行栈是用户一条
 * 一条搭出来的布局，一次点击不该抹掉它（见 `midiSettingsDefaultsForReset`）。
 * 文案必须把这件事说出来，否则"我以为只恢复设置"与"我的四条行没了"就是同一个操作
 * 的两种理解。
 */
import { AppConfirmDialog } from "../../../ui";
import type { MidiText } from "./midiTransformScope";

export interface MidiResetSettingsDialogProps extends MidiText {
    readonly onConfirm: () => void;
    readonly onClose: () => void;
}

export function MidiResetSettingsDialog({ onConfirm, onClose, t }: MidiResetSettingsDialogProps) {
    return (
        <AppConfirmDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_settings_reset")}
            message={t("midi_settings_reset_confirm")}
            confirmLabel={t("midi_settings_reset")}
            cancelLabel={t("cancel")}
            intent="danger"
            onConfirm={() => {
                onConfirm();
                onClose();
            }}
        />
    );
}
