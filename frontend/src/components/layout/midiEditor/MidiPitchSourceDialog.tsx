/**
 * 音高参考的**规则**：通道掩码 / 压平策略 / 填充空隙。
 *
 * # 为什么开关不在这里
 *
 * "这条 take 是不是参考"由画布顶部的横幅回答（见 `MidiReferenceBanner`，I706）——
 * 把开关放进对话框，等于让"关掉参考"必须先开一个对话框。而规则是"进来一次性改
 * 三条"，它需要一次提交。
 *
 * # 为什么复用同一个表单
 *
 * 派生规则只有一份（`MidiTakeData::flatten_with`），控件也只有一份
 * （`MidiPitchSourceForm`）。此前检查器那一页与设置对话框各写了一遍，于是出现
 * "对话框里选的是通道 3、检查器里显示通道 1"。
 */
import { AppDialog } from "../../../ui/Dialog";
import type { MidiPitchSourceOptions } from "../../../features/midiEditor/pitchSource";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import { MidiPitchSourceForm } from "./MidiPitchSourceForm";
import type { MidiDialog } from "./midiDialogs";
import type { MidiText } from "./midiTransformScope";

export interface MidiPitchSourceContext extends MidiText {
    /** 派生行里有几枚音符（快照给出，前端不自己算）。 */
    readonly derivedNotes: number;
    readonly theme: MidiChannelTheme;
    /** 唯一的写路径：一次提交 = 一条补丁 = 一个撤销步。 */
    readonly setPitchSourceOptions: (next: MidiPitchSourceOptions) => Promise<void> | void;
}

export function MidiPitchSourceDialog({
    dialog,
    ctx,
    onPatch,
    onClose,
}: {
    dialog: Extract<MidiDialog, { kind: "pitchSourceRules" }>;
    ctx: MidiPitchSourceContext;
    onPatch: (next: MidiDialog) => void;
    onClose: () => void;
}) {
    const { t, tVars } = ctx;
    const apply = () => {
        ctx.setPitchSourceOptions(dialog.options);
        onClose();
    };
    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_pitch_source_rules_title")}
            description={t("midi_pitch_source_help")}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <MidiPitchSourceForm
                options={dialog.options}
                derivedNotes={ctx.derivedNotes}
                theme={ctx.theme}
                onChange={(next) => onPatch({ kind: "pitchSourceRules", options: next })}
                t={t}
                tVars={tVars}
            />
        </AppDialog>
    );
}
