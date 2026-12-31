/**
 * 音高参考的**规则**（MIDI 编辑器入口）：把对话框联合里的草稿接到共享的
 * `MidiPitchReferenceDialog`。
 *
 * 开关不在这里 —— 「这条 take 是不是参考」由画布顶部的横幅与菜单的勾选回答。
 * 规则是「进来一次性改三条」，一次提交 = 一条补丁 = 一个撤销步。
 */
import type { MidiPitchSourceOptions } from "../../../features/midiEditor/pitchSource";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import type { MidiNote } from "../../../features/midiEditor/types";
import { MidiPitchReferenceDialog } from "./MidiPitchReferenceDialog";
import type { MidiDialog } from "./midiDialogs";
import type { MidiText } from "./midiTransformScope";

export interface MidiPitchSourceContext extends MidiText {
    /** 当前音符（摘要与通道计数实时算）。 */
    readonly notes: readonly MidiNote[] | null;
    readonly theme: MidiChannelTheme;
    /** 自身来源的作用范围（根轨名）。 */
    readonly scopeLabel?: string | null;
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
    return (
        <MidiPitchReferenceDialog
            title={ctx.t("midi_pitch_source_rules_title")}
            options={dialog.options}
            notes={ctx.notes}
            theme={ctx.theme}
            scopeLabel={ctx.scopeLabel ?? null}
            onChange={(next) => onPatch({ kind: "pitchSourceRules", options: next })}
            onConfirm={(options) => {
                ctx.setPitchSourceOptions(options);
                onClose();
            }}
            onClose={onClose}
            t={ctx.t}
            tVars={ctx.tVars}
        />
    );
}
