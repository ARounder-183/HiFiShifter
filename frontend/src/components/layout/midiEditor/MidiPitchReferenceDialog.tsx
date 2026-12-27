/**
 * 音高参考窗口：**唯一**的规则编辑表面（MIDI 编辑器、时间轴、取自 MIDI 片段共用）。
 *
 * 它只显示值并发出改动；草稿由调用方持有（MIDI 编辑器在对话框联合里，时间轴在
 * 自己的 dialog state 里）。主按钮只在「有音符参与」时可点 —— 参与数由**当前草稿**
 * 与**当前音符**实时算出，不用快照里上一次已应用的值。
 */
import { AppDialog } from "../../../ui/Dialog";
import type { MidiNote } from "../../../features/midiEditor/types";
import type { MidiPitchSourceOptions } from "../../../features/midiEditor/pitchSource";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import { countParticipatingNotes } from "./midiReferenceScope";
import { MidiPitchSourceForm } from "./MidiPitchSourceForm";
import type { MidiText } from "./midiTransformScope";

export interface MidiPitchReferenceDialogProps extends MidiText {
    readonly title: string;
    readonly options: MidiPitchSourceOptions;
    /** 当前音符；`null` = 仍在读取（确定禁用）。 */
    readonly notes: readonly MidiNote[] | null;
    readonly theme: MidiChannelTheme;
    /** 自身来源的作用范围：`作用范围：根轨「…」`。 */
    readonly scopeLabel?: string | null;
    /** attach 模式：源 Clip / Take 名。 */
    readonly sourceLabel?: string | null;
    /** attach 模式：写入的目标 active take。 */
    readonly targetLabel?: string | null;
    /** attach 模式：复制语义（唯一新增的说明句）。 */
    readonly hint?: string | null;
    /** 读取失败等错误（显示在窗口里）。 */
    readonly error?: string | null;
    readonly busy?: boolean;
    readonly onChange: (next: MidiPitchSourceOptions) => void;
    readonly onConfirm: (options: MidiPitchSourceOptions) => void;
    readonly onClose: () => void;
}

export function MidiPitchReferenceDialog({
    title,
    options,
    notes,
    theme,
    scopeLabel,
    sourceLabel,
    targetLabel,
    hint,
    error,
    busy = false,
    onChange,
    onConfirm,
    onClose,
    t,
    tVars,
}: MidiPitchReferenceDialogProps) {
    const kept = notes == null ? 0 : countParticipatingNotes(options, notes);
    const canConfirm = notes != null && kept > 0 && !busy;
    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={title}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                {
                    id: "apply",
                    label: t("ok"),
                    intent: "primary",
                    disabled: !canConfirm,
                    onClick: () => {
                        if (!canConfirm) return;
                        onConfirm(options);
                    },
                },
            ]}
        >
            <div className="flex flex-col gap-2">
                {scopeLabel ? (
                    <div className="hs-type-caption" data-hs-midi-pitch-scope>
                        {scopeLabel}
                    </div>
                ) : null}
                {sourceLabel ? (
                    <div className="hs-type-caption" data-hs-midi-pitch-source>
                        {sourceLabel}
                    </div>
                ) : null}
                {targetLabel ? (
                    <div className="hs-type-caption" data-hs-midi-pitch-target>
                        {targetLabel}
                    </div>
                ) : null}
                {error ? (
                    <div className="hs-type-caption text-qt-danger" role="alert">
                        {error}
                    </div>
                ) : null}
                <MidiPitchSourceForm
                    options={options}
                    notes={notes}
                    theme={theme}
                    onChange={onChange}
                    t={t}
                    tVars={tVars}
                />
                {hint ? (
                    <p className="hs-type-caption" data-hs-midi-pitch-copy-hint>
                        {hint}
                    </p>
                ) : null}
            </div>
        </AppDialog>
    );
}
