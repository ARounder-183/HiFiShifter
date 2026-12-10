/**
 * 音高来源设置对话框：`MidiPitchSourceForm` 的**草稿**外壳。
 *
 * # 为什么对话框有"确定"，检查器没有
 *
 * 对话框是"我进来一次性改三条规则"：草稿在本地累积，`确定` 落一次盘 —— 一次
 * 打开只压一个撤销步。检查器的「来源」页是"我一边听一边试"：每次改动立刻生效，
 * 否则用户听不到自己刚改的东西。
 *
 * 两者共用**同一个表单**（`MidiPitchSourceForm`），因此控件、默认值、摘要永远
 * 是同一份。
 */
import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { MidiPitchSourceForm } from "./MidiPitchSourceForm";
import {
    normalizePitchSourceState,
    type MidiPitchSourceOptions,
} from "../../../features/midiEditor/pitchSource";
import type { MidiChannelTheme } from "../../../features/midiEditor/channelIdentity";
import type { MidiText } from "./midiTransformScope";

export interface MidiPitchSourceDialogProps extends MidiText {
    /** 快照里的来源规则（`unknown`：归一化在这一层做）。 */
    readonly pitchSource: unknown;
    /** 派生行里有几枚音符（快照给出）。 */
    readonly derivedNotes: number;
    readonly theme: MidiChannelTheme;
    readonly setOptions: (options: MidiPitchSourceOptions) => void;
    readonly onClose: () => void;
}

export function MidiPitchSourceDialog({
    pitchSource,
    derivedNotes,
    theme,
    setOptions,
    onClose,
    t,
    tVars,
}: MidiPitchSourceDialogProps) {
    const current = React.useMemo(
        // 对话框编辑的是**规则**：从状态里取 options（关闭时规则仍然在）。
        () => (pitchSource == null ? null : normalizePitchSourceState(pitchSource).options),
        [pitchSource],
    );
    const [draft, setDraft] = React.useState<MidiPitchSourceOptions | null>(current);
    const dirtyRef = React.useRef(false);

    React.useEffect(() => {
        if (dirtyRef.current) return;
        setDraft(current);
    }, [current]);

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_pitch_source_settings")}
            size="md"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                {
                    id: "apply",
                    label: t("ok"),
                    intent: "primary",
                    disabled: draft == null,
                    onClick: () => {
                        if (!draft) return;
                        dirtyRef.current = false;
                        setOptions(draft);
                        onClose();
                    },
                },
            ]}
        >
            {draft ? (
                <MidiPitchSourceForm
                    options={draft}
                    derivedNotes={derivedNotes}
                    theme={theme}
                    onChange={(next) => {
                        dirtyRef.current = true;
                        setDraft(next);
                    }}
                    t={t}
                    tVars={tVars}
                />
            ) : null}
        </AppDialog>
    );
}
