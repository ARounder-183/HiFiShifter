/**
 * 和弦印章对话框（F-03）。
 *
 * 【为什么只有预设一个控件】根音由**选中的音符**决定（见 chordStamp 头注）：
 * 用户已经在卷帘上指明了要叠哪几个音，再问一次「根音是什么」是把同一个问题问两遍。
 *
 * 【为什么插入而不是替换】印章是「在这句上再加几个音」，不是「把这句改成一个和弦」。
 * 原音符保留 —— 撤销一次就能整体回退（一次插入 = 一个撤销单元）。
 */
import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm } from "../../../ui/Field";
import { AppSelect } from "../../../ui";
import {
    CHORD_PRESETS,
    buildChordNotes,
    chordPresetLabelKey,
    type ChordPresetId,
} from "../../../features/midiEditor/chordStamp";
import type { MidiNote } from "../../../features/midiEditor/types";
import type { MidiText } from "./midiTransformScope";

export interface MidiChordDialogProps extends MidiText {
    readonly preset: ChordPresetId;
    readonly onPatch: (preset: ChordPresetId) => void;
    /** 当前选中的音符（印章的根音集合）。 */
    readonly selected: readonly MidiNote[];
    /** 提交：插入新增的和弦音。 */
    readonly onInsert: (added: readonly MidiNote[]) => void;
    readonly onClose: () => void;
}

export function MidiChordDialog({
    preset,
    onPatch,
    selected,
    onInsert,
    onClose,
    t,
    tVars,
}: MidiChordDialogProps) {
    const added = React.useMemo(
        () => buildChordNotes({ notes: selected, preset }),
        [preset, selected],
    );
    const empty = selected.length === 0;
    const nothingFits = !empty && added.length === 0;
    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_chord_stamp")}
            size="sm"
            /*
             * 【顺序 = 语义】桌面端对话框是 `[取消] [确认]`，而 Enter 落在
             * **最后一个 end 动作**（见 `Dialog.defaultActionId`）。此前插入排在
             * 前面、取消排在后面 —— 于是 Enter 执行的是**取消**：用户按最自然的键，
             * 得到的是"什么都没发生"。
             */
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                {
                    id: "insert",
                    label: t("midi_chord_insert"),
                    intent: "primary",
                    disabled: added.length === 0,
                    onClick: () => {
                        if (added.length === 0) return;
                        onInsert(added);
                        onClose();
                    },
                },
            ]}
        >
            {/*
             * 只有一个控件：**不要再包一层 AppFormSection** —— 分节标题与字段
             * 标签会写同一个词，界面上看起来像"预设 / 预设"。
             */}
            <AppForm>
                <AppField label={t("midi_chord_preset")}>
                    <AppSelect
                        value={preset}
                        onValueChange={(value) => onPatch(value as ChordPresetId)}
                        options={CHORD_PRESETS.map((entry) => ({
                            value: entry.id,
                            label: t(chordPresetLabelKey(entry.id)),
                        }))}
                    />
                </AppField>
            </AppForm>
            <p className="mt-2 hs-type-caption" data-hs-midi-chord-summary>
                {empty
                    ? t("midi_chord_need_selection")
                    : nothingFits
                      ? t("midi_chord_out_of_range")
                      : tVars("midi_chord_summary", {
                            selected: selected.length,
                            added: added.length,
                        })}
            </p>
        </AppDialog>
    );
}
