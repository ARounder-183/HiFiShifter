/**
 * 三个变换对话框（量化 / 移调 / 连奏）与"设置力度"。
 *
 * 【为什么合在一个文件】它们形状完全相同（AppDialog + 一到两个字段 + 确定/取消），
 * 而且都只是"读参数 → 调既有纯函数 → 提交一次"。拆成四个文件只会让 import 列表
 * 变长，读起来仍要跳四次。
 *
 * 【为什么提交前不写后端】对话框里的每次键入都只改本地草稿；确定时合成**一条**
 * 补丁。这是"一次操作 = 一个撤销单元"的前提。
 */

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import { humanizeNotes, MIDI_HUMANIZE_SEED } from "./midiEditorState";
import type { MidiEditorModel } from "./useMidiEditorModel";

/** 量化。 */
export function MidiQuantizeDialog({ model }: { model: MidiEditorModel }) {
    const t = model.t;
    const open = model.dialogs.quantize;
    const close = () => model.setDialogs((previous) => ({ ...previous, quantize: false }));
    const apply = () => {
        const indices =
            model.selectedCount > 0
                ? model.selectedNotes
                      .map((note) => model.notes.indexOf(note))
                      .filter((index) => index >= 0)
                : model.notes.map((_, index) => index);
        const next = model.quantizeNotesLocal({
            notes: model.notes,
            indices,
            gridSec: model.gridSec,
            strength: model.quantizeStrength / 100,
            target: model.quantizeTarget,
        });
        void model.commitNextNotes(next, indices);
        close();
    };
    return (
        <AppDialog
            open={open}
            onOpenChange={(next) => {
                if (!next) close();
            }}
            title={t("midi_quantize")}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: close },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <AppForm>
                <AppField label={t("midi_quantize_target")}>
                    <AppSelect
                        value={model.quantizeTarget}
                        onValueChange={(value) =>
                            model.setQuantizeTarget(value as "start" | "end" | "both")
                        }
                        options={[
                            { value: "start", label: t("midi_quantize_start") },
                            { value: "end", label: t("midi_quantize_end") },
                            { value: "both", label: t("midi_quantize_both") },
                        ]}
                    />
                </AppField>
                <AppField label={t("midi_quantize_strength")}>
                    <AppNumberField
                        value={model.quantizeStrength}
                        unit="percent"
                        onCommit={model.setQuantizeStrength}
                    />
                </AppField>
            </AppForm>
        </AppDialog>
    );
}

/** 移调。 */
export function MidiTransposeDialog({ model }: { model: MidiEditorModel }) {
    const t = model.t;
    const open = model.dialogs.transpose;
    const close = () => model.setDialogs((previous) => ({ ...previous, transpose: false }));
    const apply = () => {
        const indices =
            model.selectedCount > 0
                ? model.selectedNotes
                      .map((note) => model.notes.indexOf(note))
                      .filter((index) => index >= 0)
                : model.notes.map((_, index) => index);
        const next = model.transposeNotesLocal(model.notes, indices, model.transposeSemitones);
        if (!next) {
            model.setError(t("midi_transpose_out_of_range"));
            close();
            return;
        }
        void model.commitNextNotes(next, indices);
        close();
    };
    return (
        <AppDialog
            open={open}
            onOpenChange={(next) => {
                if (!next) close();
            }}
            title={t("midi_transpose")}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: close },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <AppForm>
                <AppField label={t("midi_transpose_semitones")}>
                    <AppNumberField
                        value={model.transposeSemitones}
                        unit="semitone"
                        onCommit={model.setTransposeSemitones}
                    />
                </AppField>
            </AppForm>
        </AppDialog>
    );
}

/** 连奏。 */
export function MidiLegatoDialog({ model }: { model: MidiEditorModel }) {
    const t = model.t;
    const open = model.dialogs.legato;
    const close = () => model.setDialogs((previous) => ({ ...previous, legato: false }));
    const apply = () => {
        const indices =
            model.selectedCount > 0
                ? model.selectedNotes
                      .map((note) => model.notes.indexOf(note))
                      .filter((index) => index >= 0)
                : model.notes.map((_, index) => index);
        const next = model.legatoNotesLocal({
            notes: model.notes,
            indices,
            mode: model.legatoMode,
            overlapSec: model.legatoOverlapMs / 1000,
            fixedSec: model.legatoFixedSec,
        });
        void model.commitNextNotes(next, indices);
        close();
    };
    return (
        <AppDialog
            open={open}
            onOpenChange={(next) => {
                if (!next) close();
            }}
            title={t("midi_legato")}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: close },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <AppForm>
                <AppField label={t("midi_legato_mode")}>
                    <AppSelect
                        value={model.legatoMode}
                        onValueChange={(value) =>
                            model.setLegatoMode(value as "next" | "overlap" | "fixed")
                        }
                        options={[
                            { value: "next", label: t("midi_legato_next") },
                            { value: "overlap", label: t("midi_legato_overlap") },
                            { value: "fixed", label: t("midi_legato_fixed") },
                        ]}
                    />
                </AppField>
                {model.legatoMode === "overlap" ? (
                    <AppField label={t("midi_legato_overlap_ms")}>
                        <AppNumberField
                            value={model.legatoOverlapMs}
                            unit="milliseconds"
                            onCommit={model.setLegatoOverlapMs}
                        />
                    </AppField>
                ) : null}
                {model.legatoMode === "fixed" ? (
                    <AppField label={t("midi_legato_fixed_sec")}>
                        <AppNumberField
                            value={model.legatoFixedSec}
                            unit="seconds"
                            onCommit={model.setLegatoFixedSec}
                        />
                    </AppField>
                ) : null}
            </AppForm>
        </AppDialog>
    );
}

/** 人性化：力度与时间各抖一个半径（确定性种子，见 midiEditorState）。 */
export function MidiHumanizeDialog({ model }: { model: MidiEditorModel }) {
    const t = model.t;
    const open = model.dialogs.humanize;
    const close = () => model.setDialogs((previous) => ({ ...previous, humanize: false }));
    const apply = () => {
        const indices =
            model.selectedCount > 0
                ? model.selectedNotes
                      .map((note) => model.notes.indexOf(note))
                      .filter((index) => index >= 0)
                : model.notes.map((_, index) => index);
        const next = humanizeNotes({
            notes: model.notes,
            indices,
            velocityRange: model.humanizeVelocityRange,
            timingRangeSec: model.humanizeTimingMs / 1000,
            seed: MIDI_HUMANIZE_SEED,
        });
        void model.commitNextNotes(next, indices);
        close();
    };
    return (
        <AppDialog
            open={open}
            onOpenChange={(next) => {
                if (!next) close();
            }}
            title={t("midi_humanize")}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: close },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <AppForm>
                <AppField label={t("midi_humanize_velocity")}>
                    <AppNumberField
                        value={model.humanizeVelocityRange}
                        unit="integer"
                        min={0}
                        max={127}
                        onCommit={(value) =>
                            model.setHumanizeVelocityRange(
                                Math.max(0, Math.min(127, Math.round(value))),
                            )
                        }
                    />
                </AppField>
                <AppField label={t("midi_humanize_timing")}>
                    <AppNumberField
                        value={model.humanizeTimingMs}
                        unit="milliseconds"
                        min={0}
                        onCommit={(value) =>
                            model.setHumanizeTimingMs(Math.max(0, Math.round(value)))
                        }
                    />
                </AppField>
            </AppForm>
        </AppDialog>
    );
}

/** 设置力度（把选中音符的力度设为同一个值）。 */
export function MidiVelocityFixedDialog({ model }: { model: MidiEditorModel }) {
    const t = model.t;
    const open = model.dialogs.velocityFixed;
    const close = () => model.setDialogs((previous) => ({ ...previous, velocityFixed: false }));
    return (
        <AppDialog
            open={open}
            onOpenChange={(next) => {
                if (!next) close();
            }}
            title={t("midi_velocity_fixed")}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: close },
                {
                    id: "apply",
                    label: t("ok"),
                    intent: "primary",
                    onClick: () => {
                        void model.setVelocityFixed(model.velocityFixedValue);
                        close();
                    },
                },
            ]}
        >
            <AppForm>
                <AppField label={t("midi_inspector_velocity")}>
                    <AppNumberField
                        value={model.velocityFixedValue}
                        unit="integer"
                        onCommit={(value) =>
                            model.setVelocityFixedValue(
                                Math.max(0, Math.min(127, Math.round(value))),
                            )
                        }
                    />
                </AppField>
            </AppForm>
        </AppDialog>
    );
}
