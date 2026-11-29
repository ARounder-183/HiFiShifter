/**
 * MIDI 信息对话框（只读）：长度 / 时基 / tempo / 拍号 / 调号 / 表情事件统计。
 *
 * 这些是**导入时从文件里读出来的元数据**，用户改不了，但排查"为什么这条 take
 * 听起来不对"时必须看得见。
 */

import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import type { MidiEditorModel } from "./useMidiEditorModel";

export function MidiInfoDialog({ model }: { model: MidiEditorModel }) {
    const t = model.t;
    const open = model.dialogs.info;
    const data = model.snapshot?.data ?? null;
    const close = () => model.setDialogs((previous) => ({ ...previous, info: false }));

    const rows: Array<[string, string]> = data
        ? [
              [t("midi_info_length"), data.lengthSec.toFixed(3) + " s"],
              [t("midi_info_source_bpm"), data.sourceBpm > 0 ? data.sourceBpm.toFixed(2) : "—"],
              [t("midi_info_ticks"), data.ticksPerBeat > 0 ? String(data.ticksPerBeat) : "—"],
              [t("midi_info_notes"), String(data.notes.length)],
              [t("midi_info_expression"), String(data.expression.length)],
          ]
        : [];

    return (
        <AppDialog
            open={open}
            onOpenChange={(next) => {
                if (!next) close();
            }}
            title={t("midi_info")}
            size="md"
            actions={[{ id: "close", label: t("close"), onClick: close }]}
        >
            {!data ? (
                <div className="text-qt-xs text-qt-text-muted">{t("midi_info_empty")}</div>
            ) : (
                <div className="flex flex-col gap-2 text-qt-xs">
                    <div className="grid grid-cols-2 gap-x-3 gap-y-1">
                        {rows.map(([label, value]) => (
                            <React.Fragment key={label}>
                                <span className="text-qt-text-muted">{label}</span>
                                <span>{value}</span>
                            </React.Fragment>
                        ))}
                    </div>
                    {data.tempoMap.length > 0 ? (
                        <div>
                            <div className="mb-1 text-qt-text-muted">{t("midi_info_tempo")}</div>
                            <div className="flex flex-col gap-0.5">
                                {data.tempoMap.slice(0, 32).map((point, index) => (
                                    <span key={index}>
                                        {point.timeSec.toFixed(3)} s → {point.bpm.toFixed(2)} BPM
                                    </span>
                                ))}
                            </div>
                        </div>
                    ) : null}
                    {data.timeSignatures.length > 0 ? (
                        <div>
                            <div className="mb-1 text-qt-text-muted">
                                {t("midi_info_time_signature")}
                            </div>
                            <div className="flex flex-col gap-0.5">
                                {data.timeSignatures.slice(0, 32).map((entry, index) => (
                                    <span key={index}>
                                        {entry.timeSec.toFixed(3)} s → {entry.numerator}/
                                        {entry.denominator}
                                    </span>
                                ))}
                            </div>
                        </div>
                    ) : null}
                    {data.keySignatures.length > 0 ? (
                        <div>
                            <div className="mb-1 text-qt-text-muted">
                                {t("midi_info_key_signature")}
                            </div>
                            <div className="flex flex-col gap-0.5">
                                {data.keySignatures.slice(0, 32).map((entry, index) => (
                                    <span key={index}>
                                        {entry.timeSec.toFixed(3)} s →{" "}
                                        {entry.sharpsFlats > 0
                                            ? "+" + String(entry.sharpsFlats)
                                            : String(entry.sharpsFlats)}{" "}
                                        {entry.minor ? "min" : "maj"}
                                    </span>
                                ))}
                            </div>
                        </div>
                    ) : null}
                </div>
            )}
        </AppDialog>
    );
}
