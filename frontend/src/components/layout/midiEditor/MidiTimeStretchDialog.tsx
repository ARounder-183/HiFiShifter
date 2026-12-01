/**
 * 时间伸缩对话框：比例（10–400%）+ 锚点（起点 / 终点 / 中心）。
 *
 * 立即提交（没有"预览"）：伸缩是一次显式编辑，走 `commitNextNotes` —— 与
 * 量化 / 移调同一条撤销路径。
 */
import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import {
    isMidiTimeStretchAnchor,
    MIDI_TIME_STRETCH_ANCHORS,
    type MidiTimeStretchAnchor,
} from "./midiTimeStretch";
import type { MidiEditorModel } from "./useMidiEditorModel";

export function MidiTimeStretchDialog({ model }: { model: MidiEditorModel }) {
    const open = model.dialogs.timeStretch;
    const [percent, setPercent] = React.useState(100);
    const [anchor, setAnchor] = React.useState<MidiTimeStretchAnchor>("start");

    React.useEffect(() => {
        if (!open) return;
        setPercent(100);
        setAnchor("start");
    }, [open]);

    const close = () => model.setDialogs((previous) => ({ ...previous, timeStretch: false }));
    const apply = () => {
        void model.stretchSelection(percent, anchor);
        close();
    };

    const anchorLabel = (value: MidiTimeStretchAnchor): string => {
        switch (value) {
            case "end":
                return model.t("midi_time_stretch_anchor_end");
            case "center":
                return model.t("midi_time_stretch_anchor_center");
            default:
                return model.t("midi_time_stretch_anchor_start");
        }
    };

    return (
        <AppDialog
            open={open}
            onOpenChange={(next) => {
                if (!next) close();
            }}
            title={model.t("midi_time_stretch")}
            size="sm"
            actions={[
                { id: "cancel", label: model.t("cancel"), onClick: close },
                { id: "apply", label: model.t("ok"), onClick: apply, intent: "primary" },
            ]}
        >
            <AppForm>
                <AppField label={model.t("midi_time_stretch_percent")}>
                    <AppNumberField
                        value={percent}
                        unit="percent"
                        min={10}
                        max={400}
                        onCommit={(value) => setPercent(Math.max(10, Math.min(400, value)))}
                    />
                </AppField>
                <AppField label={model.t("midi_time_stretch_anchor")}>
                    <AppSelect
                        value={anchor}
                        onValueChange={(value) => {
                            if (isMidiTimeStretchAnchor(value)) setAnchor(value);
                        }}
                        options={MIDI_TIME_STRETCH_ANCHORS.map((value) => ({
                            value,
                            label: anchorLabel(value),
                        }))}
                    />
                </AppField>
            </AppForm>
        </AppDialog>
    );
}
