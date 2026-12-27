/**
 * 时间伸缩对话框：比例（10–400%）+ 锚点（起点 / 终点 / 中心）。
 *
 * 立即提交（没有"预览"）：伸缩是一次显式编辑，走 `commitNotes` —— 与
 * 量化 / 移调同一条撤销路径。
 *
 * 草稿住在 `MidiDialog` 联合的载荷里（见 `midiDialogs`）：取消再打开时回到上次的值。
 */
import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm } from "../../../ui/Field";
import { AppNumberField, AppSegmentedControl } from "../../../ui";
import { MIDI_TIME_STRETCH_ANCHORS, type MidiTimeStretchAnchor } from "./midiTimeStretch";
import type { MidiDialog } from "./midiDialogs";
import type { MidiText } from "./midiTransformScope";

export interface MidiTimeStretchDialogProps extends MidiText {
    readonly dialog: Extract<MidiDialog, { kind: "timeStretch" }>;
    readonly patch: (next: MidiDialog) => void;
    readonly stretchSelection: (percent: number, anchor: MidiTimeStretchAnchor) => void;
    readonly onClose: () => void;
}

export function MidiTimeStretchDialog({
    dialog,
    patch,
    stretchSelection,
    onClose,
    t,
}: MidiTimeStretchDialogProps) {
    const anchorLabel = (value: MidiTimeStretchAnchor): string => {
        switch (value) {
            case "end":
                return t("midi_time_stretch_anchor_end");
            case "center":
                return t("midi_time_stretch_anchor_center");
            default:
                return t("midi_time_stretch_anchor_start");
        }
    };

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_time_stretch")}
            description={t("midi_time_stretch_desc")}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                {
                    id: "apply",
                    label: t("ok"),
                    intent: "primary",
                    onClick: () => {
                        void stretchSelection(dialog.percent, dialog.anchor);
                        onClose();
                    },
                },
            ]}
        >
            <AppForm labelWidth="md" booleanRow="aligned">
                <AppField label={t("midi_time_stretch_percent")}>
                    <AppNumberField
                        value={dialog.percent}
                        unit="percent"
                        min={10}
                        max={400}
                        onCommit={(value) =>
                            patch({
                                ...dialog,
                                percent: Math.max(10, Math.min(400, value)),
                            })
                        }
                    />
                </AppField>
                <AppField label={t("midi_time_stretch_anchor")}>
                    <AppSegmentedControl
                        className="w-full"
                        ariaLabel={t("midi_time_stretch_anchor")}
                        value={dialog.anchor}
                        onChange={(value) => patch({ ...dialog, anchor: value })}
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
