/**
 * 从 MIDI 文件导入**速度映射**（Tempo / 拍号 / 调号）。
 *
 * # 为什么它是一条独立命令
 *
 * 旧实现把这三项做成"导入为音高参考块"下面的一个复选框。那等于说"只有音高参考块
 * 才需要速度"，而事实相反：**任何** MIDI 导入都可能需要它，而 tempo map 是
 * **工程级**数据，不是片段级属性。挂在某个内容角色下面，用户永远找不到它。
 *
 * # 为什么是一个只有三项的小对话框
 *
 * 这是唯一需要用户回答的问题：这三类事件要不要写进工程？轨道选择在这里没有意义
 * （不建片段），BPM 也没有意义（文件自己带着）。因此没有第二步、没有"高级"。
 *
 * # 为什么计数要先读
 *
 * "导入调号"在一个根本没有调号的文件上是空操作。把计数写在每一项的说明里，用户
 * 就不会勾了之后发现什么都没发生 —— 那是最容易被当成"功能坏了"的形态。
 */
import React from "react";

import { useI18n } from "../../../i18n/I18nProvider";
import { paramsApi } from "../../../services/api/params";
import { AppDialog } from "../../../ui/Dialog";
import { AppSwitchRow } from "../../../ui/Field";

/** 一个文件里这三类事件各有多少。 */
export interface MidiTempoMapCounts {
    readonly tempo: number;
    readonly timeSignature: number;
    readonly keySignature: number;
}

export interface MidiTempoMapSelection {
    readonly tempo: boolean;
    readonly timeSignature: boolean;
    readonly keySignature: boolean;
}

export function MidiTempoMapImportDialog({
    open,
    midiPath,
    onOpenChange,
    onConfirm,
}: {
    open: boolean;
    midiPath: string | null;
    onOpenChange: (open: boolean) => void;
    onConfirm: (selection: MidiTempoMapSelection) => void;
}) {
    const { t, tVars } = useI18n();
    const [counts, setCounts] = React.useState<MidiTempoMapCounts | null>(null);
    const [loading, setLoading] = React.useState(false);
    const [error, setError] = React.useState("");
    const [selection, setSelection] = React.useState<MidiTempoMapSelection>({
        tempo: true,
        timeSignature: true,
        keySignature: true,
    });

    React.useEffect(() => {
        if (!open || !midiPath) return;
        let cancelled = false;
        setLoading(true);
        setError("");
        setCounts(null);
        void paramsApi
            .getMidiTracks(midiPath)
            .then((result) => {
                if (cancelled) return;
                if (!result.ok) {
                    setError(String(result.error ?? "midi_import_failed"));
                    return;
                }
                const next: MidiTempoMapCounts = {
                    tempo: result.tempo_point_count ?? 0,
                    timeSignature: result.time_signature_count ?? 0,
                    keySignature: result.key_signature_count ?? 0,
                };
                setCounts(next);
                // 文件里没有的那一类默认不勾：勾了也是空操作。
                setSelection({
                    tempo: next.tempo > 0,
                    timeSignature: next.timeSignature > 0,
                    keySignature: next.keySignature > 0,
                });
            })
            .catch((cause) => {
                if (!cancelled) setError(String(cause));
            })
            .finally(() => {
                if (!cancelled) setLoading(false);
            });
        return () => {
            cancelled = true;
        };
    }, [midiPath, open]);

    const nothing =
        counts != null && counts.tempo + counts.timeSignature + counts.keySignature === 0;

    const rows = [
        {
            id: "tempo" as const,
            label: t("midi_tempo_map_tempo"),
            count: counts?.tempo ?? 0,
        },
        {
            id: "timeSignature" as const,
            label: t("midi_tempo_map_time_signature"),
            count: counts?.timeSignature ?? 0,
        },
        {
            id: "keySignature" as const,
            label: t("midi_tempo_map_key_signature"),
            count: counts?.keySignature ?? 0,
        },
    ];

    return (
        <AppDialog
            open={open}
            onOpenChange={onOpenChange}
            title={t("midi_tempo_map_import_title")}
            description={t("midi_tempo_map_import_desc")}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: () => onOpenChange(false) },
                {
                    id: "import",
                    label: t("midi_tempo_map_import_button"),
                    intent: "primary",
                    disabled: loading || nothing || error !== "",
                    onClick: () => {
                        onConfirm(selection);
                        onOpenChange(false);
                    },
                },
            ]}
        >
            <div className="flex flex-col gap-2 text-qt-xs">
                {rows.map((row) => (
                    <AppSwitchRow
                        key={row.id}
                        control="checkbox"
                        label={row.label}
                        checked={selection[row.id]}
                        disabled={row.count === 0}
                        hint={tVars("midi_tempo_map_count", { count: row.count })}
                        onCheckedChange={(next) =>
                            setSelection((current) => ({ ...current, [row.id]: next }))
                        }
                    />
                ))}
                {nothing ? (
                    <div className="text-qt-text-muted">{t("midi_tempo_map_empty")}</div>
                ) : null}
                {error ? <div className="text-qt-danger-text">{error}</div> : null}
            </div>
        </AppDialog>
    );
}
