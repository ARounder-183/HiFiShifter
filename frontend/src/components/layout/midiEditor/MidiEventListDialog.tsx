/**
 * **事件列表**（F-04）：一枚音符只要足够短、足够轻，卷帘上就点不到。
 *
 * # 为什么需要第二张表
 *
 * 卷帘是**空间**界面：3 ms 的音符在 100 px/s 下只有 0.3 像素，力度 1 的音符
 * 与力度 100 的音符是同一块颜色。这些音符**存在**、会被导出、会响 —— 但它们在
 * 卷帘上不可命中。事件列表是它们的唯一精确入口。
 *
 * # 为什么是对话框而不是侧栏
 *
 * 侧栏要从卷帘那里抢 240px 宽度，而它回答的是「我找不到某一枚」这种**低频**问题。
 * 对话框只在需要时打开，用完就走 —— 与信息对话框同一条取舍。
 *
 * # 为什么只读 + 选中
 *
 * 能改的列意味着六个字段 × 三种校验 × 一个撤销语义（表格里的批量编辑）。
 * 而这里要解决的只有一件事：**找到它**。选中之后，检查器右轨与卷帘都能接着改。
 */
import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { noteName, type MidiNote } from "../../../features/midiEditor/types";
import type { MidiText } from "./midiTransformScope";

export interface MidiEventListDialogProps extends MidiText {
    readonly notes: readonly MidiNote[];
    /** 点一行：选中那一枚（并关掉列表 —— 它是一次"带我去那儿"）。 */
    readonly onSelect: (index: number) => void;
    readonly onClose: () => void;
    /** 秒 → 可读位置（与标尺、读数同一套格式化器）。 */
    readonly formatPosition: (sec: number) => string;
    readonly formatDuration: (sec: number) => string;
}

/** 一行的排序键：起点 → 音高（同起点的和弦按音高排）。 */
function compareRows(a: { note: MidiNote; index: number }, b: { note: MidiNote; index: number }) {
    if (a.note.startSec !== b.note.startSec) return a.note.startSec - b.note.startSec;
    if (a.note.note !== b.note.note) return a.note.note - b.note.note;
    return a.index - b.index;
}

export function MidiEventListDialog({
    notes,
    onSelect,
    onClose,
    formatPosition,
    formatDuration,
    t,
}: MidiEventListDialogProps) {
    const rows = React.useMemo(
        () => notes.map((note, index) => ({ note, index })).sort(compareRows),
        [notes],
    );

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_event_list")}
            size="lg"
            actions={[{ id: "close", label: t("close"), onClick: onClose }]}
        >
            {rows.length === 0 ? (
                <div className="text-qt-xs text-qt-text-muted">{t("midi_event_list_empty")}</div>
            ) : (
                /* 【不要自己滚】滚动由 `AppDialog` 的 body 承担（见 Dialog.tsx 的
                   bodyLayout 契约）—— 这里再开一个会让两层滚动条叠在一起。 */
                <div className="flex flex-col text-qt-xs" data-hs-midi-event-list>
                    <div className="sticky top-0 flex gap-2 border-b border-qt-border bg-qt-window px-1 py-1 text-qt-text-muted">
                        <span className="w-24 shrink-0">{t("midi_inspector_start")}</span>
                        <span className="w-14 shrink-0">{t("midi_inspector_note")}</span>
                        <span className="w-24 shrink-0">{t("midi_inspector_end")}</span>
                        <span className="w-16 shrink-0 text-right">
                            {t("midi_inspector_velocity")}
                        </span>
                        <span className="w-14 shrink-0 text-right">
                            {t("midi_inspector_channel")}
                        </span>
                    </div>
                    {rows.map(({ note, index }) => (
                        <button
                            key={index}
                            type="button"
                            data-hs-midi-event-row={index}
                            className="flex items-baseline gap-2 px-1 py-0.5 text-left tabular-nums hover:bg-qt-hover"
                            onClick={() => onSelect(index)}
                        >
                            <span className="w-24 shrink-0 truncate">
                                {formatPosition(note.startSec)}
                            </span>
                            <span className="w-14 shrink-0">{noteName(note.note)}</span>
                            <span className="w-24 shrink-0 truncate">
                                {formatDuration(note.endSec - note.startSec)}
                            </span>
                            <span className="w-16 shrink-0 text-right">{note.velocity}</span>
                            <span className="w-14 shrink-0 text-right">
                                {(Math.round(note.channel) & 15) + 1}
                            </span>
                        </button>
                    ))}
                    <div className="mt-2 px-1 text-qt-micro text-qt-text-muted">
                        {t("midi_event_list_hint")}
                    </div>
                </div>
            )}
        </AppDialog>
    );
}
