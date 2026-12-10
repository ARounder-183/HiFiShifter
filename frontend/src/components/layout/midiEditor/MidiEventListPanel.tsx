/**
 * **事件列表**：一枚音符只要足够短、足够轻，卷帘上就点不到。
 *
 * # 为什么需要第二张表
 *
 * 卷帘是**空间**界面：3 ms 的音符在 100 px/s 下只有 0.3 像素，力度 1 的音符
 * 与力度 100 的音符是同一块颜色。这些音符**存在**、会被导出、会响 —— 但它们在
 * 卷帘上不可命中。事件列表是它们的唯一精确入口。
 *
 * # 为什么它住在右轨里（不是对话框）
 *
 * 它回答的是「我找不到某一枚」。在模态对话框里，用户找到它、选中、关闭、再回头
 * 看画布 —— 而"看画布"正是他判断"找到的是不是那一枚"的唯一办法（I304）。
 * 住在右轨里，点一行就能同时在卷帘上看到它。
 *
 * # 为什么只读 + 选中
 *
 * 能改的列意味着五个字段 × 三种校验 × 一个撤销语义（表格里的批量编辑）。
 * 而这里要解决的只有一件事：**找到它**。选中之后，检查器的「音符」页与卷帘
 * 都能接着改。
 *
 * # 为什么要窗口化
 *
 * 一条 10 分钟的鼓轨有一万枚音符。全量渲染 = 一万个按钮，而右轨只看得见十来行。
 * 窗口化算术在 `midiEventListModel`（纯函数，可单测）。
 */
import React from "react";

import type { MessageKey } from "../../../i18n/messages";
import { noteName, type MidiNote } from "../../../features/midiEditor/types";
import { MIDI_EVENT_ROW_PX, midiEventListWindow, midiEventRows } from "./midiEventListModel";

export interface MidiEventListPanelProps {
    readonly notes: readonly MidiNote[];
    /** 点一行：选中那一枚（并把视口滚到它 —— 这是"带我去那儿"）。 */
    readonly onSelect: (index: number) => void;
    /** 秒 → 可读位置（与标尺、读数同一套格式化器）。 */
    readonly formatPosition: (sec: number) => string;
    readonly formatDuration: (sec: number) => string;
    readonly t: (key: MessageKey) => string;
}

export function MidiEventListPanel({
    notes,
    onSelect,
    formatPosition,
    formatDuration,
    t,
}: MidiEventListPanelProps) {
    const rows = React.useMemo(() => midiEventRows(notes), [notes]);
    const scrollerRef = React.useRef<HTMLDivElement | null>(null);
    /*
     * 视口高度与滚动位置都住在 state 里，但它们只在**滚动 / 尺寸变化**时写一次 ——
     * 不是每帧。窗口化只依赖这两个数，因此滚一下重算一次就够。
     */
    const [viewport, setViewport] = React.useState({ top: 0, height: 0 });

    React.useEffect(() => {
        const element = scrollerRef.current;
        if (!element) return;
        const sync = () => setViewport({ top: element.scrollTop, height: element.clientHeight });
        sync();
        element.addEventListener("scroll", sync, { passive: true });
        /*
         * `ResizeObserver` 在 jsdom 里不存在 —— 缺了它只是"窗口不随尺寸重算"，
         * 而不是崩溃，因此这里按可选处理（与项目里其它量尺寸的地方同一条）。
         */
        const observer =
            typeof ResizeObserver === "undefined" ? null : new ResizeObserver(() => sync());
        observer?.observe(element);
        return () => {
            element.removeEventListener("scroll", sync);
            observer?.disconnect();
        };
    }, []);

    const window = midiEventListWindow({
        rowCount: rows.length,
        scrollTopPx: viewport.top,
        viewportHeightPx: viewport.height,
    });
    const visible = rows.slice(window.start, window.end);

    return (
        <section data-hs-midi-event-list className="flex min-h-0 flex-1 flex-col">
            {/* 表头：五列的宽度与下面每一行**逐列对齐**（同一组宽度类）。 */}
            <div className="flex shrink-0 items-center gap-1 border-y border-qt-border bg-qt-window px-2 py-1 hs-type-caption text-qt-text-muted">
                <span className="min-w-0 flex-1 truncate">{t("midi_inspector_start")}</span>
                <span className="w-12 shrink-0 text-right">{t("midi_readout_length")}</span>
                <span className="w-8 shrink-0">{t("midi_inspector_note")}</span>
                <span className="w-7 shrink-0 text-right">{t("midi_inspector_velocity")}</span>
                <span className="w-6 shrink-0 text-right">{t("midi_inspector_channel")}</span>
            </div>
            <div
                ref={scrollerRef}
                className="hs-scroll-gutter-flush min-h-0 flex-1 overflow-y-auto"
                data-hs-midi-event-scroller
            >
                {rows.length === 0 ? (
                    <div className="px-2 py-2 hs-type-caption text-qt-text-muted">
                        {t("midi_event_list_empty")}
                    </div>
                ) : (
                    <>
                        <div aria-hidden style={{ height: window.padTopPx }} />
                        {visible.map(({ note, index }) => (
                            <button
                                key={index}
                                type="button"
                                data-hs-midi-event-row={index}
                                className="flex w-full items-center gap-1 px-2 text-left hs-type-caption tabular-nums hover:bg-qt-hover"
                                style={{ height: MIDI_EVENT_ROW_PX }}
                                onClick={() => onSelect(index)}
                            >
                                <span className="min-w-0 flex-1 truncate">
                                    {formatPosition(note.startSec)}
                                </span>
                                <span className="w-12 shrink-0 text-right">
                                    {formatDuration(note.endSec - note.startSec)}
                                </span>
                                <span className="w-8 shrink-0">{noteName(note.note)}</span>
                                <span className="w-7 shrink-0 text-right">{note.velocity}</span>
                                <span className="w-6 shrink-0 text-right">
                                    {(Math.round(note.channel) & 15) + 1}
                                </span>
                            </button>
                        ))}
                        <div aria-hidden style={{ height: window.padBottomPx }} />
                    </>
                )}
            </div>
            <div className="shrink-0 px-2 py-1 hs-type-caption text-qt-text-muted">
                {t("midi_event_list_hint")}
            </div>
        </section>
    );
}
