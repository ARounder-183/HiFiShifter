/**
 * MIDI 编辑器的**快捷键参考**（F-09）。
 *
 * # 为什么需要一张表
 *
 * 这个编辑器有 20+ 条命令，而它们的绑定散在"设置 › 快捷键"的几百行里 —— 那一页是
 * **改**绑定的地方，不是**查**"这个编辑器能按什么"的地方。用户想问的是"画完一枚
 * 音符，想把它挪半格，按什么"，而这个问题只有一个地方能一眼回答。
 *
 * # 为什么是只读的
 *
 * 改绑定要处理冲突检测、作用域优先级、导入导出、平台差异（⌘ / Ctrl）—— 那是
 * 快捷键设置页的整块职责。在这里再实现一遍等于给同一份数据开第二个写入口，而
 * 两个写入口必然在某次校验里分叉。表里只显示**当前生效**的绑定，底部一句指路。
 *
 * # 为什么排序按标签而不是命令名
 *
 * 命令名是给代码看的（`nudgeLeft`），标签是给用户看的（"向左微移"）。按标签排序
 * 才是"按用户看到的顺序"排；按命令名排会让中文界面里的顺序看起来是随机的。
 *
 * # 为什么没有绑定的命令不出现
 *
 * 一张"参考表"列出 `（无）` 只说明"这里曾经有一条命令"。用户要查的是"能按什么"，
 * 因此只列真的能按的那些；底部那句指路已经告诉他去哪里补绑定。
 */
import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import { MIDI_EDIT_COMMANDS, midiCommandLabelKey } from "./midiCommandSpecs";
import type { MidiMenuShortcuts } from "./midiMenuModel";
import type { MidiText } from "./midiTransformScope";

export interface MidiShortcutDialogProps extends MidiText {
    /** 当前生效的绑定（`command → "Ctrl+Q"`），来自键位表。 */
    readonly labels: MidiMenuShortcuts;
    readonly onClose: () => void;
}

export function MidiShortcutDialog({ labels, onClose, t }: MidiShortcutDialogProps) {
    const rows = React.useMemo(() => {
        const out: Array<{ command: string; label: string; keys: string }> = [];
        for (const command of MIDI_EDIT_COMMANDS) {
            const keys = labels[command];
            if (!keys) continue;
            out.push({ command, label: t(midiCommandLabelKey(command)), keys });
        }
        // 按用户看到的文字排序（见模块头注）。
        out.sort((a, b) => a.label.localeCompare(b.label));
        return out;
    }, [labels, t]);

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_shortcuts")}
            size="md"
            actions={[{ id: "close", label: t("close"), onClick: onClose }]}
        >
            {rows.length === 0 ? (
                <div className="text-qt-xs text-qt-text-muted">{t("midi_shortcuts_empty")}</div>
            ) : (
                /*
                 * 【不要自己滚】`AppDialog` 的 body 已经是 `hs-scroll-gutter
                 * overflow-y-auto`（见 Dialog.tsx 的 bodyLayout 契约）。在这里再开一个
                 * `max-h-[60vh] overflow-y-auto` 会叠出第二层滚动条 —— 而两层滚动条
                 * 是"滚不动 / 滚错了"最常见的原因（designSystemGates 专门钉这条）。
                 */
                <div className="flex flex-col gap-1 text-qt-xs" data-hs-midi-shortcuts>
                    {rows.map((row) => (
                        <div
                            key={row.command}
                            className="flex items-baseline justify-between gap-3"
                            data-hs-midi-shortcut={row.command}
                        >
                            <span className="truncate">{row.label}</span>
                            <span className="shrink-0 font-mono text-qt-text-muted tabular-nums">
                                {row.keys}
                            </span>
                        </div>
                    ))}
                    <div className="mt-2 text-qt-micro text-qt-text-muted">
                        {t("midi_shortcuts_hint")}
                    </div>
                </div>
            )}
        </AppDialog>
    );
}
