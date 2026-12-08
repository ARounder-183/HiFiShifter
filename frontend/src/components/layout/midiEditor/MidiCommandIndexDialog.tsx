/**
 * MIDI 编辑器的**命令索引**（取代原来的「快捷键参考」）。
 *
 * # 为什么它必须从"快捷键参考"变成"命令索引"
 *
 * 上一版只列**已绑定键位**的命令，那是当时的正确取舍：菜单栏还在，用户可以从菜单
 * 里发现命令，这张表只回答"能按什么"。菜单栏删除之后，这张表成了**唯一**的索引 ——
 * 而它列不全：方向键微移、八度跳转这些只有键位的命令出现了，网格跳转、
 * 工具条溢出菜单里的那十二项却没有。用户读到的是"这个编辑器只有三十来条命令"。
 *
 * 现在列出**全部** `MIDI_EDIT_COMMANDS`：没有键位的显示破折号，没有菜单入口的
 * 显示「仅键位」。这样"能做什么"与"怎么触发"在同一个地方回答。
 *
 * # 三列
 *
 * | 列 | 来源 |
 * |---|---|
 * | 命令 | `labelKey` 走词典 |
 * | 键位 | 当前生效的绑定（`MidiMenuShortcuts`）；没有则破折号 |
 * | 位置 | **由注册表推导**（`surfaces` + `excludedReason`） |
 *
 * 「位置」这一列必须推导而不是手写：手写的那一份会在下一次"把某条命令从菜单里
 * 拿掉"时静默变成谎言，而这条表存在的全部理由就是"它说的是真的"。
 *
 * # 为什么按分组分节
 *
 * 九十多条命令排成一张平表没人读得下去。分节用的是注册表自己的 `group`
 * （菜单排版用的同一套），因此"索引里的分类"与"菜单里的分类"不会各说一套。
 *
 * # 为什么只读
 *
 * 改绑定要处理冲突检测、作用域优先级、导入导出、平台差异（⌘ / Ctrl）—— 那是
 * 快捷键设置页的整块职责。在这里再实现一遍等于给同一份数据开第二个写入口，而
 * 两个写入口必然在某次校验里分叉。底部一句指路。
 */
import React from "react";

import { AppDialog } from "../../../ui/Dialog";
import {
    MIDI_COMMAND_INDEX_NO_KEYS,
    midiCommandIndexSections,
    type Translate,
} from "./midiCommandIndexModel";
import type { MidiMenuShortcuts } from "./midiMenuModel";

/**
 * 【为什么不像兄弟对话框那样 `extends MidiText`】本表全是**纯标签**，一条带
 * 占位符的文案都没有，因此不需要 `tVars`。多声明一个用不到的属性只会让下一个
 * 读它的人以为"这里有模板文案"。
 */
export interface MidiCommandIndexDialogProps {
    /** 当前生效的绑定（`command → "Ctrl+Q"`），来自键位表。 */
    readonly labels: MidiMenuShortcuts;
    readonly onClose: () => void;
    readonly t: Translate;
}

export function MidiCommandIndexDialog({ labels, onClose, t }: MidiCommandIndexDialogProps) {
    const sections = React.useMemo(() => midiCommandIndexSections(labels, t), [labels, t]);
    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_command_index")}
            size="md"
            actions={[{ id: "close", label: t("close"), onClick: onClose }]}
        >
            {/*
             * 【不要自己滚】`AppDialog` 的 body 已经是 `hs-scroll-gutter
             * overflow-y-auto`（见 Dialog.tsx 的 bodyLayout 契约）。在这里再开一个
             * `max-h-[60vh] overflow-y-auto` 会叠出第二层滚动条 —— 而两层滚动条
             * 是"滚不动 / 滚错了"最常见的原因（designSystemGates 专门钉这条）。
             */}
            <div className="flex flex-col gap-3 text-qt-xs" data-hs-midi-command-index>
                {sections.map((section) => (
                    <section
                        key={section.group}
                        className="flex flex-col gap-1"
                        data-hs-midi-command-index-group={section.group}
                        aria-label={section.label}
                    >
                        <div className="text-qt-micro font-medium uppercase tracking-wide text-qt-text-muted">
                            {section.label}
                        </div>
                        {section.rows.map((row) => (
                            <div
                                key={row.command}
                                className="flex items-baseline justify-between gap-3"
                                data-hs-midi-command={row.command}
                                data-hs-midi-command-where={row.where}
                            >
                                <span className="truncate">{row.label}</span>
                                <span className="flex shrink-0 items-baseline gap-3">
                                    <span className="font-mono text-qt-text-muted tabular-nums">
                                        {row.keys ?? MIDI_COMMAND_INDEX_NO_KEYS}
                                    </span>
                                    <span className="w-16 text-right text-qt-micro text-qt-text-muted">
                                        {row.whereLabel}
                                    </span>
                                </span>
                            </div>
                        ))}
                    </section>
                ))}
                <div className="mt-1 text-qt-micro text-qt-text-muted">
                    {t("midi_command_index_hint")}
                </div>
            </div>
        </AppDialog>
    );
}
