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
import type { MessageKey } from "../../../i18n/messages";
import {
    MIDI_EDIT_COMMANDS,
    midiCommandLabelKey,
    midiCommandSpec,
    type MidiCommandGroup,
    type MidiCommandSpec,
} from "./midiCommandSpecs";
import type { MidiMenuShortcuts } from "./midiMenuModel";

/** 没有绑定键位时的占位符（与表里的其它行同宽，视觉上不跳）。 */
export const MIDI_COMMAND_INDEX_NO_KEYS = "—";

/** 这条命令**在哪里**能找到。 */
export type MidiCommandIndexWhere = "menu" | "toolbar" | "both" | "keys";

/**
 * 分节顺序（用户的工作顺序：先编辑 → 再变换 → 再看 → 最后是入口位置）。
 *
 * 【为什么不直接遍历注册表的键】对象键序是"代码里写的顺序"，它随重构漂移；
 * 而索引的阅读顺序是一次**设计决定**，应当被写下来。
 */
export const MIDI_COMMAND_INDEX_GROUPS: readonly MidiCommandGroup[] = [
    "edit",
    "structure",
    "transform",
    "value",
    "property",
    "select",
    "view",
    "clip",
    "file",
    "pitchSource",
    "lane",
    "toolbar",
];

/**
 * 分组 → 词典键。
 *
 * 手写而不是把驼峰转下划线：`pitchSource` → `pitch_source` 这条规则一旦自动
 * 生成，改一个组名就会静默换掉一个词典键（而缺键的表现是界面上出现裸键名）。
 */
/** 词典查询（与 `MidiText` 的 `t` 同一个签名；本表不需要 `tVars`）。 */
type Translate = (key: MessageKey) => string;

const GROUP_LABEL_KEYS: Record<MidiCommandGroup, MessageKey> = {
    edit: "midi_command_group_edit",
    structure: "midi_command_group_structure",
    transform: "midi_command_group_transform",
    value: "midi_command_group_value",
    property: "midi_command_group_property",
    select: "midi_command_group_select",
    view: "midi_command_group_view",
    clip: "midi_command_group_clip",
    file: "midi_command_group_file",
    pitchSource: "midi_command_group_pitch_source",
    lane: "midi_command_group_lane",
    toolbar: "midi_command_group_toolbar",
};

/**
 * 一条命令出现在哪儿。
 *
 * `toolbarOverflow` 是工具条「⋯」里的那一项，其余都是右键菜单 —— 因此"有菜单
 * 表面"= 至少一个非 `toolbarOverflow` 的 surface。两者都没有 ⇒ 只能靠键位。
 */
export function midiCommandIndexWhere(spec: MidiCommandSpec): MidiCommandIndexWhere {
    let menu = false;
    let toolbar = false;
    for (const surface of spec.surfaces) {
        if (surface === "toolbarOverflow") toolbar = true;
        else menu = true;
    }
    if (menu && toolbar) return "both";
    if (toolbar) return "toolbar";
    if (menu) return "menu";
    return "keys";
}

const WHERE_LABEL_KEYS: Record<MidiCommandIndexWhere, MessageKey> = {
    menu: "midi_command_where_menu",
    toolbar: "midi_command_where_toolbar",
    both: "midi_command_where_both",
    keys: "midi_command_where_keys",
};

export interface MidiCommandIndexRow {
    readonly command: string;
    readonly label: string;
    /** 当前生效的键位；`null` = 没有绑定。 */
    readonly keys: string | null;
    readonly where: MidiCommandIndexWhere;
    /** 「位置」列的文案。 */
    readonly whereLabel: string;
}

export interface MidiCommandIndexSection {
    readonly group: MidiCommandGroup;
    readonly label: string;
    readonly rows: readonly MidiCommandIndexRow[];
}

/**
 * 索引的全部行，按 {@link MIDI_COMMAND_INDEX_GROUPS} 分节。
 *
 * 【为什么是纯函数】"列不全"是这张表上一版的真实缺陷（`eventList` 出现了、
 * 十二条工具条命令没有）。把它做成纯函数之后，测试可以直接断言"行数 = 命令数"，
 * 而不是靠人去数 DOM。
 *
 * @param labels 当前生效的绑定（`command → "Ctrl+Q"`）。
 */
export function midiCommandIndexSections(
    labels: MidiMenuShortcuts,
    t: Translate,
): readonly MidiCommandIndexSection[] {
    const byGroup = new Map<MidiCommandGroup, MidiCommandIndexRow[]>();
    for (const command of MIDI_EDIT_COMMANDS) {
        const spec = midiCommandSpec(command);
        const where = midiCommandIndexWhere(spec);
        const rows = byGroup.get(spec.group) ?? [];
        rows.push({
            command,
            label: t(midiCommandLabelKey(command)),
            keys: labels[command] || null,
            where,
            whereLabel: t(WHERE_LABEL_KEYS[where]),
        });
        byGroup.set(spec.group, rows);
    }
    const sections: MidiCommandIndexSection[] = [];
    for (const group of MIDI_COMMAND_INDEX_GROUPS) {
        const rows = byGroup.get(group);
        if (!rows || rows.length === 0) continue;
        // 按用户看到的文字排序（命令名是给代码看的）。
        rows.sort((a, b) => a.label.localeCompare(b.label));
        sections.push({ group, label: t(GROUP_LABEL_KEYS[group]), rows });
    }
    return sections;
}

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
