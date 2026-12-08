/**
 * 工具条上的**音高来源按钮**（D-09 / S-03）。
 *
 * # 它解决什么
 *
 * 音高来源此前只有三个入口：菜单栏一段、右键菜单一个盒子、设置对话框。工具条上没有
 * 它 —— 而工具条上已经有行栈 / 试听 / 通道三个同级的"内容属性"按钮。于是"这条 take
 * 是不是参考"这件事在"每天用"的地方完全看不见，只有右键点开菜单才知道。
 *
 * # 为什么左键调的是注册表命令
 *
 * 左键 = `pitchSourceEnabled`，右键 = 同一个盒子的成员。**没有第二套命令**：
 * 工具条按钮只是这条命令的另一个入口（与磁铁按钮之于 `toggleMidiSnap` 一样）。
 * 这样"启用 / 取最高音 / 仅选中通道"的语义永远只有一份。
 *
 * # 为什么 tooltip 用 `midi_detail_pair`
 *
 * 它要说两件事：这是什么（音高来源）、现在是什么（关 / 取最高音 / 取最低音）。
 * 拼字符串会让分隔符跟着翻译塌掉，所以走模板键 —— 与读数槽、通道按钮同一条规矩。
 */
import React from "react";
import { ActivityLogIcon } from "@radix-ui/react-icons";

import { AppIconButton } from "../../../ui";
import { AppAnchoredMenu, type AppMenuItemSpec } from "../../../ui/Menu";
import type { MessageKey } from "../../../i18n/messages";

/** 按钮要报告的三种状态（与 `pitchSourceOptions.flatten` 一一对应）。 */
export type MidiPitchSourceMode = "off" | "highest" | "lowest";

export function MidiPitchSourceButton({
    mode,
    items,
    onToggle,
    t,
    tVars,
}: {
    /** 来源关着 ⇒ `"off"`；开着 ⇒ 它此刻的压平方式。 */
    readonly mode: MidiPitchSourceMode;
    /** 右键菜单：音高来源盒子本身（`midiSubmenuEntries` 生成，不是第二份清单）。 */
    readonly items: readonly AppMenuItemSpec[];
    readonly onToggle: () => void;
    readonly t: (key: MessageKey) => string;
    readonly tVars: (key: MessageKey, vars: Record<string, string | number>) => string;
}) {
    const anchorRef = React.useRef<HTMLButtonElement | null>(null);
    const menuRef = React.useRef<HTMLDivElement | null>(null);
    const [open, setOpen] = React.useState(false);

    const active = mode !== "off";
    const modeLabel =
        mode === "off"
            ? t("midi_pitch_source_off")
            : mode === "lowest"
              ? t("midi_pitch_source_lowest")
              : t("midi_pitch_source_highest");
    const tooltip = tVars("midi_detail_pair", { a: t("midi_pitch_source"), b: modeLabel });

    return (
        <>
            <AppIconButton
                ref={anchorRef}
                className="shrink-0"
                icon={<ActivityLogIcon />}
                tooltip={tooltip}
                active={active}
                emphasis="accent"
                // 右下角小三角 = "右键还有东西"（与吸附 / 通道 / 设置同一个记号）。
                menuCaret
                // 工具条上的按钮一律不进 Tab 序（Tab 从面板外直接进入卷帘与琴键）。
                tabIndex={-1}
                data-toolbar-control="midiPitchSource"
                data-hs-midi-pitch-source-mode={mode}
                aria-pressed={active}
                onClick={onToggle}
                onContextMenu={(event) => {
                    event.preventDefault();
                    setOpen(true);
                }}
            />
            <AppAnchoredMenu
                open={open}
                anchorRef={anchorRef}
                menuRef={menuRef}
                items={[...items]}
                onClose={() => setOpen(false)}
                ariaLabel={t("midi_pitch_source")}
            />
        </>
    );
}
