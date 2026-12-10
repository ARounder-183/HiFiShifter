/**
 * 工具条上的**循环开关**（I307）。
 *
 * # 为什么编辑器里要有它
 *
 * 循环此前只能在时间轴的片段右键菜单里改 —— 而用户调循环的时机永远是"我正在
 * 这个面板里听它"。回时间轴改一次，再回来，播放头已经不在原处了。
 *
 * # 为什么它不持有状态
 *
 * 它读的是**片段自己的** `clip.loopEnabled`，写的是同一条命令（`toggleLoop` →
 * `toggleClipLoop`，时间轴那段窗口归一也在里面）。编辑器里存第二份就会在时间轴
 * 改过之后说谎 —— 那正是 I307 要消灭的形状。
 *
 * # 为什么"没意义时"是禁用而不是隐藏
 *
 * 片段不比内容长时循环不会有第二次。隐藏会让用户以为"这个编辑器不能循环"；
 * 禁用 + tooltip 说的是同一件事，而且告诉他为什么。
 */
import { LoopIcon } from "@radix-ui/react-icons";

import { AppIconButton } from "../../../ui";
import type { MessageKey } from "../../../i18n/messages";
import { ToolbarSlot } from "../shared/ToolbarSlot";
import { MIDI_TOOLBAR_TIERS } from "./midiToolbarSlots";

export function MidiLoopButton({
    tier,
    loopEnabled,
    loopAvailable,
    onToggle,
    t,
}: {
    /** 当前让位档位（与工具条同一台 gauge）。 */
    readonly tier: number;
    readonly loopEnabled: boolean;
    /** 片段比内容长才可能有第二次。 */
    readonly loopAvailable: boolean;
    readonly onToggle: () => void;
    readonly t: (key: MessageKey) => string;
}) {
    return (
        <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.loop} tier={tier}>
            <AppIconButton
                className="shrink-0"
                icon={<LoopIcon />}
                tooltip={loopAvailable ? t("midi_loop") : t("midi_loop_unavailable")}
                active={loopEnabled}
                /*
                 * 【accent】工具条上另外两个开关（吸附 / 音高来源）激活时都是
                 * accent 蓝；只有循环此前是"实心灰"—— 同一个"开着"的状态在
                 * 一排按钮里长得不一样，用户会以为它只是被按下过。
                 */
                emphasis="accent"
                disabled={!loopAvailable}
                tabIndex={-1}
                data-toolbar-control="midiLoop"
                data-hs-midi-loop={loopEnabled ? "on" : "off"}
                aria-pressed={loopEnabled}
                onClick={onToggle}
            />
        </ToolbarSlot>
    );
}
