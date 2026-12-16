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
 * # 为什么它**永远可用**
 *
 * 循环是**片段容器**的状态，不是"有没有第二次"的推断。片段比内容短、正好等长、
 * 甚至内容为空时，这个开关都表达同一件事："这一段要不要绕回去重来"。用户画一个
 * 音符、把内容填满、再打开循环，是完全正常的顺序 —— 而"片段不比内容长"这个
 * 条件会在那一步之前把开关锁死，用户读到的是"这个编辑器不能循环"。
 *
 * 【为什么不再有"为什么不能用"的 tooltip】能力不可用 ⇒ 整项消失；情境不可用 ⇒
 * 只灰。循环两种都不是：它一直是可用的。旧实现给了一枚禁用按钮加一句
 * "片段不比内容长：循环不会有第二次" —— 既把用户的判断替他做了，又违反了"菜单
 * 不承载为什么不能"这条风格纪律。
 */
import { LoopIcon } from "@radix-ui/react-icons";

import { AppIconButton } from "../../../ui";
import type { MessageKey } from "../../../i18n/messages";
import { ToolbarSlot } from "../shared/ToolbarSlot";
import { MIDI_TOOLBAR_TIERS } from "./midiToolbarSlots";

export function MidiLoopButton({
    tier,
    loopEnabled,
    onToggle,
    t,
}: {
    /** 当前让位档位（与工具条同一台 gauge）。 */
    readonly tier: number;
    readonly loopEnabled: boolean;
    readonly onToggle: () => void;
    readonly t: (key: MessageKey) => string;
}) {
    return (
        <ToolbarSlot hideAt={MIDI_TOOLBAR_TIERS.loop} tier={tier}>
            <AppIconButton
                className="shrink-0"
                icon={<LoopIcon />}
                tooltip={t("midi_loop")}
                active={loopEnabled}
                /*
                 * 【accent】工具条上别的开关（吸附 / 行栈 / 监听）激活时都是
                 * accent 蓝；只有循环此前是"实心灰"—— 同一个"开着"的状态在
                 * 一排按钮里长得不一样，用户会以为它只是被按下过。
                 */
                emphasis="accent"
                tabIndex={-1}
                data-toolbar-control="midiLoop"
                data-hs-midi-loop={loopEnabled ? "on" : "off"}
                aria-pressed={loopEnabled}
                onClick={onToggle}
            />
        </ToolbarSlot>
    );
}
