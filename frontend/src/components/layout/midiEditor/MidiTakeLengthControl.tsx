/**
 * 工具条上的**内容长度**字段（take 的内容总长 / 循环周期）：名词 + 读数按钮。
 *
 * # 为什么它必须是一个字段，而不是藏在信息对话框里
 *
 * "这条 MIDI 到底多长"是一个每十分钟就要改一次的数：Loop 周期、导出长度、
 * 与音频片段对齐的基准都读它。它此前只以**只读**形式出现在信息对话框里 ——
 * 用户能看见、不能改，于是"我的片段明明 20 秒，为什么第 4 秒之后就没声了"
 * 永远解释不通（答案：内容长度还是 4 秒）。
 *
 * # 为什么是文本按钮而不是下拉
 *
 * 内容长度是一个连续量（秒），不是枚举。下拉会把"我想设成 7.25 秒"变成一次
 * 不可完成的任务；文本按钮 + 小编辑器才是 DAW 的做法。
 *
 * # 为什么编辑器不在这里
 *
 * 它曾经内联在这里（一个 `AppDialog` + 一份本地草稿）。那是"绕开唯一挂载点"的
 * 典型：面板里因此有了**第二个**能开对话框的地方，而那个对话框不登记
 * `midiLayerStack` —— Esc 关不掉它、却会清空选区。现在它只是
 * `MidiDialogHost` 的 `takeLength` 一支，字段只剩"显示 + 打开"。
 *
 * # 唯一写路径
 *
 * 这里不拼补丁：写入在对话框里，走 `toolbar.commitTakeLength`，与标尺手柄、
 * 溢出菜单、右键菜单共用同一条路径（见 `midiCommandActions.commitTakeLength`）。
 *
 * # 读数为什么带单位
 *
 * 一个裸数字（`0.050`）不是"简洁"，是没写单位 —— 用户分不清它是秒、小节还是毫秒。
 * 单位后缀走 `takeLengthField`（只有"秒"这种本身没有形状的读数才补）。
 */
import { Flex } from "@radix-ui/themes";

import { PanelToolbarTextButton } from "../shared/PanelToolbar";
import type { MidiToolbarModel } from "./midiModelFacades";

export function MidiTakeLengthControl({
    toolbar,
    contentEndSec,
    writable,
}: {
    /** 工具条窗口（内容长度读数 + 打开编辑器）。 */
    toolbar: MidiToolbarModel;
    /** 内容末端（源域秒）：编辑器里「贴合内容」的目标值。 */
    contentEndSec: number;
    /**
     * 现在能不能写。
     *
     * 草稿**可以**写（它改的是本地草稿长度，物化时成为新片段的长度）；只有
     * "宿主不允许写"或"这条 take 在当前宿主里只读"时才禁用。
     */
    writable: boolean;
}) {
    const { t, readoutTakeLength, takeLengthSec, openTakeLengthDialog } = toolbar;
    return (
        <Flex
            align="center"
            gap="1"
            style={{ flex: "0 0 auto" }}
            data-toolbar-control="midiTakeLength"
        >
            {/* 名词与值**并排**：选择器 / 字段必须能直接读出"这是什么"（S-12）。 */}
            <span className="hs-type-muted">{t("midi_take_length")}:</span>
            <PanelToolbarTextButton
                label={readoutTakeLength(takeLengthSec)}
                tooltip={
                    writable ? t("midi_take_length_editor_title") : t("midi_fail_take_readonly")
                }
                onClick={() => {
                    if (!writable) return;
                    openTakeLengthDialog(takeLengthSec, contentEndSec);
                }}
                className={writable ? undefined : "pointer-events-none opacity-40"}
            />
        </Flex>
    );
}
