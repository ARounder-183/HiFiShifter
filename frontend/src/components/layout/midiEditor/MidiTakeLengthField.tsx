/**
 * 工具条上的**内容长度**字段（take 的内容总长 / 循环周期）。
 *
 * # 为什么它是一个**可直接编辑的数值字段**
 *
 * "这条 MIDI 到底多长"是一个每十分钟就要改一次的数：循环周期、导出长度、
 * 与音频片段对齐的基准都读它。它此前是"只读读数 + 一个模态对话框"—— 同一个数
 * 抄了两遍，而对话框没有提供任何新信息。DAW 的做法是**就地可编辑**：点进去输入、
 * 方向键步进、拖动改值。
 *
 * # 唯一写路径
 *
 * 这里不拼补丁：写入走 `toolbar.commitTakeLength`，与标尺手柄、右键菜单、⋯ 子菜单
 * 共用同一条路径（见 `midiCommandActions.commitTakeLength`）。
 *
 * # 为什么不是下拉
 *
 * 内容长度是一个连续量（秒），不是枚举。下拉会把"我想设成 7.25 秒"变成一次
 * 不可完成的任务。
 */
import { Flex } from "@radix-ui/themes";

import { AppNumberField } from "../../../ui";
import { MIDI_TAKE_LENGTH } from "../../../features/midiEditor/takeLength";
import type { MidiToolbarModel } from "./midiModelFacades";

export function MidiTakeLengthField({
    toolbar,
    writable,
}: {
    /** 工具条窗口（内容长度读数 + 唯一写路径）。 */
    toolbar: MidiToolbarModel;
    /**
     * 现在能不能写。
     *
     * 草稿**可以**写（它改的是本地草稿长度，物化时成为新片段的长度）；只有
     * "宿主不允许写"或"这条 take 在当前宿主里只读"时才禁用。
     */
    writable: boolean;
}) {
    const { t, commitTakeLength, takeLengthSec } = toolbar;
    return (
        <Flex
            align="center"
            gap="1"
            style={{ flex: "0 0 auto" }}
            data-toolbar-control="midiTakeLength"
        >
            {/* 名词与值**并排**：字段必须能直接读出"这是什么"（S-12）。 */}
            <span className="hs-type-muted">{t("midi_take_length")}:</span>
            <AppNumberField
                value={takeLengthSec}
                unit="seconds"
                min={MIDI_TAKE_LENGTH.min}
                max={MIDI_TAKE_LENGTH.max}
                width={88}
                /*
                 * 工具条是 32px 行、控件 24px：不显式给 compact 时字段按默认
                 * 密度渲染成 32px —— 行里唯一的"高个子"，上下都会顶到分隔线。
                 */
                density="compact"
                suffix={t("midi_take_length_unit_suffix")}
                ariaLabel={t("midi_take_length")}
                disabled={!writable}
                onCommit={(next) => {
                    if (!writable) return;
                    void commitTakeLength(next);
                }}
            />
        </Flex>
    );
}
