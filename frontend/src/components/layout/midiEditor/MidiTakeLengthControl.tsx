/**
 * 工具条上的**内容长度**字段（take 的内容总长 / 循环周期）。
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
 * # 唯一写路径
 *
 * 这里不拼补丁：所有写入都调用 `toolbar.commitTakeLength`，与标尺手柄、溢出菜单、
 * 右键菜单共用同一条路径（见 `midiCommandActions.commitTakeLength`）。
 *
 * # 读数为什么带单位
 *
 * 一个裸数字（`0.050`）不是"简洁"，是没写单位 —— 用户分不清它是秒、小节还是毫秒。
 * 单位后缀走 `takeLengthField`（只有"秒"这种本身没有形状的读数才补）。
 */
import React from "react";
import { Flex } from "@radix-ui/themes";

import { AppDialog, AppNumberField } from "../../../ui";
import { PanelToolbarTextButton } from "../shared/PanelToolbar";
import { MIDI_TAKE_LENGTH } from "../../../features/midiEditor/takeLength";
import type { MidiToolbarModel } from "./midiModelFacades";

export function MidiTakeLengthControl({
    toolbar,
    contentEndSec,
    writable,
    open: controlledOpen,
    onOpenChange,
}: {
    /** 工具条窗口（内容长度读数 + 唯一写入口）。 */
    toolbar: MidiToolbarModel;
    /** 内容末端（源域秒）：小编辑器里「贴合内容」的目标值。 */
    contentEndSec: number;
    /**
     * 受控打开（缺省 = 自己管）。
     *
     * 【为什么需要】窄面板里字段本身让位了，「⋯」的「内容长度 ▸ 编辑…」必须能
     * 打开**同一个**编辑器 —— 而不是再造一个。菜单在工具条那一层，编辑器在这里，
     * 所以把"开着没有"提到工具条上。
     */
    open?: boolean;
    onOpenChange?: (next: boolean) => void;
    /**
     * 现在能不能写。
     *
     * 草稿**可以**写（它改的是本地草稿长度，物化时成为新片段的长度）；只有
     * "宿主不允许写"或"这条 take 在当前宿主里只读"时才禁用。
     */
    writable: boolean;
}) {
    const { t, tVars, primaryTimeUnit, readoutTakeLength, takeLengthSec, commitTakeLength } =
        toolbar;
    const [localOpen, setLocalOpen] = React.useState(false);
    const open = controlledOpen ?? localOpen;
    const setOpen = onOpenChange ?? setLocalOpen;
    const [draft, setDraft] = React.useState(takeLengthSec);

    /*
     * 每次打开都从**当前值**开始：编辑器里预填的必须是屏幕上那个数，而不是上一次
     * 打开时留下的草稿。受控路径（菜单）也要走这里 —— 它没有自己的预填逻辑。
     */
    React.useEffect(() => {
        if (open) setDraft(takeLengthSec);
    }, [open, takeLengthSec]);

    const openEditor = React.useCallback(() => {
        if (!writable) return;
        setOpen(true);
    }, [setOpen, writable]);

    const apply = React.useCallback(() => {
        // 字段是一个**文本**读数，晚一帧更新不会"跳"（见 takeLengthDisplay 的说明），
        // 因此它不需要第三层显示值，只要不落下这条拒绝。
        void commitTakeLength(draft);
        setOpen(false);
    }, [commitTakeLength, draft, setOpen]);

    const toContent = React.useCallback(() => {
        void commitTakeLength(contentEndSec);
        setOpen(false);
    }, [commitTakeLength, contentEndSec, setOpen]);

    const atContent = Math.abs(takeLengthSec - contentEndSec) <= 1e-6;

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
                onClick={openEditor}
                className={writable ? undefined : "pointer-events-none opacity-40"}
            />
            <AppDialog
                open={open}
                onOpenChange={setOpen}
                title={t("midi_take_length_editor_title")}
                size="sm"
                actions={[
                    {
                        id: "toContent",
                        label: t("midi_take_length_to_content"),
                        align: "start",
                        disabled: contentEndSec <= 0 || atContent,
                        onClick: toContent,
                    },
                    { id: "cancel", label: t("cancel"), onClick: () => setOpen(false) },
                    { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
                ]}
            >
                <Flex direction="column" gap="2">
                    <Flex align="center" gap="2">
                        <AppNumberField
                            value={draft}
                            unit="seconds"
                            min={MIDI_TAKE_LENGTH.min}
                            max={MIDI_TAKE_LENGTH.max}
                            width={112}
                            suffix={t("midi_take_length_unit_suffix")}
                            ariaLabel={t("midi_take_length")}
                            onCommit={setDraft}
                            onChange={setDraft}
                        />
                        {/*
                         * 主单位读数：**只在主单位不是秒时**出现。
                         *
                         * 工程切到小节之后，"8.000 秒"到底是第几小节？这一行回答它。
                         * 主单位就是秒时它只会把同一个数字再写一遍 —— 那就是本轮
                         * 要删掉的"一个数两种写法"。
                         */}
                        {primaryTimeUnit === "seconds" ? null : (
                            <span className="text-qt-xs text-qt-text-muted">
                                {readoutTakeLength(draft)}
                            </span>
                        )}
                    </Flex>
                    {/* 事实，不是解释：判断"要不要贴合"的依据。 */}
                    <span className="text-qt-xs text-qt-text-muted">
                        {tVars("midi_take_length_content_hint", {
                            value: readoutTakeLength(contentEndSec),
                        })}
                    </span>
                </Flex>
            </AppDialog>
        </Flex>
    );
}
