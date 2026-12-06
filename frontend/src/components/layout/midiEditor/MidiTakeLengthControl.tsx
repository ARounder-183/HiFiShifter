/**
 * 工具条上的**原长**字段（take 的内容长度 / 循环周期）。
 *
 * # 为什么它必须是一个字段，而不是藏在信息对话框里
 *
 * "这条 MIDI 到底多长"是一个每十分钟就要改一次的数：Loop 周期、导出长度、
 * 与音频片段对齐的基准都读它。它此前只以**只读**形式出现在信息对话框里 ——
 * 用户能看见、不能改，于是"我的片段明明 20 秒，为什么第 4 秒之后就没声了"
 * 永远解释不通（答案：原长还是 4 秒）。
 *
 * # 为什么是文本按钮而不是下拉
 *
 * 原长是一个连续量（秒），不是枚举。下拉会把"我想设成 7.25 秒"变成一次
 * 不可完成的任务；文本按钮 + 小编辑器才是 DAW 的做法。
 *
 * # 唯一写路径
 *
 * 这里不拼补丁：所有写入都调用 `toolbar.commitTakeLength`，与标尺手柄、
 * 信息对话框、菜单命令共用同一条路径（见 `midiCommandActions.commitTakeLength`）。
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
}: {
    /** 工具条窗口（原长读数 + 唯一写入口）。 */
    toolbar: MidiToolbarModel;
    /** 内容末端（源域秒）：小编辑器里「收口到内容」的目标值。 */
    contentEndSec: number;
    /**
     * 现在能不能写。
     *
     * 【为什么草稿态必须禁用】草稿还没有片段，`commitTakeLength` 拿不到快照，
     * 编辑会**静默无效** —— 用户拖了半天什么都没发生。宁可禁用并说明原因。
     */
    writable: boolean;
}) {
    const { t, tVars, takeLengthSec, commitTakeLength, readoutDuration, readoutPosition } = toolbar;
    const [open, setOpen] = React.useState(false);
    const [draft, setDraft] = React.useState(takeLengthSec);

    const openEditor = React.useCallback(() => {
        if (!writable) return;
        setDraft(takeLengthSec);
        setOpen(true);
    }, [takeLengthSec, writable]);

    const apply = React.useCallback(() => {
        commitTakeLength(draft);
        setOpen(false);
    }, [commitTakeLength, draft]);

    const toContent = React.useCallback(() => {
        commitTakeLength(contentEndSec);
        setOpen(false);
    }, [commitTakeLength, contentEndSec]);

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
                label={readoutDuration(takeLengthSec)}
                tooltip={writable ? t("midi_take_length_hint") : t("midi_take_length_needs_clip")}
                onClick={openEditor}
                className={writable ? undefined : "pointer-events-none opacity-40"}
            />
            <AppDialog
                open={open}
                onOpenChange={setOpen}
                title={t("midi_take_length_editor_title")}
                description={t("midi_take_length_hint")}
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
                        <span className="text-qt-xs text-qt-text-muted">
                            {t("midi_take_length")}
                        </span>
                        <AppNumberField
                            value={draft}
                            unit="seconds"
                            min={MIDI_TAKE_LENGTH.min}
                            max={MIDI_TAKE_LENGTH.max}
                            width={112}
                            ariaLabel={t("midi_take_length")}
                            onCommit={setDraft}
                            onChange={setDraft}
                        />
                        {/* 双读数：主单位（秒 / 小节…）与"位置式"读数，避免用户不知道单位。 */}
                        <span className="text-qt-xs text-qt-text-muted">
                            {tVars("midi_take_length_readout", {
                                duration: readoutDuration(draft),
                                position: readoutPosition(draft),
                            })}
                        </span>
                    </Flex>
                    <span className="text-qt-xs text-qt-text-muted">
                        {tVars("midi_take_length_content_hint", {
                            value: readoutDuration(contentEndSec),
                        })}
                    </span>
                </Flex>
            </AppDialog>
        </Flex>
    );
}
