/**
 * 内容长度编辑器（`MidiDialogHost` 的一支）。
 *
 * # 为什么它必须是一个对话框，而不是工具条字段的私有弹层
 *
 * 它此前是 `MidiTakeLengthControl` 里内联渲染的一个 `AppDialog`。于是两件事同时
 * 不成立：① 它不登记 `midiLayerStack` —— 面板的 Esc 会先清空选区、再让对话框留在
 * 屏幕上（实测 `{sel:1,dialogs:1}` → `{sel:0,dialogs:1}`）；② "同一时刻至多一个
 * 对话框"从结构上不再成立，因为字段里的这一个与联合里的十一个互不知道。
 *
 * # 为什么草稿在载荷里，而"预填当前值"由调用方负责
 *
 * 其余十一个对话框的语义是"取消不丢参数"（用户调过的量化强度下次还在）。内容长度
 * 恰好相反：它每次打开都必须预填**屏幕上那个数**，否则用户按一次确定就会把上一次的
 * 值写回去。因此唯一入口是 `openTakeLengthDialog(sec, contentEndSec)`（走
 * `openWith`，不读记忆）。
 *
 * # 为什么正文只有两行
 *
 * 它曾经是一整句解释（说明这个数与循环周期的关系，以及它不改变片段在时间轴上的
 * 长度）。工具条与它的编辑器回答"现在能做什么"，不回答"这个概念的语义"。
 * 留下的第二行是**事实**：内容末端在哪 —— 那是判断"要不要收口"的依据。
 */
import { Flex } from "@radix-ui/themes";

import { AppDialog, AppNumberField } from "../../../ui";
import { MIDI_TAKE_LENGTH } from "../../../features/midiEditor/takeLength";
import type { MidiDialog } from "./midiDialogs";
import type { MidiText } from "./midiTransformScope";
import type { TimeUnit } from "../timeline/timeFormat";

export interface MidiTakeLengthDialogProps extends MidiText {
    readonly dialog: Extract<MidiDialog, { kind: "takeLength" }>;
    /** 只改草稿（同时写回记忆）。 */
    readonly patch: (next: MidiDialog) => void;
    /** 唯一写路径（`commitTakeLength`）。 */
    readonly commit: (sec: number) => void;
    /** 屏幕上当前的内容长度：决定「收口到内容」该不该可点。 */
    readonly currentSec: number;
    /** 带单位的读数（`readoutTakeLength`）。 */
    readonly readout: (sec: number) => string;
    /** 主单位：不是秒时多给一行主单位读数。 */
    readonly primaryTimeUnit: TimeUnit;
    readonly onClose: () => void;
}

export function MidiTakeLengthDialog({
    dialog,
    patch,
    commit,
    currentSec,
    readout,
    primaryTimeUnit,
    onClose,
    t,
    tVars,
}: MidiTakeLengthDialogProps) {
    const { draftSec, contentEndSec } = dialog;
    const atContent = Math.abs(currentSec - contentEndSec) <= 1e-6;
    const apply = () => {
        commit(draftSec);
        onClose();
    };
    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_take_length_editor_title")}
            size="sm"
            actions={[
                {
                    id: "toContent",
                    label: t("midi_take_length_to_content"),
                    align: "start",
                    disabled: contentEndSec <= 0 || atContent,
                    onClick: () => {
                        commit(contentEndSec);
                        onClose();
                    },
                },
                { id: "cancel", label: t("cancel"), onClick: onClose },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <Flex direction="column" gap="2">
                <Flex align="center" gap="2">
                    <AppNumberField
                        value={draftSec}
                        unit="seconds"
                        min={MIDI_TAKE_LENGTH.min}
                        max={MIDI_TAKE_LENGTH.max}
                        width={112}
                        suffix={t("midi_take_length_unit_suffix")}
                        ariaLabel={t("midi_take_length")}
                        onCommit={(next) => patch({ ...dialog, draftSec: next })}
                        onChange={(next) => patch({ ...dialog, draftSec: next })}
                    />
                    {/*
                     * 主单位读数：**只在主单位不是秒时**出现。
                     *
                     * 工程切到小节之后，"8.000 秒"到底是第几小节？这一行回答它。
                     * 主单位就是秒时它只会把同一个数字再写一遍 —— 那就是本项目
                     * 明确要删掉的"一个数两种写法"。
                     */}
                    {primaryTimeUnit === "seconds" ? null : (
                        <span className="text-qt-xs text-qt-text-muted">{readout(draftSec)}</span>
                    )}
                </Flex>
                {/* 事实，不是解释：判断"要不要收口"的依据。 */}
                <span className="text-qt-xs text-qt-text-muted">
                    {tVars("midi_take_length_content_hint", { value: readout(contentEndSec) })}
                </span>
            </Flex>
        </AppDialog>
    );
}
