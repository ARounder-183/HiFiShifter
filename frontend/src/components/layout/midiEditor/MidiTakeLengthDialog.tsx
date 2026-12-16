/**
 * 内容长度：**一个数 + 三个预设**。
 *
 * # 为什么它必须有对话框
 *
 * 标尺上的手柄能拖，但拖不到"正好 8 小节" —— 吸附会帮忙，可用户仍然需要一个
 * 可读回的数值。一个数、一个直接操作（手柄）、一个对话框：三条入口对同一个值，
 * 而**没有一条是常驻字段**（D4）。
 *
 * # 为什么预设按钮在这里
 *
 * 「贴合内容 / 对齐到选中音符末端 / 对齐到播放头」是同一个值的三个来源。它们
 * 此前只住在手柄的右键菜单里 —— 而用户是在"想改长度"的时候才想起它们。放进
 * 对话框之后，三个来源与一个数值在同一张纸上。
 *
 * # 一次提交 = 一个撤销步
 *
 * 键入只改草稿；确定才走唯一的写路径（`commitTakeLength`）。这与音符属性对话框
 * 同一条纪律。
 */
import { Flex } from "@radix-ui/themes";

import { AppButton } from "../../../ui";
import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm } from "../../../ui/Field";
import { AppNumberField } from "../../../ui";
import { MIDI_TAKE_LENGTH } from "../../../features/midiEditor/takeLength";
import type { MidiEditCommand } from "./midiCommandSpecs";
import type { MidiDialog } from "./midiDialogs";
import type { MidiText } from "./midiTransformScope";

export interface MidiTakeLengthContext extends MidiText {
    /** 已经落盘的内容长度（秒）。 */
    readonly takeLengthSec: number;
    /** 唯一的写路径。 */
    readonly commitTakeLength: (lengthSec: number) => Promise<boolean>;
    /** 现在能不能写（宿主只读 / 草稿态由面板决定）。 */
    readonly writable: boolean;
    readonly runCommand: (command: MidiEditCommand) => void;
    /** 秒 → 音乐读数（"2 小节"这类），与工具条同一个格式化。 */
    readonly readoutTakeLength: (sec: number) => string;
}

export function MidiTakeLengthDialog({
    dialog,
    ctx,
    onPatch,
    onClose,
}: {
    dialog: Extract<MidiDialog, { kind: "takeLength" }>;
    ctx: MidiTakeLengthContext;
    onPatch: (next: MidiDialog) => void;
    onClose: () => void;
}) {
    const { t } = ctx;
    const apply = () => {
        if (ctx.writable) void ctx.commitTakeLength(dialog.seconds);
        onClose();
    };
    const preset = (command: MidiEditCommand) => {
        onClose();
        ctx.runCommand(command);
    };
    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_take_length")}
            size="sm"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <AppForm>
                <AppField
                    label={t("midi_take_length")}
                    hint={ctx.readoutTakeLength(dialog.seconds)}
                >
                    <AppNumberField
                        value={dialog.seconds}
                        unit="seconds"
                        min={MIDI_TAKE_LENGTH.min}
                        max={MIDI_TAKE_LENGTH.max}
                        disabled={!ctx.writable}
                        suffix={t("midi_take_length_unit_suffix")}
                        ariaLabel={t("midi_take_length")}
                        onCommit={(value) => onPatch({ kind: "takeLength", seconds: value })}
                    />
                </AppField>
                {/*
                 * 三个预设：它们是同一个值的三个**来源**，不是三个值。点一下就走
                 * 既有的命令（一条命令 = 一次写入 = 一个撤销步），对话框随之关闭 ——
                 * 用户已经在画布上看到结果，没有第二个"确定"要按。
                 */}
                <Flex gap="1" wrap="wrap" data-hs-midi-take-length-presets>
                    <AppButton
                        size="sm"
                        emphasis="soft"
                        onClick={() => preset("takeLengthToContent")}
                    >
                        {t("midi_take_length_to_content")}
                    </AppButton>
                    <AppButton
                        size="sm"
                        emphasis="soft"
                        onClick={() => preset("takeLengthFromSelection")}
                    >
                        {t("midi_take_length_from_selection")}
                    </AppButton>
                    <AppButton
                        size="sm"
                        emphasis="soft"
                        onClick={() => preset("takeLengthToPlayhead")}
                    >
                        {t("midi_take_length_to_playhead")}
                    </AppButton>
                </Flex>
            </AppForm>
        </AppDialog>
    );
}
