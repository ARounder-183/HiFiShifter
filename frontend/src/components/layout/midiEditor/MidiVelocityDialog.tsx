/**
 * 力度编辑的**唯一**对话框：赋值 / 缩放 / 渐变。
 *
 * # 为什么是一支而不是三支
 *
 * 这三个命令动的是同一个量（力度），参数也互相包含：赋值要一个值，缩放要一个百分比，
 * 渐变要起止两个值加一条曲线。三个对话框意味着三份校验、三份记忆、三次"为什么
 * 这里没有曲率"。合成一支之后，**切换方式不丢参数** —— 用户在渐变里调好的起止值，
 * 切到缩放再切回来还在。
 *
 * # 为什么方式用段控而不是下拉
 *
 * 三种方式是**同一个动作的三种形状**，用户需要在它们之间来回比；下拉要多两次点击
 * 才能看见"还有别的写法"。段控同时也是 I19 的既有语言（导出、设置里都用它）。
 *
 * # 提交前不写后端
 *
 * 每次键入只改本地草稿（`MidiDialog` 联合的载荷），确定时合成**一条**补丁 ——
 * "一次操作 = 一个撤销单元"。
 */
import type { MessageKey } from "../../../i18n/messages";
import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm } from "../../../ui/Field";
import { AppNumberField, AppSegmentedControl, AppSelect } from "../../../ui";
import { clampNoteVelocity } from "../../../features/midiEditor/clamps";
import { scaleVelocities } from "../../../features/midiEditor/velocity";
import { MIDI_VELOCITY_CURVES, normalizeVelocityCurve, planVelocityRamp } from "./midiVelocityRamp";
import type { MidiDialog, MidiVelocityMode } from "./midiDialogs";
import {
    resolveTransformScope,
    type MidiText,
    type MidiTransformScope,
} from "./midiTransformScope";
import type { MidiTransformContext } from "./MidiTransformDialogs";

/** 作用域行（与变换对话框同一条）。 */
function ScopeRow({ scope, text }: { scope: MidiTransformScope; text: MidiText }) {
    return (
        <div
            data-hs-midi-transform-scope={scope.explicit ? "selection" : "all"}
            className={scope.explicit ? "hs-type-caption" : "text-qt-xs text-qt-warning-text"}
        >
            {scope.explicit
                ? text.tVars("midi_scope_selected", { n: scope.count })
                : text.tVars("midi_scope_all", { n: scope.count })}
        </div>
    );
}

/** 标题：沿用命令的标签键，于是"命令叫什么、对话框就叫什么"。 */
function titleKey(mode: MidiVelocityMode): MessageKey {
    if (mode === "scale") return "midi_velocity_scale";
    if (mode === "ramp") return "midi_velocity_ramp";
    return "midi_velocity_fixed";
}

function descriptionKey(mode: MidiVelocityMode): MessageKey {
    if (mode === "scale") return "midi_velocity_mode_scale_desc";
    if (mode === "ramp") return "midi_velocity_mode_ramp_desc";
    return "midi_velocity_mode_set_desc";
}

export function MidiVelocityDialog({
    dialog,
    ctx,
    onPatch,
    onClose,
}: {
    dialog: Extract<MidiDialog, { kind: "velocity" }>;
    ctx: MidiTransformContext;
    onPatch: (next: MidiDialog) => void;
    onClose: () => void;
}) {
    const { t } = ctx;
    const scope = resolveTransformScope(ctx.notes, ctx.selectedNotes);

    const apply = () => {
        if (dialog.mode === "set") {
            void ctx.setVelocityFixed(dialog.value);
            onClose();
            return;
        }
        if (dialog.mode === "scale") {
            const next = scaleVelocities(ctx.notes, scope.indices, dialog.percent);
            void ctx.commitNotes(next, scope.indices, "velocity");
            onClose();
            return;
        }
        if (scope.indices.length === 0) {
            onClose();
            return;
        }
        const picked = scope.indices.map((index) => ctx.notes[index]!);
        const next = planVelocityRamp({
            notes: ctx.notes,
            indices: scope.indices,
            fromSec: Math.min(...picked.map((note) => note.startSec)),
            toSec: Math.max(...picked.map((note) => note.startSec)),
            fromValue: dialog.from,
            toValue: dialog.to,
            curve: dialog.curve,
        });
        void ctx.commitNotes(next, scope.indices, "velocity");
        onClose();
    };

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t(titleKey(dialog.mode))}
            description={t(descriptionKey(dialog.mode))}
            size="md"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <AppForm labelWidth="md" booleanRow="aligned">
                <AppField label={t("midi_velocity_mode")}>
                    <AppSegmentedControl
                        className="w-full"
                        ariaLabel={t("midi_velocity_mode")}
                        value={dialog.mode}
                        onChange={(mode) => onPatch({ ...dialog, mode })}
                        options={[
                            { value: "set", label: t("midi_velocity_mode_set") },
                            { value: "scale", label: t("midi_velocity_mode_scale") },
                            { value: "ramp", label: t("midi_velocity_mode_ramp") },
                        ]}
                    />
                </AppField>
                {dialog.mode === "set" ? (
                    <AppField label={t("midi_note_velocity")}>
                        <AppNumberField
                            value={dialog.value}
                            unit="integer"
                            min={0}
                            max={127}
                            onCommit={(value) =>
                                onPatch({ ...dialog, value: clampNoteVelocity(value) })
                            }
                        />
                    </AppField>
                ) : null}
                {dialog.mode === "scale" ? (
                    <AppField label={t("midi_velocity_scale_percent")}>
                        <AppNumberField
                            value={dialog.percent}
                            unit="percent"
                            min={10}
                            max={200}
                            onCommit={(value) =>
                                onPatch({
                                    ...dialog,
                                    percent: Math.max(10, Math.min(200, Math.round(value))),
                                })
                            }
                        />
                    </AppField>
                ) : null}
                {dialog.mode === "ramp" ? (
                    <>
                        <AppField label={t("midi_velocity_ramp_from")}>
                            <AppNumberField
                                value={dialog.from}
                                unit="integer"
                                min={0}
                                max={127}
                                onCommit={(value) =>
                                    onPatch({ ...dialog, from: clampNoteVelocity(value) })
                                }
                            />
                        </AppField>
                        <AppField label={t("midi_velocity_ramp_to")}>
                            <AppNumberField
                                value={dialog.to}
                                unit="integer"
                                min={0}
                                max={127}
                                onCommit={(value) =>
                                    onPatch({ ...dialog, to: clampNoteVelocity(value) })
                                }
                            />
                        </AppField>
                        <AppField label={t("midi_velocity_curve")}>
                            <AppSelect
                                value={dialog.curve}
                                onValueChange={(value) =>
                                    onPatch({ ...dialog, curve: normalizeVelocityCurve(value) })
                                }
                                options={MIDI_VELOCITY_CURVES.map((curve) => ({
                                    value: curve,
                                    label: t(
                                        curve === "ease"
                                            ? "midi_velocity_curve_ease"
                                            : curve === "random"
                                              ? "midi_velocity_curve_random"
                                              : "midi_velocity_curve_linear",
                                    ),
                                }))}
                            />
                        </AppField>
                    </>
                ) : null}
                <ScopeRow scope={scope} text={ctx} />
            </AppForm>
        </AppDialog>
    );
}
