/**
 * 两个力度命令的对话框：**缩放**与**渐变**。
 *
 * # 为什么它们不是"再给一根柱子加拖动手势"
 *
 * 拖动一次只能改一根柱子。用户真正想要的两件事是"把这一小节整体压到 80%"和
 * "从 40 渐强到 110" —— 都是**整批**操作。`planVelocityRamp` 早就有渐变算术，
 * 但它此前只有拖动一个入口（按下时按修饰键切路径），因此"整批渐变"在界面上
 * 不存在。
 *
 * # 为什么与拖动共用算术
 *
 * 两个入口如果各写一份插值，就会出现"拖出来的渐变和对话框做出来的不一样"。
 * 这里直接调 `planVelocityRamp`，参数来自对话框而不是指针。
 */
import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import { scaleVelocities } from "../../../features/midiEditor/velocity";
import { MIDI_VELOCITY_CURVES, normalizeVelocityCurve, planVelocityRamp } from "./midiVelocityRamp";
import type { MidiDialog } from "./midiDialogs";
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
            className={
                scope.explicit ? "text-qt-xs text-qt-text-muted" : "text-qt-xs text-qt-warning-text"
            }
        >
            {scope.explicit
                ? text.tVars("midi_scope_selected", { n: scope.count })
                : text.tVars("midi_scope_all", { n: scope.count })}
        </div>
    );
}

/** 缩放力度：一个百分比，作用 = `round(v × k)` 夹到 1..127。 */
export function MidiVelocityScaleDialog({
    dialog,
    ctx,
    onPatch,
    onClose,
}: {
    dialog: Extract<MidiDialog, { kind: "velocityScale" }>;
    ctx: MidiTransformContext;
    onPatch: (next: MidiDialog) => void;
    onClose: () => void;
}) {
    const { t } = ctx;
    const scope = resolveTransformScope(ctx.notes, ctx.selectedNotes);
    const apply = () => {
        const next = scaleVelocities(ctx.notes, scope.indices, dialog.percent);
        void ctx.commitNotes(next, scope.indices, "velocity");
        onClose();
    };
    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_velocity_scale")}
            size="md"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <AppForm>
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
                <ScopeRow scope={scope} text={ctx} />
            </AppForm>
        </AppDialog>
    );
}

/** 渐变力度：起始 / 结束两个值，按**起点时间**线性插值。 */
export function MidiVelocityRampDialog({
    dialog,
    ctx,
    onPatch,
    onClose,
}: {
    dialog: Extract<MidiDialog, { kind: "velocityRamp" }>;
    ctx: MidiTransformContext;
    onPatch: (next: MidiDialog) => void;
    onClose: () => void;
}) {
    const { t } = ctx;
    const scope = resolveTransformScope(ctx.notes, ctx.selectedNotes);
    const apply = () => {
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
            title={t("midi_velocity_ramp")}
            size="md"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <AppForm>
                <AppField label={t("midi_velocity_ramp_from")}>
                    <AppNumberField
                        value={dialog.from}
                        unit="integer"
                        min={0}
                        max={127}
                        onCommit={(value) =>
                            onPatch({
                                ...dialog,
                                from: Math.max(0, Math.min(127, Math.round(value))),
                            })
                        }
                    />
                </AppField>
                <AppField label={t("midi_velocity_curve")}>
                    <AppSelect
                        value={dialog.curve}
                        onValueChange={(value) =>
                            onPatch({
                                ...dialog,
                                curve: normalizeVelocityCurve(value),
                            })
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
                <AppField label={t("midi_velocity_ramp_to")}>
                    <AppNumberField
                        value={dialog.to}
                        unit="integer"
                        min={0}
                        max={127}
                        onCommit={(value) =>
                            onPatch({
                                ...dialog,
                                to: Math.max(0, Math.min(127, Math.round(value))),
                            })
                        }
                    />
                </AppField>
                <ScopeRow scope={scope} text={ctx} />
            </AppForm>
        </AppDialog>
    );
}
