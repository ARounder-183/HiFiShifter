/**
 * 五个变换对话框（量化 / 移调 / 连奏 / 人性化 / 设置力度）。
 *
 * 【为什么合在一个文件】它们形状完全相同（AppDialog + 一到两个字段 + 确定/取消），
 * 而且都只是"读参数 → 调既有纯函数 → 提交一次"。拆成五个文件只会让 import 列表
 * 变长，读起来仍要跳五次。
 *
 * 【为什么提交前不写后端】对话框里的每次键入都只改本地草稿；确定时合成**一条**
 * 补丁。这是"一次操作 = 一个撤销单元"的前提。
 *
 * 【草稿为什么在 props 里】草稿住在 `MidiDialog` 联合的载荷里（见 `midiDialogs`）：
 * 这样"取消不丢参数"由记忆表保证，而不是由每个组件各写一份 `useState`。
 *
 * 【作用域行为什么每个对话框都有】菜单里这四项**始终可用**（对整条 take 做量化是
 * 有意义的操作），因此"这一次会改到哪些音符"必须写在对话框里，而不是靠菜单置灰去
 * 暗示一件与真实行为相反的事（见 `midiTransformScope`）。
 */

import { AppDialog } from "../../../ui/Dialog";
import { AppField, AppForm } from "../../../ui/Field";
import { AppNumberField, AppSelect } from "../../../ui";
import type { MidiEditStep, MidiNote } from "../../../features/midiEditor/types";
import type { MidiMusicalGrid } from "../../../features/midiEditor/musicalGrid";
import {
    pitchQuantizeChanged,
    quantizePitchToScale,
    type MidiScaleSegment,
} from "../../../features/midiEditor/scaleTools";

import type {
    legatoNotesLocal,
    quantizeNotesLocal,
    transposeNotesLocal,
} from "../../../features/midiEditor/midiEditorModel";
import { humanizeNotes, MIDI_HUMANIZE_SEED } from "./midiEditorState";
import type { MidiDialog } from "./midiDialogs";
import {
    resolveTransformScope,
    type MidiText,
    type MidiTransformScope,
} from "./midiTransformScope";
import { formatSecondsHint, percentOfStepToSec } from "../../../features/midiEditor/unitSpec";
import { MIDI_GRID_SIZE_CHOICES } from "../../../features/midiEditor/settings";
import type { GridSize } from "../../../features/session/sessionTypes";

/**
 * 变换对话框需要的全部句柄。
 *
 * 【为什么是一个显式对象而不是整个面板模型】这些对话框只读音符表、选区与四条纯函数。
 * 传整个模型会让它们随手多读一个字段，而"多读的那个字段"就是下一次重渲染的入口。
 */
export interface MidiTransformContext extends MidiText {
    readonly notes: readonly MidiNote[];
    readonly selectedNotes: readonly MidiNote[];
    /** 音乐网格（I18）：量化与显示网格必须同一份。 */
    readonly grid: MidiMusicalGrid;
    /** 当前网格的音乐时值（人性化的"时间范围"按它的百分比算，见 I32）。 */
    readonly gridSize: GridSize;
    /**
     * 任意音乐时值在某一秒的步长（秒）。
     *
     * 【为什么由外部给】换算需要 tempo map 与拍号，而对话框只读纯数据。给一个
     * 函数而不是给一整张"每种时值的网格"，是因为后者的构造成本与用户实际会选的
     * 那几档无关。
     */
    readonly stepSecFor: (size: GridSize, atSec: number) => number;
    /** 按段音阶（`useMidiEditorDerived` 的 `scaleSegments`）。 */
    readonly scaleSegments: readonly MidiScaleSegment[];
    /**
     * 提交一批音符。
     *
     * `step` 是撤销列表里那一步的名字：量化、移调、连奏、人性化、按音阶量化发出去
     * 的都是同一份 `replace_notes`，后端从 op 形状反推不出来。
     */
    readonly commitNotes: (
        next: readonly MidiNote[],
        indices: readonly number[],
        step?: MidiEditStep,
    ) => Promise<void>;
    readonly quantizeNotesLocal: typeof quantizeNotesLocal;
    readonly transposeNotesLocal: typeof transposeNotesLocal;
    readonly legatoNotesLocal: typeof legatoNotesLocal;
    readonly setVelocityFixed: (value: number) => void;
    readonly setError: (text: string) => void;
}

/** 作用域行：有选区说"选中那几枚"，无选区说"全部"并给一条 warning 色调的说明。 */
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

/** 量化。 */
export function MidiQuantizeDialog({
    dialog,
    ctx,
    onPatch,
    onClose,
}: {
    dialog: Extract<MidiDialog, { kind: "quantize" }>;
    ctx: MidiTransformContext;
    onPatch: (next: MidiDialog) => void;
    onClose: () => void;
}) {
    const { t } = ctx;
    const scope = resolveTransformScope(ctx.notes, ctx.selectedNotes);
    const apply = () => {
        const next = ctx.quantizeNotesLocal({
            notes: ctx.notes,
            indices: scope.indices,
            grid: ctx.grid,
            strength: dialog.strength / 100,
            target: dialog.target,
        });
        void ctx.commitNotes(next, scope.indices, "quantize");
        onClose();
    };
    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_quantize")}
            size="md"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <AppForm>
                <AppField label={t("midi_quantize_target")}>
                    <AppSelect
                        value={dialog.target}
                        onValueChange={(value) =>
                            onPatch({
                                ...dialog,
                                target: value as "start" | "end" | "both",
                            })
                        }
                        options={[
                            { value: "start", label: t("midi_quantize_start") },
                            { value: "end", label: t("midi_quantize_end") },
                            { value: "both", label: t("midi_quantize_both") },
                        ]}
                    />
                </AppField>
                <AppField label={t("midi_quantize_strength")}>
                    <AppNumberField
                        value={dialog.strength}
                        unit="percent"
                        onCommit={(value) => onPatch({ ...dialog, strength: value })}
                    />
                </AppField>
                {/*
                 * 强度 < 100% 时结果**不在格上**（`原值 + (格点 − 原值) × 强度`）。
                 * 这与"吸附"给人的直觉不同，所以必须说出来；100% 是默认值，也是唯一
                 * "落在格上"的取值 —— 那时这句话是噪声，隐藏。
                 */}
                {dialog.strength < 100 ? (
                    <p className="text-qt-xs text-qt-text-muted" data-hs-midi-quantize-hint>
                        {t("midi_quantize_strength_hint")}
                    </p>
                ) : null}
                <ScopeRow scope={scope} text={ctx} />
            </AppForm>
        </AppDialog>
    );
}

/** 移调。 */
export function MidiTransposeDialog({
    dialog,
    ctx,
    onPatch,
    onClose,
}: {
    dialog: Extract<MidiDialog, { kind: "transpose" }>;
    ctx: MidiTransformContext;
    onPatch: (next: MidiDialog) => void;
    onClose: () => void;
}) {
    const { t } = ctx;
    const scope = resolveTransformScope(ctx.notes, ctx.selectedNotes);
    const apply = () => {
        const next = ctx.transposeNotesLocal(ctx.notes, scope.indices, dialog.semitones);
        if (!next) {
            ctx.setError(t("midi_transpose_out_of_range"));
            onClose();
            return;
        }
        void ctx.commitNotes(next, scope.indices, "transform");
        onClose();
    };
    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_transpose")}
            size="md"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <AppForm>
                <AppField label={t("midi_transpose_semitones")}>
                    <AppNumberField
                        value={dialog.semitones}
                        unit="semitone"
                        onCommit={(value) => onPatch({ ...dialog, semitones: value })}
                    />
                </AppField>
                <ScopeRow scope={scope} text={ctx} />
            </AppForm>
        </AppDialog>
    );
}

/** 连奏。 */
export function MidiLegatoDialog({
    dialog,
    ctx,
    onPatch,
    onClose,
}: {
    dialog: Extract<MidiDialog, { kind: "legato" }>;
    ctx: MidiTransformContext;
    onPatch: (next: MidiDialog) => void;
    onClose: () => void;
}) {
    const { t } = ctx;
    const scope = resolveTransformScope(ctx.notes, ctx.selectedNotes);
    const apply = () => {
        const next = ctx.legatoNotesLocal({
            notes: ctx.notes,
            indices: scope.indices,
            mode: dialog.mode,
            overlapSec: dialog.overlapSec,
            /*
             * 「固定长度」提交的是**音乐时值**（I32）。换算发生在使用点，并且用
             * 作用域第一枚音符所在那一段的步长 —— 0 秒那一段在 Tempo Map 变化之后
             * 已经不是同一件事了。
             */
            fixedSec: ctx.stepSecFor(dialog.fixedSize, scope.anchorSec),
        });
        void ctx.commitNotes(next, scope.indices, "transform");
        onClose();
    };
    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_legato")}
            size="md"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <AppForm>
                <AppField label={t("midi_legato_mode")}>
                    <AppSelect
                        value={dialog.mode}
                        onValueChange={(value) =>
                            onPatch({ ...dialog, mode: value as "next" | "overlap" | "fixed" })
                        }
                        options={[
                            { value: "next", label: t("midi_legato_next") },
                            { value: "overlap", label: t("midi_legato_overlap") },
                            { value: "fixed", label: t("midi_legato_fixed") },
                        ]}
                    />
                </AppField>
                {dialog.mode === "overlap" ? (
                    <AppField
                        label={t("midi_legato_overlap_ms")}
                        hint={formatSecondsHint(dialog.overlapSec)}
                    >
                        <AppNumberField
                            value={dialog.overlapSec}
                            unit="seconds"
                            min={0}
                            onCommit={(value) =>
                                onPatch({ ...dialog, overlapSec: Math.max(0, value) })
                            }
                        />
                    </AppField>
                ) : null}
                {dialog.mode === "fixed" ? (
                    <AppField
                        label={t("midi_legato_fixed_sec")}
                        hint={formatSecondsHint(ctx.stepSecFor(dialog.fixedSize, scope.anchorSec))}
                    >
                        <AppSelect
                            value={dialog.fixedSize}
                            onValueChange={(value) =>
                                onPatch({ ...dialog, fixedSize: value as GridSize })
                            }
                            options={MIDI_GRID_SIZE_CHOICES.map((size) => ({
                                value: size,
                                label: size,
                            }))}
                        />
                    </AppField>
                ) : null}
                <ScopeRow scope={scope} text={ctx} />
            </AppForm>
        </AppDialog>
    );
}

/** 人性化：力度与时间各抖一个半径（确定性种子，见 midiEditorState）。 */
export function MidiHumanizeDialog({
    dialog,
    ctx,
    onPatch,
    onClose,
}: {
    dialog: Extract<MidiDialog, { kind: "humanize" }>;
    ctx: MidiTransformContext;
    onPatch: (next: MidiDialog) => void;
    onClose: () => void;
}) {
    const { t } = ctx;
    const scope = resolveTransformScope(ctx.notes, ctx.selectedNotes);
    const apply = () => {
        const next = humanizeNotes({
            notes: ctx.notes,
            indices: scope.indices,
            velocityRange: dialog.velocityRange,
            // 「时间范围」是**网格步长的百分比**（I32）：同一个 15% 在 1/16 与 1/4
            // 上是两个不同的抖动半径，而那正是用户说「抖一点」时想表达的东西。
            timingRangeSec: percentOfStepToSec(
                dialog.timingPercent,
                ctx.stepSecFor(ctx.gridSize, scope.anchorSec),
            ),
            seed: MIDI_HUMANIZE_SEED,
        });
        void ctx.commitNotes(next, scope.indices, "transform");
        onClose();
    };
    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_humanize")}
            size="md"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <AppForm>
                <AppField label={t("midi_humanize_velocity")}>
                    <AppNumberField
                        value={dialog.velocityRange}
                        unit="integer"
                        min={0}
                        max={127}
                        onCommit={(value) =>
                            onPatch({
                                ...dialog,
                                velocityRange: Math.max(0, Math.min(127, Math.round(value))),
                            })
                        }
                    />
                </AppField>
                <AppField
                    label={t("midi_humanize_timing")}
                    hint={formatSecondsHint(
                        percentOfStepToSec(
                            dialog.timingPercent,
                            ctx.stepSecFor(ctx.gridSize, scope.anchorSec),
                        ),
                    )}
                >
                    <AppNumberField
                        value={dialog.timingPercent}
                        unit="percent"
                        min={0}
                        max={100}
                        onCommit={(value) =>
                            onPatch({
                                ...dialog,
                                timingPercent: Math.max(0, Math.min(100, value)),
                            })
                        }
                    />
                </AppField>
                <ScopeRow scope={scope} text={ctx} />
            </AppForm>
        </AppDialog>
    );
}

/** 设置力度（把选中音符的力度设为同一个值）。 */
export function MidiVelocityFixedDialog({
    dialog,
    ctx,
    onPatch,
    onClose,
}: {
    dialog: Extract<MidiDialog, { kind: "velocityFixed" }>;
    ctx: MidiTransformContext;
    onPatch: (next: MidiDialog) => void;
    onClose: () => void;
}) {
    const { t } = ctx;
    const scope = resolveTransformScope(ctx.notes, ctx.selectedNotes);
    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_velocity_fixed")}
            size="md"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                {
                    id: "apply",
                    label: t("ok"),
                    intent: "primary",
                    onClick: () => {
                        void ctx.setVelocityFixed(dialog.value);
                        onClose();
                    },
                },
            ]}
        >
            <AppForm>
                <AppField label={t("midi_inspector_velocity")}>
                    <AppNumberField
                        value={dialog.value}
                        unit="integer"
                        onCommit={(value) =>
                            onPatch({
                                ...dialog,
                                value: Math.max(0, Math.min(127, Math.round(value))),
                            })
                        }
                    />
                </AppField>
                <ScopeRow scope={scope} text={ctx} />
            </AppForm>
        </AppDialog>
    );
}

/**
 * 量化到音阶（M-04）。
 *
 * 【为什么阈值只有"±1 半音"和"总是"两档】音阶量化会**改变音高**：把一段半音经过音
 * 全部吸到音阶上，听感就从"爵士"变成"儿歌"。±1 半音是"明显跑调的那些"，"总是"是
 * "我要一条纯音阶线"。中间的阈值（±2、±3）没有可解释的音乐含义，给三档只会让用户
 * 每次都要想一遍。
 */
export function MidiQuantizeToScaleDialog({
    dialog,
    ctx,
    onPatch,
    onClose,
}: {
    dialog: Extract<MidiDialog, { kind: "quantizeToScale" }>;
    ctx: MidiTransformContext;
    onPatch: (next: MidiDialog) => void;
    onClose: () => void;
}) {
    const { t } = ctx;
    const scope = resolveTransformScope(ctx.notes, ctx.selectedNotes);
    const apply = () => {
        const next = quantizePitchToScale({
            notes: ctx.notes,
            indices: scope.indices,
            segments: ctx.scaleSegments,
            strength: dialog.strength / 100,
            maxDistanceSemitones: dialog.always ? null : 1,
        });
        // 一枚都没变就不提交：那会产生一个空撤销步（"按了没反应，但撤销有东西"）。
        if (next && pitchQuantizeChanged(ctx.notes, next)) {
            // 按音阶量化也是量化：撤销列表里应当与「量化」同一类，而不是"变换"。
            void ctx.commitNotes(next, scope.indices, "quantize");
        }
        onClose();
    };
    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_quantize_to_scale")}
            size="md"
            actions={[
                { id: "cancel", label: t("cancel"), onClick: onClose },
                { id: "apply", label: t("ok"), intent: "primary", onClick: apply },
            ]}
        >
            <AppForm>
                <AppField label={t("midi_quantize_threshold")}>
                    <AppSelect
                        value={dialog.always ? "always" : "within1"}
                        onValueChange={(value) =>
                            onPatch({ ...dialog, always: value === "always" })
                        }
                        options={[
                            { value: "within1", label: t("midi_quantize_threshold_1") },
                            { value: "always", label: t("midi_quantize_threshold_always") },
                        ]}
                    />
                </AppField>
                <AppField label={t("midi_quantize_strength")}>
                    <AppNumberField
                        value={dialog.strength}
                        unit="percent"
                        onCommit={(value) => onPatch({ ...dialog, strength: value })}
                    />
                </AppField>
                <ScopeRow scope={scope} text={ctx} />
            </AppForm>
        </AppDialog>
    );
}
