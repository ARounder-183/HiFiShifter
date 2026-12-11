/**
 * 音高参考的**横幅**：画布顶部那一行，回答"谁在驱动谁"。
 *
 * # 为什么必须有它（I706）
 *
 * 今天用户打开"作为音高参考"之后，屏幕上**什么都不变** —— 参考的结果在画布之外
 * （另一条片段的声音）。不给一个可见结果，用户唯一能得出的结论是"没生效"。
 * 横幅是这条规则的**状态出口**：它在 ⟺ 参考开着。
 *
 * # 为什么是一条横幅而不是一个面板
 *
 * 它只有一行、永远与画布同宽、不参与布局高度计算（absolute 覆盖，画布顶部让出
 * 24px —— 与标尺同一手法）。参考是一个**状态**，不是一个要展开工作的地方：
 * 需要改规则就点「规则...」，需要关掉就点「关闭参考」。
 *
 * # 为什么保留"12/40 枚参与"
 *
 * 掩码与静音都会改变"到底哪几枚在驱动"，而这两件事在画布上**看不见**（静音音符
 * 仍然画着，只是虚线）。一个数就把这件事说清了；没有它，用户只会怀疑"是不是
 * 通道选错了"。
 */
import { AppButton, AppIconButton } from "../../../ui";
import { Cross2Icon } from "@radix-ui/react-icons";
import {
    pitchSourceMaskLabel,
    type MidiPitchSourceOptions,
} from "../../../features/midiEditor/pitchSource";
import type { MidiText } from "./midiTransformScope";
import type { MidiReferenceScope } from "./midiReferenceScope";

/** 横幅高度：与行带头部同档（24px）。 */
export const MIDI_REFERENCE_BANNER_PX = 24;

export interface MidiReferenceBannerProps extends MidiText {
    readonly scope: MidiReferenceScope;
    /** 「取自」的那条片段名；`null` = 参考来自这条 take 自己的音符。 */
    readonly sourceName: string | null;
    readonly onOpenRules: () => void;
    readonly onDisable: () => void;
}

export function MidiReferenceBanner({
    scope,
    sourceName,
    onOpenRules,
    onDisable,
    t,
    tVars,
}: MidiReferenceBannerProps) {
    const options: MidiPitchSourceOptions = scope.options;
    const state = tVars("midi_pitch_source_state", {
        mode: t(
            options.flatten === "lowest" ? "midi_pitch_source_lowest" : "midi_pitch_source_highest",
        ),
        channels: pitchSourceMaskLabel(options, { t, tVars }),
    });
    return (
        <div
            data-hs-midi-reference-banner
            className="flex items-center gap-2 border-b border-qt-border bg-qt-panel px-2"
            style={{ height: MIDI_REFERENCE_BANNER_PX }}
            role="status"
        >
            {/*
             * 身份色的小菱形：与时间轴上的参考块同一枚记号。它不承载信息，
             * 只让"这条片段正在当参考"在两处看起来是同一件事。
             */}
            <span aria-hidden className="text-qt-accent" data-hs-midi-reference-mark>
                ◇
            </span>
            <span className="shrink-0 hs-type-label">{t("midi_reference_label")}</span>
            <span className="hs-type-caption min-w-0 truncate" data-hs-midi-reference-state>
                {state}
            </span>
            <span
                className="hs-type-caption shrink-0"
                data-hs-midi-reference-participation={scope.participating}
            >
                {tVars("midi_reference_participation", {
                    kept: scope.participating,
                    total: scope.total,
                })}
            </span>
            {sourceName == null ? null : (
                <span
                    className="hs-type-caption min-w-0 truncate"
                    data-hs-midi-reference-from={sourceName}
                >
                    {tVars("midi_reference_from", { name: sourceName })}
                </span>
            )}
            <div className="min-w-0 flex-1" />
            {/*
             * 两个 data 出口：浏览器门禁按它们点「规则...」与「关闭参考」。
             * 它们是**产品的真实控件**的稳定标识，不是测试专用分支。
             */}
            <AppButton size="sm" emphasis="soft" data-hs-midi-reference-rules onClick={onOpenRules}>
                {t("midi_pitch_source_rules")}
            </AppButton>
            <AppIconButton
                icon={<Cross2Icon />}
                tooltip={t("midi_reference_close")}
                aria-label={t("midi_reference_close")}
                data-hs-midi-reference-disable
                onClick={onDisable}
            />
        </div>
    );
}
