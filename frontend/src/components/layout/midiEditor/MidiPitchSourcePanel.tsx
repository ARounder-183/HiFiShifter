/**
 * 音高来源页：开关 + 规则表单。
 *
 * 【为什么开关必须在这一页】旧实现只有"来源设置"按钮，而那个按钮在来源关闭时
 * 被禁用 —— 用户看不到、也点不动"作为音高参考"的唯一入口。开关在这里之后，
 * 关闭态仍然可点，规则只在打开后显示。
 */
import React from "react";

import { AppSwitchRow } from "../../../ui/Field";
import { normalizePitchSourceState } from "../../../features/midiEditor/pitchSource";
import type { MidiRollModel } from "./midiModelTypes";
import { MidiPitchSourceForm } from "./MidiPitchSourceForm";

export function MidiPitchSourcePanel({ roll }: { roll: MidiRollModel }) {
    const t = roll.t;
    const state = roll.snapshot?.pitchSource;
    const enabled = state?.enabled === true;
    const options = React.useMemo(
        () => (state == null ? null : normalizePitchSourceState(state).options),
        [state],
    );
    return (
        <div data-hs-midi-pitch-source-panel>
            <AppSwitchRow
                label={t("midi_pitch_source_enable")}
                checked={enabled}
                onCheckedChange={() => roll.runMenuCommand("pitchSourceEnabled")}
            />
            {enabled && options ? (
                <div className="mt-2">
                    <MidiPitchSourceForm
                        options={options}
                        derivedNotes={roll.pitchSourceNotes.length}
                        theme={roll.isDark ? "dark" : "light"}
                        onChange={(next) => roll.setPitchSourceOptions(next)}
                        t={t}
                        tVars={roll.tVars}
                    />
                    <div className="mt-2 hs-type-caption">{t("midi_pitch_source_help")}</div>
                </div>
            ) : (
                <div className="mt-2 hs-type-caption" data-hs-midi-inspector-source-off>
                    {t("midi_pitch_source_off_hint")}
                </div>
            )}
        </div>
    );
}
