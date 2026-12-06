/**
 * MIDI 信息对话框（只读）：长度 / 时基 / tempo / 拍号 / 调号 / 表情事件统计。
 *
 * 这些是**导入时从文件里读出来的元数据**，用户改不了，但排查"为什么这条 take
 * 听起来不对"时必须看得见。
 *
 * # 为什么时间一律走格式化器
 *
 * 旧实现直接把「三位小数的秒 + 空格 + s」拼上屏 —— 于是同一个「1.5 秒」在中文界面里是
 * `1.500 s`、在工程按小节显示时仍然是 `1.500 s`。裸单位不是"简洁"，是**没有本地化**：
 * 小数点的符号、单位与"零基点时长 vs 绝对位置"的区分全丢了。这里长度走
 * `formatDurationUnit`（零基点时长），位置走 `formatCursorUnit`（绝对位置），
 * 与标尺、光标读数同一套规则。
 */

import React from "react";

import { Flex } from "@radix-ui/themes";

import { AppDialog, AppNumberField } from "../../../ui";
import { MIDI_TAKE_LENGTH } from "../../../features/midiEditor/takeLength";
import {
    formatCursorUnit,
    formatDurationUnit,
    type TimeFormatContext,
    type TimeUnit,
} from "../timeline/timeFormat";
import { pitchSourceMaskLabel } from "../../../features/midiEditor/pitchSource";
import type { MidiTakeSnapshot } from "../../../features/midiEditor/types";
import type { MidiText } from "./midiTransformScope";

export interface MidiInfoDialogProps extends MidiText {
    readonly data: MidiTakeSnapshot["data"] | null;
    /** 原长的唯一写路径（见 `commitTakeLength`）。 */
    readonly commitTakeLength: (lengthSec: number) => void;
    /** 相对时长格式化（与原长字段同一个）。 */
    readonly formatDuration: (sec: number) => string;
    /**
     * 片段长度（`clip.lengthSec`）；没有绑定片段时为 null。
     *
     * 【为什么两个长度都要显示】它们从本轮开始是**两个数**（I14）：片段长度决定
     * 时间轴上的矩形宽度与播放区间，内容长度是 take 里最后一个音符的结束时间。
     * 旧实现只显示后者却把它叫"长度"，于是"片段明明更长，为什么显示 8.0 秒"
     * 永远解释不通。
     */
    readonly itemLengthSec: number | null;
    readonly primaryTimeUnit: TimeUnit;
    readonly timeContext: TimeFormatContext;
    readonly onClose: () => void;
}

export function MidiInfoDialog({
    data,
    itemLengthSec,
    commitTakeLength,
    formatDuration,
    primaryTimeUnit,
    timeContext,
    onClose,
    t,
    tVars,
}: MidiInfoDialogProps) {
    const at = (sec: number) => formatCursorUnit(primaryTimeUnit, sec, timeContext);

    const rows: Array<[string, string]> = data
        ? [
              [
                  t("midi_info_length"),
                  itemLengthSec == null
                      ? "—"
                      : tVars("midi_info_duration", {
                            value: formatDurationUnit(primaryTimeUnit, itemLengthSec, timeContext),
                        }),
              ],

              [t("midi_info_source_bpm"), data.sourceBpm > 0 ? data.sourceBpm.toFixed(2) : "—"],
              [t("midi_info_ticks"), data.ticksPerBeat > 0 ? String(data.ticksPerBeat) : "—"],
              [t("midi_info_notes"), String(data.notes.length)],
              /*
               * 密度（枚/秒）**只在这里**。
               *
               * 【为什么从工具条搬过来】工具条是"现在能做什么"，密度是"这条 take
               * 是什么"—— 后者属于详情。而且密度是**稳定值**（内容属性），把它做成
               * 常驻状态片只会让工具条右簇宽度随内容跳动。
               */
              [
                  t("midi_info_density"),
                  data.lengthSec > 1e-6
                      ? tVars("midi_note_density", {
                            n: data.notes.length,
                            density: (data.notes.length / data.lengthSec).toFixed(1),
                        })
                      : "—",
              ],
              [t("midi_info_expression"), String(data.expression.length)],
              /*
               * 音高参考的两行只在角色是 pitch_reference 时出现：普通 MIDI Take
               * 上显示"最高音"只会让用户以为自己已经转了。
               */
              ...(data.pitchSource?.enabled === true
                  ? ([
                        [
                            t("midi_pitch_source_flatten"),
                            t(
                                data.pitchSource.options.flatten === "lowest"
                                    ? "midi_pitch_source_lowest"
                                    : "midi_pitch_source_highest",
                            ),
                        ],
                        [
                            t("midi_pitch_source_channels"),
                            pitchSourceMaskLabel(data.pitchSource.options, { t, tVars }),
                        ],
                        [
                            t("midi_pitch_source_fill_gaps"),
                            data.pitchSource.options.fillGaps
                                ? t("midi_pitch_source_on")
                                : t("midi_pitch_source_off"),
                        ],
                    ] as Array<[string, string]>)
                  : []),
          ]
        : [];

    return (
        <AppDialog
            open
            onOpenChange={(next) => {
                if (!next) onClose();
            }}
            title={t("midi_info")}
            size="md"
            actions={[{ id: "close", label: t("close"), onClick: onClose }]}
        >
            {!data ? (
                <div className="text-qt-xs text-qt-text-muted">{t("midi_info_empty")}</div>
            ) : (
                <div className="flex flex-col gap-2 text-qt-xs">
                    <div className="grid grid-cols-2 gap-x-3 gap-y-1">
                        {rows.map(([label, value]) => (
                            <React.Fragment key={label}>
                                <span className="text-qt-text-muted">{label}</span>
                                <span>{value}</span>
                            </React.Fragment>
                        ))}
                        {/*
                         * 原长是**唯一**一个可以从这里改的内容属性。
                         *
                         * 【为什么它不该只读】"这条 MIDI 到底多长"决定循环周期与
                         * 导出长度，而它此前只以只读形式出现 —— 用户能看见、不能改，
                         * 于是"片段明明 20 秒，为什么第 4 秒之后就没声了"永远解释不通。
                         */}
                        <span className="text-qt-text-muted">{t("midi_info_content_length")}</span>
                        <Flex align="center" gap="1">
                            <AppNumberField
                                value={data.lengthSec}
                                unit="seconds"
                                min={MIDI_TAKE_LENGTH.min}
                                max={MIDI_TAKE_LENGTH.max}
                                width={96}
                                ariaLabel={t("midi_info_content_length")}
                                onCommit={(next) => commitTakeLength(next)}
                            />
                            <span className="text-qt-text-muted">
                                {formatDuration(data.lengthSec)}
                            </span>
                        </Flex>
                    </div>
                    {data.tempoMap.length > 0 ? (
                        <div>
                            <div className="mb-1 text-qt-text-muted">{t("midi_info_tempo")}</div>
                            <div className="flex flex-col gap-0.5">
                                {data.tempoMap.slice(0, 32).map((point, index) => (
                                    <span key={index}>
                                        {tVars("midi_info_tempo_point", {
                                            time: at(point.timeSec),
                                            bpm: point.bpm.toFixed(2),
                                        })}
                                    </span>
                                ))}
                            </div>
                        </div>
                    ) : null}
                    {data.timeSignatures.length > 0 ? (
                        <div>
                            <div className="mb-1 text-qt-text-muted">
                                {t("midi_info_time_signature")}
                            </div>
                            <div className="flex flex-col gap-0.5">
                                {data.timeSignatures.slice(0, 32).map((entry, index) => (
                                    <span key={index}>
                                        {tVars("midi_info_time_signature_point", {
                                            time: at(entry.timeSec),
                                            numerator: entry.numerator,
                                            denominator: entry.denominator,
                                        })}
                                    </span>
                                ))}
                            </div>
                        </div>
                    ) : null}
                    {data.keySignatures.length > 0 ? (
                        <div>
                            <div className="mb-1 text-qt-text-muted">
                                {t("midi_info_key_signature")}
                            </div>
                            <div className="flex flex-col gap-0.5">
                                {data.keySignatures.slice(0, 32).map((entry, index) => (
                                    <span key={index}>
                                        {tVars("midi_info_key_point", {
                                            time: at(entry.timeSec),
                                            accidentals:
                                                entry.sharpsFlats > 0
                                                    ? "+" + String(entry.sharpsFlats)
                                                    : String(entry.sharpsFlats),
                                            mode: entry.minor
                                                ? t("midi_info_minor")
                                                : t("midi_info_major"),
                                        })}
                                    </span>
                                ))}
                            </div>
                        </div>
                    ) : null}
                </div>
            )}
        </AppDialog>
    );
}
