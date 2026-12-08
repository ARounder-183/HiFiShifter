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

import { AppDialog } from "../../../ui";
import {
    formatCursorUnit,
    formatDurationUnit,
    type TimeFormatContext,
    type TimeUnit,
} from "../timeline/timeFormat";
import { pitchSourceMaskLabel } from "../../../features/midiEditor/pitchSource";
import type { ClipConsumption } from "../../../features/timeline/clipConsumption";
import type { MidiTakeSnapshot } from "../../../features/midiEditor/types";
import type { MidiText } from "./midiTransformScope";

export interface MidiInfoDialogProps extends MidiText {
    readonly data: MidiTakeSnapshot["data"] | null;
    /**
     * 片段长度（`clip.lengthSec`）；没有绑定片段时为 null。
     *
     * 【为什么两个长度都要显示】它们从本轮开始是**两个数**（I14）：片段长度决定
     * 时间轴上的矩形宽度与播放区间，内容长度是 take 里最后一个音符的结束时间。
     * 旧实现只显示后者却把它叫"长度"，于是"片段明明更长，为什么显示 8.0 秒"
     * 永远解释不通。
     */
    readonly itemLengthSec: number | null;
    /**
     * 这条 take 怎么被片段消费（播放范围 / 圈数 / 速率 / 倒放 / Loop）。
     *
     * 【为什么信息面板要它】用户在这里问的是"为什么光标会回绕 / 为什么这段不响"。
     * 只写两个长度回答不了：**播放窗口**才是"这条片段播 take 的哪一段"，
     * 而圈数与速率是"播几遍 / 多快"。草稿态没有消费描述（`null` ⇒ 五行都是 `—`）。
     */
    readonly consumption: ClipConsumption | null;
    readonly primaryTimeUnit: TimeUnit;
    readonly timeContext: TimeFormatContext;
    readonly onClose: () => void;
}

export function MidiInfoDialog({
    data,
    itemLengthSec,
    consumption,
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

              /*
               * 内容长度：**只读**，紧挨着片段长度。
               *
               * 【为什么这里不能再改】它是信息对话框 —— 整张表 13 行全是"这条 take
               * 是什么"的事实，只有这一行曾经是个输入框。写入口只有两个（工具条
               * 字段、标尺手柄），第三个入口意味着"同一个数有三个归属地"。
               *
               * 【为什么两行必须并排】它们是**两个数**（I14）：片段长度是时间轴上的
               * 矩形宽度，内容长度是内容自己的总长 / 循环周期。并排放，差值一眼可见。
               */
              [
                  t("midi_info_content_length"),
                  tVars("midi_info_duration", {
                      value: formatDurationUnit(primaryTimeUnit, data.lengthSec, timeContext),
                  }),
              ],
              /*
               * 播放事实五行（I303）：范围 / 圈数 / 速率 / 倒放 / Loop。
               *
               * 【为什么在"长度"之后、"BPM"之前】它们解释的是上两行：片段长度与内容
               * 长度不相等时，用户接着要问的就是"那到底播哪一段、播几遍"。
               */
              [
                  t("midi_info_play_range"),
                  consumption
                      ? at(consumption.passStartSec) + " – " + at(consumption.passEndSec)
                      : "—",
              ],
              [
                  t("midi_info_laps"),
                  consumption && consumption.laps > 1 ? "×" + String(consumption.laps) : "—",
              ],
              [t("midi_info_rate"), consumption ? "×" + consumption.rate.toFixed(2) : "—"],
              [
                  t("midi_info_reversed"),
                  consumption ? t(consumption.reversed ? "midi_info_yes" : "midi_info_no") : "—",
              ],
              [
                  t("midi_info_loop"),
                  consumption ? t(consumption.loop ? "midi_info_yes" : "midi_info_no") : "—",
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
                <div className="hs-type-caption">{t("midi_info_empty")}</div>
            ) : (
                <div className="flex flex-col gap-2 text-qt-xs">
                    {/*
                     * 两个长度的**区别**写在表下：并排放只能让差值可见，说清"它们
                     * 各自是什么"还需要一句话（见 `midi_info_length_hint`）。
                     */}
                    <div className="grid grid-cols-2 gap-x-3 gap-y-1">
                        {rows.map(([label, value]) => (
                            <React.Fragment key={label}>
                                <span className="text-qt-text-muted">{label}</span>
                                <span>{value}</span>
                            </React.Fragment>
                        ))}
                    </div>
                    <p className="hs-type-caption m-0">{t("midi_info_length_hint")}</p>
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
