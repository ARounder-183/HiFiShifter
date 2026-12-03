/**
 * 控制器行的**唯一 y 轴**：画布参考线、左列标签、命中反算共用。
 *
 * 旧标尺是 `flex flex-1 justify-between`，从 20px 标签按钮之后开始排；画布却
 * 按整行高、6px 内边距画。高度越小，两套坐标差得越多。现在标签位置由
 * `midiLaneValueToY` 直接算出，DOM 不再参与分配。
 */
import type { MidiLaneSource } from "../../../features/midiEditor/lanes";
import { midiLaneValueAtY, midiLaneValueToY, midiLaneReferenceValues } from "./midiLaneModel";

export interface MidiLaneScaleLabel {
    readonly value: number;
    readonly text: string;
    /** 标签**中心**的 y（CSS px）。 */
    readonly yPx: number;
    readonly anchor: "top" | "middle" | "bottom";
}

export interface MidiLaneAxis {
    readonly heightPx: number;
    readonly usableTopPx: number;
    readonly usableBottomPx: number;
    readonly valueToY: (source: MidiLaneSource, value: number) => number;
    readonly yToValue: (source: MidiLaneSource, y: number) => number;
    readonly labels: (
        source: MidiLaneSource,
        textOf: (value: number) => string,
    ) => readonly MidiLaneScaleLabel[];
}

const LABEL_LINE_HEIGHT_PX = 12;
const THREE_LABEL_MIN_HEIGHT_PX = 56;
const TEXT_MIN_HEIGHT_PX = 32;

/** 由行高构造一套投影。 */
export function createMidiLaneAxis(heightPx: number): MidiLaneAxis {
    const height = Math.max(1, Number.isFinite(heightPx) ? heightPx : 1);
    return {
        heightPx: height,
        usableTopPx: 0,
        usableBottomPx: height,
        valueToY: (source, value) => midiLaneValueToY(source, value, height),
        yToValue: (source, y) => midiLaneValueAtY(source, y, height),
        labels: (source, textOf) => {
            if (height < TEXT_MIN_HEIGHT_PX) return [];
            const values = midiLaneReferenceValues(source);
            const three = height >= THREE_LABEL_MIN_HEIGHT_PX;
            const selected = three ? values : [values[0]!, values[values.length - 1]!];
            const raw = selected.map((value, index) => {
                const y = midiLaneValueToY(source, value, height);
                const top = Math.max(
                    0,
                    Math.min(height - LABEL_LINE_HEIGHT_PX, y - LABEL_LINE_HEIGHT_PX / 2),
                );
                return {
                    value,
                    text: textOf(value),
                    yPx: top + LABEL_LINE_HEIGHT_PX / 2,
                    anchor:
                        index === 0 ? "top" : index === selected.length - 1 ? "bottom" : "middle",
                } as const;
            });
            /*
             * 3 个标签若文本矩形相交，降为两端两项：宁可少一个中间刻度，
             * 也不要两个数字压在一起。
             */
            if (three && raw.length === 3) {
                const sorted = [...raw].sort((a, b) => a.yPx - b.yPx);
                for (let index = 1; index < sorted.length; index += 1) {
                    if (sorted[index]!.yPx - sorted[index - 1]!.yPx < LABEL_LINE_HEIGHT_PX) {
                        return [raw[0]!, raw[raw.length - 1]!];
                    }
                }
            }
            return raw;
        },
    };
}
