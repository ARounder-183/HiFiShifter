/**
 * 键盘音名的**唯一**生成器（参数编辑器与 MIDI 卷帘共用）。
 *
 * # 为什么要抽出来
 *
 * 两个面板各写一套标签规则时，最先分叉的不是字号而是**规则本身**：参数编辑器给
 * 每个白键与黑键都写音名、C 用强调色加粗；MIDI 卷帘只写了 C（`LABEL_PITCHES`），
 * 于是同一个应用里两架"钢琴"长得不一样 —— 用户一眼就能看出这是拼上去的。
 *
 * # 规则（与 `render.ts` 的既有观感一致）
 *
 * - 每个键都写音名（`midiToLabel`：C4 / F#3 …）；
 * - 黑键 9px、白键 10px、C 加粗 10px；
 * - 黑键文字贴左缘 3px、白键 4px（黑键更窄，靠右会压到键缝）；
 * - 键高 < 6px 不画（否则相邻两行会叠在一起）。
 *
 * 坐标是**轴列视口坐标**（x 从轴列左缘起、y 为视口 y），与键盘几何同一套。
 */

import { isBlackKey } from "../../../../../features/midiEditor/types";
import { midiToLabel } from "../../utils";
import type { TextRequest } from "../glyph/pianoRollGlyphs";
import type { Rgba } from "../../../renderKernel/instanceTypes";

/** 键高低于它就不画音名（相邻行会重叠）。 */
export const KEYBOARD_LABEL_MIN_KEY_HEIGHT_PX = 6;

export interface KeyboardLabelArgs {
    /** 可见音高范围（含端点，已夹到 0..127）。 */
    readonly lowPitch: number;
    readonly highPitch: number;
    readonly heightPx: number;
    /** 音高 p 所在行的**上缘** y（与键盘矩形同一投影）。 */
    readonly valueToY: (pitch: number) => number;
    readonly fontFamily: string;
    readonly colors: {
        readonly whiteKeyLabel: Rgba;
        readonly blackKeyLabel: Rgba;
        readonly cLabel: Rgba;
    };
}

/**
 * 生成键盘音名请求。
 *
 * @returns 文字请求序列（视口坐标、middle 基线、左对齐）。
 */
export function buildKeyboardLabelRequests(args: KeyboardLabelArgs): TextRequest[] {
    const requests: TextRequest[] = [];
    const low = Math.max(0, Math.min(127, Math.floor(args.lowPitch)));
    const high = Math.max(low, Math.min(127, Math.ceil(args.highPitch)));
    const family = args.fontFamily;
    for (let midi = low; midi <= high; midi += 1) {
        const top = args.valueToY(midi);
        const bottom = args.valueToY(midi + 1);
        const keyTop = Math.min(top, bottom);
        const keyHeight = Math.abs(bottom - top);
        if (keyHeight < KEYBOARD_LABEL_MIN_KEY_HEIGHT_PX) continue;
        if (keyTop + keyHeight < 0 || keyTop > args.heightPx) continue;
        const black = isBlackKey(midi);
        const pitchClass = ((midi % 12) + 12) % 12;
        requests.push({
            text: midiToLabel(midi),
            fontKey: black
                ? `9px ${family}`
                : pitchClass === 0
                  ? `bold 10px ${family}`
                  : `10px ${family}`,
            x: black ? 3 : 4,
            y: keyTop + keyHeight / 2,
            align: "left",
            baseline: "middle",
            rgba: black
                ? args.colors.blackKeyLabel
                : pitchClass === 0
                  ? args.colors.cLabel
                  : args.colors.whiteKeyLabel,
        });
    }
    return requests;
}
