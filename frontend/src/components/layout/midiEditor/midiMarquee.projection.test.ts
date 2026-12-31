// @vitest-environment node
/**
 * 框选的**竖直投影**（F-01；浏览器门禁 G-MARQUEE-ROW 的纯函数部分）。
 *
 * # 缺陷
 *
 * 框选锚点来自 `pitchAtY`，是**连续音高**（行内某点 = `p + 1 - f`）。旧绘制把它
 * 传给 `rowTopAtPitch` —— 那个函数内部再 `+1`（它只接受整数行）。两者不是逆函数：
 * `rowTopAtPitch(pitchAtY(y))` 恒等于 `y - rowHeight`，于是画出来的框整体上移
 * **整整一行**（= 一个半音），与用户报告的偏移量完全一致。
 *
 * 框的**高度**是对的，只有位置错，所以肉眼很难归因：用户读到的是"选区向下偏一个
 * 半音"—— 因为框上移了，而选中的音符（由内容坐标算）没动。
 *
 * # 契约
 *
 * 1. `yOfPitch` 与 `pitchAtY` 严格互逆（任意 `f`）；
 * 2. 框的上下边**就是**指针的 y（同一帧、同一投影）；
 * 3. 选中的音符是框覆盖到的那些行（`[note, note + 1)` 与音高区间相交）。
 */
import { describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import { hitNotesInContentRect } from "./midiHitTest";
import {
    MIDI_DEFAULT_PX_PER_SEC,
    pitchAtY,
    rowTopAtPitch,
    yOfPitch,
    type MidiViewport,
} from "./midiViewport";

const ROW = 12;

function view(): MidiViewport {
    return {
        pxPerSec: MIDI_DEFAULT_PX_PER_SEC,
        scrollLeftPx: 0,
        scrollTopPx: 0,
        documentWidthPx: 1000,
        contentWidthPx: 1000,
        paddedContentWidthPx: 1400,
        rowHeightPx: ROW,
        viewportWidthPx: 800,
        viewportHeightPx: 600,
    };
}

function note(pitch: number): MidiNote {
    return {
        startSec: 0,
        endSec: 1,
        note: pitch,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
}

/** 指针落在音高 `pitch` 所在行、行内比例 `f`（0 = 行底，1 = 行顶）处。 */
function pointerY(v: MidiViewport, pitch: number, f: number): number {
    return yOfPitch(v, pitch + 1 - f);
}

describe("yOfPitch / pitchAtY 互逆", () => {
    it("任意行内比例都精确往返（这是框选能用 yOfPitch 的唯一理由）", () => {
        const v = view();
        for (const pitch of [0, 36, 60, 72, 127]) {
            for (const f of [0, 0.25, 0.5, 0.75, 0.999]) {
                const y = pointerY(v, pitch, f);
                expect(pitchAtY(v, y)).toBeCloseTo(pitch + 1 - f, 9);
                expect(yOfPitch(v, pitchAtY(v, y))).toBeCloseTo(y, 9);
            }
        }
    });

    it("rowTopAtPitch 只接受整数行：连续值被再抬整整一行", () => {
        const v = view();
        // 与 f 无关：偏移恒为一行 —— 用户看到的"正好一个半音"就是这个数。
        for (const f of [0, 0.25, 0.5, 0.75, 1]) {
            const y = pointerY(v, 60, f);
            expect(rowTopAtPitch(v, pitchAtY(v, y))).toBeCloseTo(y - ROW, 9);
        }
        // 整数音高也一样（行底传入时抬到本行顶，仍然是上方一行）。
        expect(rowTopAtPitch(v, 60)).toBeCloseTo(yOfPitch(v, 61), 9);
        expect(yOfPitch(v, 61)).toBeCloseTo(yOfPitch(v, 60) - ROW, 9);
    });
});

describe("框的上下边等于指针的 y", () => {
    it("从行 60 的 1/4 拖到行 64 的 3/4：框边与指针逐像素重合", () => {
        const v = view();
        const y0 = pointerY(v, 60, 0.25);
        const y1 = pointerY(v, 64, 0.75);
        const top = yOfPitch(v, pitchAtY(v, y0));
        const bottom = yOfPitch(v, pitchAtY(v, y1));
        expect(Math.abs(top - y0)).toBeLessThanOrEqual(1e-9);
        expect(Math.abs(bottom - y1)).toBeLessThanOrEqual(1e-9);
    });

    it("选中的是框覆盖到的行：60..64，不是 61..65", () => {
        const v = view();
        const lowPitch = pitchAtY(v, pointerY(v, 60, 0.25));
        const highPitch = pitchAtY(v, pointerY(v, 64, 0.75));
        const notes = [58, 59, 60, 61, 62, 63, 64, 65, 66].map(note);
        const picked = hitNotesInContentRect({
            notes,
            startSec: -1,
            endSec: 2,
            lowPitch,
            highPitch,
        }).map((index) => notes[index]!.note);
        expect(picked).toEqual([60, 61, 62, 63, 64]);
    });

    it("行顶起笔时不多选上一行（旧实现最明显的一档）", () => {
        const v = view();
        // 行 60 的**顶部**：连续音高恰为 60 + 1 = 61 的下缘。
        const lowPitch = pitchAtY(v, pointerY(v, 60, 0.999));
        const highPitch = pitchAtY(v, pointerY(v, 62, 0.5));
        const notes = [59, 60, 61, 62, 63].map(note);
        const picked = hitNotesInContentRect({
            notes,
            startSec: -1,
            endSec: 2,
            lowPitch,
            highPitch,
        }).map((index) => notes[index]!.note);
        expect(picked).toEqual([60, 61, 62]);
    });
});
