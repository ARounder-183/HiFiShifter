/**
 * 悬停读数只说话符自己的事实。
 *
 * 【要钉死什么】它曾经会追加一句「不在播放范围」—— 那个判断读的是片段取用窗口，
 * 于是同一枚音符在 Slip 之后会突然变成「不播」，而画布一个像素都没变。读数不回答
 * 「这条片段会不会播到它」：那是时间轴的问题。
 */
import { describe, expect, it } from "vitest";

import { midiNoteHoverLines } from "./midiNoteHover";
import type { MidiNote } from "../../../features/midiEditor/types";

const note: MidiNote = {
    note: 60,
    startSec: 1,
    endSec: 1.5,
    velocity: 100,
    releaseVelocity: 0,
    channel: 0,
    muted: false,
};

const args = {
    note,
    formatPosition: (sec: number) => sec.toFixed(3) + "s",
    formatDuration: (sec: number) => sec.toFixed(3) + "s",
    t: (key: string) => key,
    tVars: (key: string, vars: Record<string, string | number>) =>
        key + ":" + Object.values(vars).join("|"),
};

describe("音符悬停读数", () => {
    it("两行：音高/力度/通道 + 起点/时长", () => {
        const lines = midiNoteHoverLines(args);
        expect(lines.line1).toContain("C4");
        expect(lines.line1).toContain("100");
        expect(lines.line1).toContain("1");
        expect(lines.line2).toContain("1.000s");
        expect(lines.line2).toContain("0.500s");
    });

    it("静音会追加标注", () => {
        const lines = midiNoteHoverLines({ ...args, note: { ...note, muted: true } });
        expect(lines.line2).toContain("midi_readout_muted");
    });

    it("★ 读数里没有「播放范围」这一句（窗口不是编辑器的知识）", () => {
        const lines = midiNoteHoverLines({ ...args, note: { ...note, muted: true } });
        expect(lines.line2).not.toContain("midi_readout_beyond");
        // 静音是唯一允许的附加状态：再多一条就说明有人又把窗口判定挂回来了。
        expect(lines.line2.match(/midi_detail_pair:/g) ?? []).toHaveLength(1);
    });
});
