/**
 * 自动交叉淡化只服务音频：MIDI Clip 不得参与**任何**计算。
 *
 * 回归场景：一条音频、一条 MIDI、再一条音频首尾相邻。MIDI 夹在中间时，
 * 旧实现会把两侧音频都当成与它"重叠"，于是编辑任意一条音频都会给另一条
 * 写出 1 秒的 auto fade；编辑 MIDI 本身甚至会给相邻音频也加 fade。
 */
import { describe, expect, test } from "vitest";

import { computeAutoCrossfadeUpdates, computeInitialCrossfadeSides } from "./autoCrossfade";

const clips = [
    { id: "a", trackId: "t", startSec: 0, lengthSec: 2 },
    {
        id: "m",
        trackId: "t",
        startSec: 1,
        lengthSec: 2,
        midiContentKind: "midi_take",
        midiTakeNoteCount: 1,
    },
    { id: "b", trackId: "t", startSec: 2, lengthSec: 2 },
];

const session = { clips } as never;

describe("auto crossfade × MIDI", () => {
    test("MIDI 夹在两条音频之间不制造交叉淡化", () => {
        expect(computeAutoCrossfadeUpdates(session, ["a"])).toEqual([]);
        expect(computeAutoCrossfadeUpdates(session, ["b"])).toEqual([]);
    });

    test("编辑 MIDI Clip 本身不写任何 auto fade", () => {
        expect(computeAutoCrossfadeUpdates(session, ["m"])).toEqual([]);
    });

    test("编辑前受影响侧也不把 MIDI 当成交叉对象", () => {
        const sides = computeInitialCrossfadeSides(clips, ["a"]);
        expect(sides.a).toEqual({ fadeIn: false, fadeOut: false });
        expect(sides.m).toBeUndefined();
    });
});
