import { describe, expect, it } from "vitest";

import {
    clampChannelMask,
    clampNoteVelocity,
    clampPitchValue,
    MIDI_ALL_CHANNELS,
    MIDI_NOTE_VELOCITY_MIN,
} from "./clamps";
import { MIDI_GRID_SIZE_CHOICES, isMidiGridChoice } from "./settings";
import { scaleVelocities } from "./velocity";

/*
 * 这一组钉的是"**一个物理量只有一个夹取**"（I209）。
 *
 * 每一条都对着一个实测过的分歧：同一枚音符走两条路径得到两个值，而没有任何
 * 断言会发现它 —— 因为两条路径各自的测试都只验证自己那一半。
 */

describe("力度只有一个夹取：0..127（显式动作可以到 0）", () => {
    it("低于下界的一律抬到 0", () => {
        expect(clampNoteVelocity(0)).toBe(MIDI_NOTE_VELOCITY_MIN);
        expect(clampNoteVelocity(-5)).toBe(0);
        expect(clampNoteVelocity(-0.4)).toBe(0);
    });

    it("上界是 127，并且取整", () => {
        expect(clampNoteVelocity(200)).toBe(127);
        expect(clampNoteVelocity(127.4)).toBe(127);
        expect(clampNoteVelocity(126.6)).toBe(127);
    });

    it("非有限值取最安静的那一个", () => {
        expect(clampNoteVelocity(Number.NaN)).toBe(0);
        expect(clampNoteVelocity(Number.POSITIVE_INFINITY)).toBe(0);
    });

    /*
     * 【为什么下界是 0 而不是 1】上一版计划写的是 1，理由是"力度 0 = note-off，
     * 会让音符看得见但永远不响"。而仓库里已有一条**明确的反向决定**（带测试）：
     * 拖到地板 / 按 Home 是显式动作，用户有权把一枚音符压到最轻。
     *
     * 真正的缺陷不是下界取 1 还是 0，而是**同一个字段有两个下界**。现在域只有
     * 一个（0..127），"缩放不能删音符"这条纪律留在 `scaleVelocities` 自己身上
     * （它保 1 的下限）—— 两件事分开之后，同一枚音符不再有两条路径两个值。
     */
    it("缩放仍然不删音符（那条纪律留在 scaleVelocities 自己身上）", () => {
        const scaled = scaleVelocities(
            [
                {
                    startSec: 0,
                    endSec: 1,
                    note: 60,
                    velocity: 1,
                    channel: 0,
                    muted: false,
                    releaseVelocity: 0,
                },
            ],
            [0],
            10,
        );
        expect(scaled[0]!.velocity).toBe(1);
    });
});

describe("音高只有一个夹取：0..127 且取整", () => {
    it("四舍五入到键号", () => {
        expect(clampPitchValue(60.6)).toBe(61);
        expect(clampPitchValue(60.4)).toBe(60);
    });

    it("夹到 MIDI 的 128 个键", () => {
        expect(clampPitchValue(-1)).toBe(0);
        expect(clampPitchValue(128)).toBe(127);
        expect(clampPitchValue(Number.NaN)).toBe(0);
    });
});

describe("16 位掩码只有一个夹取：坏值 ⇒ 全部通道", () => {
    it("非有限值 ⇒ 全部通道（宁可多看见，不要静默消失）", () => {
        expect(clampChannelMask(Number.NaN)).toBe(MIDI_ALL_CHANNELS);
        expect(clampChannelMask(undefined)).toBe(MIDI_ALL_CHANNELS);
        expect(clampChannelMask("nonsense")).toBe(MIDI_ALL_CHANNELS);
    });

    it("负数 ⇒ 0；超出 16 位 ⇒ 饱和到 0xffff", () => {
        expect(clampChannelMask(-3)).toBe(0);
        expect(clampChannelMask(0x1_0003)).toBe(MIDI_ALL_CHANNELS);
        expect(clampChannelMask(3)).toBe(3);
    });
});

describe("网格词表只有一份：UI 能选出的值 = 归一化接受的值", () => {
    it("13 档，全部被归一化接受", () => {
        expect(MIDI_GRID_SIZE_CHOICES.length).toBe(13);
        for (const grid of MIDI_GRID_SIZE_CHOICES) expect(isMidiGridChoice(grid)).toBe(true);
    });

    it("session 有但 MIDI 控件没有的划分被拒绝（否则下拉框会显示空白）", () => {
        // 1/1d、1/2t 在 session 的 21 档里，但不在 MIDI 的 13 档里。
        expect(isMidiGridChoice("1/1d")).toBe(false);
        expect(isMidiGridChoice("1/2t")).toBe(false);
        expect(isMidiGridChoice("nonsense")).toBe(false);
        expect(isMidiGridChoice(null)).toBe(false);
    });
});
