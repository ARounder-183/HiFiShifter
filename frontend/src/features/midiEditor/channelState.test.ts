/**
 * 通道三列模型（I305）：一个模型，三列，两个袋子。
 *
 * 【为什么值得单测】"改'看'不该顺手发一次 IPC"是一条**结构**判据：它决定
 * `patchChannelState` 返回的两个袋子里哪个是空的。写错的表现不是崩溃，而是
 * 每次改可见性都多发一次试听 IPC —— 用户看到的是"通道按钮偶尔卡一下"。
 */
import { describe, expect, it } from "vitest";

import { MIDI_CHANNEL_ALL } from "./channels";
import { midiChannelStateOf, midiChannelStateSummary, patchChannelState } from "./channelState";

const STATE = midiChannelStateOf({
    previewChannels: 0b0000_0000_0000_0011,
    visibleChannels: 0b0000_0000_0000_0111,
    defaultChannel: 2,
});

describe("midiChannelStateOf", () => {
    it("三列各自从自己的来源取（听读快照，看 / 写读设置）", () => {
        expect(STATE).toEqual({ audible: 3, visible: 7, write: 2 });
    });

    it('草稿态没有快照：听按"全部通道"处理（宁可多响，不要静默一半）', () => {
        expect(
            midiChannelStateOf({ previewChannels: null, visibleChannels: 0, defaultChannel: 0 }),
        ).toEqual({
            audible: MIDI_CHANNEL_ALL,
            visible: 0,
            write: 0,
        });
    });

    it("坏值有确定答案（掩码夹到 16 位，通道号夹到 0–15）", () => {
        const state = midiChannelStateOf({
            previewChannels: Number.NaN,
            visibleChannels: 0x1_0001,
            defaultChannel: 99,
        });
        expect(state.audible).toBe(MIDI_CHANNEL_ALL);
        expect(state.visible).toBe(MIDI_CHANNEL_ALL);
        expect(state.write).toBe(15);
    });
});

describe("patchChannelState", () => {
    it('改"看"只产出 settings（不发 IPC）', () => {
        const patch = patchChannelState(STATE, { visible: 0b1111 });
        expect(patch.settings).toEqual({ visibleChannels: 0b1111 });
        expect(patch.preview).toEqual({});
    });

    it('改"听"只产出 preview（不写 UI 设置）', () => {
        const patch = patchChannelState(STATE, { audible: 0b1111 });
        expect(patch.preview).toEqual({ channels: 0b1111 });
        expect(patch.settings).toEqual({});
    });

    it('改"写"落在 settings，且夹在 0–15', () => {
        expect(patchChannelState(STATE, { write: 9 }).settings).toEqual({ defaultChannel: 9 });
        expect(patchChannelState(STATE, { write: 99 }).settings).toEqual({ defaultChannel: 15 });
        expect(patchChannelState(STATE, { write: -3 }).settings).toEqual({ defaultChannel: 0 });
    });

    it("值没变时两个袋子都是空的（不产生空写入）", () => {
        expect(patchChannelState(STATE, { visible: STATE.visible })).toEqual({
            settings: {},
            preview: {},
        });
    });

    it("一次改两列：各自进各自的袋子", () => {
        const patch = patchChannelState(STATE, { audible: 1, visible: 2 });
        expect(patch.settings).toEqual({ visibleChannels: 2 });
        expect(patch.preview).toEqual({ channels: 1 });
    });
});

describe("midiChannelStateSummary", () => {
    it("三种边界各有各的说法", () => {
        expect(midiChannelStateSummary(MIDI_CHANNEL_ALL)).toBe("all");
        expect(midiChannelStateSummary(0)).toBe("none");
        expect(midiChannelStateSummary(0b101)).toBe("some");
    });
});
