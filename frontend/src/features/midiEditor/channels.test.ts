/**
 * 通道工具：16 位掩码与"选区出现过的通道"（I25 的一半）。
 *
 * 【为什么值得一条专门测试】`selectionChannelsOf` 是"菜单灰不灰"与"命令做什么"
 * 共用的那一个数组。旧模型在 `useMemo` 里依赖两个**身份恒定**的 ref 读取器，
 * 于是选区变了、数组不变 —— 菜单一直灰着，快捷键却真的动手。
 */
import { describe, expect, it } from "vitest";

import {
    MIDI_CHANNEL_ALL,
    countChannels,
    midiChannelBit,
    selectionChannelsOf,
    toggleChannelBit,
} from "./channels";

describe("selectionChannelsOf", () => {
    it("去重并升序：与 16 位矩阵的位序一致", () => {
        expect(selectionChannelsOf([{ channel: 5 }, { channel: 2 }, { channel: 5 }])).toEqual([
            2, 5,
        ]);
    });

    it("空选区给空数组（不是全通道）", () => {
        expect(selectionChannelsOf([])).toEqual([]);
    });

    /*
     * 这条就是 G-SELECTION-CHANNELS-LIVE 的纯函数形态：**内容不变、只换选区**，
     * 结果必须跟着变。旧实现挂掉的正是这一条 —— 它读的是 ref，内容没变它就
     * 认为什么都不必重算。
     */
    it("不换内容、只换选区：通道跟着选区走", () => {
        const notes = [{ channel: 2 }, { channel: 2 }, { channel: 2 }, { channel: 5 }];
        expect(selectionChannelsOf(notes.slice(0, 3))).toEqual([2]);
        expect(selectionChannelsOf([notes[3]!])).toEqual([5]);
        expect(selectionChannelsOf(notes)).toEqual([2, 5]);
    });
});

describe("掩码位", () => {
    it("越界的通道不污染掩码", () => {
        expect(midiChannelBit(-1)).toBe(0);
        expect(midiChannelBit(16)).toBe(0);
        expect(midiChannelBit(0)).toBe(1);
        expect(midiChannelBit(15)).toBe(1 << 15);
    });

    it("翻转一位两次回到原值，且始终夹在 16 位内", () => {
        const once = toggleChannelBit(MIDI_CHANNEL_ALL, 3);
        expect(once & (1 << 3)).toBe(0);
        expect(toggleChannelBit(once, 3)).toBe(MIDI_CHANNEL_ALL);
        expect(toggleChannelBit(MIDI_CHANNEL_ALL, 40)).toBe(MIDI_CHANNEL_ALL);
    });
});
describe("countChannels", () => {
    it("数的是亮的位，不是位数上限", () => {
        expect(countChannels(0xffff)).toBe(16);
        expect(countChannels(0)).toBe(0);
        expect(countChannels(0b101)).toBe(2);
    });

    it("越界与非法值不产生假数（掩码先夹到 16 位）", () => {
        expect(countChannels(-1)).toBe(16);
        expect(countChannels(0x1ffff)).toBe(16);
        expect(countChannels(Number.NaN)).toBe(0);
    });
});
