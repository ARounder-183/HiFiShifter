/**
 * 音高来源命令的**可逆性**（报告 3）。
 *
 * 这里不测"菜单长什么样"，只测**写出去的那一次调用**：
 * - 关闭来源 = 只发 `enabled: false`（规则一个字节都不动）；
 * - 重新打开 = 只发 `enabled: true`（不需要选区，也不需要重新猜规则）；
 * - 改规则 = `options` + `enabled: true`（一次点击一个撤销步）。
 */
import { beforeEach, describe, expect, it, vi } from "vitest";

import { togglePitchSource, setPitchSourceFlatten } from "./midiCommandActions";
import type { MidiCommandContext } from "./midiCommandActions";
import type { MidiPitchSourceState } from "../../../features/midiEditor/pitchSource";

const { setMidiPitchSource } = vi.hoisted(() => ({
    setMidiPitchSource: vi.fn(async (..._args: unknown[]) => ({ ok: true })),
}));

vi.mock("../../../services/api/params", () => ({
    paramsApi: { setMidiPitchSource },
}));

function context(pitchSource: MidiPitchSourceState): MidiCommandContext {
    return {
        clip: { id: "clip-1" } as never,
        takeId: "take-1",
        dispatch: async () => undefined,
        refreshTake: async () => undefined,
        showError: () => undefined,
        /*
         * 成功也要发言（I706 的唯一例外）：参考的结果在画布之外，不给一句话用户
         * 无法确认。这里只断言"它被调用了"，文案由词典门禁保证。
         */
        showNotice: () => undefined,
        t: (key: string) => key,
        tVars: (key: string) => key,
        snapshotRef: { current: { pitchSource, contentHash: "hash-1" } as never },
        selectionChannels: [2],
        // 参与音符数由 countParticipatingNotes 算；这里只要一份非空的音符表。
        baseNotes: () => [
            {
                startSec: 0,
                endSec: 1,
                note: 60,
                velocity: 100,
                channel: 2,
                muted: false,
                releaseVelocity: 0,
            },
        ],
    } as unknown as MidiCommandContext;
}

const OPTIONS = { channels: 1 << 2, flatten: "lowest", fillGaps: true } as const;

beforeEach(() => {
    setMidiPitchSource.mockClear();
});

describe("togglePitchSource", () => {
    it("关闭：只翻开关，规则原样保留", async () => {
        await togglePitchSource(context({ enabled: true, options: OPTIONS }));
        expect(setMidiPitchSource).toHaveBeenCalledTimes(1);
        const update = setMidiPitchSource.mock.calls[0]![2] as Record<string, unknown>;
        expect(update).toEqual({ enabled: false });
    });

    it("重新打开：规则仍是关闭前那一份（不读选区）", async () => {
        await togglePitchSource(context({ enabled: false, options: OPTIONS }));
        const update = setMidiPitchSource.mock.calls[0]![2] as Record<string, unknown>;
        expect(update).toEqual({ enabled: true });
    });

    it("开关翻转两次回到初值（可逆）", async () => {
        const state: MidiPitchSourceState = { enabled: false, options: OPTIONS };
        await togglePitchSource(context(state));
        expect((setMidiPitchSource.mock.calls[0]![2] as { enabled: boolean }).enabled).toBe(true);
        await togglePitchSource(context({ enabled: true, options: OPTIONS }));
        expect((setMidiPitchSource.mock.calls[1]![2] as { enabled: boolean }).enabled).toBe(false);
    });
});

describe("setPitchSourceFlatten", () => {
    it("改规则 = 以这条规则打开（同时发 options 与 enabled）", async () => {
        await setPitchSourceFlatten(context({ enabled: false, options: OPTIONS }), "highest");
        const update = setMidiPitchSource.mock.calls[0]![2] as {
            enabled: boolean;
            options: { flatten: string; channels: number; fill_gaps: boolean };
        };
        expect(update.enabled).toBe(true);
        expect(update.options.flatten).toBe("highest");
        // 通道与填隙保持关闭前的值，不被重置。
        expect(update.options.channels).toBe(1 << 2);
        expect(update.options.fill_gaps).toBe(true);
    });
});
