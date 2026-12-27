/**
 * 音高参考命令的**写出去的那一次调用**：
 * - 关闭 = 只发 `enabled: false`（规则一个字节都不动）；
 * - 重开 = 只发 `enabled: true`（不读选区、不重新猜规则）；
 * - 按命中音符的通道 = `channels: 1 << channel` + `enabled: true`，不传 keepIndices；
 * - 开关与选通道都不碰试听、不弹成功通知。
 */
import { beforeEach, describe, expect, it, vi } from "vitest";

import {
    setPitchSourceFromNoteChannel,
    setPitchSourceFromSelection,
    setPitchSourceOptions,
    togglePitchSource,
} from "./midiCommandActions";
import type { MidiCommandContext } from "./midiCommandActions";
import type { MidiPitchSourceState } from "../../../features/midiEditor/pitchSource";

const { setMidiPitchSource, setMidiPreview } = vi.hoisted(() => ({
    setMidiPitchSource: vi.fn(
        async (..._args: unknown[]): Promise<{ ok: boolean; error?: string }> => ({ ok: true }),
    ),
    setMidiPreview: vi.fn(async (..._args: unknown[]) => ({ ok: true })),
}));

vi.mock("../../../services/api/params", () => ({
    paramsApi: { setMidiPitchSource, setMidiPreview },
}));

function context(pitchSource: MidiPitchSourceState): MidiCommandContext {
    return {
        clip: { id: "clip-1" } as never,
        takeId: "take-1",
        dispatch: async () => undefined,
        refreshTake: async () => undefined,
        showError: vi.fn(),
        showNotice: vi.fn(),
        t: (key: string) => key,
        tVars: (key: string) => key,
        snapshotRef: {
            current: {
                pitchSource,
                contentHash: "hash-1",
                data: {
                    preview: {
                        enabled: false,
                        gainDb: -12,
                        timbre: "soft_sine",
                        polyphony: 32,
                        channels: 0xffff,
                    },
                },
            } as never,
        },
        selectionChannels: [2],
        selectedIndices: () => [0],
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
    setMidiPreview.mockClear();
});

describe("togglePitchSource", () => {
    it("关闭：只翻开关，规则原样保留", async () => {
        const ctx = context({ enabled: true, options: OPTIONS });
        await togglePitchSource(ctx);
        expect(setMidiPitchSource).toHaveBeenCalledTimes(1);
        const update = setMidiPitchSource.mock.calls[0]![2] as Record<string, unknown>;
        expect(update).toEqual({ enabled: false });
        // 成功动作不发言，也不碰试听（试听是独立的轴）。
        expect(ctx.showNotice).not.toHaveBeenCalled();
        expect(setMidiPreview).not.toHaveBeenCalled();
    });

    it("重新打开：规则仍是关闭前那一份（不读选区）", async () => {
        const ctx = context({ enabled: false, options: OPTIONS });
        await togglePitchSource(ctx);
        const update = setMidiPitchSource.mock.calls[0]![2] as Record<string, unknown>;
        expect(update).toEqual({ enabled: true });
        expect(setMidiPreview).not.toHaveBeenCalled();
        expect(ctx.showNotice).not.toHaveBeenCalled();
    });

    it("开关翻转两次回到初值（可逆）", async () => {
        const state: MidiPitchSourceState = { enabled: false, options: OPTIONS };
        await togglePitchSource(context(state));
        expect((setMidiPitchSource.mock.calls[0]![2] as { enabled: boolean }).enabled).toBe(true);
        await togglePitchSource(context({ enabled: true, options: OPTIONS }));
        expect((setMidiPitchSource.mock.calls[1]![2] as { enabled: boolean }).enabled).toBe(false);
    });
});

describe("setPitchSourceOptions", () => {
    it("确定 = enabled:true + options（一次提交）", async () => {
        await setPitchSourceOptions(context({ enabled: false, options: OPTIONS }), {
            channels: 1 << 1,
            flatten: "highest",
            fillGaps: false,
        });
        const update = setMidiPitchSource.mock.calls[0]![2] as {
            enabled: boolean;
            options: { flatten: string; channels: number; fill_gaps: boolean };
        };
        expect(update.enabled).toBe(true);
        expect(update.options).toEqual({ channels: 1 << 1, flatten: "highest", fill_gaps: false });
    });
});

describe("setPitchSourceFromNoteChannel", () => {
    it("以命中音符的通道为参考：只改通道，不传 keepIndices，不静音其他音符", async () => {
        const ctx = context({ enabled: false, options: OPTIONS });
        await setPitchSourceFromNoteChannel(ctx, 5);
        const call = setMidiPitchSource.mock.calls[0]!;
        expect(call[2]).toEqual({
            enabled: true,
            options: { channels: 1 << 5, flatten: "lowest", fill_gaps: true },
        });
        expect(call[3]).toBeUndefined();
        expect(call[4]).toBeUndefined();
        expect(setMidiPreview).not.toHaveBeenCalled();
        expect(ctx.showNotice).not.toHaveBeenCalled();
    });
});

describe("setPitchSourceFromSelection", () => {
    it("仍然明确使用 keepIndices + 内容哈希 CAS（其余静音）", async () => {
        await setPitchSourceFromSelection(context({ enabled: true, options: OPTIONS }));
        const call = setMidiPitchSource.mock.calls[0]!;
        expect(call[3]).toEqual([0]);
        expect(call[4]).toBe("hash-1");
    });
});

describe("失败时", () => {
    it("失败回包走 showError，不弹成功通知", async () => {
        setMidiPitchSource.mockResolvedValueOnce({ ok: false, error: "midi_pitch_source_stale" });
        const ctx = context({ enabled: true, options: OPTIONS });
        await togglePitchSource(ctx);
        expect(ctx.showError).toHaveBeenCalledWith(
            "midi_pitch_source_stale",
            "midi_pitch_source_stale",
        );
        expect(ctx.showNotice).not.toHaveBeenCalled();
    });
});
