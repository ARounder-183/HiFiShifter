/**
 * 伪影宽度的两条探测路径：音频读媒体时长，MIDI 读文件摘要（D-11）。
 *
 * 【为什么值得四条】这一层是"拖放预览看起来对不对"的唯一输入。它错的方式很具体：
 * MIDI 走了音频探针（永远拿不到数）、失败之后没有回落（伪影宽度变成 0）、或者
 * 每次 `over` 都重新发一次 IPC（拖拽期间几十次）。
 */
import { beforeEach, describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => ({
    readMidiFileSummary: vi.fn(),
    getAudioFileInfo: vi.fn(),
}));

vi.mock("../../services/api", () => ({
    paramsApi: { readMidiFileSummary: mocks.readMidiFileSummary },
    fileBrowserApi: { getAudioFileInfo: mocks.getAudioFileInfo },
}));

import {
    MIDI_DROP_PREVIEW_FALLBACK_SEC,
    probeDropPreviewDuration,
    readDropPreviewDuration,
    resetDropPreviewDurationCache,
} from "./dropPreviewDuration";

beforeEach(() => {
    resetDropPreviewDurationCache();
    mocks.readMidiFileSummary.mockReset();
    mocks.getAudioFileInfo.mockReset();
});

describe("probeDropPreviewDuration", () => {
    it("音频走媒体探针", async () => {
        mocks.getAudioFileInfo.mockResolvedValue({ durationSec: 12.5 });
        await expect(probeDropPreviewDuration("D:/a.wav", "importAudio")).resolves.toBe(12.5);
        expect(mocks.getAudioFileInfo).toHaveBeenCalledWith("D:/a.wav");
        // 音频不该去问 MIDI 摘要。
        expect(mocks.readMidiFileSummary).not.toHaveBeenCalled();
    });

    it("MIDI 走文件摘要：宽度就是片段落地之后的跨度", async () => {
        mocks.readMidiFileSummary.mockResolvedValue({
            ok: true,
            contentStartSec: 0.5,
            contentEndSec: 8.5,
            durationSec: 8,
            trackCount: 1,
            noteCount: 3,
            initialBpm: 120,
        });
        await expect(probeDropPreviewDuration("D:/a.mid", "importMidi")).resolves.toBe(8);
        expect(mocks.readMidiFileSummary).toHaveBeenCalledWith("D:/a.mid");
        expect(mocks.getAudioFileInfo).not.toHaveBeenCalled();
    });

    it("探不到时回落：MIDI 给占位宽度，音频给 0（还不知道）", async () => {
        mocks.readMidiFileSummary.mockRejectedValue(new Error("boom"));
        await expect(probeDropPreviewDuration("D:/b.mid", "importMidi")).resolves.toBe(
            MIDI_DROP_PREVIEW_FALLBACK_SEC,
        );
        // 后端明确说"读不了"时同样回落，而不是把 undefined 当宽度。
        mocks.readMidiFileSummary.mockResolvedValue({ ok: false, error: "file_not_found" });
        await expect(probeDropPreviewDuration("D:/c.mid", "importMidi")).resolves.toBe(
            MIDI_DROP_PREVIEW_FALLBACK_SEC,
        );
        mocks.getAudioFileInfo.mockRejectedValue(new Error("boom"));
        await expect(probeDropPreviewDuration("D:/b.wav", "importAudio")).resolves.toBe(0);
    });

    it("同一个路径只问一次（拖拽期间 over 每秒几十次）", async () => {
        mocks.readMidiFileSummary.mockResolvedValue({ ok: true, durationSec: 4 });
        await probeDropPreviewDuration("D:/d.mid", "importMidi");
        await probeDropPreviewDuration("D:/d.mid", "importMidi");
        expect(mocks.readMidiFileSummary).toHaveBeenCalledTimes(1);
        // 命中之后同步读得到，伪影不必等下一帧。
        expect(readDropPreviewDuration("D:/d.mid")).toBe(4);
    });

    it("失败的音频探测不缓存 0：下一次拖拽还能拿到真实时长", async () => {
        // 第一次拖拽时文件还在被写入 / 后端临时失败。
        mocks.getAudioFileInfo.mockRejectedValueOnce(new Error("not ready"));
        await expect(probeDropPreviewDuration("D:/same.flac", "importAudio")).resolves.toBe(0);
        expect(readDropPreviewDuration("D:/same.flac")).toBeUndefined();

        // 第二次拖拽同一路径必须重新探测，而不是命中 0 永远停在 1s 占位宽度。
        mocks.getAudioFileInfo.mockResolvedValueOnce({ durationSec: 12.5 });
        await expect(probeDropPreviewDuration("D:/same.flac", "importAudio")).resolves.toBe(12.5);
        expect(mocks.getAudioFileInfo).toHaveBeenCalledTimes(2);
        expect(readDropPreviewDuration("D:/same.flac")).toBe(12.5);
    });
});
