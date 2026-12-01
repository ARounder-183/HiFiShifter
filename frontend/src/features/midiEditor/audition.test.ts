/**
 * 试听控制器的四条边界。
 *
 * 这些用例对应"设置对话框写只影响监听、点击反馈却完全不听设置"的缺陷：
 * 关闭试听仍会响、solo 通道仍会响、增益改了没反应。
 */
import { beforeEach, describe, expect, it, vi } from "vitest";

import {
    DEFAULT_MIDI_AUDITION_SETTINGS,
    MIDI_AUDITION_MAX_VOICES,
    MidiAuditionController,
    auditionGainFromDb,
    type MidiAuditionEngine,
} from "./audition";

function createEngine() {
    return {
        play: vi.fn(),
        stop: vi.fn(),
        stopAll: vi.fn(),
    } satisfies MidiAuditionEngine;
}

let engine: ReturnType<typeof createEngine>;
let controller: MidiAuditionController;

beforeEach(() => {
    engine = createEngine();
    controller = new MidiAuditionController(engine);
});

describe("试听设置生效", () => {
    it("关闭试听 ⇒ 完全不发声", () => {
        controller.setSettings({ ...DEFAULT_MIDI_AUDITION_SETTINGS, enabled: false });
        controller.start(60, 100, 0);
        expect(engine.play).not.toHaveBeenCalled();
    });

    it("通道被掩码排除 ⇒ 该通道的音符不发声", () => {
        controller.setSettings({ ...DEFAULT_MIDI_AUDITION_SETTINGS, channels: 0b0001 });
        controller.start(60, 100, 0);
        expect(engine.play).toHaveBeenCalledTimes(1);
        engine.play.mockClear();
        controller.start(62, 100, 3);
        expect(engine.play).not.toHaveBeenCalled();
    });

    it("琴键（channel = null）不受通道掩码影响", () => {
        controller.setSettings({ ...DEFAULT_MIDI_AUDITION_SETTINGS, channels: 0 });
        controller.start(60, 100, null);
        expect(engine.play).toHaveBeenCalledTimes(1);
    });

    it("增益按 gainDb 换算成线性增益并传下去", () => {
        controller.setSettings({ ...DEFAULT_MIDI_AUDITION_SETTINGS, gainDb: -6 });
        controller.start(60, 127, 0);
        const options = engine.play.mock.calls[0]![2] as { gain: number; timbre: string };
        expect(options.gain).toBeCloseTo(0.501, 3);
        expect(options.timbre).toBe("soft_sine");
    });
});

describe("发声生命周期", () => {
    it("复音上限：超过上限时停掉最早的那一个", () => {
        controller.setSettings({ ...DEFAULT_MIDI_AUDITION_SETTINGS, polyphony: 2 });
        controller.start(60, 100, 0);
        controller.start(62, 100, 0);
        controller.start(64, 100, 0);
        expect(engine.stop).toHaveBeenCalledWith(60);
        expect(controller.readActive()).toEqual([62, 64]);
    });

    it("前端上限不超过 MIDI_AUDITION_MAX_VOICES（后端 32 复音不搬进 UI）", () => {
        controller.setSettings({ ...DEFAULT_MIDI_AUDITION_SETTINGS, polyphony: 32 });
        for (let index = 0; index < 12; index += 1) {
            controller.start(40 + index, 100, 0);
        }
        expect(controller.readActive()).toHaveLength(MIDI_AUDITION_MAX_VOICES);
    });

    it("关闭试听 / 改通道掩码 ⇒ 立刻停掉正在发的音", () => {
        controller.start(60, 100, 0);
        controller.setSettings({ ...DEFAULT_MIDI_AUDITION_SETTINGS, enabled: false });
        expect(engine.stopAll).toHaveBeenCalledTimes(1);

        // 重新开一个音，再改通道掩码：这一次也必须把它掐掉。
        controller.setSettings({ ...DEFAULT_MIDI_AUDITION_SETTINGS, enabled: true });
        controller.start(62, 100, 0);
        engine.stopAll.mockClear();
        controller.setSettings({ ...DEFAULT_MIDI_AUDITION_SETTINGS, channels: 0b0010 });
        expect(engine.stopAll).toHaveBeenCalledTimes(1);
    });

    it("stop 只停指定的音，stopAll 清空", () => {
        controller.start(60, 100, 0);
        controller.start(64, 100, 0);
        controller.stop(60);
        expect(engine.stop).toHaveBeenCalledWith(60);
        expect(controller.readActive()).toEqual([64]);
        controller.stopAll();
        expect(engine.stopAll).toHaveBeenCalledTimes(1);
        expect(controller.readActive()).toEqual([]);
    });
});

describe("auditionGainFromDb", () => {
    it("0dB = 1，-6dB ≈ 0.501，极小的 dB 夹到 0（静音）", () => {
        expect(auditionGainFromDb(0)).toBe(1);
        expect(auditionGainFromDb(-6)).toBeCloseTo(0.501, 3);
        expect(auditionGainFromDb(-400)).toBeCloseTo(0, 12);
    });
});
