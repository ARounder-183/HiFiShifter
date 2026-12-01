/**
 * MIDI 面板的**试听控制器**：把"我现在听什么"这条监控状态真正接到每一条发声路径上。
 *
 * # 它修的是什么
 *
 * 试听设置（开关 / 增益 / 音色 / 复音 / 通道掩码）此前只对**后端预览调度**生效。
 * 用户点击音符、按住琴键听到的那一声来自 `pianoKeySound.play(pitch, 0.25)` ——
 * 它读不到任何设置。于是：
 *
 * - 关掉试听，点音符**还是响**；
 * - solo 通道 3，点通道 7 的音符**还是响**；
 * - 把增益调到 -30dB，那一声音量**一点没变**。
 *
 * 设置对话框写"只影响监听"，而所有点击反馈都不在监听规则之内 —— 这是谎报。
 *
 * # 边界
 *
 * 这里只有"点击反馈"：短促、单声部叠加有限、不进入导出 / 渲染缓存 / 主机写回。
 * 后端预览仍是它自己的调度器；前端不假装复刻 32 复音，只做 `MIDI_AUDITION_MAX_VOICES`
 * 个同时发声的 UI 反馈。
 */
import { isChannelAudible } from "./channelIdentity";
import { pianoKeySound, type PianoKeyTimbre } from "../../utils/PianoKeySound";

/** 前端点击试听的并发上限（不是后端预览的复音数）。 */
export const MIDI_AUDITION_MAX_VOICES = 8;

/** 控制器需要的设置子集（结构上兼容 `MidiPreviewSettings`）。 */
export interface MidiAuditionSettings {
    readonly enabled: boolean;
    readonly gainDb: number;
    readonly timbre: PianoKeyTimbre;
    readonly polyphony: number;
    readonly channels: number;
}

/** 没有快照时的默认值（与后端默认一致）。 */
export const DEFAULT_MIDI_AUDITION_SETTINGS: MidiAuditionSettings = {
    enabled: true,
    gainDb: -12,
    timbre: "soft_sine",
    polyphony: 32,
    channels: 0xffff,
};

/** 试听引擎（可注入，单测不需要 AudioContext）。 */
export interface MidiAuditionEngine {
    play(
        note: number,
        velocity: number,
        options?: { readonly timbre?: PianoKeyTimbre; readonly gain?: number },
    ): void;
    stop(note: number): void;
    stopAll(): void;
}

/** 分贝 → 线性增益（`-12dB` ⇒ 0.251）。 */
export function auditionGainFromDb(gainDb: number): number {
    if (!Number.isFinite(gainDb)) return 1;
    return Math.max(0, Math.min(4, Math.pow(10, gainDb / 20)));
}

/**
 * 试听控制器。
 *
 * 一条实例属于**一块 MIDI 面板**（不是模块级单例）：两个面板可以各自绑定不同的
 * take，设置也就不同。引擎默认是共享的 `pianoKeySound`（WebAudio 节点本来就是
 * 进程级的），但状态与策略是每面板一份。
 */
export class MidiAuditionController {
    private settings: MidiAuditionSettings = DEFAULT_MIDI_AUDITION_SETTINGS;
    private readonly active: number[] = [];

    private readonly engine: MidiAuditionEngine;

    constructor(engine: MidiAuditionEngine = pianoKeySound) {
        this.engine = engine;
    }

    /** 更新设置。关闭试听或改动通道掩码时立刻停掉正在发的音。 */
    setSettings(settings: MidiAuditionSettings): void {
        const previous = this.settings;
        this.settings = settings;
        if (!settings.enabled || previous.channels !== settings.channels) this.stopAll();
    }

    /** 当前设置（只读副本，测试与 UI 用）。 */
    readSettings(): MidiAuditionSettings {
        return this.settings;
    }

    /**
     * 发一个音。
     *
     * @param note MIDI 音高（0..127）。
     * @param velocity 力度（0..127，与音符数据同一口径）。
     * @param channel 音符通道；`null` = 琴键（没有通道，不受掩码影响）。
     */
    start(note: number, velocity: number, channel: number | null): void {
        const settings = this.settings;
        if (!settings.enabled) return;
        if (channel != null && !isChannelAudible(settings.channels, channel)) return;
        const pitch = Math.max(0, Math.min(127, Math.round(note)));
        if (this.active.includes(pitch)) return;

        const limit = Math.max(
            1,
            Math.min(MIDI_AUDITION_MAX_VOICES, Math.round(settings.polyphony) || 1),
        );
        while (this.active.length >= limit) {
            const oldest = this.active.shift();
            if (oldest == null) break;
            this.engine.stop(oldest);
        }

        this.active.push(pitch);
        const level = Math.max(0.05, Math.min(1, Math.abs(velocity) / 127));
        this.engine.play(pitch, level, {
            timbre: settings.timbre,
            gain: auditionGainFromDb(settings.gainDb),
        });
    }

    /** 停一个音（没有在发就什么也不做）。 */
    stop(note: number): void {
        const pitch = Math.max(0, Math.min(127, Math.round(note)));
        const index = this.active.indexOf(pitch);
        if (index < 0) return;
        this.active.splice(index, 1);
        this.engine.stop(pitch);
    }

    /** 停掉全部（切换掩码 / 关闭试听 / 窗口失焦 / 卸载）。 */
    stopAll(): void {
        if (this.active.length === 0) return;
        this.active.length = 0;
        this.engine.stopAll();
    }

    /** 当前正在发的音（测试用）。 */
    readActive(): readonly number[] {
        return this.active;
    }
}
