/**
 * 音乐网格（不变量 I18）。
 *
 * 一个 `gridSec: number` 只能表达"直线网格"。Swing 需要"第几个格"、Tempo Map
 * 需要"当前段 BPM / 拍号"、附点 / 三连音需要"拍数换算"。把音乐位置压成一个秒数，
 * 必然在某个维度上撒谎 —— 显示是曲线网格，编辑却是直线，Swing / Tempo Map 下
 * 用户看到的格子和吸到的格子永远是两套。
 *
 * 本模块把 **音乐位置** 作为第一性，秒只是投影：
 *
 * - 显示：`buildTempoGridLines`（与标尺 / BackgroundGrid 同一份）；
 * - 吸附：在同一个生成器产出的候选点里取最近；
 * - 默认长度 / 最小长度：`stepSecAt`；
 * - 小节步进：`barSecAt`。
 */
import type { GridSize } from "../session/sessionTypes";
import {
    beatToSec,
    beatsPerBarOf,
    buildTempoGridLines,
    secToBeat,
    tempoAtSec,
    type TempoMap,
} from "../../utils/tempoMap";

export interface MidiMusicalGridSpec {
    readonly bpm: number;
    readonly beatsPerBar: number;
    readonly grid: GridSize;
    readonly tempoMap: TempoMap | null;
    /** 0..100。只影响弱网格的奇数索引，与 `buildTempoGridLines` 同口径。 */
    readonly swingPercent: number;
}

export interface MidiMusicalGrid {
    readonly stepBeats: number;
    readonly spec: MidiMusicalGridSpec;
    beatAtSec(sec: number): number;
    secAtBeat(beat: number): number;
    /** 当前位置最近的可吸附点（含 Swing / Tempo Map / 小节线）。 */
    snapSec(sec: number): number;
    /** 当前步长（秒）；用于默认音符长度。 */
    stepSecAt(sec: number): number;
    /** 当前网格的最小步长（秒）；用于最小音符长度。 */
    minStepSecAt(sec: number): number;
    snapRange(
        startSec: number,
        endSec: number,
    ): { readonly startSec: number; readonly endSec: number };
    /** 一小节的秒数（用于 PageUp / PageDown）。 */
    barSecAt(sec: number): number;
}

/** 工程网格：只服务片段末端，与 take 的音乐网格分开（见 I18）。 */
export type MidiProjectGrid = MidiMusicalGrid;

/** 解析 `1/8` / `1/8d` / `1/8t`。 */
export function gridStepBeats(grid: GridSize | string): number {
    const match = /^1\/(\d+)([dt]?)$/.exec(grid);
    const denominator = match ? Math.max(1, Number(match[1])) : 4;
    const base = 4 / denominator;
    if (match?.[2] === "d") return base * 1.5;
    if (match?.[2] === "t") return base * (2 / 3);
    return base;
}

function safeBpm(bpm: number): number {
    return Number.isFinite(bpm) && bpm > 0 ? bpm : 120;
}

export function createMidiMusicalGrid(spec: MidiMusicalGridSpec): MidiMusicalGrid {
    const bpm = safeBpm(spec.bpm);
    const stepBeats = Math.max(1e-9, gridStepBeats(spec.grid));
    const swingPercent = Math.max(
        0,
        Math.min(100, Number.isFinite(spec.swingPercent) ? spec.swingPercent : 0),
    );
    const map = spec.tempoMap;
    const fallbackBeatsPerBar = Math.max(1, Math.round(spec.beatsPerBar || 4));
    const normalizedSpec: MidiMusicalGridSpec = { ...spec, bpm, swingPercent };

    const beatAtSec = (sec: number): number => secToBeat(map, Math.max(0, sec), bpm);
    const secAtBeat = (beat: number): number => beatToSec(map, Math.max(0, beat), bpm);

    /**
     * 当前步长（秒）。
     *
     * 【为什么先夹到 0】`beatAtSec` 内部夹了，但若这里仍减**原始** `sec`，
     * 负时间会得到一个巨大的"步长"（-98s 处算出一格 98.25s）。拉伸 / 绘制在
     * 指针拖到时间轴左侧时正好会传负值 —— 那会让最小长度变成几十秒。
     */
    const stepSecAt = (sec: number): number => {
        const at = Math.max(0, Number.isFinite(sec) ? sec : 0);
        const beat = beatAtSec(at);
        return Math.max(1e-6, secAtBeat(beat + stepBeats) - at);
    };

    /**
     * 直接向显示网格要候选点。
     *
     * 【为什么不再自己算 `round(sec/gridSec)`】Swing 的奇数索引、Tempo Map 的段内
     * 重置都是显示层已经实现过的语义；复制一份推导就等于给"看到的"和"吸到的"
     * 制造第二条真值。这里只在当前秒附近取一小段网格线，取最近的一条。
     */
    const snapSec = (sec: number): number => {
        if (!Number.isFinite(sec)) return 0;
        const target = Math.max(0, sec);
        const approximateStep = stepSecAt(target);
        const radius = Math.max(approximateStep * 10, 0.25);
        const lines = buildTempoGridLines({
            startSec: Math.max(0, target - radius),
            endSec: target + radius,
            map,
            stepBeats,
            fallbackBpm: bpm,
            fallbackBeatsPerBar,
            swingPercent,
        });
        let best = target;
        let bestDistance = Number.POSITIVE_INFINITY;
        for (const line of lines) {
            const distance = Math.abs(line.sec - target);
            if (distance < bestDistance) {
                best = line.sec;
                bestDistance = distance;
            }
        }
        if (Number.isFinite(bestDistance)) return Math.max(0, best);
        // 空网格（极短范围 / 非法地图）也要有确定结果。
        return Math.max(0, secAtBeat(Math.round(beatAtSec(target) / stepBeats) * stepBeats));
    };

    const barSecAt = (sec: number): number => {
        const clamped = Math.max(0, Number.isFinite(sec) ? sec : 0);
        const at = tempoAtSec(map, clamped, {
            bpm,
            beatsPerBar: fallbackBeatsPerBar,
        });
        const beats = Math.max(
            1,
            beatsPerBarOf({ numerator: at.numerator, denominator: at.denominator }),
        );
        const beat = beatAtSec(clamped);
        return Math.max(1e-6, secAtBeat(beat + beats) - clamped);
    };

    return {
        stepBeats,
        spec: normalizedSpec,
        beatAtSec,
        secAtBeat,
        snapSec,
        stepSecAt,
        minStepSecAt: stepSecAt,
        snapRange: (startSec, endSec) => ({
            startSec: snapSec(startSec),
            endSec: snapSec(endSec),
        }),
        barSecAt,
    };
}

/** 工程网格：工程 BPM / 拍号 / 时间轴吸附划分与工程 Swing。 */
export function createMidiProjectGrid(args: {
    readonly bpm: number;
    readonly beatsPerBar: number;
    readonly grid: GridSize;
    readonly tempoMap: TempoMap | null;
    readonly swingPercent: number;
}): MidiProjectGrid {
    return createMidiMusicalGrid(args);
}
