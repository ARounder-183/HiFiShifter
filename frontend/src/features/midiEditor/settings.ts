/**
 * MIDI 编辑器的**独立**网格 / 吸附 / 默认值设置片。
 *
 * # 为什么必须是独立的一份
 *
 * 时间轴的吸附服务于「clip 边界 / 光标」，MIDI 的吸附服务于「音符起止 / 网格」：
 * 常用划分不同（时间轴常驻 1/4，MIDI 常驻 1/16）、作用对象不同。此前 MIDI 直接读
 * session.snapEnabled / session.grid / session.timelineSnap，于是：
 *
 * - 用户为了把音符对到 1/16，必须把整个工程的吸附网格改成 1/16；
 * - 关掉时间轴吸附（想让 clip 自由摆放）会连带让 MIDI 音符不再吸附；
 * - 工具条的网格下拉写的是**全局** grid —— 改 MIDI 网格等于改时间轴网格。
 *
 * 这三条都是「同一个词在两个地方指两件事」的症状。本模块把 MIDI 的这一份单独拿出来，
 * 随 UI 设置落盘（`persistUiSettings`），与全局吸附互不影响。
 *
 * # 默认值
 *
 * - grid = 1/16：MIDI 编辑最常见的划分（16 分音符 = 一格）；
 * - snapEnabled = true：能画就对格，是 DAW 的出厂手感；
 * - swingEnabled = false：不让新用户莫名其妙画歪；
 * - noteLength = 1/16：与 grid 同步，随后可独立设置；
 * - defaultVelocity = 100、defaultChannel = 0：与旧实现的硬编码值一致，
 *   因此迁移不会改变既有用户的画音符结果。
 */

import type { GridSize } from "../session/sessionTypes";
import { VALID_GRID_SIZES } from "../session/sessionSlice/settings";

/** MIDI 编辑器自己的设置片（持久化到 UI 设置）。 */
export interface MidiEditorSettings {
    /** 显示网格 / 吸附划分。 */
    grid: GridSize;
    /** MIDI 吸附总开关（与时间轴 session.snapEnabled 无关）。 */
    snapEnabled: boolean;
    /** 是否启用 swing 网格（只影响显示与吸附位置）。 */
    swingEnabled: boolean;
    /** Swing 强度（0..100）。 */
    swingPercent: number;
    /** 新音符的默认长度。 */
    noteLength: GridSize;
    /** 新音符的默认力度（0..127）。 */
    defaultVelocity: number;
    /** 新音符的默认通道（0..15）。 */
    defaultChannel: number;
    /** 是否显示同片段其他 take 的鬼影音符。 */
    showGhosts: boolean;
    /**
     * 显示网格是否跟随工程全局网格。
     *
     * 【为什么默认 false】它只影响**显示**，不影响吸附；默认关闭意味着 MIDI 网格
     * 永远是用户自己设定的那一份。打开它是给「我希望 MIDI 网格跟时间轴一致」的人
     * 一个显式开关 —— 而不是像旧实现那样暗中用 session.grid 覆盖。
     */
    followArrangeGrid: boolean;
    /**
     * 时间轴上选中 MIDI 片段时，编辑器是否自动换源。
     *
     * 【为什么默认关】REAPER 的 "Sync to selection" 也是默认关：打开它意味着
     * 在时间轴上点任何一条 MIDI 片段都会把当前编辑器从 A 换到 B —— 用户正在 A 上
     * 排音符时点了一下 B 看长度，工作区就换了。换源永远是显式行为，除非用户要求跟随。
     */
    followSelection: boolean;
}

/** 出厂默认值。 */
export const DEFAULT_MIDI_EDITOR_SETTINGS: MidiEditorSettings = {
    grid: "1/16",
    snapEnabled: true,
    swingEnabled: false,
    swingPercent: 0,
    noteLength: "1/16",
    defaultVelocity: 100,
    defaultChannel: 0,
    showGhosts: false,
    followArrangeGrid: false,
    followSelection: false,
};

/** 合法的网格划分（与 session 同一份词表，避免两处枚举漂移）。 */
export function isGridSize(value: unknown): value is GridSize {
    return typeof value === "string" && VALID_GRID_SIZES.has(value as GridSize);
}

function clampInt(value: unknown, fallback: number, min: number, max: number): number {
    const n = Number(value);
    if (!Number.isFinite(n)) return fallback;
    return Math.max(min, Math.min(max, Math.round(n)));
}

function clampNumber(value: unknown, fallback: number, min: number, max: number): number {
    const n = Number(value);
    if (!Number.isFinite(n)) return fallback;
    return Math.max(min, Math.min(max, n));
}

function bool(value: unknown, fallback: boolean): boolean {
    return typeof value === "boolean" ? value : fallback;
}

/**
 * 归一化：把任意输入（旧设置 / 损坏的 JSON / 局部 patch）收敛成完整设置片。
 *
 * 【为什么不在 reducer 里写字段级 if】持久化载荷来自磁盘，任何字段都可能是
 * 旧类型 / 缺失 / 被手改过。逐字段归一化让「读进来一份坏设置」永远退化成
 * 「用默认值」，而不是让某个字段变成 undefined 后在渲染期崩掉。
 */
export function normalizeMidiEditorSettings(
    base: MidiEditorSettings,
    patch: Partial<MidiEditorSettings> | null | undefined,
): MidiEditorSettings {
    const input = patch ?? {};
    return {
        grid: isGridSize(input.grid) ? input.grid : base.grid,
        snapEnabled: bool(input.snapEnabled, base.snapEnabled),
        swingEnabled: bool(input.swingEnabled, base.swingEnabled),
        swingPercent: clampNumber(input.swingPercent, base.swingPercent, 0, 100),
        noteLength: isGridSize(input.noteLength) ? input.noteLength : base.noteLength,
        defaultVelocity: clampInt(input.defaultVelocity, base.defaultVelocity, 0, 127),
        defaultChannel: clampInt(input.defaultChannel, base.defaultChannel, 0, 15),
        showGhosts: bool(input.showGhosts, base.showGhosts),
        followArrangeGrid: bool(input.followArrangeGrid, base.followArrangeGrid),
        followSelection: bool(input.followSelection, base.followSelection),
    };
}

/**
 * 读一份可能来自持久化的设置载荷。
 *
 * 与 normalize 的差别：这里没有 base，缺失字段一律取出厂默认值。
 */
export function readMidiEditorSettings(value: unknown): MidiEditorSettings {
    if (value == null || typeof value !== "object") return { ...DEFAULT_MIDI_EDITOR_SETTINGS };
    return normalizeMidiEditorSettings(
        DEFAULT_MIDI_EDITOR_SETTINGS,
        value as Partial<MidiEditorSettings>,
    );
}

/** 显示用的网格划分清单（工具条与吸附菜单共用）。 */
export const MIDI_GRID_SIZE_CHOICES: readonly GridSize[] = [
    "1/1",
    "1/2",
    "1/4",
    "1/8",
    "1/16",
    "1/32",
    "1/64",
    "1/4t",
    "1/8t",
    "1/16t",
    "1/4d",
    "1/8d",
    "1/16d",
];
