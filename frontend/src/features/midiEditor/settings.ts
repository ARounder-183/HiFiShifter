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

/**
 * 控制器行的**类型**。与"是否展开"正交 —— 见 `MidiEditorSettings.laneVisible`。
 *
 * 【为什么它住在这里】它现在是一份**持久化设置**（用户上次看的是哪条 lane，重开面板
 * 要回到那一条）。类型跟着数据走，界面层只消费。
 */
export type MidiLaneKind = "velocity" | "expression";

/** 合法的 lane 类型（词表只有一处）。 */
export const MIDI_LANE_KINDS: readonly MidiLaneKind[] = ["velocity", "expression"];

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
    /**
     * 拖动绘制越过阈值后是否发一个短音（试听）。
     *
     * 【为什么默认开】画音符时最直接的反馈是"听到它"。它走 MidiAuditionController，
     * 因此受试听开关 / 增益 / 音色 / 通道掩码控制；关掉它不影响任何写入。
     */
    auditionWhileDrawing: boolean;
    /**
     * 拖动**已有音符**时，音高变了是否发一个短音。
     *
     * 【为什么与"绘制试听"分开】它们是两个动作：画的时候每一枚都是新的（用户想听到它），
     * 拖的时候只关心"我把它挪到哪个音高"—— 拖 100 枚音符时每帧发一个音是噪声。
     * 因此这里只在**主音符的音高真的变了**时发一个音（去重 + 60ms 节流，见
     * `useMidiAudition.auditionDragNote`）。
     */
    auditionWhileDragging: boolean;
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
    /**
     * 控制器行显示**哪一条**（力度 / 控制器）。
     *
     * 【为什么与 `laneVisible` 分开】显隐是二元开关（工具条按钮左键，高频），
     * lane 是互斥选择（菜单，低频）。合成一个三态字段时，"隐藏"只能变成单选组里的
     * 一项 —— 那正是"菜单里不该有隐藏"的由来。两者正交，就不该共用一个入口。
     */
    lane: MidiLaneKind;
    /** 控制器行是否展开（工具条按钮左键）。 */
    laneVisible: boolean;
    /**
     * 控制器行高度（CSS px）。0 = 折叠。
     *
     * 【为什么与 `laneVisible` 分开】显隐是二元开关，高度是连续量。合成一个字段时
     * "隐藏"只能变成高度的一个特殊值，拖拽恢复时就没有"上次多高"可回。
     */
    laneHeightPx: number;
    /** 新音符是否吸附到当前音阶（±1 半音内才修正）。 */
    scaleSnap: boolean;
    /**
     * 是否在宽音符右端写通道号。
     *
     * 【为什么默认开】16 个色相在色觉障碍用户眼里可能塌缩成 3–4 组；一个两位数字
     * 是**唯一**与色觉无关的冗余编码。它只在放得下时画（宽 ≥ 44px、行高 ≥ 14px），
     * 因此默认开不会让密集段落变糊。
     */
    showChannelBadge: boolean;
    /**
     * 试听通道掩码（16 位，1 = 试听该通道）。
     *
     * 【为什么持久化】通道过滤在 DAW 里是"临时独听某条通道"，最高频的动作是
     * "全开 ↔ 回到我上次那组"。工具条按钮的左键就做这件事，因此上一次的掩码必须记得住。
     */
    channelMask: number;
}

/**
 * 控制器行高度的约束。
 *
 * `collapseBelow` 是"拖到这个值以下就视为折叠"的阈值：低于它放不下一根柱子 +
 * 一条参考线，继续保留只会变成一条看不清的缝。
 */
export const MIDI_LANE_HEIGHT = {
    min: 28,
    default: 96,
    max: 320,
    collapseBelow: 44,
    /**
     * 卷帘至少保留的高度（CSS px）。
     *
     * 【为什么是常量】旧实现把它写成 `element.clientHeight - 160` 的字面量，
     * 与 `max: 320` 是同一个约束的两半，改一处忘一处就会出现"lane 能把卷帘压成缝"。
     */
    minRollPx: 160,
} as const;

/**
 * 片段长度的可拖范围（秒）。
 *
 * `min` = 50ms（比最细网格还短，但仍是"一个片段"）；`max` = 10 分钟
 * （防一次误拖把长度拖成天文数字 —— 长度会写回宿主，改回来要再拖一次）。
 */
export const MIDI_ITEM_LENGTH = {
    min: 0.05,
    max: 600,
} as const;

/** 出厂默认值。 */
export const DEFAULT_MIDI_EDITOR_SETTINGS: MidiEditorSettings = {
    grid: "1/16",
    snapEnabled: true,
    swingEnabled: false,
    swingPercent: 0,
    noteLength: "1/16",
    defaultVelocity: 100,
    defaultChannel: 0,
    auditionWhileDrawing: true,
    auditionWhileDragging: true,
    showGhosts: false,
    followArrangeGrid: false,
    followSelection: false,
    lane: "velocity",
    laneVisible: true,
    laneHeightPx: MIDI_LANE_HEIGHT.default,
    scaleSnap: false,
    showChannelBadge: true,
    channelMask: 0xffff,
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
        auditionWhileDrawing: bool(input.auditionWhileDrawing, base.auditionWhileDrawing),
        auditionWhileDragging: bool(input.auditionWhileDragging, base.auditionWhileDragging),
        showGhosts: bool(input.showGhosts, base.showGhosts),
        followArrangeGrid: bool(input.followArrangeGrid, base.followArrangeGrid),
        followSelection: bool(input.followSelection, base.followSelection),
        lane: isMidiLaneKind(input.lane) ? input.lane : base.lane,
        laneVisible: bool(input.laneVisible, base.laneVisible),
        // 【显示但高度 0 是死状态】归一化时纠正为默认高度。
        laneHeightPx: resolveLaneHeight(
            bool(input.laneVisible, base.laneVisible),
            clampInt(input.laneHeightPx, base.laneHeightPx, 0, MIDI_LANE_HEIGHT.max),
            base.laneHeightPx,
        ),
        scaleSnap: bool(input.scaleSnap, base.scaleSnap),
        showChannelBadge: bool(input.showChannelBadge, base.showChannelBadge),
        channelMask: clampMask(input.channelMask, base.channelMask),
    };
}

/**
 * 归一化控制器行高度。
 *
 * 两条规则：
 * 1. 展开时高度必须 ≥ min（"显示但高度 0"是死状态）；
 * 2. 折叠时允许 0，但恢复时要能回到一个合法值 —— 由调用方记住上次高度。
 */
function resolveLaneHeight(visible: boolean, height: number, fallback: number): number {
    if (!visible) return Math.max(0, Math.min(MIDI_LANE_HEIGHT.max, height));
    if (height < MIDI_LANE_HEIGHT.min) {
        return Math.max(MIDI_LANE_HEIGHT.min, Math.min(MIDI_LANE_HEIGHT.max, fallback));
    }
    return Math.min(MIDI_LANE_HEIGHT.max, height);
}

/** 合法的 lane 类型。 */
export function isMidiLaneKind(value: unknown): value is MidiLaneKind {
    return typeof value === "string" && (MIDI_LANE_KINDS as readonly string[]).includes(value);
}

/** 通道掩码：只保留低 16 位；坏值退回 base。 */
function clampMask(value: unknown, fallback: number): number {
    const n = Number(value);
    if (!Number.isFinite(n)) return fallback;
    return Math.round(n) & 0xffff;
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
