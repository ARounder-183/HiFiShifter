/**
 * 循环区的**写**侧：周期（一份内容多长）与圈数（播几次）。
 *
 * # 与 `loopRegion.ts` 的分工
 *
 * | 模块 | 回答的问题 | 方向 |
 * |---|---|---|
 * | `loopRegion.ts` | 现在这一段的**可编辑区**是哪一段 | 读 |
 * | 本模块 | 用户拖出来的那个数，要写进**哪个字段** | 写 |
 *
 * 两个数、两个字段、两条写回：
 *
 * | 用户拖什么 | 改的数 | 写回的字段 | 谁受影响 |
 * |---|---|---|---|
 * | 标尺括号的右端 | **周期**（源域秒） | `sourceEndSec` = `sourceStart + cycle` | 一份内容变长 / 变短，圈数随之重算 |
 * | 括号右侧的 `×K` | **圈数**（整数） | `lengthSec` = `K × cycle / rate` | 片段在工程域变长 / 变短 |
 *
 * # 为什么周期写 `sourceEndSec` 而不是"新加一个 loopPeriodSec 字段"
 *
 * Loop 片段的 `[sourceStartSec, sourceEndSec)` **就是**回绕窗口本身（见
 * `itemWindow` 的三种模式表）：后端 `clip_loop_period_sec` 在没有宿主读数时
 * 就退回这个跨度，前端 `midiLoopCycleSec` 同样退回它。再加一个可写字段等于
 * 让"周期"有两个来源，而音频渲染、音高曲线、参数块投影、时间轴预览全都按
 * 各自的时机读其中一个 —— 那正是"逐圈漂移"的配方。
 *
 * # 宿主读数优先，且**不可写**
 *
 * 插件模式下 `loop_period_sec` 来自 REAPER 的 take SOURCE SECTION（`assembly`
 * 把它写进 clip）。那是**宿主的事实**：我们能改自己的投影，改不了宿主怎么回绕。
 * 所以有宿主读数时周期是只读的 —— 与其提供一个拖了会弹回的把手，不如把它标成
 * 不可拖并说明原因（`block = "host-period"`）。
 *
 * # 为什么夹取在这里
 *
 * 周期会写回宿主（`source_end_sec` 是 item 的源区间）。1e-7 秒的周期配一条
 * 257 秒的片段就是每个音符 2.5e6 块 —— 内核 `normalize_source_window` 专门
 * 为这个现场加过守卫。下限因此不是审美问题，是**防止一次误拖把窗口拖死**。
 */
import { MIDI_ITEM_LENGTH, clampMidiItemLength } from "./settings";
import { midiLoopCycleSec, type MidiItemWindow } from "./itemWindow";
import { resolveLoopRegion } from "./loopRegion";

/**
 * 周期（一份内容）的可拖范围，源域秒。
 *
 * - `min` = 20 ms：比 1/128 音符（120 BPM 下 15.6 ms）略长，再短就没有可编辑的
 *   内容了，而每圈一块的展开会把预算打穿；
 * - `max` = 1 小时：上界只是防"天文数字"（周期乘圈数会成为工程域长度），
 *   真实的上界是源窗口本身的跨度。
 */
export const MIDI_LOOP_CYCLE = { min: 0.02, max: 3600 } as const;

/**
 * 圈数的可拖范围。
 *
 * `max` = 999 与工具条读数、`×K` 的显示宽度一致：三位数再宽就会盖住标尺刻度。
 */
export const MIDI_LOOP_REPEAT = { min: 1, max: 999 } as const;

/**
 * 周期**为什么不能拖**（`null` = 能拖）。
 *
 * 三种"不能"，三种说明。把它们合成一个布尔会让"为什么拖不动"重新变成猜谜。
 */
export type LoopCycleBlock = "not-loop" | "readonly" | "host-period";

/** 循环区的两个可编辑数（读模型 + 可写性）。 */
export interface LoopCycleState {
    /** 一份内容多长（源域秒）。 */
    readonly cycleSec: number;
    /** 播几次（>= 1）。 */
    readonly repeatCount: number;
    readonly looped: boolean;
    /** 周期能不能拖。 */
    readonly editable: boolean;
    /** 不能拖的原因（能拖时为 `null`）。 */
    readonly block: LoopCycleBlock | null;
}

/** 夹进 `MIDI_LOOP_CYCLE` 并取整到 1 ms（与 `clampMidiItemLength` 同一口径）。 */
export function clampLoopCycle(cycleSec: number): number {
    if (!Number.isFinite(cycleSec)) return MIDI_LOOP_CYCLE.min;
    const clamped = Math.max(MIDI_LOOP_CYCLE.min, Math.min(MIDI_LOOP_CYCLE.max, cycleSec));
    return Math.round(clamped * 1000) / 1000;
}

/** 夹进 `MIDI_LOOP_REPEAT`（非有限值按 1 圈）。 */
export function clampLoopRepeat(repeatCount: number): number {
    if (!Number.isFinite(repeatCount)) return MIDI_LOOP_REPEAT.min;
    const rounded = Math.round(repeatCount);
    return Math.max(MIDI_LOOP_REPEAT.min, Math.min(MIDI_LOOP_REPEAT.max, rounded));
}

/**
 * 解析循环区的两个数与它们的可写性。
 *
 * @param window 片段窗口（唯一翻译层）。
 * @param options `readonly` = 宿主 / take 不允许写。
 */
export function resolveLoopCycleState(
    window: MidiItemWindow,
    options?: { readonly?: boolean },
): LoopCycleState {
    const region = resolveLoopRegion(window);
    const readonly = options?.readonly === true;
    const hostPeriod = window.loopPeriodSec != null && window.loopPeriodSec > 0;
    const block: LoopCycleBlock | null = !region.looped
        ? "not-loop"
        : readonly
          ? "readonly"
          : hostPeriod
            ? "host-period"
            : null;
    return {
        cycleSec: clampLoopCycle(region.cycleSec),
        repeatCount: clampLoopRepeat(region.repeatCount),
        looped: region.looped,
        editable: block == null,
        block,
    };
}

/**
 * 周期 → `sourceEndSec`（**唯一**换算）。
 *
 * Loop 的回绕窗口左缘恒为 `sourceStartSec`（见 `resolveLoopRegion` 的模式表），
 * 因此右缘就是"左缘 + 周期"。倒放不影响这条：倒放的循环同样从
 * `sourceStartSec` 起算，方向只影响**播放**，不影响**窗口**。
 */
export function sourceEndForCycle(window: MidiItemWindow, cycleSec: number): number {
    return window.sourceStartSec + clampLoopCycle(cycleSec);
}

/** `sourceEndSec` → 周期（`sourceEndForCycle` 的逆）。 */
export function cycleForSourceEnd(window: MidiItemWindow, sourceEndSec: number): number {
    if (!Number.isFinite(sourceEndSec)) return clampLoopCycle(midiLoopCycleSec(window));
    return clampLoopCycle(sourceEndSec - window.sourceStartSec);
}

/**
 * 圈数 → 片段长度（工程域秒）。
 *
 * 一次循环在工程域占 `cycle / rate` 秒；K 圈就是 K 倍。**取整走
 * `clampMidiItemLength`** —— 长度要写回宿主，尾巴会让右缘永远对不上网格。
 */
export function lengthForRepeats(window: MidiItemWindow, repeatCount: number): number {
    const cycle = midiLoopCycleSec(window);
    const rate = Math.max(1e-9, window.playbackRate);
    return clampMidiItemLength((clampLoopRepeat(repeatCount) * cycle) / rate);
}

/** 片段长度 → 圈数（`lengthForRepeats` 的逆，至少 1 圈）。 */
export function repeatsForLength(window: MidiItemWindow, lengthSec: number): number {
    const cycle = Math.max(1e-9, midiLoopCycleSec(window));
    const rate = Math.max(1e-9, window.playbackRate);
    if (!Number.isFinite(lengthSec)) return MIDI_LOOP_REPEAT.min;
    return clampLoopRepeat((lengthSec * rate) / cycle);
}

/**
 * 拖动 → 新周期（**唯一**的手势算术）。
 *
 * @param window 拖动开始时的窗口（**不是**每帧重读的那个 —— 重读会把已经
 *               写进草稿的周期当成起点，位移被反复累加）。
 * @param startCycleSec 按下时的周期。
 * @param deltaSec 指针位移换算出的源域秒。
 * @param snap 吸附函数（源域秒 → 吸附点）；`null` = 不吸附。
 */
export function resolveLoopCycleDrag(args: {
    readonly window: MidiItemWindow;
    readonly startCycleSec: number;
    readonly deltaSec: number;
    readonly snap: ((sourceSec: number) => number) | null;
}): number {
    const { window, startCycleSec, deltaSec, snap } = args;
    const raw = startCycleSec + (Number.isFinite(deltaSec) ? deltaSec : 0);
    /*
     * 【吸附在源域、以窗口左缘为原点】`snapSec` 的候选点是整条时间线的网格，
     * 而周期是"从左缘量起的长度"。直接把右缘吸附到网格上，等于假设左缘正好
     * 落在网格上 —— 裁剪过的片段（`sourceStartSec = -54.855`）左缘不在网格上，
     * 吸附结果因此每次都会带上一个固定的偏差。
     */
    const snapped = snap == null ? raw : snap(window.sourceStartSec + raw) - window.sourceStartSec;
    return clampLoopCycle(snapped);
}

/**
 * 拖动 → 新圈数（**唯一**的手势算术）。
 *
 * 圈数是整数：位移按 `pxPerRepeat` 折算成"几圈"，起点取按下时的整数圈。
 * 不做四舍五入到半圈 —— 半个循环在工程域里没有意义，而它会立刻被
 * `lengthForRepeats` 夹回整数，用户看到的是"拖了但读数在抖"。
 */
export function resolveLoopRepeatDrag(args: {
    readonly startRepeat: number;
    readonly deltaPx: number;
    readonly pxPerRepeat: number;
}): number {
    const { startRepeat, deltaPx, pxPerRepeat } = args;
    const step = Math.max(1, pxPerRepeat);
    /*
     * 【为什么是"对称取整"而不是 `Math.round`】`Math.round(-2.5) = -2` 而
     * `Math.round(2.5) = 3` —— 同一个位移在正负两侧会差一整圈。拖动是连续的，
     * 用户感受不到单次的差，但"往左拖回来一圈"会回不到原位，而且这条偏置在
     * 每一个半圈的位置上重复出现（与分桶的 `G-SYMMETRIC-BUCKET` 同一条纪律）。
     */
    const steps = Number.isFinite(deltaPx) ? deltaPx / step : 0;
    const delta = Math.sign(steps) * Math.round(Math.abs(steps));
    return clampLoopRepeat(startRepeat + delta);
}

/** 片段长度是否已经撞到 `MIDI_ITEM_LENGTH` 的上界（读数据此提示"拖不动了"）。 */
export function atLengthCeiling(lengthSec: number): boolean {
    return lengthSec >= MIDI_ITEM_LENGTH.max - 1e-6;
}
