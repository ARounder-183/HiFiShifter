/**
 * 「拖拽 clip 期间参数编辑器波形错位」的**行为回归**。
 *
 * ## 被钉住的缺陷
 *
 * 波形乘数是 `volume(t) × dyn增益(t)`，而 `dyn增益 = 目标电平 / 原声电平基线`。
 * 基线是 **clip 几何的函数**：clip 从 0s 移到 3s，同一段素材的基线就从帧 `[0,200)`
 * 挪到 `[600,800)`。时间轴拖拽期间几何只在 Redux 里乐观更新，响度快照要等提交才
 * 重取 —— 于是整个手势期间「旧位置的基线 × 新位置的峰值」：
 *
 * - 把 clip 拖到**静音区**：新位置的旧基线接近 0，"无内容淡出"把波形压成一条平线；
 * - 拖到**响区**：目标/极小基线被放大成满高平台。
 *
 * 松手后快照重取，波形才恢复 —— 这正是用户报告的「拖拽过程中波形有很大问题」。
 *
 * 本文件的每一条用例都对应一个必须成立的语义，而不是实现细节。
 */
import { describe, expect, it } from "vitest";

import {
    makeLoudnessAmplitudeMap,
    type LoudnessAutomationSource,
} from "./PianoRollWaveformSurface";
import {
    createLoudnessGeometryWarp,
    type LoudnessGeometryWarp,
    type WarpClipGeometry,
} from "./loudnessGeometryWarp";
import type { WaveformAmplitudeFactors } from "../../../waveform/geometry";

/** 帧周期 10ms：帧号 ×10 = 毫秒，便于心算。 */
const FP = 10;

function source(args: {
    volume: number[];
    dynTarget: number[];
    dynBaseline: number[];
}): LoudnessAutomationSource {
    return {
        startFrame: 0,
        stride: 1,
        framePeriodMs: FP,
        volume: args.volume,
        dynTarget: args.dynTarget,
        dynBaseline: args.dynBaseline,
    };
}

/** 建映射实例（`warp` 惰性读取，便于在同一实例上换映射后重建查表）。 */
function amplitudeMap(
    src: LoudnessAutomationSource,
    warp: () => LoudnessGeometryWarp | null,
): WaveformAmplitudeFactors {
    const map = makeLoudnessAmplitudeMap(
        src,
        { volume: () => null, dyn: () => null },
        () => 0,
        warp,
    );
    return map as unknown as WaveformAmplitudeFactors;
}

interface GeoOpts {
    amplitudeGain?: number;
    sourceStartSec?: number;
    sourceEndSec?: number;
    playbackRate?: number;
    reversed?: boolean;
    loopEnabled?: boolean;
}

/** 一份 clip 几何（源窗口默认为 [0, 长度×速率)）。 */
function geo(
    id: string,
    startSec: number,
    lengthSec: number,
    opts: GeoOpts = {},
): WarpClipGeometry {
    const rate = opts.playbackRate ?? 1;
    const sourceStartSec = opts.sourceStartSec ?? 0;
    return {
        id,
        startSec,
        lengthSec,
        amplitudeGain: opts.amplitudeGain ?? 1,
        sourceStartSec,
        sourceEndSec: opts.sourceEndSec ?? sourceStartSec + lengthSec * rate,
        playbackRate: rate,
        reversed: opts.reversed ?? false,
        loopEnabled: opts.loopEnabled ?? false,
    };
}

function warpOf(
    origin: readonly WarpClipGeometry[],
    clips: readonly WarpClipGeometry[],
    lockParamLines = false,
): LoudnessGeometryWarp | null {
    return createLoudnessGeometryWarp({
        origin,
        clips,
        framePeriodMs: FP,
        lockParamLines,
    });
}

/** 帧号 → 秒。 */
const at = (frame: number): number => (frame * FP) / 1000;

describe("拖拽期间基线跟随几何", () => {
    /** 前 16 帧响（0.5），之后是远低于下限的静音（0.0001）。 */
    function loudThenSilent(): LoudnessAutomationSource {
        const loud = new Array<number>(16).fill(0.5);
        const silent = new Array<number>(32).fill(0.0001);
        const baseline = [...loud, ...silent];
        return source({
            volume: new Array<number>(48).fill(1),
            // 目标与基线逐位相同 = 「未画」（后端出口把哨兵物化成了基线值）。
            dynTarget: [...baseline],
            dynBaseline: baseline,
        });
    }

    it("★ 把 clip 拖进静音区后波形不再被压平（未画帧的目标跟随原声）", () => {
        const src = loudThenSilent();
        // clip 从帧 [0,16) 移到 [16,32)：查询帧 24 的素材原先在帧 8。
        const origin = [geo("c1", 0, 0.16)];
        const moved = [geo("c1", 0.16, 0.16)];

        // 无映射（= 修复前的行为）：新位置的旧基线是静音 ⇒ 淡出把波形压成 0。
        const before = amplitudeMap(src, () => null);
        expect(before.factorAt?.(at(24))).toBe(0);

        // 有映射：基线跟着素材搬到帧 8（响段）⇒ 未画帧增益 1，波形保持原样。
        const after = amplitudeMap(src, () => warpOf(origin, moved));
        expect(after.factorAt?.(at(24))).toBeCloseTo(1, 6);
    });

    it("★ 平移的「形状不变」性质：新位置的因子等于旧位置的因子", () => {
        // 带起伏的曲线，避免"恒等"掩盖错误。
        const baseline = Array.from(
            { length: 48 },
            (_, f) => 0.2 + 0.5 * Math.abs(Math.sin(f * 0.4)),
        );
        const target = baseline.map((b, f) => b * (0.3 + 1.5 * Math.abs(Math.cos(f * 0.31))));
        const src = source({
            volume: Array.from({ length: 48 }, (_, f) => 0.6 + 0.4 * Math.sin(f * 0.23)),
            dynTarget: target,
            dynBaseline: baseline,
        });
        const delta = 12;
        const warp = warpOf([geo("c1", 0, 0.24)], [geo("c1", at(delta), 0.24)], true);
        const mapped = amplitudeMap(src, () => warp);
        const plain = amplitudeMap(src, () => null);
        for (let k = 0; k < 24; k += 1) {
            expect(mapped.factorAt?.(at(delta + k))).toBeCloseTo(
                plain.factorAt?.(at(k)) as number,
                10,
            );
        }
    });

    it("无映射时映射路径与既有行为逐值相同（稳态零影响）", () => {
        const baseline = Array.from(
            { length: 32 },
            (_, f) => 0.1 + 0.4 * Math.abs(Math.sin(f * 0.5)),
        );
        const src = source({
            volume: new Array<number>(32).fill(1),
            dynTarget: baseline.map((b) => b * 0.7),
            dynBaseline: baseline,
        });
        // 一侧挂映射 provider（恒返回 null），一侧完全不传 —— 稳态下必须逐值相同。
        const withProvider = amplitudeMap(src, () => null);
        const withoutProvider = makeLoudnessAmplitudeMap(
            src,
            { volume: () => null, dyn: () => null },
            () => 0,
        ) as unknown as WaveformAmplitudeFactors;
        for (let f = 0; f < 32; f += 1) {
            expect(withProvider.factorAt?.(at(f))).toBe(withoutProvider.factorAt?.(at(f)));
        }
        // 带查表也一样（映射恒为 null 时 LUT 的键与既有路径一致）。
        withProvider.beginWindow?.(at(0), at(31));
        for (let f = 0; f < 32; f += 1) {
            expect(withProvider.factorAt?.(at(f))).toBe(withoutProvider.factorAt?.(at(f)));
        }
    });
});

describe("用户曲线是否随几何搬移（镜像后端的锁定参数线开关）", () => {
    // 目标曲线在帧 0 与帧 4 处明显不同，用来区分"搬移"与"不搬移"。
    const src = source({
        volume: new Array<number>(8).fill(1),
        dynTarget: [0.8, 0.8, 0.5, 0.5, 0.4, 0.4, 0.4, 0.4],
        dynBaseline: new Array<number>(8).fill(0.5),
    });
    // 帧 [0,2) → [4,6)：纯移动。
    const origin = [geo("c1", 0, 0.02)];
    const moved = [geo("c1", at(4), 0.02)];

    it("锁定参数线关闭：目标曲线留在绝对时间（后端不会搬移它）", () => {
        const map = amplitudeMap(src, () => warpOf(origin, moved, false));
        // 帧 4 的目标仍是 0.4（原位置的值），基线取帧 0 的 0.5 → 0.8。
        expect(map.factorAt?.(at(4))).toBeCloseTo(0.4 / 0.5, 6);
    });

    it("锁定参数线开启：目标曲线跟着 clip 搬移（与后端同一语义）", () => {
        const map = amplitudeMap(src, () => warpOf(origin, moved, true));
        // 帧 4 的目标来自帧 0 的 0.8，基线同样来自帧 0 的 0.5 → 1.6。
        expect(map.factorAt?.(at(4))).toBeCloseTo(0.8 / 0.5, 6);
    });

    it("锁定参数线开启：被搬走的旧范围恢复为 pad（音量 1.0）", () => {
        const volumeSrc = source({
            volume: [2, 2, 2, 2, 1, 1, 1, 1],
            dynTarget: [],
            dynBaseline: [],
        });
        const map = amplitudeMap(volumeSrc, () => warpOf(origin, moved, true));
        // 新范围 [4,6)：音量取自帧 0..1（= 2）。
        expect(map.factorAt?.(at(4))).toBeCloseTo(2, 6);
        // 旧范围 [0,2) 未被新范围覆盖 → pad → 音量归 1。
        expect(map.factorAt?.(at(0))).toBeCloseTo(1, 6);
        // 既不在旧范围也不在新范围 → 恒等。
        expect(map.factorAt?.(at(6))).toBeCloseTo(1, 6);
    });

    it("★ Slip：曲线**不**跟着搬（后端对 Slip 不做参数线重映射）", () => {
        // 单调目标曲线：曲线若被搬移，取值会明显不同（可判别）。
        const slipSrc = source({
            volume: new Array<number>(8).fill(1),
            dynTarget: [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            dynBaseline: new Array<number>(8).fill(0.5),
        });
        // 同一时间轴区间，源窗口平移 0.01 s（1 帧）⇒ 内容整体提前 1 帧。
        const base = [geo("c1", 0, 0.08, { sourceStartSec: 0, sourceEndSec: 0.08 })];
        const slipped = [geo("c1", 0, 0.08, { sourceStartSec: 0.01, sourceEndSec: 0.09 })];
        for (const lock of [false, true]) {
            const map = amplitudeMap(slipSrc, () => warpOf(base, slipped, lock));
            // 帧 4：基线来自帧 5（= 0.5，内容搬了）；目标仍是该帧画的值 0.6（曲线没搬）。
            expect(map.factorAt?.(at(4))).toBeCloseTo(0.6 / 0.5, 6);
        }
    });
});

describe("增益变化（基线含静态 clip 增益）", () => {
    it("★ item 1.0→2.0：拖拽与松手的因子/上界逐值一致（已画目标）", () => {
        const target = new Array<number>(8).fill(0.8);
        const drag = amplitudeMap(
            source({
                volume: new Array<number>(8).fill(1),
                dynTarget: target,
                dynBaseline: new Array<number>(8).fill(0.5),
            }),
            () =>
                warpOf(
                    [geo("c1", 0, 0.08, { amplitudeGain: 1 })],
                    [geo("c1", 0, 0.08, { amplitudeGain: 2 })],
                ),
        );
        const release = amplitudeMap(
            source({
                volume: new Array<number>(8).fill(1),
                dynTarget: target,
                dynBaseline: new Array<number>(8).fill(1),
            }),
            () => null,
        );
        drag.beginWindow?.(0, at(7));
        release.beginWindow?.(0, at(7));
        for (let frame = 0; frame < 8; frame += 1) {
            expect(drag.factorAt?.(at(frame))).toBeCloseTo(
                release.factorAt?.(at(frame)) ?? Number.NaN,
                9,
            );
            expect(drag.levelCeilingOverWindow?.(at(frame), at(frame))).toBeCloseTo(
                release.levelCeilingOverWindow?.(at(frame), at(frame)) ?? Number.NaN,
                9,
            );
        }
    });

    const baseline = new Array<number>(8).fill(0.5);

    it("未画帧：增益变化后仍为「不改变」（目标跟随缩放后的原声）", () => {
        const src = source({
            volume: new Array<number>(8).fill(1),
            dynTarget: [...baseline],
            dynBaseline: baseline,
        });
        const map = amplitudeMap(src, () =>
            warpOf(
                [geo("c1", 0, 0.08, { amplitudeGain: 1 })],
                [geo("c1", 0, 0.08, { amplitudeGain: 2 })],
            ),
        );
        // 基线 ×2 → 1.0；未画帧的目标也取 1.0 ⇒ 增益 1（后端语义：未画 = 不改变）。
        expect(map.factorAt?.(at(2))).toBeCloseTo(1, 6);
    });

    it("画过的帧：目标不随增益缩放（它是绝对电平），增益按新基线兑现", () => {
        const src = source({
            volume: new Array<number>(8).fill(1),
            dynTarget: new Array<number>(8).fill(0.8),
            dynBaseline: baseline,
        });
        const map = amplitudeMap(src, () =>
            warpOf(
                [geo("c1", 0, 0.08, { amplitudeGain: 1 })],
                [geo("c1", 0, 0.08, { amplitudeGain: 2 })],
            ),
        );
        // 目标 0.8（绝对） / 新基线 1.0 = 0.8。
        expect(map.factorAt?.(at(2))).toBeCloseTo(0.8, 6);
    });

    it("★ 增益拉大时：拖拽期与松手后的波形逐像素一致（同一渲染口径）", () => {
        // 前端的波形幅度映射在拖拽与松手两条路径上只由「快照 + 几何映射」决定：
        // 拖拽期用按下前快照 + 乐观增益映射；松手用权威快照 + 无映射。
        // 两者必须在因子与上界上逐值一致，不存在任何「拖拽专用」的钳制/缩放分支。
        const oldBase = new Array<number>(8).fill(0.2);
        const newBase = new Array<number>(8).fill(0.8);
        const target = new Array<number>(8).fill(0.4);
        const makeSrc = (dynTarget: number[], dynBaseline: number[]) =>
            source({
                volume: new Array<number>(8).fill(1),
                dynTarget,
                dynBaseline,
            });
        const drag = amplitudeMap(makeSrc([...target], oldBase), () =>
            warpOf(
                [geo("c1", 0, 0.08, { amplitudeGain: 1 })],
                [geo("c1", 0, 0.08, { amplitudeGain: 4 })],
            ),
        );
        const release = amplitudeMap(makeSrc([...target], newBase), () => null);
        drag.beginWindow?.(at(0), at(7));
        release.beginWindow?.(at(0), at(7));
        for (let frame = 0; frame < 8; frame += 1) {
            expect(drag.factorAt?.(at(frame))).toBeCloseTo(
                release.factorAt?.(at(frame)) ?? Number.NaN,
                9,
            );
            expect(drag.levelCeilingOverWindow?.(at(frame), at(frame))).toBeCloseTo(
                release.levelCeilingOverWindow?.(at(frame), at(frame)) ?? Number.NaN,
                9,
            );
        }
        // 未画帧（目标物化为权威基线）在拉大增益后仍不改变增益。
        const unpainted = amplitudeMap(makeSrc([...newBase], oldBase), () =>
            warpOf(
                [geo("c1", 0, 0.08, { amplitudeGain: 1 })],
                [geo("c1", 0, 0.08, { amplitudeGain: 4 })],
            ),
        );
        unpainted.beginWindow?.(at(0), at(7));
        expect(unpainted.factorAt?.(at(2))).toBeCloseTo(1, 9);
        expect(unpainted.levelCeilingOverWindow?.(at(2), at(2))).toBeCloseTo(0.8, 9);
    });

    it("★ 增益拉大（1.0→4.0）：拖拽全程不被旧基线的上界钳住，且与松手逐值一致", () => {
        // 按下前基线 0.2（含旧增益 1），拉大到 4.0 后权威基线 0.8。
        // 波形几何层已把峰值乘上乐观增益 4.0，因此拖拽期的底噪增益与可达上界
        // 都必须基于 0.2 × 4 = 0.8：否则上界停在 0.2 × 目标，整个拖拽过程
        // 波形被「限制」住，只有松手换成新快照时才突变。
        const oldBase = new Array<number>(8).fill(0.2);
        const newBase = new Array<number>(8).fill(0.8);
        const target = new Array<number>(8).fill(0.4);
        const drag = amplitudeMap(
            source({
                volume: new Array<number>(8).fill(1),
                dynTarget: [...target],
                dynBaseline: oldBase,
            }),
            () =>
                warpOf(
                    [geo("c1", 0, 0.08, { amplitudeGain: 1 })],
                    [geo("c1", 0, 0.08, { amplitudeGain: 4 })],
                ),
        );
        const release = amplitudeMap(
            source({
                volume: new Array<number>(8).fill(1),
                dynTarget: [...target],
                dynBaseline: newBase,
            }),
            () => null,
        );
        drag.beginWindow?.(at(0), at(7));
        release.beginWindow?.(at(0), at(7));
        for (let frame = 0; frame < 8; frame += 1) {
            expect(drag.factorAt?.(at(frame))).toBeCloseTo(
                release.factorAt?.(at(frame)) ?? Number.NaN,
                9,
            );
            expect(drag.levelCeilingOverWindow?.(at(frame), at(frame))).toBeCloseTo(
                release.levelCeilingOverWindow?.(at(frame), at(frame)) ?? Number.NaN,
                9,
            );
        }
        // 未画帧（目标物化为权威基线）在拉大增益后仍不改变增益。
        const unpainted = amplitudeMap(
            source({
                volume: new Array<number>(8).fill(1),
                dynTarget: [...oldBase],
                dynBaseline: oldBase,
            }),
            () =>
                warpOf(
                    [geo("c1", 0, 0.08, { amplitudeGain: 1 })],
                    [geo("c1", 0, 0.08, { amplitudeGain: 4 })],
                ),
        );
        unpainted.beginWindow?.(at(0), at(7));
        expect(unpainted.factorAt?.(at(2))).toBeCloseTo(1, 6);
        expect(unpainted.levelCeilingOverWindow?.(at(2), at(2))).toBeCloseTo(0.8, 9);
    });

    it("★ 增益拉小（1.0→0.25）：拖拽与松手的因子/上界同样逐值一致", () => {
        const oldBase = new Array<number>(8).fill(0.5);
        const newBase = new Array<number>(8).fill(0.125);
        const target = new Array<number>(8).fill(0.2);
        const drag = amplitudeMap(
            source({
                volume: new Array<number>(8).fill(1),
                dynTarget: [...target],
                dynBaseline: oldBase,
            }),
            () =>
                warpOf(
                    [geo("c1", 0, 0.08, { amplitudeGain: 1 })],
                    [geo("c1", 0, 0.08, { amplitudeGain: 0.25 })],
                ),
        );
        const release = amplitudeMap(
            source({
                volume: new Array<number>(8).fill(1),
                dynTarget: [...target],
                dynBaseline: newBase,
            }),
            () => null,
        );
        drag.beginWindow?.(at(0), at(7));
        release.beginWindow?.(at(0), at(7));
        for (let frame = 0; frame < 8; frame += 1) {
            expect(drag.factorAt?.(at(frame))).toBeCloseTo(
                release.factorAt?.(at(frame)) ?? Number.NaN,
                9,
            );
            expect(drag.levelCeilingOverWindow?.(at(frame), at(frame))).toBeCloseTo(
                release.levelCeilingOverWindow?.(at(frame), at(frame)) ?? Number.NaN,
                9,
            );
        }
    });
});

describe("手势几何 → 映射的整链", () => {
    it("★ 从「按下时 / 当前」几何构造出的映射，能让波形保持形状", () => {
        const loud = new Array<number>(16).fill(0.5);
        const silent = new Array<number>(32).fill(0.0001);
        const baseline = [...loud, ...silent];
        const src = source({
            volume: new Array<number>(48).fill(1),
            dynTarget: [...baseline],
            dynBaseline: baseline,
        });

        const warp = warpOf([geo("c1", 0, 0.16)], [geo("c1", 0.16, 0.16)]);
        expect(warp).not.toBeNull();
        const map = amplitudeMap(src, () => warp);
        expect(map.factorAt?.(at(24))).toBeCloseTo(1, 6);
        // 未受影响区域（新范围之外）保持恒等：那里没有素材被搬动。
        const plain = amplitudeMap(src, () => null);
        expect(map.factorAt?.(at(40))).toBe(plain.factorAt?.(at(40)));
    });

    it("★ 延伸：新露出的帧不再被旧快照的残留基线压平（宣告未知 ⇒ 不施加动态增益）", () => {
        const loud = new Array<number>(16).fill(0.5);
        const silent = new Array<number>(32).fill(0.0001);
        const baseline = [...loud, ...silent];
        const src = source({
            volume: new Array<number>(48).fill(1),
            dynTarget: [...baseline],
            dynBaseline: baseline,
        });
        // 右边延伸：旧 [0,16) → 新 [0,32)。
        const warp = warpOf([geo("c1", 0, 0.16)], [geo("c1", 0, 0.32)]);
        const map = amplitudeMap(src, () => warp);
        // 保留区（帧 8）恒等 ⇒ 未画帧增益 1。
        expect(map.factorAt?.(at(8))).toBeCloseTo(1, 6);
        // 新露出区（帧 24）：旧快照那里是静音；未知语义下按"无动态增益"处理 ⇒ 1，
        // 而不是被"无内容淡出"压成 0。
        expect(map.factorAt?.(at(24))).toBeCloseTo(1, 6);
    });
});

/**
 * ★ 回归：窗口内**没有任何帧有已知基线**时，上界必须仍然给出一个**有限的正值**
 *（= `目标电平 × 音量`），而不是 `0`（钳到静音）、也不该是 `null`（放弃钳制）。
 *
 * 症状：拖拽延伸 / Slip 时，新揭示的帧"有峰值、但基线未知"。旧实现让这些帧整帧
 * 跳过，窗口内全部跳过时 `ceiling` 返回 `null` = **完全放弃上界钳制** —— 粗档
 * （L2）每列只剩 1 个桶、1 次求值，于是**整列**都不钳制，揭示区画出后端不会有的
 * 幻峰，松手拿到权威基线后才被压回去（"拖拽时略微不对、松手才恢复"）。
 *
 * 【为什么 `目标 × 音量` 就是正确的上界】`reachableLevel` 对非静音内容与基线无关
 *（`dynLevelTargetingGain(base, base) ≡ 1`），因此这个值**正是松手后权威基线给出的
 * 那个上界**。而动态增益本身仍退化为 1（`base := target`），与修复前逐值相同 ——
 * 本修复只补上界，不改乘数。
 *
 * 【与"无数据"的区别仍然保留】真正没有动态数据（`dynBaseline` 为空）时
 * `hasBaseline` 为 false，上界依旧不钳制（见 `loudnessLutEquivalence.test.ts`
 * 的「无动态基线时不钳制」）。
 */
describe("可达电平上界：揭示帧给出目标电平上界，而不是放弃钳制", () => {
    /** 有真实基线、目标与基线逐位相同（= 全部"未画"）。 */
    function undrawnSource(): LoudnessAutomationSource {
        const baseline = Array.from(
            { length: 48 },
            (_, f) => 0.3 + 0.2 * Math.abs(Math.sin(f * 0.3)),
        );
        return source({
            volume: new Array<number>(48).fill(1),
            dynTarget: [...baseline],
            dynBaseline: baseline,
        });
    }

    it("★ 整窗落在新揭示区（基线未知）⇒ 上界 = 目标电平（有限、非 0、非 null）", () => {
        const src = undrawnSource();
        // 右边延伸：`[0,16)` → `[0,32)`，帧 ≥16 的基线在旧快照里不可见。
        const warp = warpOf([geo("c1", 0, 0.16)], [geo("c1", 0, 0.32)]);
        for (const useLut of [false, true]) {
            const map = amplitudeMap(src, () => warp);
            if (useLut) map.beginWindow?.(at(0), at(47));
            const ceiling = map.levelCeilingOverWindow?.(at(20), at(24));
            expect(ceiling, `useLut=${useLut}`).not.toBeNull();
            expect(ceiling as number).toBeGreaterThan(0);
            // 音量恒 1 ⇒ 上界 = 窗口内最大的目标电平（目标与基线逐位相同）。
            let expected = 0;
            for (let f = 20; f <= 24; f += 1) {
                expected = Math.max(expected, src.dynTarget[f] as number);
            }
            expect(ceiling as number, `useLut=${useLut}`).toBeCloseTo(expected, 9);
        }
    });

    it("Slip 同理：被搬出旧覆盖范围的整窗 ⇒ 上界 = 目标电平", () => {
        const src = undrawnSource();
        // 源窗口右移 0.04 s（4 帧）：clip 占帧 [0,24)，映射 g(f) = f + 4，
        // 于是帧 ≥20 的基线落在旧覆盖范围 [0,24) 之外。
        const warp = warpOf(
            [geo("c1", 0, 0.24, { sourceStartSec: 0, sourceEndSec: 0.24 })],
            [geo("c1", 0, 0.24, { sourceStartSec: 0.04, sourceEndSec: 0.28 })],
        );
        for (const useLut of [false, true]) {
            const map = amplitudeMap(src, () => warp);
            if (useLut) map.beginWindow?.(at(0), at(47));
            const ceiling = map.levelCeilingOverWindow?.(at(21), at(23));
            expect(ceiling, `useLut=${useLut}`).not.toBeNull();
            expect(ceiling as number, `useLut=${useLut}`).toBeGreaterThan(0);
        }
        // 对照组：同一 clip 内靠前的帧仍在旧覆盖范围内 ⇒ 照常有上界。
        const map = amplitudeMap(src, () => warp);
        map.beginWindow?.(at(0), at(47));
        expect(map.levelCeilingOverWindow?.(at(8), at(12))).not.toBeNull();
    });

    it("★ 揭示区的上界与「松手后（无映射）」逐值一致", () => {
        const src = undrawnSource();
        const warp = warpOf([geo("c1", 0, 0.16)], [geo("c1", 0, 0.32)]);
        const drag = amplitudeMap(src, () => warp);
        drag.beginWindow?.(at(0), at(47));
        const release = amplitudeMap(src, () => null);
        release.beginWindow?.(at(0), at(47));
        for (let f = 17; f <= 30; f += 1) {
            // 揭示区在拖拽期与松手后给出同一个上界 ⇒ 该列的高度不会在松手瞬间跳变。
            expect(drag.levelCeilingOverWindow?.(at(f), at(f + 2))).toBeCloseTo(
                release.levelCeilingOverWindow?.(at(f), at(f + 2)) as number,
                9,
            );
        }
    });

    it("窗口内仍有已知帧时照常给出上界（修复不能变成「永不钳制」）", () => {
        const src = undrawnSource();
        const warp = warpOf([geo("c1", 0, 0.16)], [geo("c1", 0, 0.32)]);
        const map = amplitudeMap(src, () => warp);
        map.beginWindow?.(at(0), at(47));
        const ceiling = map.levelCeilingOverWindow?.(at(8), at(20));
        expect(ceiling).not.toBeNull();
        expect(ceiling as number).toBeGreaterThan(0);
    });

    it("用户把目标**画成 0**（真静音）时仍然钳到 0 —— 与「无数据」区分开", () => {
        // 目标全为 0：一个取值 0 的真实贡献，仍然应当把该窗钳成静音。
        const src = source({
            volume: new Array<number>(48).fill(1),
            dynTarget: new Array<number>(48).fill(0),
            dynBaseline: new Array<number>(48).fill(0.5),
        });
        for (const useLut of [false, true]) {
            const map = amplitudeMap(src, () => null);
            if (useLut) map.beginWindow?.(at(0), at(47));
            expect(map.levelCeilingOverWindow?.(at(8), at(12)), `useLut=${useLut}`).toBe(0);
        }
    });
});

describe("收尾竞态：新几何快照先于手势结束落地", () => {
    it("★ 把拖拽映射留在已含新增益的快照上会把上界压到 gain²（收尾判据必须挡住）", () => {
        // 按下时基线 0.5（增益 1）；拖到 0.25 后提交 —— 新快照的基线已含新增益
        // （0.125），未画帧的目标也物化为同一值。
        const oldBase = new Array<number>(8).fill(0.5);
        const newBase = new Array<number>(8).fill(0.125);
        const warp = warpOf(
            [geo("c1", 0, 0.08, { amplitudeGain: 1 })],
            [geo("c1", 0, 0.08, { amplitudeGain: 0.25 })],
        );
        // 拖拽期（旧快照）：上界 = 0.5 × 0.25 = 0.125。
        const drag = amplitudeMap(
            source({
                volume: new Array<number>(8).fill(1),
                dynTarget: [...oldBase],
                dynBaseline: oldBase,
            }),
            () => warp,
        );
        drag.beginWindow?.(at(0), at(7));
        expect(drag.levelCeilingOverWindow?.(at(2), at(2))).toBeCloseTo(0.125, 9);

        // 若错误地把映射留在新快照上：基线被再乘一次 0.25 ⇒ 上界 0.03125。
        const bad = amplitudeMap(
            source({
                volume: new Array<number>(8).fill(1),
                dynTarget: [...newBase],
                dynBaseline: newBase,
            }),
            () => warp,
        );
        bad.beginWindow?.(at(0), at(7));
        expect(bad.levelCeilingOverWindow?.(at(2), at(2))).toBeCloseTo(0.03125, 9);

        // 正确收尾（映射撤下）：上界与拖拽期逐值一致。
        const good = amplitudeMap(
            source({
                volume: new Array<number>(8).fill(1),
                dynTarget: [...newBase],
                dynBaseline: newBase,
            }),
            () => null,
        );
        good.beginWindow?.(at(0), at(7));
        expect(good.levelCeilingOverWindow?.(at(2), at(2))).toBeCloseTo(0.125, 9);
    });

    it("★ 松手瞬间先闪到 baselineScale²、下一次取数才闪回的根因：旧映射绝不能留在已含新增益的快照上", () => {
        // 完整时序：
        // 1) 拖拽期：旧快照 (基线 0.5) × 映射 (baselineScale = 0.25) ⇒ 上界 0.125（正确）；
        // 2) 提交回包让新快照 (基线 0.125) 先于 endClipGeometryPreview 落地：
        //    冻结基准 k1 不重定，映射仍在 ⇒ 上界被压成 0.03125（错误波形的起点）；
        // 3) 手势结束 dispatch：收尾判据必须命中，同一渲染撤下映射 ⇒ 上界 0.125（正确）。
        const oldBase = new Array<number>(8).fill(0.5);
        const newBase = new Array<number>(8).fill(0.125);
        const warp = warpOf(
            [geo("c1", 0, 0.08, { amplitudeGain: 1 })],
            [geo("c1", 0, 0.08, { amplitudeGain: 0.25 })],
        );
        const oldSnapshot = source({
            volume: new Array<number>(8).fill(1),
            dynTarget: [...oldBase],
            dynBaseline: oldBase,
        });
        const newSnapshot = source({
            volume: new Array<number>(8).fill(1),
            dynTarget: [...newBase],
            dynBaseline: newBase,
        });
        // 快照与映射成对构成一次渲染；收尾判据命中时两者在同一批里一起换成权威值。
        const drag = amplitudeMap(oldSnapshot, () => warp);
        drag.beginWindow?.(at(0), at(7));
        for (let frame = 0; frame < 8; frame += 1) {
            expect(drag.levelCeilingOverWindow?.(at(frame), at(frame))).toBeCloseTo(0.125, 9);
        }

        // 新快照落地但手势尚未结束（映射仍在）⇒ 错误帧 0.03125；
        // 这正是用户报告的「先闪烁到错误波形大小」。
        const wrong = amplitudeMap(newSnapshot, () => warp);
        wrong.beginWindow?.(at(0), at(7));
        expect(wrong.levelCeilingOverWindow?.(at(2), at(2))).toBeCloseTo(0.03125, 9);

        // 手势结束、收尾判据命中 ⇒ 同一渲染撤下映射 + 权威快照 ⇒ 正确大小 0.125，
        // 与拖拽期逐值一致（不再有第二次闪烁）。
        const settled = amplitudeMap(newSnapshot, () => null);
        settled.beginWindow?.(at(0), at(7));
        for (let frame = 0; frame < 8; frame += 1) {
            expect(settled.levelCeilingOverWindow?.(at(frame), at(frame))).toBeCloseTo(
                drag.levelCeilingOverWindow?.(at(frame), at(frame)) as number,
                9,
            );
        }
    });
});
