/**
 * 捕获区间列表的派生契约。
 *
 * 【要钉死什么】用户在捕获过程中可以把播放光标跳到任意位置再继续录。此前的实现把
 * 后端报的**并集**（首段起点 .. 末段终点）当成一条带子，于是"录了 0..3 秒、跳到
 * 30 秒、又录了 30..33 秒"在界面上是一条 0..33 秒的连续带 —— 中间 27 秒其实什么都
 * 没录到。这个文件把"必须逐段"钉成可执行的事实。
 *
 * 【本轮新增的第二组契约】带子的**右缘**只能来自「呈现前沿」：`min(内容写头,
 * 宿主 UI 光标)`。写头（`positionFrame`）在 VEGAS 上领先光标 0.43–0.67 s ——
 * 拿它当光标画，带子就停在光标右侧（90d 之后的现场）。
 */
import { afterEach, expect, test, vi } from "vitest";

import * as frontendLogModule from "../../services/frontendLog";
import {
    captureBandsAt,
    captureScrollExtentSec,
    createCaptureBandFrontierGate,
    deriveCaptureBands,
    gateCaptureBands,
    resetCaptureRangeWarningsForTests,
} from "./captureRange";
import type { CaptureStatus } from "./captureApi";

/**
 * 一个最小的状态载荷（只填本函数关心的字段）。
 *
 * 走 `unknown` 是有意的：派生函数只读 `capture` 与 `sampleRate`，把载荷的其余字段
 * 全部填满只会让这份夹具变成第二个 `CaptureStatus` 定义，改一处就要改两处。
 */
function status(capture: Partial<NonNullable<CaptureStatus["capture"]>> | null): CaptureStatus {
    return {
        state: capture === null ? "standby" : "recording",
        standby: capture === null,
        recording: null,
        capture:
            capture === null
                ? null
                : {
                      startFrame: 0,
                      endFrame: 0,
                      positionFrame: 0,
                      sampleRate: 48_000,
                      runs: [],
                      ...capture,
                  },
        material: null,
        hasMaterial: false,
        span: null,
        takes: [],
        missingTakes: [],
        options: {
            maxDurationSec: 60,
            segmentSec: 8,
            monitor: false,
            outsidePassthrough: false,
        },
        takeCount: 0,
        activeTake: null,
        sawContext: true,
        sawInput: true,
        sawOffline: false,
        canCapture: true,
        hostPlaying: true,
        unsupportedPrecision: false,
        limitWarning: false,
        araBound: false,
        araSupported: false,
        backendError: null,
    } as unknown as CaptureStatus;
}

afterEach(() => {
    vi.restoreAllMocks();
});

test("没有在捕获时返回 null", () => {
    expect(deriveCaptureBands(status(null))).toBeNull();
    expect(deriveCaptureBands(null)).toBeNull();
});

test("跳播产生的两段必须画成两条带，而不是被并成一条", () => {
    const derived = deriveCaptureBands(
        status({
            runs: [
                { startFrame: 0, endFrame: 144_000 },
                { startFrame: 1_440_000, endFrame: 1_584_000 },
            ],
            positionFrame: 1_584_000,
        }),
    );
    expect(derived?.bands).toEqual([
        { startSec: 0, endSec: 3 },
        { startSec: 30, endSec: 33 },
    ]);
    expect(derived?.contentHeadSec).toBe(33);
});

test("当前位置只延长**最后一段**，历史段不得被拉到当前位置", () => {
    // 若把 max(endFrame, positionFrame) 应用到每一段，第一段会变成 0..25 —— 那正是
    // 本项最容易写错的一行，也正是"又并成一整条"的成因。
    const derived = deriveCaptureBands(
        status({
            runs: [
                { startFrame: 0, endFrame: 48_000 },
                { startFrame: 1_152_000, endFrame: 1_200_000 },
            ],
            positionFrame: 1_200_000,
        }),
    );
    expect(derived?.bands[0]).toEqual({ startSec: 0, endSec: 1 });
    expect(derived?.bands[1]).toEqual({ startSec: 24, endSec: 25 });
});

test("旧载荷（没有 runs）退回并集那一段", () => {
    const derived = deriveCaptureBands(
        status({ startFrame: 0, endFrame: 96_000, positionFrame: 96_000, runs: [] }),
    );
    expect(derived?.bands).toEqual([{ startSec: 0, endSec: 2 }]);
});

test("零长度区间被丢弃，但仍返回位置（位置线不该跟着消失）", () => {
    // 【为什么这条契约变了】此前 `bands.length === 0` 直接返回 `null`，`CaptureRangeLayer`
    // 于是整层 `return null` —— 录制刚起或 seek 之后**连位置线一起消失**，用户以为
    // 捕获停了。位置线不依赖任何一段已经成立。
    const derived = deriveCaptureBands(
        status({ runs: [{ startFrame: 5, endFrame: 5 }], positionFrame: 5 }),
    );
    expect(derived?.bands).toEqual([]);
    expect(derived?.contentHeadSec).toBeCloseTo(5 / 48_000, 9);
});

test("前向 seek 之后带子不得横跨空洞", () => {
    // 宿主把光标跳到 30 秒时 `positionFrame` 立刻跳过去，而那里一个样本都没录。
    // 无条件 `max(end, position)` 会把最后一段拉成 0..30 —— 一整条撒谎的带子。
    const derived = deriveCaptureBands(
        status({
            runs: [{ startFrame: 0, endFrame: 48_000 }],
            positionFrame: 1_440_000,
        }),
    );
    expect(derived?.bands).toEqual([{ startSec: 0, endSec: 1 }]);
});

// ── 呈现前沿：带右缘 = min(内容写头, 宿主 UI 光标) ─────────────────────────

/** 现场形状：写头 1.0 s，宿主光标 0.625 s（`ui_offset` = 0.375 s）。 */
function frontierStatus(): CaptureStatus {
    return status({
        runs: [{ startFrame: 0, endFrame: 48_000 }],
        positionFrame: 48_000,
        uiPlayheadFrame: 30_000,
    });
}

test("★ 捕获带右缘来自 uiPlayheadFrame，不是内容写头", () => {
    const derived = deriveCaptureBands(frontierStatus());
    expect(derived?.bands).toEqual([{ startSec: 0, endSec: 0.625 }]);
    expect(derived?.contentHeadSec).toBe(1);
    expect(derived?.frontierSec).toBe(0.625);
});

test("★ 视觉播放头把右缘补到 60 Hz（在写头以内）", () => {
    const derived = deriveCaptureBands(frontierStatus(), 0.7);
    expect(derived?.bands).toEqual([{ startSec: 0, endSec: 0.7 }]);
});

test("★ 视觉值超过内容写头时被写头封顶（写头是真正的上限）", () => {
    const derived = deriveCaptureBands(frontierStatus(), 5);
    expect(derived?.bands).toEqual([{ startSec: 0, endSec: 1 }]);
    expect(derived?.frontierSec).toBe(1);
});

test("★ 旧载荷没有 uiPlayheadFrame：退回内容写头，并只告警一次", () => {
    const warn = vi.spyOn(frontendLogModule, "frontendLog").mockImplementation(() => undefined);
    resetCaptureRangeWarningsForTests();
    const legacy = status({
        runs: [{ startFrame: 0, endFrame: 48_000 }],
        positionFrame: 48_000,
    });
    expect(deriveCaptureBands(legacy)?.bands).toEqual([{ startSec: 0, endSec: 1 }]);
    expect(deriveCaptureBands(legacy)?.bands).toEqual([{ startSec: 0, endSec: 1 }]);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn.mock.calls[0][0]).toBe("warn");
});

test("★ 多段时只裁当前段（覆盖内容写头的那一段），已封口段不动", () => {
    const derived = deriveCaptureBands(
        status({
            runs: [
                { startFrame: 0, endFrame: 48_000 },
                { startFrame: 1_440_000, endFrame: 1_584_000 },
            ],
            positionFrame: 1_584_000,
            uiPlayheadFrame: 1_449_600, // 30.2 s
        }),
    );
    expect(derived?.bands[0]).toEqual({ startSec: 0, endSec: 1 });
    expect(derived?.bands[1]).toEqual({ startSec: 30, endSec: 30.2 });
});

test("★ 向后 seek：当前段右缘回到前沿，已封口段不受影响", () => {
    const derived = deriveCaptureBands(
        status({
            runs: [
                { startFrame: 0, endFrame: 48_000 },
                { startFrame: 1_440_000, endFrame: 1_584_000 },
            ],
            positionFrame: 1_584_000,
            uiPlayheadFrame: 48_000, // 前沿回到 1 s
        }),
    );
    // 当前段（30..33）被前沿裁到 30 之前 → 这一段还没有「被听到」的部分，不画。
    // 已封口的第一段（0..1）原样保留。
    expect(derived?.bands).toEqual([{ startSec: 0, endSec: 1 }]);
});

test("★ 宿主从不说自己在播时，带子照样要长（非实时预览）", () => {
    // 【旧实现上为什么红】`following` 要求 `status.hostPlaying`，而"应用非实时事件
    // FX"的预览里宿主把 `kPlaying` 全程留在 0 —— 于是带子永远不长。
    const previewing = {
        ...status({
            runs: [{ startFrame: 0, endFrame: 48_000 }],
            positionFrame: 48_000,
            uiPlayheadFrame: 30_000,
        }),
        hostPlaying: false,
    };
    expect(deriveCaptureBands(previewing, 0.7)?.bands).toEqual([{ startSec: 0, endSec: 0.7 }]);
});

test("★ 参数编辑器的带子跟着视觉播放头走（同一个派生）", () => {
    expect(captureBandsAt(frontierStatus(), 0.7)?.bands).toEqual([{ startSec: 0, endSec: 0.7 }]);
    // 没有视觉值时退回 5 Hz 基线（uiPlayheadFrame），不是写头。
    expect(captureBandsAt(frontierStatus(), null)?.bands).toEqual([{ startSec: 0, endSec: 0.625 }]);
});

test("捕获中的位置可以推出可滚域延伸", () => {
    const recording = status({
        runs: [{ startFrame: 0, endFrame: 144_000 }],
        positionFrame: 1_440_000, // 30s
    });
    // 位置已经跳到 30s；即使最后一段只到 3s，滚动也必须能到当前位置。
    expect(captureScrollExtentSec(recording)).toBeGreaterThanOrEqual(30);
});

test("可滚域不再加「领先量」，以内容写头为准", () => {
    const recording = status({
        runs: [{ startFrame: 0, endFrame: 48_000 }],
        positionFrame: 48_000,
        uiPlayheadFrame: 30_000,
    });
    // 前沿只影响带子的右缘；可滚域仍由内容写头决定（不会因为光标落后而变短）。
    expect(captureScrollExtentSec(recording)).toBe(1);
});

test("没有捕获 / 采样率非法时没有额外长度", () => {
    expect(captureScrollExtentSec(null)).toBe(0);
    expect(captureScrollExtentSec(status(null))).toBe(0);
    expect(captureScrollExtentSec(status({ sampleRate: 0 }))).toBe(0);
});

test("捕获带起点留在工程内容域：0 秒或 7.25 秒都不含 UI 播放头 offset", () => {
    // VEGAS 现场曾报 `ui_offset=16822` @ 48 kHz = 0.350458 s。捕获状态现在逐值
    // 保留 Recorder 的工程帧，所以派生结果必须从 0 开始，而不是从 −0.35 秒开始。
    const fromZero = deriveCaptureBands(
        status({
            runs: [{ startFrame: 0, endFrame: 48_000 }],
            positionFrame: 48_000,
            uiPlayheadFrame: 48_000,
        }),
    );
    expect(fromZero?.bands[0].startSec).toBe(0);

    // 7.25 s = 348000 帧 @ 48 kHz，任意历史 offset 都不参与派生。
    const fromSeven = deriveCaptureBands(
        status({
            runs: [{ startFrame: 348_000, endFrame: 396_000 }],
            positionFrame: 396_000,
            uiPlayheadFrame: 396_000,
        }),
    );
    expect(fromSeven?.bands[0]).toEqual({ startSec: 7.25, endSec: 8.25 });
});

test("损坏的负帧被夹到 0，不生成负 UI 坐标", () => {
    const derived = deriveCaptureBands(
        status({
            runs: [{ startFrame: -16_822, endFrame: 48_000 }],
            positionFrame: -16_822,
            startFrame: -16_822,
            endFrame: 48_000,
        }),
    );
    expect(derived?.contentHeadSec).toBe(0);
    expect(derived?.bands.every((band) => band.startSec >= 0 && band.endSec >= 0)).toBe(true);
    expect(derived?.bands).toEqual([]);
});

test("采样率不可用时返回 null（不猜一个率去画）", () => {
    expect(
        deriveCaptureBands(
            status({
                sampleRate: 0,
                runs: [{ startFrame: 0, endFrame: 48_000 }],
                positionFrame: 48_000,
            }),
        ),
    ).toBeNull();
});

// ── 单调闸：视觉时钟纠偏时右缘不该回退 ────────────────────────────────

test("同一代次内，右缘被单调闸顶住（回退几毫秒不抖）", () => {
    const gate = createCaptureBandFrontierGate();
    const first = gateCaptureBands(gate, deriveCaptureBands(frontierStatus(), 0.7));
    expect(first?.bands).toEqual([{ startSec: 0, endSec: 0.7 }]);
    const regressed = gateCaptureBands(gate, deriveCaptureBands(frontierStatus(), 0.69));
    expect(regressed?.bands).toEqual([{ startSec: 0, endSec: 0.7 }]);
    // 前沿线（时间轴用它画）与带子右缘同值。
    expect(regressed?.frontierSec).toBe(0.7);
    // 仍然不能越过内容写头。
    const forward = gateCaptureBands(gate, deriveCaptureBands(frontierStatus(), 0.8));
    expect(forward?.bands).toEqual([{ startSec: 0, endSec: 0.8 }]);
});

test("内容写头回退（真 seek）时单调闸清零，带子跟着缩回", () => {
    const gate = createCaptureBandFrontierGate();
    gateCaptureBands(gate, deriveCaptureBands(frontierStatus(), 0.7));
    // 向后 seek：写头也回退了（Recorder 在新位置写块）。
    const seeked = status({
        runs: [{ startFrame: 0, endFrame: 24_000 }],
        positionFrame: 24_000,
        uiPlayheadFrame: 24_000,
    });
    expect(gateCaptureBands(gate, deriveCaptureBands(seeked, 0.5))?.bands).toEqual([
        { startSec: 0, endSec: 0.5 },
    ]);
});

test("离开 recording 之后单调闸清零", () => {
    const gate = createCaptureBandFrontierGate();
    gateCaptureBands(gate, deriveCaptureBands(frontierStatus(), 0.7));
    const paused = { ...frontierStatus(), state: "standby" as const };
    // 暂停后视觉值停在 0.5，5 Hz 基线仍是 0.625 → 前沿 = max(基线, 视觉) = 0.625。
    // 闸清零之后带子可以回到基线（而不是被上一帧的 0.7 钉住）。
    expect(gateCaptureBands(gate, deriveCaptureBands(paused, 0.5))?.bands).toEqual([
        { startSec: 0, endSec: 0.625 },
    ]);
});

test("前沿把当前段裁没（段数变了）时，单调闸不得把上一段拉长", () => {
    const gate = createCaptureBandFrontierGate();
    const twoBands = status({
        runs: [
            { startFrame: 0, endFrame: 48_000 },
            { startFrame: 1_440_000, endFrame: 1_584_000 },
        ],
        positionFrame: 1_584_000,
        uiPlayheadFrame: 1_449_600, // 30.2 s
    });
    gateCaptureBands(gate, deriveCaptureBands(twoBands));
    // 前沿回到 1 s（内容写头未变）：当前段 [30, 30.2] 被裁没 → 段数 2 → 1。
    // 若闸按「上一帧的右缘」把最后一段抬回去，已封口的第一段会被拉长到 30.2 s。
    const seeked = {
        ...twoBands,
        capture: { ...twoBands.capture!, uiPlayheadFrame: 48_000 },
    };
    expect(gateCaptureBands(gate, deriveCaptureBands(seeked))?.bands).toEqual([
        { startSec: 0, endSec: 1 },
    ]);
});

test("没有捕获时单调闸清零", () => {
    const gate = createCaptureBandFrontierGate();
    gateCaptureBands(gate, deriveCaptureBands(frontierStatus(), 0.7));
    expect(gateCaptureBands(gate, null)).toBeNull();
    expect(gate.presentedEndSec).toBeNull();
});
