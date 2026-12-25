/**
 * 捕获区间列表的派生契约。
 *
 * 【要钉死什么】用户在捕获过程中可以把播放光标跳到任意位置再继续录。此前的实现把
 * 后端报的**并集**（首段起点 .. 末段终点）当成一条带子，于是"录了 0..3 秒、跳到
 * 30 秒、又录了 30..33 秒"在界面上是一条 0..33 秒的连续带 —— 中间 27 秒其实什么都
 * 没录到。这个文件把"必须逐段"钉成可执行的事实。
 */
import { expect, test } from "vitest";

import {
    MAX_LEAD_SEC,
    captureBandsAt,
    captureScrollExtentSec,
    deriveCaptureBands,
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
    expect(derived?.positionSec).toBe(33);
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
    expect(derived?.positionSec).toBeCloseTo(5 / 48_000, 9);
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

test("视觉播放头只补齐轮询间隙，且有上限", () => {
    const base = status({ runs: [{ startFrame: 0, endFrame: 48_000 }], positionFrame: 48_000 });
    // 视觉值只领先一点点 ⇒ 带子跟上去（这就是"不再一顿一顿"的那一段）。
    expect(deriveCaptureBands(base, 1.05)?.bands).toEqual([{ startSec: 0, endSec: 1.05 }]);
    // 视觉值离得很远（或本身就是陈旧的）⇒ 只延伸到上限。
    expect(deriveCaptureBands(base, 5)?.bands).toEqual([{ startSec: 0, endSec: 1 + MAX_LEAD_SEC }]);
    // 不在录制中时完全不跟随：`standby` / `ready` 都不是"正在长出来"。
    const standby = { ...base, state: "standby" as const, hostPlaying: false };
    expect(deriveCaptureBands(standby, 5)?.bands).toEqual([{ startSec: 0, endSec: 1 }]);
});

test("★ 参数编辑器的带子必须跟着视觉播放头走（问题 4）", () => {
    // 【旧实现上为什么红】参数编辑器只读 `getCaptureBands()`（非订阅快照，5 Hz），
    // 而光标是 60 Hz 插值值 —— 于是带子每 200 ms 往前跳一格。时间轴那条早就接了
    // 视觉播放头，同一个量在两个面板上走成两种节奏。
    const base = status({ runs: [{ startFrame: 0, endFrame: 48_000 }], positionFrame: 48_000 });
    expect(captureBandsAt(base, 1.2)?.bands).toEqual([{ startSec: 0, endSec: 1.2 }]);
    // 没有视觉值时退回快照（与 `deriveCaptureBands` 同一条路径）。
    expect(captureBandsAt(base, null)?.bands).toEqual([{ startSec: 0, endSec: 1 }]);
});

test("★ 宿主从不说自己在播时，带子照样要长（非实时预览）", () => {
    // 【旧实现上为什么红】`following` 要求 `status.hostPlaying`，而"应用非实时事件
    // FX"的预览里宿主把 `kPlaying` 全程留在 0 —— 于是带子永远不长，用户看到的是
    // "捕获光标在动、带子不动"。
    const previewing = {
        ...status({ runs: [{ startFrame: 0, endFrame: 48_000 }], positionFrame: 48_000 }),
        hostPlaying: false,
    };
    expect(deriveCaptureBands(previewing, 1.05)?.bands).toEqual([{ startSec: 0, endSec: 1.05 }]);
});

test("捕获中的位置可以推出可滚域延伸", () => {
    const recording = status({
        runs: [{ startFrame: 0, endFrame: 144_000 }],
        positionFrame: 1_440_000, // 30s
    });
    // 位置已经跳到 30s；即使最后一段只到 3s，滚动也必须能到当前位置。
    expect(captureScrollExtentSec(recording)).toBeGreaterThanOrEqual(30);
});

test("较早开始但更晚结束的段也必须计入可滚长度", () => {
    // 反向 seek 后可能出现 [0..100s] 与 [10..20s] 两段；按起点排序时最后一段
    // 不是最右端，不能只看最后一段。
    const recording = status({
        runs: [
            { startFrame: 0, endFrame: 4_800_000 },
            { startFrame: 480_000, endFrame: 960_000 },
        ],
        positionFrame: 960_000,
    });
    expect(captureScrollExtentSec(recording)).toBeGreaterThanOrEqual(100);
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
        status({ runs: [{ startFrame: 0, endFrame: 48_000 }], positionFrame: 48_000 }),
    );
    expect(fromZero?.bands[0].startSec).toBe(0);

    // 7.25 s = 348000 帧 @ 48 kHz，任意历史 offset 都不参与派生。
    const fromSeven = deriveCaptureBands(
        status({ runs: [{ startFrame: 348_000, endFrame: 396_000 }], positionFrame: 396_000 }),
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
    expect(derived?.bands).toEqual([{ startSec: 0, endSec: 1 }]);
    expect(derived?.positionSec).toBe(0);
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
