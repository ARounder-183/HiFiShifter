/**
 * Loop 回绕 / 媒体边界标记：**一份数学**（I409）。
 *
 * 波形面（WebGL）与细节层（Canvas2D）都调 `resolveLoopMarkerSpecs`。这组用例
 * 钉的是"两边不可能各说一个周期"：音频（媒体时长 D）与纯 MIDI（内容长度 D）
 * 的头部进入段 / 周期 / 边界必须由同一套锚点数学给出。
 */
import { describe, expect, it } from "vitest";

import { resolveLoopMarkerSpecs } from "./loopMarkers";

const AUDIO = {
    sourcePath: "/a.wav",
    durationSec: 4,
    durationFrames: null,
    sourceSampleRate: null,
} as const;

describe("Loop：按回绕周期铺标记", () => {
    it("整文件 Loop：头部进入段之后每个整周期一个", () => {
        const specs = resolveLoopMarkerSpecs({
            ...AUDIO,
            loopEnabled: true,
            reversed: false,
            lengthSec: 10,
            playbackRate: 1,
            sourceStartSec: 0,
            sourceEndSec: 4,
        });
        // 4s 周期、10s clip ⇒ 4 / 8 两个回绕点（0 处不画）。
        expect(specs.map((spec) => spec.localSec)).toEqual([4, 8]);
        expect(specs.every((spec) => spec.kind === "loop")).toBe(true);
    });

    it("从中间进入：首个标记在头部段耗尽处，不是 k×周期", () => {
        const specs = resolveLoopMarkerSpecs({
            ...AUDIO,
            loopEnabled: true,
            reversed: false,
            lengthSec: 10,
            playbackRate: 1,
            sourceStartSec: 3,
            sourceEndSec: 4,
        });
        // 头部进入段 = D − mod(ss, D) = 1s ⇒ 1 / 5 / 9。
        expect(specs.map((spec) => spec.localSec)).toEqual([1, 5, 9]);
    });

    it("播放倍率把周期换算到时间线时间", () => {
        const specs = resolveLoopMarkerSpecs({
            ...AUDIO,
            loopEnabled: true,
            reversed: false,
            lengthSec: 10,
            playbackRate: 2,
            sourceStartSec: 0,
            sourceEndSec: 4,
        });
        // 周期 4s / 2 = 2s ⇒ 2 / 4 / 6 / 8。
        expect(specs.map((spec) => spec.localSec)).toEqual([2, 4, 6, 8]);
    });

    it("纯 MIDI：周期来自内容长度，入口即窗口起点", () => {
        const specs = resolveLoopMarkerSpecs({
            loopEnabled: true,
            reversed: false,
            lengthSec: 3,
            playbackRate: 1,
            sourceStartSec: 0,
            sourceEndSec: 1,
            sourcePath: null,
            midiTakeLengthSec: 1,
        });
        expect(specs.map((spec) => spec.localSec)).toEqual([1, 2]);
    });

    it("fromLocalSec 跳过视口左侧的整周期（长循环不会空转）", () => {
        const specs = resolveLoopMarkerSpecs({
            ...AUDIO,
            durationSec: 1,
            loopEnabled: true,
            reversed: false,
            lengthSec: 1000,
            playbackRate: 1,
            sourceStartSec: 0,
            sourceEndSec: 1,
            fromLocalSec: 900,
        });
        expect(specs[0]!.localSec).toBeCloseTo(900, 6);
        expect(specs).toHaveLength(100);
    });

    it("toLocalSec 只产出严格早于它的标记", () => {
        const specs = resolveLoopMarkerSpecs({
            ...AUDIO,
            durationSec: 1,
            loopEnabled: true,
            reversed: false,
            lengthSec: 10,
            playbackRate: 1,
            sourceStartSec: 0,
            sourceEndSec: 1,
            fromLocalSec: 2,
            toLocalSec: 4.5,
        });
        // 起点含、终点不含：恰好落在视口左缘的标记要画，右缘的不画。
        expect(specs.map((spec) => spec.localSec)).toEqual([2, 3, 4]);
    });
});

describe("非 Loop：媒体 / 内容边界", () => {
    it("两端边界都落在 clip 内部时各出一个", () => {
        const specs = resolveLoopMarkerSpecs({
            ...AUDIO,
            loopEnabled: false,
            reversed: false,
            lengthSec: 6,
            playbackRate: 1,
            // 源窗口从 1s 开始、clip 6s ⇒ 边界 0s 落在 clip 之前，只有 4s 那个。
            sourceStartSec: 1,
            sourceEndSec: 4,
        });
        expect(specs.map((spec) => spec.localSec)).toEqual([3]);
        expect(specs[0]!.kind).toBe("media-boundary");
    });

    it("倒放按消费方向投影边界", () => {
        const specs = resolveLoopMarkerSpecs({
            ...AUDIO,
            loopEnabled: false,
            reversed: true,
            lengthSec: 6,
            playbackRate: 1,
            sourceStartSec: 1,
            sourceEndSec: 5,
        });
        // 倒放：t = (se − b) / rate ⇒ b=0 → 5s，b=4 → 1s。
        expect(specs.map((spec) => spec.localSec)).toEqual([1, 5]);
    });

    it("恰好在两端的不画（与 drawLoopMarkers 的约定一致）", () => {
        const specs = resolveLoopMarkerSpecs({
            ...AUDIO,
            loopEnabled: false,
            reversed: false,
            lengthSec: 4,
            playbackRate: 1,
            sourceStartSec: 0,
            sourceEndSec: 4,
        });
        expect(specs).toEqual([]);
    });
});
