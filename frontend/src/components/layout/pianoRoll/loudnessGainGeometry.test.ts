/**
 * 增益拖拽期间「参数编辑器波形」与松手后逐像素一致的回归。
 *
 * 走真实 `buildWaveformGeometry`：拖拽期 = 按下前快照 + 乐观增益映射；
 * 松手后 = 权威快照 + 无映射。两条路径必须在同一套渲染口径下产出相同顶点。
 */
import { describe, expect, it } from "vitest";

import {
    makeLoudnessAmplitudeMap,
    type LoudnessAutomationSource,
} from "./PianoRollWaveformSurface";
import { createLoudnessGeometryWarp, type WarpClipGeometry } from "./loudnessGeometryWarp";
import { buildWaveformGeometry, type WaveformAmplitudeFactors } from "../../../waveform/geometry";
import type { WaveformScene, WaveformSceneSegment } from "../../../waveform/sceneBuilder";

const FP = 10;
function geo(
    id: string,
    startSec: number,
    lengthSec: number,
    amplitudeGain: number,
): WarpClipGeometry {
    return {
        id,
        startSec,
        lengthSec,
        amplitudeGain,
        sourceStartSec: 0,
        sourceEndSec: lengthSec,
        playbackRate: 1,
        reversed: false,
        loopEnabled: false,
    };
}
function src(dynBaseline: number[], dynTarget: number[]): LoudnessAutomationSource {
    return {
        startFrame: 0,
        stride: 1,
        framePeriodMs: FP,
        volume: dynBaseline.map(() => 1),
        dynTarget,
        dynBaseline,
    };
}
function render(
    gain: number,
    map: ReturnType<typeof makeLoudnessAmplitudeMap> | undefined,
    peak: number,
) {
    const segment: WaveformSceneSegment = {
        clipId: "c1",
        sourcePath: "/a.wav",
        sourceSampleRate: 1000,
        sourceStartSec: 0,
        sourceEndSec: 0.08,
        clipLocalStartSec: 0,
        clipLocalEndSec: 0.08,
        clipTotalDurationSec: 0.08,
        screenRect: { x: 0, y: 0, width: 80, height: 100 },
        reversed: false,
        amplitudeGain: gain,
        fadeInSec: 0,
        fadeOutSec: 0,
        fadeInShape: 0,
        fadeInDir: 0,
        fadeOutShape: 0,
        fadeOutDir: 0,
        alpha: 1,
        channelMode: 0,
        sourceChannels: 1,
    };
    const scene: WaveformScene = { segments: [segment], markers: [] };
    return buildWaveformGeometry({
        scene,
        color: "rgba(255,255,255,1)",
        getPeaks: () => ({
            min: new Float32Array([-peak, -peak, -peak, -peak, -peak, -peak, -peak, -peak]),
            max: new Float32Array([peak, peak, peak, peak, peak, peak, peak, peak]),
            dataStartSec: 0,
            dataDurationSec: 0.08,
            channels: 1,
        }),
        amplitudeMap: map,
        dpr: 1,
    }).vertices;
}
describe("增益拖拽：真实几何管线拖拽期与松手期逐顶点一致", () => {
    for (const gain of [4, 2, 0.5, 0.25]) {
        for (const painted of [false, true]) {
            for (const targetLevel of [0.1, 0.4]) {
                it(`gain=${gain} painted=${painted} target=${targetLevel}`, () => {
                    const oldBase = new Array<number>(8).fill(0.2);
                    const newBase = new Array<number>(8).fill(0.2 * gain);
                    // 画过的帧：目标绝对电平固定（与增益无关）；未画帧：目标随权威基线。
                    const target = painted ? new Array<number>(8).fill(targetLevel) : null;
                    const warp = createLoudnessGeometryWarp({
                        origin: [geo("c1", 0, 0.08, 1)],
                        clips: [geo("c1", 0, 0.08, gain)],
                        framePeriodMs: FP,
                        lockParamLines: false,
                    });
                    expect(warp).not.toBeNull();
                    for (const useLut of [false, true]) {
                        const dragMap = makeLoudnessAmplitudeMap(
                            src(oldBase, target ?? [...oldBase]),
                            { volume: () => null, dyn: () => null },
                            () => 0,
                            () => warp,
                        ) as ReturnType<typeof makeLoudnessAmplitudeMap> & WaveformAmplitudeFactors;
                        const releaseMap = makeLoudnessAmplitudeMap(
                            src(newBase, target ?? [...newBase]),
                            { volume: () => null, dyn: () => null },
                            () => 0,
                            () => null,
                        ) as ReturnType<typeof makeLoudnessAmplitudeMap> & WaveformAmplitudeFactors;
                        if (useLut) {
                            dragMap.beginWindow?.(0, 0.08);
                            releaseMap.beginWindow?.(0, 0.08);
                        }
                        const dragVerts = render(gain, dragMap, 0.2);
                        const releaseVerts = render(gain, releaseMap, 0.2);
                        expect(dragVerts.length, `useLut=${useLut}`).toBe(releaseVerts.length);
                        for (let i = 0; i < dragVerts.length; i += 1) {
                            expect(dragVerts[i], `useLut=${useLut} vertex=${i}`).toBeCloseTo(
                                releaseVerts[i] as number,
                                6,
                            );
                        }
                    }
                });
            }
        }
    }
});
