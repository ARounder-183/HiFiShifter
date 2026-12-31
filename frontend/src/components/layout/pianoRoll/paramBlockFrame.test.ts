import { describe, expect, it } from "vitest";

import type { ParamViewSegment } from "./types";
import { createLiveEditOverride } from "./strokeBuffer";
import {
    buildParamBlockFrameCenters,
    resolveParamBlockFrameValue,
    resolveParamBlockFrameView,
    resolveParamBlockPanelValues,
} from "./paramBlockFrame";
import type { ParamBlock } from "./paramBlocks";

const authoritative: ParamViewSegment = {
    key: "v2|track|pitch|0|4|1",
    framePeriodMs: 5,
    startFrame: 0,
    stride: 1,
    referenceKind: "source_curve",
    orig: [60, 60, 60, 60],
    edit: [60, 60, 60, 60],
    edited: [],
};

describe("param block visual frame", () => {
    it("uses the interaction curve as the only source for lines and block sampling", () => {
        const interaction = { ...authoritative, edit: [64, 64, 64, 64] };
        // live 覆盖按绝对帧投影到当前窗口：只画了 4 帧，正好覆盖 authoritative 的窗口。
        const live = createLiveEditOverride("v2|track|pitch", 1);
        live.buffer.write(authoritative.startFrame, [62, 62, 62, 62]);
        const frameView = resolveParamBlockFrameView({
            interaction,
            live,
            paramView: authoritative,
        });

        expect(frameView).toBe(interaction);
    });

    it("derives an automatic block center from the current frame curve", () => {
        const interaction = { ...authoritative, edit: [64, 64, 64, 64] };
        const value = resolveParamBlockFrameValue({
            block: {
                startSec: 0,
                endSec: 0.02,
                averageValue: 58,
            },
            samples: {
                values: interaction.edit,
                startFrame: interaction.startFrame,
                stride: interaction.stride,
                framePeriodMs: interaction.framePeriodMs,
                isPitch: true,
                param: "pitch",
            },
        });

        expect(value).toBe(64);
    });

    it("uses the gesture frame center immediately while curve sampling catches up", () => {
        const value = resolveParamBlockFrameValue({
            block: {
                startSec: 0,
                endSec: 0.02,
                averageValue: 58,
                displayCenterValue: 48,
                frameCenterValue: 65,
            },
            samples: {
                values: authoritative.edit,
                startFrame: authoritative.startFrame,
                stride: authoritative.stride,
                framePeriodMs: authoritative.framePeriodMs,
                isPitch: true,
                param: "pitch",
            },
        });

        expect(value).toBe(65);
    });

    it("moves every selected block center by the same gesture delta", () => {
        const centers = buildParamBlockFrameCenters({
            blocks: [
                { id: "a", anchorValue: 60 },
                { id: "b", anchorValue: 64 },
            ],
            valueDelta: 2,
            param: "pitch",
            snapToSemitone: true,
        });

        expect([...centers]).toEqual([
            ["a", 62],
            ["b", 66],
        ]);
    });

    it("uses the derived fallback when no samples overlap", () => {
        const value = resolveParamBlockFrameValue({
            block: {
                startSec: 10,
                endSec: 11,
                averageValue: 58,
            },
            samples: {
                values: [64, 64, 64],
                startFrame: 0,
                stride: 1,
                framePeriodMs: 5,
                isPitch: true,
                param: "pitch",
            },
        });

        expect(value).toBe(58);
    });

    it("keeps an explicit drag target when a new sampled curve has a different cluster center", () => {
        expect(
            resolveParamBlockFrameValue({
                block: { startSec: 0, endSec: 0.02, averageValue: 58, logicalCenterValue: 62.5 },
                samples: {
                    values: [64, 64, 64, 64],
                    startFrame: 0,
                    stride: 1,
                    framePeriodMs: 5,
                    isPitch: true,
                    param: "pitch",
                },
            }),
        ).toBe(62.5);
    });

    it("honors the frozen center during a time resize or transition preview", () => {
        expect(
            resolveParamBlockFrameValue({
                block: { startSec: 0, endSec: 0.02, displayCenterValue: 61 },
                samples: {
                    values: [64, 64, 64, 64],
                    startFrame: 0,
                    stride: 1,
                    framePeriodMs: 5,
                    isPitch: true,
                    param: "pitch",
                },
            }),
        ).toBe(61);
    });

    it.each([
        ["volume", 1],
        ["dyn", 0.4],
        ["tension", 20],
        ["formant_shift_cents", -100],
        ["pitch_offset_cents", 50],
    ])("does not place a %s block at the pitch note's saved MIDI center", (param, value) => {
        expect(
            resolveParamBlockFrameValue({
                block: { startSec: 0, endSec: 0.02, averageValue: 64, logicalCenterValue: 64 },
                samples: {
                    values: [value, value, value, value],
                    startFrame: 0,
                    stride: 1,
                    framePeriodMs: 5,
                    isPitch: false,
                    param,
                },
            }),
        ).toBe(value);
    });

    it("keeps a persisted manual value for non-pitch user blocks", () => {
        const userBlock: ParamBlock = {
            id: "volume-block",
            rootTrackId: "track",
            kind: "user",
            startSec: 0,
            endSec: 0.02,
            members: [],
            averageValue: 0.3,
            manualValue: 0.8,
        };
        const volumeView = {
            ...authoritative,
            key: "v2|track|volume|0|4|1",
            edit: [0.3, 0.3, 0.3, 0.3],
        };
        const volume = resolveParamBlockPanelValues({
            blocks: [userBlock],
            param: "volume",
            paramView: volumeView,
            fallbackValue: 0,
        })[0];
        expect(volume.averageValue).toBe(0.8);
        expect(volume.manualValue).toBe(0.8);

        const autoBlock: ParamBlock = { ...userBlock, kind: "auto" };
        expect(
            resolveParamBlockPanelValues({
                blocks: [autoBlock],
                param: "volume",
                paramView: volumeView,
                fallbackValue: 0,
            })[0].averageValue,
        ).toBe(0.3);
    });

    it("derives each parameter from its own curve while preserving the pitch placement", () => {
        const block: ParamBlock = {
            id: "note",
            rootTrackId: "track",
            kind: "auto",
            startSec: 0,
            endSec: 0.02,
            members: [],
            averageValue: 64,
            manualValue: 64,
        };
        for (const [param, value] of [
            ["volume", 1],
            ["dyn", 0.4],
            ["tension", 20],
        ] as const) {
            const pv = {
                ...authoritative,
                key: `v2|track|${param}|0|4|1`,
                edit: [value, value, value, value],
            };
            const current = resolveParamBlockPanelValues({
                blocks: [block],
                param,
                paramView: pv,
                fallbackValue: 0,
            })[0];
            expect(current.averageValue).toBe(value);
            expect(current.manualValue).toBeNull();
        }
        const pitch = resolveParamBlockPanelValues({
            blocks: [block],
            param: "pitch",
            paramView: authoritative,
            fallbackValue: 60,
        })[0];
        expect(pitch.averageValue).toBe(64);
        expect(pitch.manualValue).toBe(64);
        expect(block.manualValue).toBe(64);
        expect(
            resolveParamBlockPanelValues({
                blocks: [block],
                param: "volume",
                paramView: null,
                fallbackValue: 1,
            })[0].averageValue,
        ).toBeNull();
        expect(
            resolveParamBlockPanelValues({
                blocks: [block],
                param: "volume",
                paramView: null,
                fallbackValue: 1,
                allowFallback: true,
            })[0].averageValue,
        ).toBe(1);
        expect(
            resolveParamBlockPanelValues({
                blocks: [block],
                param: "volume",
                paramView: null,
                fallbackValue: 1,
                previousValues: new Map([["note", { value: 0.75, startSec: 0, endSec: 0.02 }]]),
            })[0].averageValue,
        ).toBe(0.75);
        // A trimmed/slipped block keeps its logical identity: reusing the last
        // value is required so a left-cut block never disappears on refresh.
        expect(
            resolveParamBlockPanelValues({
                blocks: [block],
                param: "volume",
                paramView: null,
                fallbackValue: 1,
                previousValues: new Map([["note", { value: 0.75, startSec: 0.1, endSec: 0.12 }]]),
            })[0].averageValue,
        ).toBe(0.75);
    });
});

it("does not project a previous parameter or root's preview into the new editor", () => {
    const stale = { ...authoritative, edit: [90, 90, 90, 90] };
    const volume = { ...authoritative, key: "v2|track|volume|0|4|1", edit: [1, 1, 1, 1] };
    expect(
        resolveParamBlockFrameView({
            interaction: stale,
            live: null,
            paramView: volume,
            param: "volume",
        }),
    ).toBe(volume);
    expect(
        resolveParamBlockFrameView({
            interaction: stale,
            live: null,
            paramView: null,
            param: "volume",
        }),
    ).toBeNull();
    const other = { ...authoritative, key: "v2|other|pitch|0|4|1" };
    expect(
        resolveParamBlockFrameView({
            interaction: stale,
            live: null,
            paramView: other,
            param: "pitch",
        }),
    ).toBe(other);
});

it("locked centerPolicy never falls back to curve sampling", () => {
    expect(
        resolveParamBlockFrameValue({
            block: {
                startSec: 0,
                endSec: 0.02,
                averageValue: 58,
                displayCenterValue: 61,
                centerPolicy: "locked",
            },
            samples: {
                values: [64, 64, 64, 64],
                startFrame: 0,
                stride: 1,
                framePeriodMs: 5,
                isPitch: true,
                param: "pitch",
            },
        }),
    ).toBe(61);
});

describe("unvalued block fallback chain", () => {
    const unvalued: ParamBlock = {
        id: "cut",
        rootTrackId: "track",
        kind: "auto",
        startSec: 0,
        endSec: 0.02,
        members: [{ clipId: "clip", startSec: 0, endSec: 0.02 }],
        averageValue: null,
        sourceNote: 64,
        sourceKey: "clip|take|0",
        cutStart: true,
    };

    it("uses the source note for pitch and never returns null", () => {
        const [block] = resolveParamBlockPanelValues({
            blocks: [unvalued],
            param: "pitch",
            paramView: null,
            fallbackValue: 0,
        });
        expect(block.averageValue).toBe(64);
        expect(block.centerPolicy).toBe("fallback");
        expect(
            resolveParamBlockFrameValue({
                block: { ...block, members: [{}], sourceNote: 64 },
                samples: null,
                param: "pitch",
            }),
        ).toBe(64);
    });

    it("uses the nearest sample only for one-frame blocks", () => {
        const samples = {
            values: [64, 64],
            startFrame: 10,
            stride: 1,
            framePeriodMs: 5,
            isPitch: true,
            param: "pitch",
        };
        expect(
            resolveParamBlockFrameValue({
                block: { startSec: 0.051, endSec: 0.055, averageValue: 58 },
                samples,
                param: "pitch",
            }),
        ).toBe(64);
        expect(
            resolveParamBlockFrameValue({
                block: { startSec: 0.04, endSec: 0.045 },
                samples: { ...samples, startFrame: 10, values: [64, 64] },
                param: "pitch",
                currentParamDefaultValue: 60,
            }),
        ).toBe(60);
    });

    it("uses a same-source neighbor before the default value", () => {
        const neighbor: ParamBlock = {
            ...unvalued,
            id: "neighbor",
            startSec: 0.5,
            endSec: 0.6,
            averageValue: 61,
            sourceNote: null,
        };
        const [block] = resolveParamBlockPanelValues({
            blocks: [{ ...unvalued, sourceNote: null }, neighbor],
            param: "volume",
            paramView: null,
            fallbackValue: 0,
            currentParamDefaultValue: 1,
        });
        expect(block.averageValue).toBe(61);
        expect(block.centerPolicy).toBe("fallback");
    });

    it("falls back to the parameter default when nothing else is available", () => {
        const [block] = resolveParamBlockPanelValues({
            blocks: [{ ...unvalued, sourceNote: null }],
            param: "tension",
            paramView: null,
            fallbackValue: 0,
            currentParamDefaultValue: 20,
        });
        expect(block.averageValue).toBe(20);
        expect(block.centerPolicy).toBe("fallback");
    });
});

/**
 * 最近邻是兜底链的**倒数第二级** —— 这两条用例把它钉成「只有前面全空才求值」。
 *
 * 【为什么用访问器而不是计时】「没被求值」与「求值了但很便宜」在结果上无法区分，
 * 用毫秒阈值又会随机器与并发漂移。把 averageValue 换成一个记账的访问器，就得到
 * 一个**精确**的判据：每条块只允许被读一次（previewAverage 那一处）；一旦最近邻
 * 被提前求值，读次数必然超过块数。
 */
describe("param block panel values：最近邻惰性求值", () => {
    const NEIGHBOR_COUNT = 64;

    function neighbourBlocks(overrides: (index: number) => Partial<ParamBlock>): {
        readonly blocks: ParamBlock[];
        readonly reads: () => number;
    } {
        let reads = 0;
        const blocks = Array.from({ length: NEIGHBOR_COUNT }, (_, index) => {
            const base: ParamBlock = {
                id: "n" + index,
                rootTrackId: "track",
                kind: "auto",
                startSec: index * 0.1,
                endSec: index * 0.1 + 0.05,
                members: [{ clipId: "clip", takeId: "take", cycle: 0, startSec: 0, endSec: 0.05 }],
                averageValue: 60,
                sourceKey: "clip|take|0",
                ...overrides(index),
            };
            return Object.defineProperty({ ...base }, "averageValue", {
                get() {
                    reads += 1;
                    return null;
                },
                enumerable: true,
                configurable: true,
            }) as ParamBlock;
        });
        return { blocks, reads: () => reads };
    }

    it("does not scan neighbours when an earlier fallback supplies the value", () => {
        const { blocks, reads } = neighbourBlocks((index) => ({
            sourceNote: 60 + (index % 12),
        }));
        const values = resolveParamBlockPanelValues({
            blocks,
            param: "pitch",
            paramView: null,
            fallbackValue: 0,
        });
        /*
         * 每条块恰好被读两次：一次是兜底链对 averageValue 的探针，一次是返回时
         * 的 { ...block } 展开（展开本身就会读一遍访问器）。最近邻一旦被提前
         * 求值，这个数会按「邻块数」倍增 —— 那正是要禁止的。
         */
        expect(reads()).toBe(NEIGHBOR_COUNT * 2);
        expect(values.map((block) => block.averageValue)).toEqual(
            blocks.map((_, index) => 60 + (index % 12)),
        );
    });

    it("still scans neighbours when every earlier fallback is empty", () => {
        const { blocks, reads } = neighbourBlocks(() => ({ sourceNote: null }));
        resolveParamBlockPanelValues({
            blocks,
            param: "pitch",
            paramView: null,
            fallbackValue: 0,
        });
        // 兜底链走到最近邻：每条块额外读一遍邻块的 averageValue。
        expect(reads()).toBeGreaterThan(NEIGHBOR_COUNT * 2);
    });
});

describe("param block visual frame：取样域（I-D1）", () => {
    it("extends the view to the viewport when the stroke reaches outside the window", () => {
        // 【回归】绘制工具拖到水平边缘自动滚屏：窗口还没跟上，笔画已经画到窗口之外。
        // 曲线拿到的视图必须覆盖**视口**，否则那一段既不进数组也不进画面。
        const live = createLiveEditOverride("v2|track|pitch", 1);
        for (let frame = 0; frame < 40; frame += 1) live.buffer.write(frame, [70]);

        const withoutViewport = resolveParamBlockFrameView({
            interaction: null,
            live,
            paramView: authoritative,
            param: "pitch",
        });
        expect(withoutViewport?.edit).toEqual([70, 70, 70, 70]);

        const withViewport = resolveParamBlockFrameView({
            interaction: null,
            live,
            paramView: authoritative,
            param: "pitch",
            viewport: { startFrame: 20, endFrame: 30 },
        });
        expect(withViewport).not.toBe(withoutViewport);
        // 窗口是 [0, 400)，视口是 [20, 30) —— 视口在窗口之外，扩展必须一路盖到视口右缘。
        const lastFrame =
            withViewport!.startFrame + (withViewport!.edit.length - 1) * withViewport!.stride;
        expect(lastFrame).toBeGreaterThanOrEqual(30);
        expect(withViewport!.edit[4]).toBe(70);
        expect(withViewport!.startFrame).toBe(0);
    });

    it("without a viewport the resolver is byte-identical to today (regression pin)", () => {
        const live = createLiveEditOverride("v2|track|pitch", 1);
        live.buffer.write(0, [62, 62, 62, 62]);
        const view = resolveParamBlockFrameView({
            interaction: null,
            live,
            paramView: authoritative,
        });
        expect(view).not.toBeNull();
        expect(view!.edit).toEqual([62, 62, 62, 62]);
        expect(view!.orig).toBe(authoritative.orig);
        expect(view!.key).toBe(authoritative.key);
        expect(view!.startFrame).toBe(authoritative.startFrame);
    });
});
