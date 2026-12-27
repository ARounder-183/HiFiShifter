import { describe, expect, it } from "vitest";
import { createTimelineAxis } from "../../../renderKernel/timelineAxis";
import {
    hitTestParamBlockSeam,
    layoutParamBlockSeam,
    listParamBlockSeams,
} from "../../paramBlockSeam";
import {
    buildParamBlockInstances,
    buildParamBlockScene,
    buildParamBlockSeamScene,
    snapParamBlockRect,
} from "./blockInstances";

const rgba = [0.2, 0.2, 0.2, 1] as const;
const selectedRgba = [0.1, 0.5, 1, 1] as const;
const groupedRgba = [1, 0.5, 0.2, 1] as const;

describe("buildParamBlockInstances", () => {
    const axis = createTimelineAxis({ pxPerSec: 100, scrollLeftPx: 0, viewportWidthPx: 800 });

    it("每个块产出四条边框，且不画填充", () => {
        const items = buildParamBlockInstances({
            axis,
            viewportHeightPx: 400,
            blocks: [
                {
                    id: "a",
                    startSec: 1,
                    endSec: 3,
                    topPx: 100,
                    heightPx: 40,
                    selected: false,
                    grouped: false,
                },
            ],
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
        });
        expect(items).toHaveLength(4);
        expect(items.every((item) => item.rgba === rgba)).toBe(true);
        expect(items.map((item) => [item.x, item.y, item.w, item.h])).toEqual([
            [100, 100, 1, 40],
            [299, 100, 1, 40],
            [100, 100, 200, 1],
            [100, 139, 200, 1],
        ]);
    });

    it("选中块只换描边色，不改变几何", () => {
        const items = buildParamBlockInstances({
            axis,
            viewportHeightPx: 400,
            blocks: [
                {
                    id: "a",
                    startSec: 1,
                    endSec: 3,
                    topPx: 100,
                    heightPx: 40,
                    selected: true,
                    grouped: false,
                },
            ],
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
        });
        expect(items.every((item) => item.rgba === selectedRgba)).toBe(true);
    });

    it("亚像素短块仍保留至少 1 CSS px 的可见填充", () => {
        const scene = buildParamBlockScene({
            axis,
            viewportHeightPx: 400,
            blocks: [
                {
                    id: "tiny",
                    startSec: 1,
                    endSec: 1.001,
                    topPx: 100,
                    heightPx: 40,
                    selected: false,
                    grouped: false,
                },
            ],
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
            fillRgba: rgba,
        });
        expect(scene.fills).toHaveLength(1);
        expect(scene.fills[0]?.w).toBeGreaterThanOrEqual(1);
        expect(scene.items.length).toBeGreaterThan(0);
    });

    it("每个块都保留左右边界，即使它与相邻块时间相接", () => {
        const items = buildParamBlockInstances({
            axis,
            viewportHeightPx: 400,
            blocks: [
                {
                    id: "a",
                    startSec: 1,
                    endSec: 2,
                    topPx: 100,
                    heightPx: 40,
                    selected: false,
                    grouped: false,
                    contiguousEnd: true,
                },
                {
                    id: "b",
                    startSec: 2,
                    endSec: 3,
                    topPx: 100,
                    heightPx: 40,
                    selected: false,
                    grouped: false,
                    contiguousStart: true,
                },
            ],
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
        });
        // 2 块 × 4 边；左右边界没有因连续关系而省略。
        expect(items).toHaveLength(8);
        expect(items.filter((item) => item.w === 1 && item.h === 40)).toHaveLength(4);
    });

    it("合并块额外有一条归属线", () => {
        const items = buildParamBlockInstances({
            axis,
            viewportHeightPx: 400,
            blocks: [
                {
                    id: "m",
                    startSec: 1,
                    endSec: 5,
                    topPx: 80,
                    heightPx: 60,
                    selected: false,
                    grouped: true,
                },
            ],
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
        });
        expect(items).toHaveLength(5);
        expect(items[4].rgba).toBe(groupedRgba);
    });

    it("视口外块与零宽块不产生几何", () => {
        const items = buildParamBlockInstances({
            axis,
            viewportHeightPx: 400,
            blocks: [
                {
                    id: "off",
                    startSec: 20,
                    endSec: 25,
                    topPx: 0,
                    heightPx: 40,
                    selected: false,
                    grouped: false,
                },
                {
                    id: "zero",
                    startSec: 3,
                    endSec: 3,
                    topPx: 0,
                    heightPx: 40,
                    selected: false,
                    grouped: false,
                },
            ],
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
        });
        expect(items).toEqual([]);
    });

    it("高度与位置收敛在视口内，不产生 NaN", () => {
        const items = buildParamBlockInstances({
            axis,
            viewportHeightPx: 400,
            blocks: [
                {
                    id: "h",
                    startSec: 1,
                    endSec: 2,
                    topPx: 390,
                    heightPx: 80,
                    selected: false,
                    grouped: false,
                },
            ],
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
        });
        expect(items.every((item) => Number.isFinite(item.y) && Number.isFinite(item.h))).toBe(
            true,
        );
        expect(items.every((item) => item.y + item.h <= 400 + 1e-6)).toBe(true);
    });

    it("块足够宽高时生成标签；窄块省略标签", () => {
        const scene = buildParamBlockScene({
            axis,
            viewportHeightPx: 400,
            blocks: [
                {
                    id: "wide",
                    startSec: 1,
                    endSec: 3,
                    topPx: 100,
                    heightPx: 40,
                    selected: false,
                    grouped: false,
                    label: "64.2",
                },
                {
                    id: "narrow",
                    startSec: 4,
                    endSec: 4.03,
                    topPx: 100,
                    heightPx: 40,
                    selected: false,
                    grouped: false,
                    label: "72.0",
                },
            ],
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
            labelRgba: rgba,
        });
        expect(scene.labels).toHaveLength(1);
        expect(scene.labels[0]).toMatchObject({ text: "64.2", align: "left", baseline: "middle" });
    });

    it("选中块标签用选中色；没有标签色时不产生文字", () => {
        const block = {
            id: "a",
            startSec: 1,
            endSec: 3,
            topPx: 100,
            heightPx: 40,
            selected: true,
            grouped: false,
            label: "60.0",
        };
        expect(
            buildParamBlockScene({
                axis,
                viewportHeightPx: 400,
                blocks: [block],
                borderRgba: rgba,
                selectedRgba,
                groupedRgba,
            }).labels,
        ).toHaveLength(0);
        expect(
            buildParamBlockScene({
                axis,
                viewportHeightPx: 400,
                blocks: [block],
                borderRgba: rgba,
                selectedRgba,
                groupedRgba,
                labelRgba: rgba,
            }).labels[0].rgba,
        ).toBe(rgba);
        expect(
            buildParamBlockScene({
                axis,
                viewportHeightPx: 400,
                blocks: [block],
                borderRgba: rgba,
                selectedRgba,
                groupedRgba,
                labelRgba: rgba,
                selectedLabelRgba: selectedRgba,
            }).labels[0].rgba,
        ).toBe(selectedRgba);
    });

    it("实心块：填充、顶部高光、边框按顺序分层", () => {
        const scene = buildParamBlockScene({
            axis,
            viewportHeightPx: 400,
            blocks: [
                {
                    id: "a",
                    startSec: 1,
                    endSec: 3,
                    topPx: 100,
                    heightPx: 40,
                    selected: false,
                    grouped: false,
                },
            ],
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
            fillRgba: [0.5, 0.6, 0.7, 1],
            topHighlightRgba: [1, 1, 1, 0.2],
            topHighlightPx: 2,
            cornerRadiusPx: 2,
        });
        expect(scene.fills).toHaveLength(1);
        expect(scene.fills[0].radius).toBe(2);
        expect(scene.highlights).toHaveLength(1);
        expect(scene.items).toHaveLength(4);
    });

    it("接缝视觉由 seam 场景统一生成，块场景不再自带圆点或假曲线", () => {
        const blockInputs = [
            {
                id: "a",
                startSec: 1,
                endSec: 2,
                topPx: 100,
                heightPx: 24,
                selected: false,
                grouped: false,
                sourceKey: "clip|take|0",
                transitionSec: 0.1,
            },
            {
                id: "b",
                startSec: 2,
                endSec: 3,
                topPx: 130,
                heightPx: 24,
                selected: false,
                grouped: false,
                sourceKey: "clip|take|0",
            },
        ];
        const blockScene = buildParamBlockScene({
            axis,
            viewportHeightPx: 400,
            blocks: blockInputs,
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
        });
        expect(blockScene.handles).toEqual([]);
        const seams = listParamBlockSeams(blockInputs);
        expect(seams).toHaveLength(1);
        const geometry = layoutParamBlockSeam({
            seam: seams[0]!,
            left: blockInputs[0]!,
            right: blockInputs[1]!,
            axis,
            viewportHeightPx: 400,
        });
        const seamScene = buildParamBlockSeamScene({
            geometries: [geometry],
            hoveredSeamKey: null,
            selectedBlockIds: new Set<string>(),
            viewportWidthPx: 800,
            viewportHeightPx: 400,
            handleRgba: selectedRgba,
            railRgba: selectedRgba,
            surfaceRgba: rgba,
        });
        // 边界 x=200；锚点中心在 union top (100) 上方 20，即 y=80。
        expect(geometry.anchorRect).toMatchObject({ x: 188, y: 68, w: 24, h: 24 });
        expect(
            seamScene.handles.some(
                (item) => item.w === 16 && item.h === 16 && item.x === 192 && item.y === 72,
            ),
        ).toBe(true);
        expect(
            seamScene.handles.some(
                (item) => item.w === 20 && item.h === 2 && item.x === 190 && item.y === 87,
            ),
        ).toBe(true);
        expect(
            seamScene.handles.some(
                (item) => item.w === 6 && item.h === 14 && item.x === 187 && item.y === 81,
            ),
        ).toBe(true);
    });

    it("hover 的接缝只在两块顶部加 1px 亮边，不刷块体填充", () => {
        const blockInputs = [
            {
                id: "a",
                startSec: 0,
                endSec: 1,
                topPx: 100,
                heightPx: 24,
                selected: false,
                grouped: false,
                sourceKey: "clip|take|0",
                transitionSec: 0.1,
            },
            {
                id: "b",
                startSec: 1,
                endSec: 2,
                topPx: 100,
                heightPx: 24,
                selected: false,
                grouped: false,
                sourceKey: "clip|take|0",
            },
        ];
        const seam = listParamBlockSeams(blockInputs)[0]!;
        const geometry = layoutParamBlockSeam({
            seam,
            left: blockInputs[0]!,
            right: blockInputs[1]!,
            axis,
            viewportHeightPx: 400,
        });
        const scene = buildParamBlockScene({
            axis,
            viewportHeightPx: 400,
            blocks: blockInputs,
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
            seamLayouts: [geometry],
            hoveredSeamKey: seam.key,
            handleRgba: selectedRgba,
        });
        expect(scene.highlights).toHaveLength(2);
        expect(scene.highlights.every((item) => item.h === 1 && item.rgba === selectedRgba)).toBe(
            true,
        );
    });

    it("未选中且宽度为零时不画手柄；有宽度时即使未选中也常显轨道", () => {
        const base = {
            id: "a",
            startSec: 1,
            endSec: 2,
            topPx: 100,
            heightPx: 24,
            selected: false,
            grouped: false,
            sourceKey: "clip|take|0",
        };
        const zero = buildParamBlockSeamScene({
            geometries: [
                layoutParamBlockSeam({
                    seam: {
                        key: "a@200",
                        leftId: "a",
                        rightId: "b",
                        boundarySec: 2,
                        halfWidthSec: 0,
                    },
                    left: base,
                    right: { ...base, id: "b", startSec: 2, endSec: 3 },
                    axis,
                    viewportHeightPx: 400,
                }),
            ],
            hoveredSeamKey: null,
            selectedBlockIds: new Set<string>(),
            viewportWidthPx: 800,
            viewportHeightPx: 400,
            handleRgba: selectedRgba,
            railRgba: selectedRgba,
            surfaceRgba: rgba,
        });
        expect(zero.handles).toEqual([]);
        const wide = buildParamBlockSeamScene({
            geometries: [
                layoutParamBlockSeam({
                    seam: {
                        key: "a@200",
                        leftId: "a",
                        rightId: "b",
                        boundarySec: 2,
                        halfWidthSec: 0.1,
                    },
                    left: base,
                    right: { ...base, id: "b", startSec: 2, endSec: 3 },
                    axis,
                    viewportHeightPx: 400,
                }),
            ],
            hoveredSeamKey: null,
            selectedBlockIds: new Set<string>(),
            viewportWidthPx: 800,
            viewportHeightPx: 400,
            handleRgba: selectedRgba,
            railRgba: selectedRgba,
            surfaceRgba: rgba,
        });
        expect(wide.handles.length).toBeGreaterThan(0);
    });
});

it("at a small zoom the seam anchor stays above the higher block and hit testing follows it", () => {
    const smallAxis = createTimelineAxis({ pxPerSec: 10, scrollLeftPx: 0, viewportWidthPx: 800 });
    const blocks = [
        {
            id: "left",
            startSec: 0,
            endSec: 1,
            topPx: 100,
            heightPx: 24,
            selected: false,
            grouped: false,
            sourceKey: "clip|take|0",
            transitionSec: 0,
        },
        {
            id: "right",
            startSec: 1,
            endSec: 2,
            topPx: 60,
            heightPx: 24,
            selected: false,
            grouped: false,
            sourceKey: "clip|take|0",
        },
    ];
    const seams = listParamBlockSeams(blocks);
    const geometry = layoutParamBlockSeam({
        seam: seams[0]!,
        left: blocks[0]!,
        right: blocks[1]!,
        axis: smallAxis,
        viewportHeightPx: 400,
    });
    expect(geometry.topY).toBe(60);
    expect(geometry.anchorRect.y + geometry.anchorRect.h).toBe(52);
    expect(
        hitTestParamBlockSeam({ clientX: 10, localY: 40 }, seams, [geometry], smallAxis)?.seam
            .leftId,
    ).toBe("left");
    expect(
        hitTestParamBlockSeam({ clientX: 10, localY: 94 }, seams, [geometry], smallAxis),
    ).toBeNull();
});

describe("snapParamBlockRect / high-DPI borders", () => {
    it.each([1, 1.25, 1.5, 1.75, 2, 2.5, 3])(
        "keeps every edge on a device-pixel boundary at dpr=%s",
        (dpr) => {
            const rect = snapParamBlockRect({
                x0: 10.13,
                x1: 90.77,
                rawTop: 20.31,
                rawBottom: 60.63,
                viewportWidthPx: 200,
                viewportHeightPx: 100,
                dpr,
            });
            expect(rect).not.toBeNull();
            for (const value of [rect!.left, rect!.right, rect!.top, rect!.bottom]) {
                expect(Math.abs(value * dpr - Math.round(value * dpr))).toBeLessThan(1e-9);
            }
            expect(Math.abs(rect!.borderPx * dpr - Math.round(rect!.borderPx * dpr))).toBeLessThan(
                1e-9,
            );
            expect(rect!.right - rect!.left).toBeGreaterThanOrEqual(rect!.borderPx - 1e-9);
            expect(rect!.bottom - rect!.top).toBeGreaterThanOrEqual(rect!.borderPx - 1e-9);
        },
    );

    it("shares the same snapped rectangle between fill and all four borders", () => {
        const dpr = 1.5;
        const axis = createTimelineAxis({
            pxPerSec: 100,
            scrollLeftPx: 0,
            viewportWidthPx: 800,
            dpr,
        });
        const scene = buildParamBlockScene({
            axis,
            viewportHeightPx: 400,
            blocks: [
                {
                    id: "a",
                    startSec: 1,
                    endSec: 3,
                    topPx: 100.3,
                    heightPx: 40.2,
                    selected: false,
                    grouped: false,
                },
            ],
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
            fillRgba: rgba,
        });
        const fill = scene.fills[0]!;
        const vertical = scene.items.filter((item) => item.w === 1 / dpr);
        const horizontal = scene.items.filter((item) => item.h === 1 / dpr);
        expect(vertical).toHaveLength(2);
        expect(horizontal).toHaveLength(2);
        for (const edge of [...vertical, ...horizontal]) {
            expect(edge.x * dpr).toBeCloseTo(Math.round(edge.x * dpr), 9);
            expect(edge.y * dpr).toBeCloseTo(Math.round(edge.y * dpr), 9);
        }
        expect(fill.x).toBe(vertical[0]?.x);
        expect(fill.y).toBe(horizontal[0]?.y);
        expect(fill.w).toBeCloseTo((vertical[1]?.x ?? 0) + 1 / dpr - fill.x, 9);
        expect(fill.h).toBeCloseTo((horizontal[1]?.y ?? 0) + 1 / dpr - fill.y, 9);
    });
});

describe("cut edges and fallback display style", () => {
    const axis = createTimelineAxis({ pxPerSec: 100, scrollLeftPx: 0, viewportWidthPx: 800 });
    const base = {
        id: "cut",
        startSec: 1,
        endSec: 3,
        topPx: 100,
        heightPx: 40,
        selected: false,
        grouped: false,
        label: "cut",
    };

    it("keeps a subpixel one-frame block as at least one physical pixel", () => {
        const scene = buildParamBlockScene({
            axis,
            viewportHeightPx: 400,
            blocks: [{ ...base, startSec: 0.001, endSec: 0.0011 }],
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
            fillRgba: [0.4, 0.6, 0.8, 0.5],
        });
        expect(scene.fills.length).toBeGreaterThan(0);
        expect(scene.items.length).toBeGreaterThan(0);
    });

    it("draws a flat edge and an inner strip at a cut side", () => {
        const scene = buildParamBlockScene({
            axis,
            viewportHeightPx: 400,
            blocks: [{ ...base, cutStart: true }],
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
            fillRgba: [0.4, 0.6, 0.8, 0.5],
            cornerRadiusPx: 4,
        });
        expect(scene.fills[0]?.radius).toBe(0);
        expect(
            scene.highlights.some(
                (item) => Math.abs(item.x - 100) < 1 && item.w <= 2 && item.h === 40,
            ),
        ).toBe(true);
    });

    it("keeps rounded corners for an ordinary block", () => {
        const scene = buildParamBlockScene({
            axis,
            viewportHeightPx: 400,
            blocks: [base],
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
            fillRgba: [0.4, 0.6, 0.8, 0.5],
            cornerRadiusPx: 4,
        });
        expect(scene.fills[0]?.radius).toBe(4);
    });

    it("makes a fallback block hollow without removing its border", () => {
        const scene = buildParamBlockScene({
            axis,
            viewportHeightPx: 400,
            blocks: [{ ...base, fallback: true }],
            borderRgba: rgba,
            selectedRgba,
            groupedRgba,
            fillRgba: [0.4, 0.6, 0.8, 0.8],
        });
        expect(scene.fills[0]?.rgba[3]).toBeCloseTo(0.2);
        expect(scene.items.length).toBeGreaterThan(4);
    });
});
