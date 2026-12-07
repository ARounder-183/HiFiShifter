/**
 * MIDI 视口投影的单测 —— 钉住"看到的就是可点的"的数学前提。
 *
 * 这些断言都是**可复现的判据**，不是"看起来对"：旧实现出问题的每一个环节
 * （纵向拉伸、行顶对齐、死区、滚动边界）在这里都有一条对应用例。
 */
import { describe, expect, it } from "vitest";

import { readDevicePixelRatio } from "../../../utils/devicePixelLine";
import {
    MIDI_DEFAULT_ROW_HEIGHT_PX,
    MIDI_PITCH_COUNT,
    applyCommitToView,
    clampPxPerSec,
    clampScrollLeftToPx,
    planScrollTo,
    clampRowHeightPx,
    clampScrollTopPx,
    contentHeightPx,
    MIDI_MAX_PX_PER_SEC,
    MIDI_MIN_PX_PER_SEC,
    midiContentWidthPx,
    midiMinPxPerSec,
    midiScrollRange,
    maxScrollTopPx,
    noteRect,
    pitchAtY,
    pitchToY,
    pitchTopAt,
    rowTopAtPitch,
    scrollTopForCenterPitch,
    secToX,
    visiblePitchBounds,
    xToSec,
    yOfPitch,
    type MidiViewport,
} from "./midiViewport";

function view(overrides: Partial<MidiViewport> = {}): MidiViewport {
    return {
        pxPerSec: 64,
        scrollLeftPx: 0,
        scrollTopPx: 0,
        documentWidthPx: 512,
        contentWidthPx: 512,
        paddedContentWidthPx: 1312,
        rowHeightPx: MIDI_DEFAULT_ROW_HEIGHT_PX,
        viewportWidthPx: 800,
        viewportHeightPx: 432,
        ...overrides,
    };
}

const EPS = 1e-9;

describe("时间轴投影", () => {
    it("secToX / xToSec 互逆（误差 < 1e-9）", () => {
        const v = view({ scrollLeftPx: 137.5 });
        for (const sec of [0, 0.001, 1, 12.3456, 480]) {
            expect(Math.abs(xToSec(v, secToX(v, sec)) - sec)).toBeLessThan(EPS);
        }
    });

    it("滚动只是平移，不改变缩放", () => {
        const a = view();
        const b = view({ scrollLeftPx: 100 });
        expect(secToX(b, 2) - secToX(a, 2)).toBeCloseTo(-100, 9);
        expect(secToX(a, 1) - secToX(a, 0)).toBeCloseTo(a.pxPerSec, 9);
    });
});

describe("音高投影", () => {
    it("yOfPitch / pitchAtY 互逆（连续投影）", () => {
        const v = view({ scrollTopPx: 96 });
        for (const pitch of [0, 12.5, 60, 127]) {
            expect(Math.abs(pitchAtY(v, yOfPitch(v, pitch)) - pitch)).toBeLessThan(EPS);
        }
    });

    it("pitchToY 给出**行中心**：比行顶低半个行高", () => {
        const v = view({ scrollTopPx: 40 });
        for (const pitch of [0, 59, 60, 127]) {
            expect(pitchToY(v, pitch) - rowTopAtPitch(v, pitch)).toBeCloseTo(v.rowHeightPx / 2, 9);
        }
    });

    it("noteRect 的纵向中心 ≈ pitchToY（绘制与命中同一锚点，误差 ≤ 半个物理像素）", () => {
        /*
         * 【为什么是"≈"而不是"==="】块的上缘与高度都落在**物理像素**上（行格栅），
         * 于是块心与连续行心的差是取整误差 —— 上界半个物理像素。
         * 精确到 0 的相等只在 dpr = 1 且行高为整数时偶然成立，把它写成契约
         * 就会逼着实现放弃设备像素对齐（那正是"线时粗时细"的来源）。
         */
        const v = view({ scrollTopPx: 123 });
        const dpr = readDevicePixelRatio();
        for (const pitch of [0, 60, 127]) {
            const rect = noteRect(v, { startSec: 1, endSec: 2, note: pitch });
            expect(Math.abs(rect.top + rect.height / 2 - pitchToY(v, pitch))).toBeLessThanOrEqual(
                1 / dpr + 1e-9,
            );
        }
    });

    it("行内没有死区：整行都落在同一个音高的判定带里", () => {
        const v = view();
        for (const pitch of [0, 61, 127]) {
            const top = rowTopAtPitch(v, pitch);
            // 行内任意位置（含上下缘）的连续音高都落在 [pitch, pitch + 1) 内
            for (const fraction of [0, 0.001, 0.5, 0.999, 1]) {
                const value = pitchAtY(v, top + fraction * v.rowHeightPx);
                expect(value).toBeGreaterThanOrEqual(pitch - 1e-9);
                expect(value).toBeLessThanOrEqual(pitch + 1 + 1e-9);
            }
        }
    });

    it("相邻两行首尾相接（无缝隙）", () => {
        const v = view();
        for (const pitch of [1, 60, 127]) {
            expect(rowTopAtPitch(v, pitch) + v.rowHeightPx).toBeCloseTo(
                rowTopAtPitch(v, pitch - 1),
                9,
            );
        }
    });

    it("音符矩形高度 ≤ 行高（一条物理像素的缝），且是**整数个物理像素**", () => {
        const dpr = readDevicePixelRatio();
        for (const rowHeightPx of [6, 12, 40]) {
            const v = view({ rowHeightPx });
            const rect = noteRect(v, { startSec: 0, endSec: 1, note: 60 });
            // 行高被夹进 [6, 40] 之后，块高恒为 round(rowHeight·dpr) − 1 个物理像素。
            expect(rect.height).toBeLessThanOrEqual(rowHeightPx);
            expect(rect.height).toBeGreaterThanOrEqual(1);
            const physical = rect.height * dpr;
            expect(Math.abs(physical - Math.round(physical))).toBeLessThan(1e-9);
            // 同一份格栅里所有行的块高相同（I43）。
            expect(noteRect(v, { startSec: 0, endSec: 1, note: 72 }).height).toBe(rect.height);
        }
    });

    it("极短音符仍有可点的最小宽度", () => {
        const v = view({ pxPerSec: 1 });
        const rect = noteRect(v, { startSec: 0, endSec: 0.0001, note: 60 });
        expect(rect.width).toBeGreaterThanOrEqual(2);
    });
});

describe("内容尺寸与滚动边界", () => {
    it("内容高度恒为 128 行", () => {
        for (const rowHeightPx of [6, 12, 40]) {
            expect(contentHeightPx(view({ rowHeightPx }))).toBe(MIDI_PITCH_COUNT * rowHeightPx);
        }
    });

    it("scrollTop = 0 ⇒ 视口上缘音高 128", () => {
        expect(pitchTopAt(view({ scrollTopPx: 0 }))).toBe(128);
    });

    it("scrollTop = 最大值 ⇒ 视口下缘音高 0", () => {
        const v = view({ rowHeightPx: 12, viewportHeightPx: 400 });
        const max = maxScrollTopPx(v);
        const bottom = pitchTopAt({ ...v, scrollTopPx: max }) - 400 / 12;
        expect(bottom).toBeCloseTo(0, 9);
    });

    it("clampScrollTopPx 两端都夹住", () => {
        const v = view({ rowHeightPx: 12, viewportHeightPx: 400 });
        expect(clampScrollTopPx(v, -1000)).toBe(0);
        expect(clampScrollTopPx(v, 1e9)).toBe(maxScrollTopPx(v));
        expect(clampScrollTopPx(v, Number.NaN)).toBe(0);
    });

    it("内容比视口矮时最大滚动量为 0", () => {
        const v = view({ rowHeightPx: 6, viewportHeightPx: 2000 });
        expect(maxScrollTopPx(v)).toBe(0);
    });

    it("可见音高范围落在 0..127", () => {
        for (const scrollTopPx of [0, 200, 1400]) {
            const bounds = visiblePitchBounds(view({ scrollTopPx }));
            expect(bounds.low).toBeGreaterThanOrEqual(0);
            expect(bounds.high).toBeLessThanOrEqual(127);
            expect(bounds.high).toBeGreaterThanOrEqual(bounds.low);
        }
    });
});

describe("缩放与派生值", () => {
    it("行高与横向缩放都夹在范围内", () => {
        expect(clampRowHeightPx(0)).toBe(6);
        expect(clampRowHeightPx(1000)).toBe(40);
        expect(clampRowHeightPx(Number.NaN)).toBe(MIDI_DEFAULT_ROW_HEIGHT_PX);
        expect(clampPxPerSec(0)).toBe(MIDI_MIN_PX_PER_SEC);
        expect(clampPxPerSec(1e6)).toBe(MIDI_MAX_PX_PER_SEC);
        // 动态下限：调用方给出的下限优先（内核与规划层必须用同一个）。
        expect(clampPxPerSec(0.1, 0.25)).toBe(0.25);
    });

    it("缩放下限永远允许整段可见（10 分钟片段也看得全）", () => {
        const viewport = 800;
        // 短片段：沿用时间轴的"再缩小一档"（0.5），但绝不会被"整段可见"抬高。
        expect(midiMinPxPerSec(4, viewport)).toBe(0.5);
        // 10 分钟：缩到底时整段装得进视口。
        expect(600 * midiMinPxPerSec(600, viewport)).toBeLessThanOrEqual(viewport);
        // 1 小时：绝对下限装不下，下限必须继续下降，否则永远看不全。
        const floor = midiMinPxPerSec(3600, viewport);
        expect(floor).toBeLessThan(1);
        expect(3600 * floor).toBeLessThanOrEqual(viewport + 1e-9);
        // 非法输入不产生 NaN / 0。
        expect(midiMinPxPerSec(0, 0)).toBeGreaterThan(0);
        expect(midiMinPxPerSec(Number.NaN, viewport)).toBeGreaterThan(0);
    });

    it("scrollTopForCenterPitch 把目标音高放在视口中心", () => {
        const v = view({ rowHeightPx: 12, viewportHeightPx: 400 });
        // 中音区一定能居中（上下都还有内容可滚）
        const scrollTopPx = scrollTopForCenterPitch(v, 60);
        expect(pitchAtY({ ...v, scrollTopPx }, v.viewportHeightPx / 2)).toBeCloseTo(60.5, 9);
    });

    it("scrollTopForCenterPitch 在两端被钳制而不是滚出内容", () => {
        const v = view({ rowHeightPx: 12, viewportHeightPx: 400 });
        expect(scrollTopForCenterPitch(v, 0)).toBe(maxScrollTopPx(v));
        expect(scrollTopForCenterPitch(v, 127)).toBe(0);
    });

    it("内容宽 = 片段长 × 缩放，向上取整，且恒为正", () => {
        // 旧实现是 `length × pxPerSec + 32`（尾部留白）。右侧多出一整屏之后那 32px
        // 只让"滚到最右"的位置与时间轴差 32 像素。
        expect(midiContentWidthPx(64, 4)).toBe(256);
        expect(midiContentWidthPx(64, 4.001)).toBe(257);
        expect(midiContentWidthPx(64, 0)).toBe(1);
        expect(midiContentWidthPx(64, -5)).toBe(1);
        expect(midiContentWidthPx(64, Number.NaN)).toBe(1);
    });

    it("水平范围与时间轴同一个函数：上限 = 内容宽，右侧多一整屏", () => {
        // 照抄 timelineScrollRange.test.ts 的三点连续判据。
        const narrow = midiScrollRange(64, 2, 800); // 内容 128 < 视口 800
        const equal = midiScrollRange(64, 12.5, 800); // 内容 800 = 视口
        const wide = midiScrollRange(64, 40, 800); // 内容 2560 > 视口
        expect(narrow.maxScrollLeft).toBe(128);
        expect(equal.maxScrollLeft).toBe(800);
        expect(wide.maxScrollLeft).toBe(2560);
        // 连续性：跨过"内容 = 视口"那一点时上限不跳变。
        const before = midiScrollRange(64, 12.499, 800).maxScrollLeft;
        const after = midiScrollRange(64, 12.501, 800).maxScrollLeft;
        expect(equal.maxScrollLeft - before).toBeLessThanOrEqual(1);
        expect(after - equal.maxScrollLeft).toBeLessThanOrEqual(1);
        // 内容外层宽 = 内容宽 + 视口宽（spacer / 滚动条口径）。
        expect(narrow.paddedContentWidth).toBe(928);
        expect(wide.paddedContentWidth).toBe(3360);
    });
});

describe("文档宽与可滚上限是两件事", () => {
    it("clampScrollLeftToPx 夹在一个**已知**上限内，不重算长度", () => {
        expect(clampScrollLeftToPx(2560, 9999)).toBe(2560);
        expect(clampScrollLeftToPx(2560, -5)).toBe(0);
        expect(clampScrollLeftToPx(2560, Number.NaN)).toBe(0);
        // 非法上限退化成 0，而不是 NaN 传播出去。
        expect(clampScrollLeftToPx(Number.NaN, 100)).toBe(0);
    });

    it("planScrollTo 读 view.contentWidthPx，不按 lengthSec 重算", () => {
        /*
         * 手势期间 contentWidthPx 比文档更远。若这里按 lengthSec 重算，
         * 边缘自动滚屏永远撞在"拖动之前"的文档末端 —— 扩展只改了滚动条几何，
         * 没真正放开可滚范围。
         */
        const view = {
            pxPerSec: 64,
            scrollLeftPx: 0,
            scrollTopPx: 0,
            documentWidthPx: 1920, // 30s
            contentWidthPx: 2560, // 手势把上限推到 40s
            paddedContentWidthPx: 3360,
            rowHeightPx: MIDI_DEFAULT_ROW_HEIGHT_PX,
            viewportWidthPx: 800,
            viewportHeightPx: 400,
        } satisfies MidiViewport;

        // lengthSec 是文档长度：它**不参与**这次夹取。
        expect(planScrollTo({ view, lengthSec: 30 }, 2560, 0).scrollLeftPx).toBe(2560);
        expect(planScrollTo({ view, lengthSec: 30 }, 9999, 0).scrollLeftPx).toBe(2560);
        expect(planScrollTo({ view, lengthSec: 30 }, -10, 0).scrollLeftPx).toBe(0);
    });

    it("文档内的滚动与扩展后的滚动都落在同一个夹取公式上", () => {
        const view = {
            pxPerSec: 64,
            scrollLeftPx: 0,
            scrollTopPx: 0,
            documentWidthPx: 1920,
            contentWidthPx: 1920,
            paddedContentWidthPx: 2720,
            rowHeightPx: MIDI_DEFAULT_ROW_HEIGHT_PX,
            viewportWidthPx: 800,
            viewportHeightPx: 400,
        } satisfies MidiViewport;
        // 没有扩展时，上限就是文档宽。
        expect(planScrollTo({ view, lengthSec: 30 }, 5000, 0).scrollLeftPx).toBe(1920);
    });

    it("applyCommitToView 同时算文档宽与可滚上限，并保留手势扩展", () => {
        const view = {
            pxPerSec: 64,
            scrollLeftPx: 0,
            scrollTopPx: 0,
            documentWidthPx: 1920,
            contentWidthPx: 2560, // 40s：手势推远的
            paddedContentWidthPx: 3360,
            rowHeightPx: MIDI_DEFAULT_ROW_HEIGHT_PX,
            viewportWidthPx: 800,
            viewportHeightPx: 400,
        } satisfies MidiViewport;

        const next = applyCommitToView(
            view,
            { pxPerSec: 128, scrollLeftPx: 0, scrollTopPx: 0, reason: "zoom" },
            30,
        );

        // 文档宽按新缩放重算（30s × 128）。
        expect(next.documentWidthPx).toBe(3840);
        // 手势多出来的那 10 秒按同一个比例换算（10s × 128）。
        expect(next.contentWidthPx).toBeCloseTo(5120, 0);
        expect(next.paddedContentWidthPx).toBeCloseTo(5120 + 800, 0);
    });

    it("没有手势扩展时 applyCommitToView 的两个宽度相等", () => {
        const view = {
            pxPerSec: 64,
            scrollLeftPx: 0,
            scrollTopPx: 0,
            documentWidthPx: 1920,
            contentWidthPx: 1920,
            paddedContentWidthPx: 2720,
            rowHeightPx: MIDI_DEFAULT_ROW_HEIGHT_PX,
            viewportWidthPx: 800,
            viewportHeightPx: 400,
        } satisfies MidiViewport;
        const next = applyCommitToView(
            view,
            { scrollLeftPx: 100, scrollTopPx: 0, reason: "scroll" },
            30,
        );
        expect(next.documentWidthPx).toBe(1920);
        expect(next.contentWidthPx).toBe(1920);
        expect(next.scrollLeftPx).toBe(100);
    });
});
