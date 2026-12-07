// @vitest-environment jsdom
/**
 * ★ 门禁：播放头"在不在"只有一个判据（I27）。
 *
 * 这一组钉的是**能被用户看见的那两件事**：
 *
 * 1. 片段外的播放头必须 `visible: false` —— 它不能被挪到 0、不能被夹到边缘，
 *    因为那两个坐标都在说"播放头在片段里"；
 * 2. 写 DOM 的函数在两个分支里都要**表态**：可见写 `display: ""` + `left`，
 *    不可见写 `display: none`。只写一半就是残影的成因。
 *
 * 【为什么这个文件是 jsdom】纯函数那 7 条本身不需要 DOM，但 `applyPlayheadDom`
 * 的"两个分支都表态"只能靠真实元素断言；拆成两个文件只为了让一半测试跑在 node 上，
 * 换不来任何东西。
 */
import { describe, expect, it } from "vitest";

import { applyPlayheadDom, planMidiPlayhead } from "./midiPlayheadPlacement";

/** 一个可读的基准视口：100px/s、未滚动、宽 500px、dpr = 1。 */
const VIEW = { pxPerSec: 100, scrollLeftPx: 0, viewportWidthPx: 500, dpr: 1 } as const;

function plan(sourceSec: number | null) {
    return planMidiPlayhead({ ...VIEW, sourceSec });
}

describe("播放头落点判据（I27）", () => {
    it("源域没有值 ⇒ 不可见（不是「在 0 秒」）", () => {
        const place = plan(null);
        expect(place.visible).toBe(false);
        expect(place.leftPx).toBe(0);
    });

    it("非有限值 ⇒ 不可见", () => {
        for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
            expect(plan(bad).visible, String(bad)).toBe(false);
        }
    });

    it("片段之前 ⇒ 不可见", () => {
        // 源 -1 秒 = 视口 -100px，远在容差之外。
        expect(plan(-1).visible).toBe(false);
    });

    it("片段之后 ⇒ 不可见", () => {
        // 源 10 秒 = 视口 1000px，视口只有 500px。
        expect(plan(10).visible).toBe(false);
    });

    it("左缘 1px 之内 ⇒ 可见（半个设备像素不算出界）", () => {
        const place = plan(0.01);
        expect(place.visible).toBe(true);
        expect(place.leftPx).toBe(1);
    });

    it("右缘 1px 之内 ⇒ 可见", () => {
        const place = plan(4.99);
        expect(place.visible).toBe(true);
        expect(place.leftPx).toBe(499);
    });

    it("视口正中 ⇒ 可见，且左缘与共享函数逐像素一致", () => {
        const place = plan(2.5);
        expect(place.visible).toBe(true);
        // 100px/s × 2.5s = 250px，奇数物理宽度补半像素后仍是 250。
        expect(place.leftPx).toBe(250);
    });

    it("线宽 = 1 物理像素（dpr 1 / 1.5 / 2 三档）", () => {
        for (const dpr of [1, 1.5, 2]) {
            const place = planMidiPlayhead({ ...VIEW, dpr, sourceSec: 2.5 });
            expect(place.widthPx, String(dpr)).toBeCloseTo(1 / dpr, 9);
        }
    });

    it("写 DOM：可见时先清 display，再写 left **与** width", () => {
        const el = document.createElement("div");
        el.style.display = "none";
        applyPlayheadDom(el, { visible: true, leftPx: 250, widthPx: 0.5 });
        expect(el.style.display).toBe("");
        expect(el.style.left).toBe("250px");
        // 宽度与左缘同一次写入：只有 left 的话，跨屏（dpr 变了）之后线宽会停在旧值。
        expect(el.style.width).toBe("0.5px");
    });

    it("写 DOM：不可见时只写 display，不留旧坐标", () => {
        const el = document.createElement("div");
        el.style.left = "250px";
        applyPlayheadDom(el, { visible: false, leftPx: 0, widthPx: 1 });
        expect(el.style.display).toBe("none");
        // 不可见分支一个坐标都不写（"在不在"与"在哪"是两件事）。
        expect(el.style.left).toBe("250px");
    });

    it("写 DOM：元素缺席不是错误（卸载与首帧都会发生）", () => {
        expect(() =>
            applyPlayheadDom(null, { visible: true, leftPx: 1, widthPx: 1 }),
        ).not.toThrow();
    });
});
