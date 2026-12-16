// @vitest-environment node
/**
 * 调号 → 音阶键名（F-12 的输入端）。
 *
 * 三条契约：升号 / 降号按纯五度顺序展开、关系大小调同集合、非法调号夹到最近一端。
 */
import { describe, expect, it } from "vitest";

import { SCALE_NOTES, scaleKeyForSignature } from "./musicalScales";

describe("scaleKeyForSignature", () => {
    it("升号按纯五度顺序展开（0..7）", () => {
        expect([0, 1, 2, 3, 4, 5, 6, 7].map(scaleKeyForSignature)).toEqual([
            "C",
            "G",
            "D",
            "A",
            "E",
            "B",
            "Gb",
            "Db",
        ]);
    });

    it("降号按纯五度反向展开（-1..-7）", () => {
        expect([-1, -2, -3, -4, -5, -6, -7].map(scaleKeyForSignature)).toEqual([
            "F",
            "Bb",
            "Eb",
            "Ab",
            "Db",
            "Gb",
            "B",
        ]);
    });

    it("关系大小调共用同一个键（ScaleLike 的键名是音级集合）", () => {
        // sf = 0 的 A 小调与 C 大调七个音相同；minor 因此不参与换算。
        const key = scaleKeyForSignature(0);
        expect(key).toBe("C");
        expect(SCALE_NOTES[key]).toEqual([0, 2, 4, 5, 7, 9, 11]);
    });

    it("非法调号夹到最近的一端，而不是返回空", () => {
        expect(scaleKeyForSignature(99)).toBe("Db");
        expect(scaleKeyForSignature(-99)).toBe("B");
        expect(scaleKeyForSignature(Number.NaN)).toBe("C");
        expect(scaleKeyForSignature(2.4)).toBe("D");
    });

    it("每个键名都对应七个音级", () => {
        for (let sf = -7; sf <= 7; sf += 1) {
            expect(SCALE_NOTES[scaleKeyForSignature(sf)]).toHaveLength(7);
        }
    });
});
