/**
 * 回绕三角的扫描线几何：尺寸 / 半宽 / 设备行 / 贴边裁剪只有这一份。
 *
 * 这些判据来自一条真实的错位：音频 lane 用设备行扫描、MIDI lane 用路径三角形，
 * 同一条 Clip 上两种标记在分数 DPR 下大小不同。门禁把"两个消费者拿到同一批行"
 * 钉死。
 */
import { describe, expect, it } from "vitest";

import { loopMarkerRows } from "./loopMarkerGeometry";

describe("loopMarkerRows", () => {
    it("dpr=1：行中心落在设备行中心，行宽逐行收窄", () => {
        const rows = loopMarkerRows({ xPx: 10, topPx: 20, heightPx: 100, dpr: 1 });
        expect(rows.length).toBeGreaterThanOrEqual(4);
        expect(rows[0]!.y).toBeCloseTo(20.5, 6);
        expect(rows[1]!.y).toBeCloseTo(21.5, 6);
        const widths = rows.map((row) => row.x1 - row.x0);
        for (let index = 1; index < widths.length; index += 1) {
            expect(widths[index]!).toBeLessThan(widths[index - 1]!);
        }
    });

    it("dpr=2：行落在设备行中心，行距 = 一个包络列（2 设备像素 = 1 CSS px）", () => {
        const rows = loopMarkerRows({ xPx: 10, topPx: 20, heightPx: 100, dpr: 2 });
        expect(rows[0]!.y).toBeCloseTo(20.25, 6);
        expect(rows[1]!.y - rows[0]!.y).toBeCloseTo(1, 6);
    });

    it("贴着 Clip 左缘时逐行裁到边界，不把三角画到 Clip 外", () => {
        const rows = loopMarkerRows({
            xPx: 0,
            topPx: 0,
            heightPx: 100,
            dpr: 1,
            clipLeftPx: 0,
            clipRightPx: 100,
        });
        expect(rows.length).toBeGreaterThan(0);
        for (const row of rows) {
            expect(row.x0).toBeGreaterThanOrEqual(0);
            expect(row.x1).toBeLessThanOrEqual(100);
        }
        // 三角一半在 Clip 外：第一行只保留右半边。
        expect(rows[0]!.x0).toBe(0);
        expect(rows[0]!.x1).toBeGreaterThan(0);
    });

    it("完全落在 Clip 之外时不产生退化行", () => {
        const rows = loopMarkerRows({
            xPx: -50,
            topPx: 0,
            heightPx: 100,
            dpr: 1,
            clipLeftPx: 0,
            clipRightPx: 100,
        });
        expect(rows).toEqual([]);
    });

    it("高度决定三角大小：更高 lane 的三角不会无限变大", () => {
        const small = loopMarkerRows({ xPx: 10, topPx: 0, heightPx: 20, dpr: 1 });
        const tall = loopMarkerRows({ xPx: 10, topPx: 0, heightPx: 400, dpr: 1 });
        const width = (rows: typeof small) => rows[0]!.x1 - rows[0]!.x0;
        expect(width(small)).toBeLessThan(width(tall));
        expect(width(tall)).toBeCloseTo(7 * 0.62 * 2, 5);
    });
});
