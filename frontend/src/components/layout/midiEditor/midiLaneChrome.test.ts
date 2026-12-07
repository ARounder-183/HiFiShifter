/**
 * 控制器行的手柄与值刻度（G-L1 / S-03）。
 *
 * 【为什么手柄那组测试被删掉了】它钉的是"手柄恒在 lane **内**"—— 那条不变量本身
 * 已经被推翻：手柄现在**居中在行的顶边**上（上下各 3px），因为分隔线是两行共有的，
 * 抓的是那条线。留下旧测试等于把一条已经作废的规则钉死。
 *
 * 【替代它的是门禁】"一个可拖区域只有一个可拖元素"由 `midiEditorChrome.test.ts`
 * 的 G-LANE-ONE-GRIP 检查（`MIDI_LANE_GRIP_BAR` 不得存在）。
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";

import { describe, expect, it } from "vitest";

import { LANE_SCALE_INSET_PX, laneSurface } from "./laneSurface";
import { midiLaneValueToY } from "./midiLaneModel";

describe("laneSurface（画布里的值刻度）", () => {
    it("刻度 y 与柱子 y 是**同一次**计算", () => {
        const surface = laneSurface({
            widthPx: 640,
            heightPx: 96,
            source: { kind: "velocity" },
        });
        expect(surface.labels.length).toBe(3);
        for (const label of surface.labels) {
            expect(label.yPx).toBeCloseTo(
                midiLaneValueToY({ kind: "velocity" }, label.value, 96),
                9,
            );
        }
    });

    it("行高变化之后刻度跟着变（不是停在旧位置）", () => {
        const short = laneSurface({ widthPx: 640, heightPx: 96, source: { kind: "velocity" } });
        const tall = laneSurface({ widthPx: 640, heightPx: 160, source: { kind: "velocity" } });
        /*
         * 两端被夹在 LABEL_LINE_HEIGHT/2 之内（127 在两个行高下都是 y=6），
         * 因此"变没变"要看中间那一项 —— 它随行高线性移动。
         */
        const shortMiddle = short.labels[1]!.yPx;
        const tallMiddle = tall.labels[1]!.yPx;
        expect(tallMiddle).toBeCloseTo(midiLaneValueToY({ kind: "velocity" }, 64, 160), 9);
        expect(Math.abs(tallMiddle - shortMiddle)).toBeGreaterThan(20);
    });

    it("行高 32 时至少两项（最矮的可读高度）", () => {
        expect(
            laneSurface({ widthPx: 400, heightPx: 32, source: { kind: "velocity" } }).labels.length,
        ).toBeGreaterThanOrEqual(2);
    });

    it("低于 32 一个数字都不画（避免两行字压在一起）", () => {
        expect(
            laneSurface({ widthPx: 400, heightPx: 24, source: { kind: "velocity" } }).labels,
        ).toEqual([]);
    });

    it("右对齐基线 = 画布宽 − 内缩（避开滚动条与边界）", () => {
        expect(
            laneSurface({ widthPx: 640, heightPx: 96, source: { kind: "velocity" } }).labelRightPx,
        ).toBe(640 - LANE_SCALE_INSET_PX);
    });

    it("弯音与 CC 的刻度也走同一份投影", () => {
        for (const source of [
            { kind: "pitch_bend" as const },
            { kind: "control_change" as const, controller: 11 },
        ]) {
            for (const label of laneSurface({ widthPx: 400, heightPx: 96, source }).labels) {
                expect(label.yPx).toBeCloseTo(midiLaneValueToY(source, label.value, 96), 9);
            }
        }
    });
});

describe("lane 参考线", () => {
    /*
     * 【为什么单独钉】`Math.round(y) + 0.5` 是"CSS 像素半格"的写法：dpr=1.5 时它
     * 落在 1.5 个物理像素上，线宽被抗锯齿摊成两行灰 —— 与网格竖线（严格 1 物理像素）
     * 粗细不一致。两条 lane 都必须走 horizontalHairlineGeometry。
     */
    it("两条 lane 都走设备像素横线（不再有 Math.round(y) + 0.5）", () => {
        for (const file of ["MidiVelocityLane.tsx", "MidiExpressionLane.tsx"]) {
            const source = readFileSync(
                join("src", "components", "layout", "midiEditor", file),
                "utf8",
            );
            // 半格写法只有一种：把 y 取整到 CSS 像素再加 0.5。注释里提到它是允许的，
            // 因此只看**代码行**（去掉块注释与行注释）。
            const code = source
                .split("\n")
                .filter((line) => !/^\s*(\*|\/\/|\/\*)/.test(line))
                .join("\n");
            expect(code, file + " 仍在用 CSS 半格画横线").not.toMatch(
                /Math\.round\([^)]*\)\s*\+\s*0\.5/,
            );
            expect(source, file + " 必须用共享的设备像素横线").toContain(
                "horizontalHairlineGeometry",
            );
        }
    });
});
