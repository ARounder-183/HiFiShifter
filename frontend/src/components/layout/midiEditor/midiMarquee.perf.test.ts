/**
 * 框选命中：1000 音符、120 次移动的预算。
 *
 * 【这条钉什么】框选的成本必须只与"音符数 × 移动次数"成正比，且**不构造 key**。
 * 旧实现每个 move 为每个命中音符拼一次 `noteKey` 字符串、建两个 Set、两次 setState，
 * 120Hz 触控板上直接掉到 30fps。
 *
 * 纯函数部分（下标命中）在这里计时；"0 次 setState"由模型把预览放进 ref 保证
 * （见 `useMidiEditorModel` 的 `updateMarqueePreview`）。
 */
import { describe, expect, it } from "vitest";

import { hitNotesInContentRect } from "./midiHitTest";

const notes = Array.from({ length: 1000 }, (_, index) => ({
    note: 36 + (index % 48),
    startSec: (index % 100) * 0.1,
    endSec: (index % 100) * 0.1 + 0.05,
}));

describe("框选命中预算", () => {
    it("1000 音符 × 120 次移动 < 200ms", () => {
        const started = performance.now();
        let hits = 0;
        for (let step = 0; step < 120; step += 1) {
            const endSec = 0.5 + step * 0.05;
            hits += hitNotesInContentRect({
                notes,
                startSec: 0,
                endSec,
                lowPitch: 36,
                highPitch: 84,
            }).length;
        }
        const elapsed = performance.now() - started;
        expect(hits).toBeGreaterThan(0);
        expect(elapsed).toBeLessThan(200);
    });
});
