import { describe, expect, it } from "vitest";
import {
    resolveClipConsumption,
    type ClipConsumptionFacts,
} from "../../../features/timeline/clipConsumption";
import { midiWindowMarks } from "./midiWindowMarkPlan";

/** 基线：Loop 片段，放置 8 s，内容 4 s，源窗口 [0, 4)。 */
const base: ClipConsumptionFacts = {
    startSec: 10,
    lengthSec: 8,
    sourceStartSec: 0,
    sourceEndSec: 4,
    playbackRate: 1,
    reversed: false,
    loopEnabled: true,
    loopPeriodSec: null,
    contentLengthSec: 4,
};

describe("midiWindowMarks", () => {
    it("未裁剪、循环点与内容末端重合 ⇒ 一条记号都没有", () => {
        expect(midiWindowMarks(resolveClipConsumption(base))).toEqual([]);
    });

    it("裁剪过 ⇒ 标出播放起点", () => {
        expect(midiWindowMarks(resolveClipConsumption({ ...base, sourceStartSec: 2 }))).toEqual([
            { kind: "passStart", sec: 2 },
        ]);
    });

    it("宿主 SECTION 与内容长度不同 ⇒ 标出循环点", () => {
        expect(midiWindowMarks(resolveClipConsumption({ ...base, loopPeriodSec: 2 }))).toEqual([
            { kind: "wrap", sec: 2 },
        ]);
    });

    it("非 Loop ⇒ 没有循环点这个概念", () => {
        expect(
            midiWindowMarks(
                resolveClipConsumption({ ...base, loopEnabled: false, loopPeriodSec: null }),
            ),
        ).toEqual([]);
    });

    it("内容长度未知 ⇒ 不猜循环点（宁可少一条线）", () => {
        expect(
            midiWindowMarks(
                resolveClipConsumption({ ...base, loopPeriodSec: 2, contentLengthSec: null }),
            ),
        ).toEqual([]);
    });

    it("倒放 Loop ⇒ 循环点在锚点末端之前一个周期", () => {
        const reversed = resolveClipConsumption({
            ...base,
            reversed: true,
            sourceStartSec: 0,
            sourceEndSec: 4,
            loopPeriodSec: 2,
        });
        expect(midiWindowMarks(reversed)).toEqual([{ kind: "wrap", sec: 2 }]);
    });
});
