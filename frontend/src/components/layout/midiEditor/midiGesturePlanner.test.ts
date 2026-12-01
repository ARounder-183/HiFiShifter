/**
 * 空手势 / 绘制的三档边界。
 *
 * 这些用例就是用户报告的那条行为：
 * 单击空白**不创建任何音符**，只移动播放光标；拖过 4px 才创建一枚。
 */
import { describe, expect, it } from "vitest";

import {
    MIDI_GESTURE_DRAG_THRESHOLD_PX,
    planEmptyGestureUpgrade,
    planMidiGestureRelease,
} from "./midiGesturePlanner";

describe("planEmptyGestureUpgrade", () => {
    it("可写 + 起点在片段内 ⇒ 升级为绘制", () => {
        expect(planEmptyGestureUpgrade({ canWrite: true, anchorSec: 1, itemEndSec: 4 })).toBe(
            "draw",
        );
    });

    it("只读 ⇒ 不升级（但仍然可以后续 seek）", () => {
        expect(planEmptyGestureUpgrade({ canWrite: false, anchorSec: 1, itemEndSec: 4 })).toBe(
            "ignored-readonly",
        );
    });

    it("起点在片段末端之后 ⇒ 不创建", () => {
        expect(planEmptyGestureUpgrade({ canWrite: true, anchorSec: 4, itemEndSec: 4 })).toBe(
            "ignored-beyond-item",
        );
    });
});

describe("planMidiGestureRelease", () => {
    it("空手势未越过阈值 ⇒ seek", () => {
        expect(
            planMidiGestureRelease({ kind: "empty", dragging: false, hasDraftNote: false }),
        ).toBe("seek");
    });

    it("空手势越过了阈值但没升级（只读 / 片段外）⇒ 不 seek 也不创建", () => {
        expect(planMidiGestureRelease({ kind: "empty", dragging: true, hasDraftNote: false })).toBe(
            "discard",
        );
    });

    it("绘制有一枚草稿 ⇒ 只提交这一枚", () => {
        expect(planMidiGestureRelease({ kind: "draw", dragging: true, hasDraftNote: true })).toBe(
            "commit-draw",
        );
    });

    it("绘制却没有草稿 ⇒ 什么都不提交", () => {
        expect(planMidiGestureRelease({ kind: "draw", dragging: true, hasDraftNote: false })).toBe(
            "discard",
        );
    });

    it("移动 / 拉伸越过阈值 ⇒ 提交编辑", () => {
        expect(planMidiGestureRelease({ kind: "other", dragging: true, hasDraftNote: false })).toBe(
            "commit-edit",
        );
    });
});

describe("阈值常量", () => {
    it("与 Clip 的 4px 同一口径（不再是 0，也不随设备像素变）", () => {
        expect(MIDI_GESTURE_DRAG_THRESHOLD_PX).toBe(4);
    });
});
