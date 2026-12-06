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
    resolveMidiGestureKind,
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

/*
 * 三条**顺序**规则（见 resolveMidiGestureKind 的头注）。
 *
 * 它们不是"哪种手势"的问题，而是"两种手势同时成立时谁赢"：中键落在音符上、
 * 右键落在音符上、按住 Alt 的同时还按着多选键 —— 这三种组合都是日常操作，
 * 而写成一串 if 时优先级只能靠读代码确认。
 */
describe("按下的优先级", () => {
    const onNote = { edge: null } as const;

    it("Alt 优先于一切：擦除修饰键压过复制拖动与命中边缘", () => {
        expect(
            resolveMidiGestureKind({
                button: 0,
                eraseModifier: true,
                copyModifier: true,
                hit: { edge: "left" },
            }),
        ).toBe("erase");
    });

    it("中键不进入手势表：落在音符上也不开始编辑手势", () => {
        expect(
            resolveMidiGestureKind({
                button: 1,
                eraseModifier: false,
                copyModifier: false,
                hit: onNote,
            }),
        ).toBeNull();
        // 中键 + 擦除修饰键仍然是平移（修饰键不能改变按键的语义）。
        expect(
            resolveMidiGestureKind({
                button: 1,
                eraseModifier: true,
                copyModifier: false,
                hit: onNote,
            }),
        ).toBeNull();
    });

    it("右键优先于左键：落在音符上也是菜单（绝不移动音符）", () => {
        expect(
            resolveMidiGestureKind({
                button: 2,
                eraseModifier: false,
                copyModifier: false,
                hit: onNote,
            }),
        ).toBe("menu");
    });

    it("左键：命中边缘是拉伸，空白是空手势，复制键是复制拖动", () => {
        const left = { eraseModifier: false, button: 0 } as const;
        expect(resolveMidiGestureKind({ ...left, copyModifier: false, hit: null })).toBe("empty");
        expect(
            resolveMidiGestureKind({ ...left, copyModifier: false, hit: { edge: "left" } }),
        ).toBe("resize-left");
        expect(
            resolveMidiGestureKind({ ...left, copyModifier: false, hit: { edge: "right" } }),
        ).toBe("resize-right");
        expect(resolveMidiGestureKind({ ...left, copyModifier: false, hit: onNote })).toBe("move");
        // 复制拖动压过边缘：按住复制键时整枚拖动，不进入拉伸。
        expect(resolveMidiGestureKind({ ...left, copyModifier: true, hit: onNote })).toBe(
            "copy-move",
        );
    });

    it("侧键不开始任何手势", () => {
        expect(
            resolveMidiGestureKind({
                button: 3,
                eraseModifier: false,
                copyModifier: false,
                hit: onNote,
            }),
        ).toBeNull();
    });
});
