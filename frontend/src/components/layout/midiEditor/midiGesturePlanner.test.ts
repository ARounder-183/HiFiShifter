/**
 * 空手势 / 绘制的**两档**边界。
 *
 * 这些用例就是用户报告的那条行为：
 * 单击空白**不创建任何音符**，只移动播放光标；拖过 4px 才创建一枚。
 *
 * 【第三档去哪了】这里曾经有一条 `ignored-beyond-item`：按下点在"片段末端"之后
 * 就不创建。而那个"末端"是画布长度（内容 + 1 小节）—— 用户没设过它。
 * 现在只剩物理上限，而它由 planner 自己夹（见 `planDrawNote`）。
 */
import { describe, expect, it } from "vitest";

import { MIDI_LANE_GESTURE_KINDS } from "./midiGestureState";
import {
    MIDI_GESTURE_DRAG_THRESHOLD_PX,
    midiGestureExtendsTime,
    midiGestureShowsReadout,
    planEmptyGestureUpgrade,
    planMidiGestureRelease,
    resolveMidiGestureKind,
} from "./midiGesturePlanner";

/*
 * ★ 哪些手势可以把**可滚上限**临时推远。
 *
 * 【为什么这条重要】手势期间内核会把可滚上限推到指针之后一小节，好让边缘自动
 * 滚屏真的能继续走。只有"可能产生更远内容"的手势需要它；拖力度柱（纯纵向）与
 * 擦除都不该碰 —— 那会让原生 spacer 每一帧改一次宽度，是可见的抖动来源。
 */
describe("midiGestureExtendsTime", () => {
    it("会产生更远内容的手势：扩展", () => {
        for (const kind of [
            "draw",
            "move",
            "resize-left",
            "resize-right",
            "stretch",
            "copy-move",
            "expression-stroke",
            "expression-point",
        ] as const) {
            expect(midiGestureExtendsTime(kind), kind).toBe(true);
        }
    });

    it("不会产生更远内容的手势：不扩展", () => {
        for (const kind of [
            "empty",
            "erase",
            "menu",
            "velocity",
            "velocity-ramp",
            "velocity-paint",
            "expression-empty",
            "expression-erase",
        ] as const) {
            expect(midiGestureExtendsTime(kind), kind).toBe(false);
        }
    });
});

/*
 * ★ 按下的一刻，读数气泡是**移交**还是**藏掉**。
 *
 * 悬停读数与手势读数共用同一个节点，而手势读数要到第一次移动才产生。按下时若把
 * 悬停读数藏掉，用户看到的就是"按住鼠标气泡消失、一动又回来"（用户报障）。
 * 判据因此必须按种类回答：会自己产生读数的手势移交，其余显式藏掉。
 */
describe("midiGestureShowsReadout", () => {
    it("会自己产生读数的手势：移交悬停气泡", () => {
        for (const kind of [
            "move",
            "resize-left",
            "resize-right",
            "stretch",
            "copy-move",
            "draw",
            "velocity",
            "velocity-ramp",
            "velocity-paint",
            "expression-empty",
            "expression-stroke",
            "expression-point",
        ] as const) {
            expect(midiGestureShowsReadout(kind), kind).toBe(true);
        }
    });

    it("不产生读数的手势：按下就藏掉（被删掉的那一枚不该继续说话）", () => {
        for (const kind of ["empty", "erase", "menu", "expression-erase"] as const) {
            expect(midiGestureShowsReadout(kind), kind).toBe(false);
        }
    });

    it("两种手势机都覆盖到了（漏一种 = 那种按下时没有读数）", () => {
        for (const kind of MIDI_LANE_GESTURE_KINDS) {
            expect(typeof midiGestureShowsReadout(kind), kind).toBe("boolean");
        }
    });
});

describe("planEmptyGestureUpgrade", () => {
    it("可写 ⇒ 升级为绘制（没有第二个判据）", () => {
        expect(planEmptyGestureUpgrade({ canWrite: true })).toBe("draw");
    });

    it("只读 ⇒ 不升级（但仍然可以后续 seek）", () => {
        expect(planEmptyGestureUpgrade({ canWrite: false })).toBe("ignored-readonly");
    });
});

describe("planMidiGestureRelease", () => {
    it("空手势未越过阈值 ⇒ seek", () => {
        expect(
            planMidiGestureRelease({ kind: "empty", dragging: false, hasDraftNote: false }),
        ).toBe("seek");
    });

    it("空手势越过了阈值但没升级（只读）⇒ 不 seek 也不创建", () => {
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
