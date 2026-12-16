/**
 * 内容长度手柄的**显示值**状态机（`drag → pending → committed`）。
 *
 * 这七条合起来证明一件用户能看到的事：**松手之后线不会回到旧位置**。
 * 它们也是 `MidiTakeLengthHandle` 组件测试的地基 —— 组件只负责把这里的
 * 转移接到指针事件上。
 */
import { describe, expect, it } from "vitest";

import { MIDI_TAKE_LENGTH } from "./takeLength";
import {
    EMPTY_TAKE_LENGTH_DISPLAY,
    abandonTakeLengthDisplay,
    beginTakeLengthDrag,
    beginTakeLengthPending,
    endTakeLengthDrag,
    moveTakeLengthDrag,
    settleTakeLengthDisplay,
    takeLengthDisplayValue,
    type TakeLengthDisplay,
} from "./takeLengthDisplay";

const COMMITTED = 8;

/** 一条完整的拖动：按下 → 拖到 `value` → 松手。 */
function dragTo(value: number) {
    const down = beginTakeLengthDrag(EMPTY_TAKE_LENGTH_DISPLAY, COMMITTED);
    const moving = moveTakeLengthDrag(down, value);
    return { down, moving, up: endTakeLengthDrag(moving, COMMITTED) };
}

describe("takeLengthDisplayValue", () => {
    it("没有拖动、没有在途时读事实层", () => {
        expect(takeLengthDisplayValue(EMPTY_TAKE_LENGTH_DISPLAY, COMMITTED)).toBe(COMMITTED);
    });

    it("拖动优先于在途、在途优先于事实", () => {
        const both: TakeLengthDisplay = { drag: 3, pending: 5 };
        expect(takeLengthDisplayValue(both, COMMITTED)).toBe(3);
        expect(takeLengthDisplayValue({ drag: null, pending: 5 }, COMMITTED)).toBe(5);
        expect(takeLengthDisplayValue({ drag: null, pending: null }, COMMITTED)).toBe(COMMITTED);
    });
});

describe("beginTakeLengthDrag", () => {
    it("草稿从**显示值**起步，不是从事实层起步", () => {
        // 上一次提交还在途（pending = 5，事实层仍是 8）：按下时线必须留在 5。
        const display: TakeLengthDisplay = { drag: null, pending: 5 };
        const down = beginTakeLengthDrag(display, COMMITTED);
        expect(down).toEqual({ drag: 5, pending: null });
        expect(takeLengthDisplayValue(down, COMMITTED)).toBe(5);
    });

    it("按下会清掉在途的值（两条路不同时非空）", () => {
        const down = beginTakeLengthDrag({ drag: null, pending: 5 }, COMMITTED);
        expect(down.pending).toBeNull();
    });
});

describe("moveTakeLengthDrag", () => {
    it("只改草稿，不碰在途", () => {
        const display: TakeLengthDisplay = { drag: 3, pending: null };
        expect(moveTakeLengthDrag(display, 4)).toEqual({ drag: 4, pending: null });
    });

    it("没有在拖时原样返回（指针事件可能在松手之后才到）", () => {
        const display: TakeLengthDisplay = { drag: null, pending: 5 };
        expect(moveTakeLengthDrag(display, 4)).toBe(display);
    });

    it("夹进内容长度的物理范围", () => {
        const display: TakeLengthDisplay = { drag: 3, pending: null };
        expect(moveTakeLengthDrag(display, -5)).toEqual({
            drag: MIDI_TAKE_LENGTH.min,
            pending: null,
        });
        expect(moveTakeLengthDrag(display, 1e9)).toEqual({
            drag: MIDI_TAKE_LENGTH.max,
            pending: null,
        });
    });
});

describe("endTakeLengthDrag", () => {
    it("草稿变成待回执，并给出要提交的值", () => {
        const { up } = dragTo(12);
        expect(up.commit).toBe(12);
        expect(up.display).toEqual({ drag: null, pending: 12 });
        expect(takeLengthDisplayValue(up.display, COMMITTED)).toBe(12);
    });

    it("按下没动 ⇒ 不提交，并且回到事实", () => {
        const { up } = dragTo(COMMITTED);
        expect(up.commit).toBeNull();
        expect(up.display).toEqual(EMPTY_TAKE_LENGTH_DISPLAY);
    });
});

describe("settleTakeLengthDisplay", () => {
    it("回执到了就清掉在途（即使回执值与请求值不同 —— 被夹取的情形）", () => {
        // 拖到 2 秒，内容末端在 8 秒：请求 2，回执 8。
        const { up } = dragTo(2);
        expect(up.commit).toBe(2);
        const settled = settleTakeLengthDisplay(up.display);
        expect(settled).toEqual(EMPTY_TAKE_LENGTH_DISPLAY);
        // 线落在**回执**的 8 秒，而不是请求的 2 秒。
        expect(takeLengthDisplayValue(settled, 8)).toBe(8);
    });

    it("没有在途时原样返回（可以在每次 takeLengthSec 变化时无脑调用）", () => {
        expect(settleTakeLengthDisplay(EMPTY_TAKE_LENGTH_DISPLAY)).toBe(EMPTY_TAKE_LENGTH_DISPLAY);
    });
});

describe("abandonTakeLengthDisplay", () => {
    it("提交被拒 ⇒ 清掉在途，屏幕回到事实", () => {
        const { up } = dragTo(12);
        const abandoned = abandonTakeLengthDisplay(up.display);
        expect(abandoned).toEqual(EMPTY_TAKE_LENGTH_DISPLAY);
        expect(takeLengthDisplayValue(abandoned, COMMITTED)).toBe(COMMITTED);
    });

    it("取消拖动（Esc / 失焦）⇒ 草稿没了，也没有在途", () => {
        const { moving } = dragTo(12);
        expect(abandonTakeLengthDisplay(moving)).toEqual(EMPTY_TAKE_LENGTH_DISPLAY);
    });
});

describe("不变量：drag 与 pending 不同时非空", () => {
    it("任何一条转移之后都成立", () => {
        const states: TakeLengthDisplay[] = [
            EMPTY_TAKE_LENGTH_DISPLAY,
            beginTakeLengthPending(9),
            beginTakeLengthDrag(beginTakeLengthPending(9), COMMITTED),
            moveTakeLengthDrag({ drag: 1, pending: null }, 2),
            endTakeLengthDrag({ drag: 1, pending: null }, COMMITTED).display,
            settleTakeLengthDisplay({ drag: null, pending: 4 }),
            abandonTakeLengthDisplay({ drag: null, pending: 4 }),
        ];
        for (const state of states) {
            const both = state.drag != null && state.pending != null;
            expect(both, JSON.stringify(state)).toBe(false);
        }
    });
});
