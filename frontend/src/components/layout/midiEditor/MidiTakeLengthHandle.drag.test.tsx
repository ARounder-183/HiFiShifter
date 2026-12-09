// @vitest-environment jsdom
/**
 * 内容长度手柄：**松手不闪回**（E-01 的回归钉）。
 *
 * 闪回是一条**帧级**缺陷，所以这里不看"最终值对不对"，而是看**每一个用户事件
 * 之后屏幕上那个数**。旧实现里 `pointerup` 那一帧会读回"已提交值"，因此这些
 * 断言会在**松手之后立刻**失败 —— 那正是用户看到的闪回。
 *
 * 四条覆盖三个出口：
 * 1. 写成功 ⇒ 线停在放下处；
 * 2. 回执被 `resolveTakeLength` 抬高（拖到 2 秒、内容末端 8 秒）⇒ 回执到达时
 *    线落在**回执**的位置，中间不停在旧值上；
 * 3. 提交被拒 ⇒ 回到事实（而不是停在一个不存在的数上）；
 * 4. Esc / 失焦取消 ⇒ 回到事实、不写。
 *
 * 外加一条键盘路径：方向键连按不闪。
 */

import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { I18nProvider } from "../../../i18n/I18nProvider";
import { enUS } from "../../../i18n/en-US";
import { MidiTakeLengthHandle } from "./MidiTakeLengthHandle";
import type { MidiRollModel } from "./midiModelFacades";
import {
    abandonTakeLengthDisplay,
    beginTakeLengthPending,
    EMPTY_TAKE_LENGTH_DISPLAY,
    type TakeLengthDisplay,
} from "../../../features/midiEditor/takeLengthDisplay";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const NOTES = [
    {
        startSec: 0,
        endSec: 3,
        note: 60,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    },
];

/** 视口：100 px/s、无滚动 ⇒ 秒数 × 100 就是线所在的 x。 */
const kernel = {
    read: () => ({ pxPerSec: 100, scrollLeftPx: 0, viewportWidthPx: 800 }),
    subscribe: () => () => undefined,
};

/** 显示层（三层状态机）。测试自己持有它，才能观察"屏幕此刻显示什么"。 */
function display(): { current: TakeLengthDisplay } {
    return { current: EMPTY_TAKE_LENGTH_DISPLAY };
}

/**
 * 写路径的桩：**与真实现同构** —— 立起"待回执"层；没写成时回到事实。
 *
 * 这两个动作现在属于 `commitTakeLength`（屏幕先于回执存在，E-01），因此桩也必须
 * 照做，否则"松手不闪回"测的就不是真实契约。
 */
function pendingWrite(displayRef: { current: TakeLengthDisplay }) {
    let resolveWrite: (written: boolean) => void = () => undefined;
    const commitTakeLength = vi.fn((value: number) => {
        const pending = beginTakeLengthPending(value);
        displayRef.current = pending;
        return new Promise<boolean>((resolve) => (resolveWrite = resolve)).then((written) => {
            if (!written && displayRef.current === pending) {
                displayRef.current = abandonTakeLengthDisplay(pending);
            }
            return written;
        });
    });
    return { commitTakeLength, settle: (written: boolean) => resolveWrite(written) };
}

/** 立即成功的写路径桩。 */
function instantWrite(displayRef: { current: TakeLengthDisplay }) {
    return vi.fn(async (value: number) => {
        displayRef.current = beginTakeLengthPending(value);
        return true;
    });
}

function makeRoll(overrides: Partial<Record<string, unknown>> = {}): MidiRollModel {
    const base = {
        t: (key: keyof typeof enUS) => String(enUS[key]),
        tVars: (key: keyof typeof enUS, vars: Record<string, string | number>) =>
            String(enUS[key]).replace(/\{(\w+)\}/g, (_m, name: string) => String(vars[name] ?? "")),
        viewportApi: { kernel, scrollerRef: { current: null } },
        takeLengthSec: 8,
        takeLengthDisplayRef: display(),
        runMenuCommand: () => undefined,
        commitTakeLength: async () => true,
        readPlayheadSourceSec: () => 5,
        selectedNotes: [],
        notes: NOTES,
        grid: "1/16",
        stepSecFor: () => 0.25,
        readoutDuration: (sec: number) => sec.toFixed(2) + "s",
        isFineAdjustEvent: () => false,
        itemTarget: { writable: true },
        ...overrides,
    };
    return base as unknown as MidiRollModel;
}

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    localStorage.setItem("hifishifter.locale", "en-US");
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

async function render(roll: MidiRollModel): Promise<void> {
    await act(async () => {
        root.render(
            <I18nProvider>
                <MidiTakeLengthHandle roll={roll} rulerHeightPx={48} />
            </I18nProvider>,
        );
    });
}

function grip(): HTMLElement {
    const element = host.querySelector<HTMLElement>("[data-hs-midi-take-length]");
    expect(element).not.toBeNull();
    return element!;
}

/** 屏幕上那根线的横坐标（CSS px）。 */
function lineX(): number {
    const line = host.querySelector<HTMLElement>("[data-hs-midi-take-length-line]");
    expect(line).not.toBeNull();
    const match = /translate3d\((-?[\d.]+)px, 0(?:px)?, 0(?:px)?\)/.exec(line!.style.transform);
    expect(match, line!.style.transform).not.toBeNull();
    return Number(match![1]);
}

/**
 * 发一个指针事件。
 *
 * jsdom 不一定导出 `PointerEvent`；React 与 window 的监听器只按 `type` 分发，
 * 因此退化成 `MouseEvent` 也能驱动同一个处理函数。
 */
function firePointer(
    target: EventTarget,
    type: string,
    init: { clientX: number; button?: number },
) {
    const Ctor: typeof MouseEvent =
        (globalThis as { PointerEvent?: typeof MouseEvent }).PointerEvent ?? MouseEvent;
    target.dispatchEvent(new Ctor(type, { bubbles: true, cancelable: true, ...init }));
}

async function pointerDownAt(sec: number): Promise<void> {
    await act(async () => {
        firePointer(grip(), "pointerdown", { clientX: sec * 100, button: 0 });
    });
}

async function moveTo(sec: number): Promise<void> {
    await act(async () => {
        firePointer(window, "pointermove", { clientX: sec * 100 });
    });
}

async function pointerUpAt(sec: number): Promise<void> {
    await act(async () => {
        firePointer(window, "pointerup", { clientX: sec * 100 });
    });
}

/** 让"待回执"的 promise 结算。 */
async function flush(): Promise<void> {
    await act(async () => {
        await Promise.resolve();
        await Promise.resolve();
    });
}

describe("MidiTakeLengthHandle：松手不闪回", () => {
    it("写成功：线停在放下处，任何一个用户事件之后都没有跳回旧位置", async () => {
        const displayRef = display();
        const { commitTakeLength, settle } = pendingWrite(displayRef);
        await render(makeRoll({ commitTakeLength, takeLengthDisplayRef: displayRef }));

        expect(lineX()).toBe(800);
        await pointerDownAt(8);
        expect(lineX()).toBe(800);
        await moveTo(5);
        expect(lineX()).toBe(500);
        await pointerUpAt(5);
        // ← 旧实现在这一行就是 800（闪回），然后等 React 提交再跳到 500。
        expect(lineX()).toBe(500);
        expect(commitTakeLength).toHaveBeenCalledWith(5);

        await act(async () => settle(true));
        await flush();
        expect(lineX()).toBe(500);

        // 回执到达：宿主把内容长度变成 5。
        await render(
            makeRoll({ commitTakeLength, takeLengthDisplayRef: displayRef, takeLengthSec: 5 }),
        );
        expect(lineX()).toBe(500);
    });

    it("回执被抬高（拖到 2 秒、内容末端 8 秒）：回执到达时线落在**回执**的位置", async () => {
        const displayRef = display();
        const { commitTakeLength, settle } = pendingWrite(displayRef);
        await render(
            makeRoll({ commitTakeLength, takeLengthDisplayRef: displayRef, takeLengthSec: 12 }),
        );

        await pointerDownAt(12);
        await moveTo(2);
        await pointerUpAt(2);
        // 请求 2 秒：线停在 2 秒（用户放下的位置），不停在 12 秒。
        expect(lineX()).toBe(200);

        await act(async () => settle(true));
        await flush();
        expect(lineX()).toBe(200);

        // 后端 normalize() 把它抬到内容末端 8 秒。
        await render(
            makeRoll({ commitTakeLength, takeLengthDisplayRef: displayRef, takeLengthSec: 8 }),
        );
        expect(lineX()).toBe(800);
    });

    it("提交被拒：回到事实，而不是停在一个不存在的数上", async () => {
        const displayRef = display();
        const { commitTakeLength, settle } = pendingWrite(displayRef);
        await render(makeRoll({ commitTakeLength, takeLengthDisplayRef: displayRef }));

        await pointerDownAt(8);
        await moveTo(5);
        await pointerUpAt(5);
        // 在途期间停在放下处（屏幕先于回执存在）。
        expect(lineX()).toBe(500);

        await act(async () => settle(false));
        await flush();
        expect(lineX()).toBe(800);
    });

    it("取消（pointercancel / 失焦）：回到事实，且不写", async () => {
        const displayRef = display();
        const commitTakeLength = instantWrite(displayRef);
        await render(makeRoll({ commitTakeLength, takeLengthDisplayRef: displayRef }));

        await pointerDownAt(8);
        await moveTo(5);
        await act(async () => {
            firePointer(window, "pointercancel", { clientX: 500 });
        });
        expect(lineX()).toBe(800);
        expect(commitTakeLength).not.toHaveBeenCalled();
    });

    it("按下没动：不提交，也不移动", async () => {
        const displayRef = display();
        const commitTakeLength = instantWrite(displayRef);
        await render(makeRoll({ commitTakeLength, takeLengthDisplayRef: displayRef }));

        await pointerDownAt(8);
        await pointerUpAt(8);
        expect(lineX()).toBe(800);
        expect(commitTakeLength).not.toHaveBeenCalled();
    });
});

describe("MidiTakeLengthHandle：键盘连按不闪", () => {
    it("两次 → 逐格前进，中间没有回到起点", async () => {
        const displayRef = display();
        const commitTakeLength = instantWrite(displayRef);
        const samples: number[] = [];
        await render(makeRoll({ commitTakeLength, takeLengthDisplayRef: displayRef }));
        samples.push(lineX());

        await act(async () => {
            grip().dispatchEvent(
                new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
            );
        });
        samples.push(lineX());
        expect(commitTakeLength).toHaveBeenLastCalledWith(8.25);

        // 回执到达：内容长度 = 8.25。
        await render(
            makeRoll({ commitTakeLength, takeLengthDisplayRef: displayRef, takeLengthSec: 8.25 }),
        );
        samples.push(lineX());

        await act(async () => {
            grip().dispatchEvent(
                new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
            );
        });
        samples.push(lineX());
        expect(commitTakeLength).toHaveBeenLastCalledWith(8.5);

        expect(samples).toEqual([800, 825, 825, 850]);
    });
});
