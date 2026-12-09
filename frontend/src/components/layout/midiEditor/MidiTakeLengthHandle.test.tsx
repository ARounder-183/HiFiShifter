// @vitest-environment jsdom
/**
 * 内容长度手柄：**唯一的第二个写入口**。
 *
 * 这里只钉四件用户能感知的事：
 * 1. 它是一个可聚焦的 slider，读屏能读出当前值；
 * 2. 键盘左右按网格步进、Home 收口到内容末端；
 * 3. **没有** End 键（它指向的"画布末端"是一个用户没定义过的派生数）；
 * 4. 只读 take 上它不写任何东西。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { I18nProvider } from "../../../i18n/I18nProvider";
import { enUS } from "../../../i18n/en-US";
import { MidiTakeLengthHandle } from "./MidiTakeLengthHandle";
import type { MidiRollModel } from "./midiModelFacades";
import { MIDI_TAKE_LENGTH } from "../../../features/midiEditor/takeLength";
import {
    beginTakeLengthPending,
    EMPTY_TAKE_LENGTH_DISPLAY,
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

function makeRoll(overrides: Partial<Record<string, unknown>> = {}) {
    // 写成功：显示层因此停在"待回执"，不触发 abandon。
    /*
     * 写路径负责立起"待回执"层（见 `commitTakeLength`），因此这里的桩也必须这么
     * 做 —— 否则"松手不闪回"的断言测的就不是真实契约。
     */
    const takeLengthDisplayRef = { current: EMPTY_TAKE_LENGTH_DISPLAY };
    const commitTakeLength = vi.fn(async (value: number) => {
        takeLengthDisplayRef.current = beginTakeLengthPending(value);
        return true;
    });
    const kernel = {
        read: () => ({ pxPerSec: 100, scrollLeftPx: 0, viewportWidthPx: 800 }),
        subscribe: () => () => undefined,
    };
    const base = {
        t: (key: keyof typeof enUS) => enUS[key],
        tVars: (key: keyof typeof enUS, vars: Record<string, string | number>) =>
            String(enUS[key]).replace(/\{(\w+)\}/g, (_m, name: string) => String(vars[name] ?? "")),
        viewportApi: { kernel, scrollerRef: { current: null } },
        takeLengthSec: 8,
        commitTakeLength,
        takeLengthDisplayRef,
        runMenuCommand: () => undefined,
        readPlayheadSourceSec: () => 5,
        selectedNotes: [],
        notes: NOTES,
        grid: "1/16",
        stepSecFor: () => 0.25,
        readoutDuration: (sec: number) => sec.toFixed(2) + "s",
        isFineAdjustEvent: () => false,
        itemTarget: { writable: true },
    };
    return { roll: { ...base, ...overrides } as unknown as MidiRollModel, commitTakeLength };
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

async function mount(roll: MidiRollModel): Promise<void> {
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

describe("MidiTakeLengthHandle", () => {
    it("是可聚焦的 slider，并报出当前值", async () => {
        const { roll } = makeRoll();
        await mount(roll);
        const element = grip();
        expect(element.getAttribute("role")).toBe("slider");
        expect(element.getAttribute("aria-valuemin")).toBe(String(MIDI_TAKE_LENGTH.min));
        expect(element.getAttribute("aria-valuemax")).toBe(String(MIDI_TAKE_LENGTH.max));
        expect(element.getAttribute("aria-valuenow")).toBe("8");
        expect(element.getAttribute("aria-valuetext")).toBe("8.00s");
        expect(element.getAttribute("tabindex")).toBe("0");
    });

    it("ArrowRight 按网格步进提交一次", async () => {
        const { roll, commitTakeLength } = makeRoll();
        await mount(roll);
        await act(async () => {
            grip().dispatchEvent(
                new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
            );
        });
        expect(commitTakeLength).toHaveBeenCalledWith(8.25);
    });

    it("Home 收口到内容末端", async () => {
        const { roll, commitTakeLength } = makeRoll();
        await mount(roll);
        await act(async () => {
            grip().dispatchEvent(new KeyboardEvent("keydown", { key: "Home", bubbles: true }));
        });
        expect(commitTakeLength).toHaveBeenCalledWith(3);
    });

    it("没有 End 键：那条键指向的是画布末端，不是用户定义过的长度", async () => {
        const { roll, commitTakeLength } = makeRoll();
        await mount(roll);
        await act(async () => {
            grip().dispatchEvent(new KeyboardEvent("keydown", { key: "End", bubbles: true }));
        });
        expect(commitTakeLength).not.toHaveBeenCalled();
    });

    it("只读：不可聚焦、键盘不写入", async () => {
        const { roll, commitTakeLength } = makeRoll({ itemTarget: { writable: false } });
        await mount(roll);
        const element = grip();
        expect(element.getAttribute("tabindex")).toBe("-1");
        expect(element.getAttribute("aria-disabled")).toBe("true");
        await act(async () => {
            element.dispatchEvent(
                new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }),
            );
        });
        expect(commitTakeLength).not.toHaveBeenCalled();
    });
});
