// @vitest-environment jsdom
/**
 * 标尺上那条 **3px 取用窗口带**的契约。
 *
 * # 它在替谁说话
 *
 * 「这一圈会播到 take 的哪一段」。三件事实必须在像素上一致：
 *
 * | 情形 | take 上的区间 |
 * |---|---|
 * | 正放 | `[ss, ss + L·rate]` |
 * | 倒放 | `[se − L·rate, se]`（工程末端对应 take 的**左**边） |
 * | Loop | `[ss, ss + period]`（一圈，不是整条 clip 的宽度） |
 *
 * # 它为什么必须注册在视口总线上
 *
 * 带在**内容坐标**里。若只靠 React 重渲染，滚动时它会像旧网格那样每 256px 跳
 * 一次，与边界线脱开。这里用「总线派发一帧 → 带移动」钉住这条接线。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import {
    resolveMidiDraftWindow,
    resolveMidiItemWindow,
    type MidiItemWindow,
} from "../../../features/midiEditor/itemWindow";
import { MIDI_ITEM_END_HIT_PX } from "./MidiItemEndBand";
import { MIDI_PLAYED_WINDOW_BAND_PX, MidiPlayedWindowBand } from "./MidiPlayedWindowBand";
import type { MidiViewportBus } from "./midiViewportBus";
import type { MidiViewport } from "./midiViewport";

const BASE_VIEW = {
    pxPerSec: 100,
    scrollLeftPx: 0,
    scrollTopPx: 0,
    contentWidthPx: 4000,
    paddedContentWidthPx: 4800,
    rowHeightPx: 12,
    viewportWidthPx: 800,
    viewportHeightPx: 400,
};

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

/** 造一条只记录图层注册的假总线（测试不关心帧提交器本身）。 */
function fakeBus() {
    const layers: Array<{ name: string; paint: () => void }> = [];
    const bus = {
        register: vi.fn((layer: { name: string; paint: () => void }) => {
            layers.push(layer);
            return () => {
                const i = layers.indexOf(layer);
                if (i >= 0) layers.splice(i, 1);
            };
        }),
    } as unknown as MidiViewportBus;
    return { bus, layers };
}

function mount(window: MidiItemWindow, overrides: Record<string, unknown> = {}) {
    const view = { ...BASE_VIEW };
    const { bus, layers } = fakeBus();
    const paintListeners = new Set<() => void>();
    const props = {
        readViewport: () => view as unknown as MidiViewport,
        readItemWindow: () => window,
        viewportBus: bus,
        subscribePaint: (listener: () => void) => {
            paintListeners.add(listener);
            return () => paintListeners.delete(listener);
        },
        color: "#8ab4f8",
        ...overrides,
    };
    act(() => {
        root.render(<MidiPlayedWindowBand {...props} />);
    });
    const element = host.querySelector<HTMLElement>("[data-hs-midi-played-window]");
    if (!element) throw new Error("band not rendered");
    const notifyContent = () => act(() => [...paintListeners].forEach((fn) => fn()));
    const commitViewport = () => act(() => layers.forEach((layer) => layer.paint()));
    return { element, view, layers, notifyContent, commitViewport };
}

test("正放：从窗口起点铺到 起点 + 长度×速率", () => {
    const { element } = mount(resolveMidiDraftWindow(2.5));
    expect(element.style.left).toBe("0px");
    expect(element.style.width).toBe("250px");
});

test("★ 倒放：带落在 take 的左侧（工程末端 = take 左边）", () => {
    const reversed = resolveMidiItemWindow({
        startSec: 0,
        lengthSec: 2.5,
        sourceStartSec: 3.5,
        sourceEndSec: 6,
        playbackRate: 1,
        reversed: true,
        loopEnabled: false,
        loopPeriodSec: null,
    });
    const { element } = mount(reversed);
    // [6 − 2.5, 6] = [3.5, 6] ⇒ 350px 起、250px 宽。
    expect(element.style.left).toBe("350px");
    expect(element.style.width).toBe("250px");
});

test("速率 2×：带长 = 长度×速率（take 上真的取了这么长）", () => {
    const fast = resolveMidiItemWindow({
        startSec: 0,
        lengthSec: 2.5,
        sourceStartSec: 0,
        sourceEndSec: 5,
        playbackRate: 2,
        reversed: false,
        loopEnabled: false,
        loopPeriodSec: null,
    });
    const { element } = mount(fast);
    expect(element.style.width).toBe("500px");
});

test("★ Loop：带 = 一圈周期，不是整条 clip 的宽度", () => {
    const looped = resolveMidiItemWindow({
        startSec: 0,
        lengthSec: 10,
        sourceStartSec: 0,
        sourceEndSec: 2,
        playbackRate: 1,
        reversed: false,
        loopEnabled: true,
        loopPeriodSec: 2,
    });
    const { element } = mount(looped);
    // 10s 的 clip 只播 2s 的 take —— 带必须是 200px，不能是 1000px。
    expect(element.style.width).toBe("200px");
});

test("★ 滚动一帧：带跟着内容坐标走（注册在视口总线上）", () => {
    const { element, view, layers, commitViewport } = mount(resolveMidiDraftWindow(2.5));
    expect(layers.map((l) => l.name)).toEqual(["midi-played-window-band"]);
    view.scrollLeftPx = 100;
    commitViewport();
    // 0s 在 100px 处，2.5s 在 250px 处 ⇒ 左缘裁到 0，宽 150px。
    expect(element.style.left).toBe("0px");
    expect(element.style.width).toBe("150px");
});

test("内容重绘（改长度/草稿）也重放一次", () => {
    const { element, view, notifyContent } = mount(resolveMidiDraftWindow(2.5));
    view.pxPerSec = 200;
    notifyContent();
    expect(element.style.width).toBe("500px");
});

test("整条带在视口外时只藏自己不写坐标（不闪旧位置）", () => {
    const { element, view, commitViewport } = mount(resolveMidiDraftWindow(2.5));
    view.scrollLeftPx = 1000;
    commitViewport();
    expect(element.style.display).toBe("none");
    // 不许把上一次的 left 留在元素上：下一帧会先闪一下再消失。
    expect(element.style.left).toBe("0px");
});

test("它是纯装饰：aria-hidden、无 role、不接收指针、不抢焦点", () => {
    const { element } = mount(resolveMidiDraftWindow(2.5));
    expect(element.getAttribute("aria-hidden")).toBe("true");
    expect(element.getAttribute("role")).toBeNull();
    expect(element.getAttribute("tabindex")).toBeNull();
    expect(element.className).toContain("pointer-events-none");
    // 3px：比末端命中带（6px）窄，用户不会以为整条都能拖。
    expect(MIDI_PLAYED_WINDOW_BAND_PX).toBe(3);
    expect(MIDI_PLAYED_WINDOW_BAND_PX).toBeLessThan(MIDI_ITEM_END_HIT_PX);
    expect(element.style.height).toBe("3px");
    expect(element.style.bottom).toBe(String(MIDI_ITEM_END_HIT_PX) + "px");
});

test("没有总线时也不炸（面板可以不带视口）", () => {
    const { element } = mount(resolveMidiDraftWindow(2.5), { viewportBus: null });
    expect(element.style.width).toBe("250px");
});
