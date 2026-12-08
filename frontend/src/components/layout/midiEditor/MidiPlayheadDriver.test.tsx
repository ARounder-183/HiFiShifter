// @vitest-environment jsdom
/**
 * G-PLAYHEAD-EXISTS / G-LAP-BADGE：播放头**在不在**只有一个判据（I301 / I313）。
 *
 * # 为什么这一组必须存在
 *
 * 旧实现的四个可见元素（标尺线 / 标尺箭头 / 控制器行线 / 画布叠加层）各写各的
 * 判据，而喂给它们的源域秒是**全域**换算的结果：播放头在片段之外时，非 Loop 片段
 * 会把它画成内容末尾之外的某个位置，Loop 片段会把它折回窗口内的某个位置 ——
 * 用户看到的就是"时间轴上根本没播这条 take，卷帘里的光标却在循环动"。
 *
 * 现在驱动只认 `readPlayheadPlacement`：`null` ⇒ 三个 DOM 元素与徽标全部
 * `display:none`，画布叠加层收到 `null`。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { Provider } from "react-redux";
import { configureStore } from "@reduxjs/toolkit";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import sessionReducer from "../../../features/session/sessionSlice";
import keybindingsReducer from "../../../features/keybindings/keybindingsSlice";
import { MidiPlayheadDriver } from "./MidiPlayheadDriver";
import type { SourceAtProject } from "../../../features/timeline/clipConsumption";
import type { MidiPlayheadCanvasHandle } from "./MidiPlayheadOverlay";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const store = configureStore({
    reducer: { session: sessionReducer, keybindings: keybindingsReducer },
});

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

const VIEW = {
    pxPerSec: 100,
    scrollLeftPx: 0,
    viewportWidthPx: 800,
    viewportHeightPx: 400,
    scrollTopPx: 0,
    rowHeightPx: 12,
    topPitch: 127,
    documentWidthPx: 800,
    contentWidthPx: 800,
    contentHeightPx: 1536,
} as unknown as Parameters<typeof MidiPlayheadDriver>[0]["readViewport"] extends () => infer R
    ? R
    : never;

interface Handles {
    readonly rulerLine: HTMLDivElement;
    readonly rulerHead: HTMLDivElement;
    readonly laneLine: HTMLDivElement;
    readonly badge: HTMLSpanElement;
    readonly overlayCalls: Array<number | null>;
}

async function mount(placement: SourceAtProject | null): Promise<Handles> {
    const rulerLine = document.createElement("div");
    const rulerHead = document.createElement("div");
    const laneLine = document.createElement("div");
    const badge = document.createElement("span");
    document.body.append(rulerLine, rulerHead, laneLine, badge);
    const overlayCalls: Array<number | null> = [];
    const overlayRef = {
        current: {
            draw: (sourceSec: number | null) => overlayCalls.push(sourceSec),
        } as unknown as MidiPlayheadCanvasHandle,
    };
    await act(async () => {
        root.render(
            <Provider store={store}>
                <MidiPlayheadDriver
                    visualPlayheadSecRef={{ current: 0 }}
                    readPlayheadPlacement={() => placement}
                    readViewport={() => VIEW}
                    subscribeViewport={() => () => undefined}
                    autoScrollTo={() => undefined}
                    overlayRef={overlayRef}
                    rulerLineRef={{ current: rulerLine }}
                    rulerHeadRef={{ current: rulerHead }}
                    laneLineRef={{ current: laneLine }}
                    lapBadgeRef={{ current: badge }}
                    consumption={null}
                />
            </Provider>,
        );
    });
    return { rulerLine, rulerHead, laneLine, badge, overlayCalls };
}

describe("MidiPlayheadDriver", () => {
    it("窗口之外：三个元素与徽标全部 display:none，叠加层收到 null", async () => {
        const handles = await mount(null);
        for (const [name, element] of [
            ["标尺线", handles.rulerLine],
            ["标尺箭头", handles.rulerHead],
            ["控制器行线", handles.laneLine],
            ["圈号徽标", handles.badge],
        ] as const) {
            expect(element.style.display, name + " 在窗口之外仍然可见").toBe("none");
        }
        expect(handles.overlayCalls.at(-1)).toBeNull();
    });

    it("窗口之内：三个元素可见且落在同一个左缘", async () => {
        const handles = await mount({ sourceSec: 2, lap: 0, inClip: true });
        for (const [name, element] of [
            ["标尺线", handles.rulerLine],
            ["标尺箭头", handles.rulerHead],
            ["控制器行线", handles.laneLine],
        ] as const) {
            expect(element.style.display, name + " 在窗口之内不可见").toBe("");
        }
        // 同一帧、同一个落点：三条线的左缘必须逐字相等。
        expect(handles.rulerLine.style.left).toBe(handles.laneLine.style.left);
        expect(handles.rulerHead.style.left).toBe(handles.rulerLine.style.left);
        expect(handles.overlayCalls.at(-1)).toBe(2);
        // 非 Loop 片段没有圈号徽标（\`1/1\` 不是信息，是噪音）。
        expect(handles.badge.style.display).toBe("none");
    });

    it("Loop 片段：徽标写着第 n / N 圈", async () => {
        const rulerLine = document.createElement("div");
        const badge = document.createElement("span");
        document.body.append(rulerLine, badge);
        const overlayRef = {
            current: { draw: () => undefined } as unknown as MidiPlayheadCanvasHandle,
        };
        await act(async () => {
            root.render(
                <Provider store={store}>
                    <MidiPlayheadDriver
                        visualPlayheadSecRef={{ current: 0 }}
                        readPlayheadPlacement={() => ({ sourceSec: 2, lap: 2, inClip: true })}
                        readViewport={() => VIEW}
                        subscribeViewport={() => () => undefined}
                        autoScrollTo={() => undefined}
                        overlayRef={overlayRef}
                        rulerLineRef={{ current: rulerLine }}
                        rulerHeadRef={{ current: null }}
                        laneLineRef={{ current: null }}
                        lapBadgeRef={{ current: badge }}
                        consumption={{ laps: 4 } as never}
                    />
                </Provider>,
            );
        });
        expect(badge.style.display).toBe("");
        // 0 基 lap 2 ⇒ 第 3 圈，共 4 圈。
        expect(badge.textContent).toBe("3/4");
    });
});
