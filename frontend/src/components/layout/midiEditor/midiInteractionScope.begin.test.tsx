// @vitest-environment jsdom
/**
 * ★ 门禁：按下的一刻，读数气泡**移交**，不消失。
 *
 * 用户报障：在 MIDI 编辑器里按住鼠标（拖音符 / 拖力度柱 / 拖控制器点）的那一刻，
 * 「弹出展示参数」的气泡消失，拖起来才回来。原因是收口在按下时把悬停读数藏掉了，
 * 而手势读数要到第一次移动才产生。
 *
 * 收口是**唯一**入口（I13），所以这里断言的就是它的顺序与分支：
 *
 * 1. 有读数的手势：`setGestureActive(true)`（原地移交），**不** hidePointer；
 * 2. 没有读数的手势（擦除 / 右键 / 空白）：移交之后立刻 hidePointer；
 * 3. 无论哪一支，悬停下标都要清（`clearHover`）。
 *
 * 判据只看日志顺序：这三件事谁先谁后就是语义本身。
 */
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { testGrid } from "../../../test/midiGrid";

import type { MidiNote } from "../../../features/midiEditor/types";
import {
    makeGesture,
    makeLaneGesture,
    type MidiGestureBase,
    type MidiAnyGesture,
} from "./midiGestureState";
import { useMidiInteractionScope, type MidiInteractionScope } from "./midiInteractionScope";
import type { MidiReadoutApi } from "./useMidiReadout";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;
let scope: MidiInteractionScope | null = null;
let log: string[] = [];

/** 读数层的替身：只记**谁被调用**（内容与定位不在这条契约里）。 */
function fakeReadout(): MidiReadoutApi {
    const noop = () => undefined;
    return {
        enabled: true,
        pointerRef: { current: null },
        axisRef: { current: null },
        showPointer: () => log.push("showPointer"),
        hidePointer: () => log.push("hidePointer"),
        showHover: () => log.push("showHover"),
        hideHover: () => log.push("hideHover"),
        showAxis: noop,
        hideAxis: noop,
        setGestureActive: (active) => log.push("setGestureActive:" + String(active)),
    };
}

function Harness() {
    scope = useMidiInteractionScope({
        draftRef: { current: null },
        marqueeRef: { current: null },
        snapGuideRef: { current: null },
        canWrite: true,
        readout: fakeReadout(),
        clearHover: () => log.push("clearHover"),
        stopAudition: () => undefined,
        auditionDragNote: () => undefined,
        repaint: () => undefined,
    });
    return null;
}

const NOTE: MidiNote = {
    startSec: 0,
    endSec: 0.5,
    note: 60,
    velocity: 100,
    channel: 0,
    muted: false,
    releaseVelocity: 0,
};

function gestureBase(): MidiGestureBase {
    return {
        pointerId: 1,
        captureTarget: null,
        startX: 0,
        startY: 0,
        downMods: {
            altKeyDown: false,
            multiSelectToggleRaw: false,
            rangeSelectRaw: false,
            multiSelectToggleActive: false,
            rangeSelectActive: false,
            shouldPrimeSelection: false,
        },
        anchorPoint: { sec: 0, pitch: 60 },
        originSelection: new Set(),
        startLatch: { grid: testGrid(0.25), enabled: true, noSnap: false },
        base: [NOTE],
        laneHeight: 100,
        dragging: false,
        lastPoint: { sec: 0, pitch: 60 },
        lastX: 0,
        lastY: 0,
    };
}

beforeEach(() => {
    host = document.createElement("div");
    document.body.append(host);
    root = createRoot(host);
    scope = null;
    log = [];
});

afterEach(async () => {
    await act(async () => root.unmount());
    document.body.innerHTML = "";
});

async function mount(): Promise<MidiInteractionScope> {
    await act(async () => {
        root.render(<Harness />);
    });
    if (!scope) throw new Error("harness did not mount");
    return scope;
}

/** 一次按下（同步记录读数层收到的每一条请求）。 */
function press(api: MidiInteractionScope, gesture: MidiAnyGesture): void {
    log = [];
    act(() => {
        api.begin(gesture);
    });
}

describe("按下时的读数移交", () => {
    it("有读数的手势：只移交，不藏气泡", async () => {
        const api = await mount();
        press(api, makeGesture(gestureBase(), "move", { indices: [0], primaryIndex: 0 }));
        // 移交在前、清悬停在后；中间没有 hidePointer（那一步就是用户看到的"闪一下"）。
        expect(log).toEqual(["setGestureActive:true", "clearHover"]);
    });

    it("没有读数的手势：移交之后立刻藏掉（擦除 / 右键 / 空白）", async () => {
        const api = await mount();
        press(api, makeGesture(gestureBase(), "erase", { erased: new Set([0]) }));
        expect(log).toEqual(["setGestureActive:true", "hidePointer", "clearHover"]);

        press(api, makeGesture(gestureBase(), "menu", { marqueeMode: "normal" }));
        expect(log).toEqual(["setGestureActive:true", "hidePointer", "clearHover"]);

        press(api, makeGesture(gestureBase(), "empty", {}));
        expect(log).toEqual(["setGestureActive:true", "hidePointer", "clearHover"]);
    });

    it("控制器行同一条：拖点保留悬停读数，擦点不保留", async () => {
        const api = await mount();
        const lane = {
            laneId: "lane-1",
            source: { kind: "control_change", controller: 11 } as const,
            channel: 0,
            baseEvents: [],
        };
        press(api, makeLaneGesture(gestureBase(), "expression-point", { ...lane, pointIndex: 0 }));
        expect(log).toEqual(["setGestureActive:true", "clearHover"]);

        press(
            api,
            makeLaneGesture(gestureBase(), "expression-erase", { ...lane, erased: new Set() }),
        );
        expect(log).toEqual(["setGestureActive:true", "hidePointer", "clearHover"]);
    });
});
