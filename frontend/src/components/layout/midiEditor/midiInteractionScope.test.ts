/**
 * ★ 门禁 I13：一次交互结束之后，**七样瞬态一律为空**。
 *
 * 这七样各自活在不同的存储里，旧实现里由不同的代码路径清理（见
 * `midiInteractionScope` 头注）。因此这里的判据不是"某一样被清了"，而是
 * **七样同时被清**，且对 `up` / `cancel` 两条路径**完全一致**。
 *
 * 纯函数测试（node，无 DOM）：结算单是七个回调，探针就是七个数组。
 */
import { describe, expect, it } from "vitest";

import type { MidiNote } from "../../../features/midiEditor/types";
import type { MidiMarquee } from "./midiGestureState";
import { clearMidiTransients, settleMidiInteraction } from "./midiInteractionScope";
import type { MidiSnapGuide } from "./midiSnapLatch";

const NOTE: MidiNote = {
    startSec: 0,
    endSec: 0.5,
    note: 60,
    velocity: 100,
    channel: 0,
    muted: false,
    releaseVelocity: 0,
};

const MARQUEE: MidiMarquee = {
    anchor: { sec: 0, pitch: 60 },
    current: { sec: 1, pitch: 64 },
    mode: "normal",
    hits: new Set([0]),
    effective: new Set([0]),
};

const GUIDE: MidiSnapGuide = { startSec: 0, endSec: 0.5 };

/** 三个瞬态 ref 的可变替身（`React.RefObject` 的运行时形状只有 `.current`）。 */
function slots() {
    return {
        draftRef: { current: [NOTE] as readonly MidiNote[] | null },
        marqueeRef: { current: MARQUEE as MidiMarquee | null },
        snapGuideRef: { current: GUIDE as MidiSnapGuide | null },
    };
}

/**
 * 一张结算单 + 一份"屏幕状态"记录。
 *
 * 【为什么把状态记成字符串】七样里有两样（读数、光标）不是 ref，而是"节点上现在
 * 是什么"。用一条日志记录它们，断言就与实现无关：只要顺序对，日志就对。
 */
function settlement(log: string[]) {
    const refs = slots();
    let gestureActive = true;
    let pointerVisible = true;
    let cursor: string = "grabbing";
    let auditioning = true;
    let dragNote: MidiNote | null = NOTE;
    return {
        refs,
        state: () => ({
            draft: refs.draftRef.current,
            marquee: refs.marqueeRef.current,
            snapGuide: refs.snapGuideRef.current,
            gestureActive,
            pointerVisible,
            cursor,
            auditioning,
            dragNote,
        }),
        settlement: {
            clearTransients: () => {
                log.push("transients");
                clearMidiTransients(refs);
            },
            setGestureActive: (active: boolean) => {
                log.push("gestureActive:" + String(active));
                gestureActive = active;
            },
            hidePointer: () => {
                log.push("hidePointer");
                pointerVisible = false;
            },
            resetCursor: () => {
                log.push("resetCursor");
                cursor = "crosshair";
            },
            stopAudition: () => {
                log.push("stopAudition");
                auditioning = false;
            },
            auditionDragNote: (note: MidiNote | null) => {
                log.push("auditionDragNote:" + String(note == null));
                dragNote = note;
            },
            repaint: () => {
                log.push("repaint");
            },
        },
    };
}

describe("clearMidiTransients", () => {
    it("清掉草稿 / 框选（含命中预览）/ 吸附线三样", () => {
        const refs = slots();
        clearMidiTransients(refs);
        expect(refs.draftRef.current).toBeNull();
        expect(refs.marqueeRef.current).toBeNull();
        expect(refs.snapGuideRef.current).toBeNull();
    });
});

describe("settleMidiInteraction —— 七个瞬态", () => {
    it("一次调用之后七样全空", () => {
        const probe = settlement([]);
        settleMidiInteraction(probe.settlement);
        const state = probe.state();
        expect(state.draft).toBeNull();
        expect(state.marquee).toBeNull();
        expect(state.snapGuide).toBeNull();
        expect(state.gestureActive).toBe(false);
        expect(state.pointerVisible).toBe(false);
        expect(state.cursor).toBe("crosshair");
        expect(state.auditioning).toBe(false);
        expect(state.dragNote).toBeNull();
    });

    it("顺序承重：先交还持有者、再藏节点（否则 hidePointer 之后还有读数被点亮）", () => {
        const log: string[] = [];
        const probe = settlement(log);
        settleMidiInteraction(probe.settlement);
        expect(log).toEqual([
            "transients",
            "gestureActive:false",
            "hidePointer",
            "resetCursor",
            "stopAudition",
            "auditionDragNote:true",
            "repaint",
        ]);
    });

    it("幂等：连做两次，第二次仍然不抛、状态不变", () => {
        const log: string[] = [];
        const probe = settlement(log);
        settleMidiInteraction(probe.settlement);
        expect(() => settleMidiInteraction(probe.settlement)).not.toThrow();
        const state = probe.state();
        expect(state.draft).toBeNull();
        expect(state.marquee).toBeNull();
        expect(state.snapGuide).toBeNull();
    });
});
