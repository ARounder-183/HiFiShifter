/**
 * ★ 门禁：卷帘手势表的**键与联合逐一相等**，以及"零改动拖动"的收尾契约。
 *
 * # 为什么要单独测"零改动拖动"
 *
 * 用户最高频的一条路径是**反悔**：拖一枚音符、又拖回原位、松手。这时
 * `buildOpsForNextNotes` 返回空数组 ⇒ 没有提交 ⇒ 没有宿主回读 ⇒ 旧实现的
 * `clearTransient`（只由快照到达触发）永不执行，吸附提示线永久留在画布上。
 *
 * 修法不是"给零 op 补一条分支"，而是把清理从"有没有提交"里**解耦**：业务收尾
 * （可能什么都不提交）与瞬态收口（一定清空）是两件事。这条用例同时断言这两件事。
 */
import { describe, expect, it, vi } from "vitest";

import { testGrid } from "../../../test/midiGrid";

import type { MidiNote } from "../../../features/midiEditor/types";
import type { MidiGestureBase, MidiMarquee } from "./midiGestureState";
import type { MidiGestureContext } from "./midiGestureTable";
import { MIDI_GESTURE_TABLE } from "./midiGestureTable";
import { settleMidiInteraction } from "./midiInteractionScope";
import type { MidiSnapGuide } from "./midiSnapLatch";

function note(startSec: number, pitch: number, endSec = startSec + 0.5): MidiNote {
    return {
        startSec,
        endSec,
        note: pitch,
        velocity: 100,
        channel: 0,
        muted: false,
        releaseVelocity: 0,
    };
}

function gestureBase(base: readonly MidiNote[]): MidiGestureBase {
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
        base,
        laneHeight: 0,
        dragging: true,
        lastPoint: { sec: 0, pitch: 60 },
        lastX: 0,
        lastY: 0,
    };
}

/** 只带被测分支真正读到的字段；其余用断言挡住（读到就是测试写错了）。 */
function contextFor(overrides: Partial<MidiGestureContext>): MidiGestureContext {
    return overrides as MidiGestureContext;
}

describe("MIDI_GESTURE_TABLE 的键", () => {
    /*
     * 硬编码这份清单是刻意的：它必须与 `MidiGestureKind` 联合逐字相同。
     * 静态门禁（`midiEditorChrome.test.ts` 的 G-NO-DEAD-GESTURE）会从
     * `midiGestureState.ts` 的源码里把联合解析出来与本表对比 —— 两处一起改才算改完。
     */
    const KINDS = [
        "empty",
        "draw",
        "move",
        "resize-left",
        "resize-right",
        "stretch",
        "copy-move",
        "erase",
        "menu",
    ];

    it("每一种手势都有条目，一条不多一条不少", () => {
        expect(Object.keys(MIDI_GESTURE_TABLE).sort()).toEqual([...KINDS].sort());
    });

    it("没有 marquee 这个死种类（左键空白处只有绘制一种语义）", () => {
        expect(Object.keys(MIDI_GESTURE_TABLE)).not.toContain("marquee");
    });

    it("每一条都至少有一个 onMove 与一个 onRelease", () => {
        for (const kind of KINDS) {
            const handler = MIDI_GESTURE_TABLE[kind as keyof typeof MIDI_GESTURE_TABLE];
            expect(typeof handler.onMove, kind).toBe("function");
            expect(typeof handler.onRelease, kind).toBe("function");
        }
    });
});

/*
 * ★ 单击的**两种**收尾（I30 的另一半）。
 *
 * 时间轴上点一个片段只选中、播放头不动。MIDI 编辑器里点一枚音符却会把播放头拖走
 * —— 于是播放中选音符会不断让音频跳位，同一件事在两个面板两个结果。
 *
 * 旧实现把两者合在一个 `releaseAsClick` 里，7 种手势共用它，其中 5 种是音符手势。
 */
describe("单击：空白定位，音符不定位", () => {
    function clickCtx() {
        const seekToSource = vi.fn();
        const repaint = vi.fn();
        const draftRef = { current: null as readonly MidiNote[] | null };
        return {
            seekToSource,
            repaint,
            draftRef,
            ctx: contextFor({
                seekToSource,
                repaint,
                draftRef,
                snapshotRef: { current: null },
                selectionAnchorRef: { current: null },
                applySelection: vi.fn(),
            } as unknown as Partial<MidiGestureContext>),
        };
    }

    it("空白单击定位播放头", () => {
        const { ctx, seekToSource } = clickCtx();
        MIDI_GESTURE_TABLE.empty.onRelease(
            { ...gestureBase([note(0, 60)]), kind: "empty", dragging: false },
            ctx,
        );
        expect(seekToSource).toHaveBeenCalledWith(0);
    });

    it("音符单击**不**定位播放头（五种音符手势一致）", () => {
        const kinds = ["move", "resize-left", "resize-right", "copy-move", "erase"] as const;
        for (const kind of kinds) {
            const { ctx, seekToSource } = clickCtx();
            const gesture = {
                ...gestureBase([note(0, 60)]),
                kind,
                dragging: false,
                indices: [0],
                primaryIndex: 0,
                // erase 手势按下那一刻就带着"已擦掉的下标集"（空集 = 没命中任何音符）。
                erased: new Set<number>(),
            };
            MIDI_GESTURE_TABLE[kind].onRelease(gesture as never, ctx);
            expect(seekToSource, kind + " 不该定位播放头").not.toHaveBeenCalled();
        }
    });
});

describe("零改动拖动：不提交，但瞬态一定收干净", () => {
    it("拖回原位不产生 op、不发 IPC，收口后吸附线与草稿都为空", () => {
        const base = [note(0, 60), note(1, 62)];
        // 草稿与 base 逐字段相同 ⇒ buildOpsForNextNotes 返回 []
        const draftRef = { current: [note(0, 60), note(1, 62)] as readonly MidiNote[] | null };
        const snapGuideRef = { current: { startSec: null, endSec: 0 } as MidiSnapGuide | null };
        const marqueeRef = { current: null as MidiMarquee | null };
        const beginCommit = vi.fn(() => null);
        const flushCommit = vi.fn(async () => true);
        const repaint = vi.fn();

        const ctx = contextFor({
            draftRef,
            snapGuideRef,
            repaint,
            beginCommit,
            flushCommit,
        });

        MIDI_GESTURE_TABLE.move.onRelease(
            { ...gestureBase(base), kind: "move", indices: [0, 1], primaryIndex: 0 },
            ctx,
        );

        // 业务层：零 op ⇒ 不立 pending、不发 IPC。
        expect(beginCommit).not.toHaveBeenCalled();
        expect(flushCommit).not.toHaveBeenCalled();
        // 但草稿必须已经被业务收尾清掉（否则画布会停在草稿上）。
        expect(draftRef.current).toBeNull();

        // 收口层：吸附线一定清 —— 这正是 F-03 的修法。
        settleMidiInteraction({
            clearTransients: () => {
                draftRef.current = null;
                marqueeRef.current = null;
                snapGuideRef.current = null;
            },
            setGestureActive: () => undefined,
            hidePointer: () => undefined,
            resetCursor: () => undefined,
            stopAudition: () => undefined,
            auditionDragNote: () => undefined,
            repaint,
        });
        expect(snapGuideRef.current).toBeNull();
        expect(marqueeRef.current).toBeNull();
    });

    it("右键框选松手：命中集合被读取一次，矩形由收口清", () => {
        const base = [note(0, 60)];
        const hits = new Set([0]);
        const marqueeRef = {
            current: {
                anchor: { sec: 0, pitch: 60 },
                current: { sec: 1, pitch: 60 },
                mode: "normal",
                hits,
                effective: hits,
            } as MidiMarquee | null,
        };
        const readMarqueeHits = vi.fn(() => marqueeRef.current?.hits ?? null);
        const commitMarqueeSelection = vi.fn();
        const ctx = contextFor({
            readMarqueeHits,
            commitMarqueeSelection,
            repaint: () => undefined,
            openMenuAt: () => undefined,
        });

        MIDI_GESTURE_TABLE.menu.onRelease(
            { ...gestureBase(base), kind: "menu", marqueeMode: "normal" },
            ctx,
            null,
        );

        expect(readMarqueeHits).toHaveBeenCalledTimes(1);
        expect(commitMarqueeSelection).toHaveBeenCalledWith(expect.anything(), hits);
        // 表不负责清矩形（那是收口的事）—— 所以此刻它还在。
        expect(marqueeRef.current).not.toBeNull();
    });

    it("右键单击（没越过阈值）打开菜单，不碰框选", () => {
        const base = [note(0, 60)];
        const readMarqueeHits = vi.fn(() => new Set<number>());
        const commitMarqueeSelection = vi.fn();
        const openMenuAt = vi.fn();
        const ctx = contextFor({
            readMarqueeHits,
            commitMarqueeSelection,
            openMenuAt,
            repaint: () => undefined,
        });

        MIDI_GESTURE_TABLE.menu.onRelease(
            { ...gestureBase(base), kind: "menu", marqueeMode: "normal", dragging: false },
            ctx,
            null,
        );

        expect(openMenuAt).toHaveBeenCalledTimes(1);
        expect(readMarqueeHits).not.toHaveBeenCalled();
        expect(commitMarqueeSelection).not.toHaveBeenCalled();
    });
});
