// @vitest-environment jsdom
/**
 * 回归：宿主帧必须**消费**波形重绘标脏（live 覆盖的帧内变化不改变投影）。
 *
 * 现象：在参数编辑器里拖拽编辑 volume / dyn 时，曲线层逐帧更新而波形不动，
 * 松手（快照落地 → React 重渲染）才更新。根因是 `requestWaveformRepaint()`
 * 标脏后走 `host.invalidate()` 的帧回调；`applyScrollLayers` 里的
 * `pianoRollViewportBus.emit` 会因「投影没变」被帧提交器去重，而标脏没有任何
 * 人消费 —— 波形图层收不到 paint。
 *
 * 本用例驱动真实 hook 的 `applyScrollLayers`：消费 → 投影不变也要强制提交一次
 * （`invalidate`）；未消费时保持原去重语义（同一投影 emit 不重绘）。
 */
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { createTimelineAxis } from "../../renderKernel/timelineAxis.js";
import { pianoRollViewportBus } from "../pianoRollViewportBus";
import { usePianoRollScrollKernel } from "./usePianoRollScrollKernel";

type HookInputs = Parameters<typeof usePianoRollScrollKernel>[0];

function makeInputs(consume: () => boolean): HookInputs {
    return {
        s: { paramEditorSyncTimeline: false },
        hostRef: { current: null },
        scrollerRef: { current: null },
        scrollLeftRef: { current: 0 },
        lastScrollLeftRef: { current: null },
        lastMirroredScrollLeftRef: { current: 0 },
        lastMirroredScrollTopRef: { current: 0 },
        pxPerSecRef: { current: 100 },
        viewSizeRef: { current: { w: 500, h: 300 } },
        paramEditorSyncTimelineRef: { current: false },
        timelineOffsetRef: { current: 0 },
        timelineSyncApplyingRef: { current: false },
        scrollStateRafRef: { current: null },
        setScrollLeft: () => {},
        visualPlayheadSecRef: { current: 0 },
        rulerPlayheadLineRef: { current: null },
        rulerPlayheadHeadRef: { current: null },
        captureBandsRef: { current: null },
        rulerContentRef: { current: null },
        gridLayerRef: { current: null },
        drawRef: { current: () => {} },
        consumeWaveformRepaintRef: { current: consume },
        kernelDataRef: { current: {} as never },
        editParamRef: { current: "volume" },
        pitchViewRef: { current: { center: 60, span: 12 } },
        paramViewsRef: { current: {} },
        hScrollbarThumbRef: { current: null },
        vScrollbarThumbRef: { current: null },
        hScrollbarTrackRef: { current: null },
        vScrollbarTrackRef: { current: null },
        glCanvasRef: { current: null },
        glAxisCanvasRef: { current: null },
        glOverlayCanvasRef: { current: null },
        getCurrentViewportForScrollbar: () => ({ center: 60, span: 12 }),
        getParamValueBoundsForScrollbar: () => ({ min: 0, max: 127 }),
    };
}

let captured: ReturnType<typeof usePianoRollScrollKernel> | null = null;

function Harness({ inputs }: { inputs: HookInputs }) {
    captured = usePianoRollScrollKernel(inputs);
    return null;
}

describe("usePianoRollScrollKernel · 波形重绘标脏的宿主帧消费", () => {
    let container: HTMLDivElement;
    let root: ReturnType<typeof createRoot>;
    let layerPaint: ReturnType<typeof vi.fn<() => void>>;
    let unregister: () => void;

    beforeEach(async () => {
        container = document.createElement("div");
        document.body.appendChild(container);
        root = createRoot(container);
        layerPaint = vi.fn<() => void>();
        unregister = pianoRollViewportBus.register(
            { name: "test-waveform", paint: () => layerPaint() },
            30,
        );
        pianoRollViewportBus.commit(
            createTimelineAxis({ pxPerSec: 100, scrollLeftPx: 0, viewportWidthPx: 500 }),
        );
        layerPaint.mockClear();
    });

    afterEach(async () => {
        await act(async () => root.unmount());
        unregister();
        container.remove();
        captured = null;
    });

    it("消费标脏后，投影不变也要强制重绘一次（emit 被去重）", async () => {
        const consume = vi.fn(() => true);
        await act(async () => {
            root.render(<Harness inputs={makeInputs(consume)} />);
        });
        if (captured === null) throw new Error("hook did not run");

        await act(async () => {
            captured!.applyScrollLayers(0);
        });
        expect(consume).toHaveBeenCalledTimes(1);
        // 投影没变（emit 被去重）但消费了标脏 ⇒ 必须强制提交，波形图层才收得到 paint。
        expect(layerPaint).toHaveBeenCalledTimes(1);
    });

    it("没有标脏时仍保持投影去重（同一投影 emit 不重绘）", async () => {
        const consume = vi.fn(() => false);
        await act(async () => {
            root.render(<Harness inputs={makeInputs(consume)} />);
        });
        if (captured === null) throw new Error("hook did not run");

        await act(async () => {
            captured!.applyScrollLayers(0);
        });
        expect(consume).toHaveBeenCalledTimes(1);
        expect(layerPaint).not.toHaveBeenCalled();
    });
});
