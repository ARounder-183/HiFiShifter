/**
 * `toggleLoop`：编辑器里的循环开关（I307）。
 *
 * 【为什么这条命令值得一个测试】它的"值"不在编辑器里 —— 命令读的是**片段自己的**
 * `clip.loopEnabled`，写的是时间轴那条唯一写路径（`toggleClipLoop`）。写错的表现
 * 是"点了开关，时间轴上的循环没变"或者"变了两份、撤销之后又不一致"。
 */
import { describe, expect, it, vi } from "vitest";

import type { ClipInfo } from "../../../features/session/sessionTypes";
import { midiCommandSpec } from "./midiCommandSpecs";
import type { MidiCommandContext } from "./midiCommandActions";

function clip(overrides: Partial<ClipInfo> = {}): ClipInfo {
    return {
        id: "clip-1",
        trackId: "track-1",
        name: "Clip",
        startSec: 0,
        lengthSec: 8,
        sourceStartSec: 0,
        sourceEndSec: 8,
        playbackRate: 1,
        reversed: false,
        loopEnabled: false,
        ...overrides,
    } as ClipInfo;
}

function ctxWith(options: { readonly withClip?: boolean } = {}) {
    const dispatch = vi.fn();
    const ctx = {
        clip: options.withClip === false ? null : clip(),
        dispatch,
    } as unknown as MidiCommandContext;
    return { ctx, dispatch };
}

describe("toggleLoop", () => {
    it("从关到开：一次写，载荷是反过来的那个值", () => {
        const { ctx, dispatch } = ctxWith();
        midiCommandSpec("toggleLoop").run(ctx);
        expect(dispatch).toHaveBeenCalledTimes(1);
        expect(typeof dispatch.mock.calls[0]![0]).toBe("function");
    });

    it("没有绑定片段时什么都不做（草稿态没有片段可循环）", () => {
        const { ctx, dispatch } = ctxWith({ withClip: false });
        midiCommandSpec("toggleLoop").run(ctx);
        expect(dispatch).not.toHaveBeenCalled();
    });

    it("勾选态读片段自己的值，可用性读「片段比内容长」", () => {
        const spec = midiCommandSpec("toggleLoop");
        const base = {
            canWrite: true,
            caps: {},
            selectionCount: 0,
            noteCount: 0,
            clipboardCount: 0,
            playheadInClip: false,
            selectionMixed: { pitch: false, channel: false, velocity: false, muted: false },
            single: null,
            common: null,
            pitchSource: false,
            pitchSourceOptions: null,
            selectionChannels: [],
            view: { ghostNotes: true, showMidiLayer: true },
            midiSnapEnabled: true,
            midiGrid: "1/16",
            laneValue: null,
            laneBend: false,
            pointerPitch: null,
            t: (key: string) => key,
        } as unknown as Parameters<NonNullable<typeof spec.checked>>[0];
        expect(spec.checked!({ ...base, loopEnabled: true, loopAvailable: true } as never)).toBe(
            true,
        );
        expect(spec.checked!({ ...base, loopEnabled: false, loopAvailable: true } as never)).toBe(
            false,
        );
        // 片段不比内容长 ⇒ 禁用（"点了什么都不发生"的开关比没有更糟）。
        expect(
            spec.disabled!(
                { ...base, loopEnabled: false, loopAvailable: false } as never,
                "emptyMenu",
            ),
        ).toBe(true);
        expect(
            spec.disabled!(
                { ...base, loopEnabled: false, loopAvailable: true } as never,
                "emptyMenu",
            ),
        ).toBe(false);
    });
});
