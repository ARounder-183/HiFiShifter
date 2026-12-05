/**
 * 片段边界的**唯一真值**（不变量 I14）。
 *
 * 这组用例钉的是"边界从哪来"，不是"边界画在哪"：只要 `lengthSec` 来自 `clip`，
 * 时间轴矩形、播放区间、越界判定与宿主 item 右缘就自动是同一个数。反过来说，
 * 旧实现之所以"拖了没反应"，正是因为这里的答案是 `take.length_sec`。
 */
import { describe, expect, it } from "vitest";

import { MIDI_ITEM_LENGTH } from "../../../features/midiEditor/settings";
import {
    MIDI_DRAFT_ITEM_BARS,
    midiBarSec,
    midiDraftLengthSec,
    resolveItemEndResizeBlock,
    resolveMidiItemTarget,
} from "./midiItemTarget";

const CLIP = { id: "clip-1", trackId: "track-1", startSec: 12, lengthSec: 8 };

function resolve(overrides: Partial<Parameters<typeof resolveMidiItemTarget>[0]> = {}) {
    return resolveMidiItemTarget({
        clip: CLIP,
        isMidiClip: true,
        takeId: "take-1",
        role: "midi_take",
        takeReadonly: false,
        hostWritable: true,
        fallbackTrackId: "track-2",
        draftLengthSec: 8,
        ...overrides,
    });
}

describe("resolveMidiItemTarget —— 四种绑定状态", () => {
    it("有 MIDI 片段：边界来自 clip，不是 take", () => {
        const target = resolve();
        expect(target.kind).toBe("item");
        if (target.kind !== "item") throw new Error("unreachable");
        expect(target.clipId).toBe("clip-1");
        expect(target.takeId).toBe("take-1");
        expect(target.trackId).toBe("track-1");
        expect(target.startSec).toBe(12);
        expect(target.lengthSec).toBe(8);
        expect(target.role).toBe("midi_take");
        expect(target.writable).toBe(true);
    });

    it("take 的 role 原样带出（音高参考块也要能编辑）", () => {
        const target = resolve({ role: "pitch_reference" });
        if (target.kind !== "item") throw new Error("unreachable");
        expect(target.role).toBe("pitch_reference");
    });

    it("有音频片段：草稿落在它所在的轨道上", () => {
        const target = resolve({ isMidiClip: false });
        expect(target.kind).toBe("draft");
        if (target.kind !== "draft") throw new Error("unreachable");
        expect(target.trackId).toBe("track-1");
        expect(target.lengthSec).toBe(8);
        expect(target.role).toBe("midi_take");
    });

    it("无绑定：草稿落在 fallback 轨道上", () => {
        const target = resolve({ clip: null, isMidiClip: false });
        expect(target.kind).toBe("draft");
        if (target.kind !== "draft") throw new Error("unreachable");
        expect(target.trackId).toBe("track-2");
        expect(target.writable).toBe(true);
    });

    it("非活动 take：可读不可写，但仍然是一个 item 目标", () => {
        const target = resolve({ takeReadonly: true });
        expect(target.kind).toBe("item");
        if (target.kind !== "item") throw new Error("unreachable");
        expect(target.writable).toBe(false);
    });

    it("宿主不可写：草稿也不可写（不能假装能建片段）", () => {
        const target = resolve({ clip: null, isMidiClip: false, hostWritable: false });
        expect(target.writable).toBe(false);
    });
});

describe("resolveItemEndResizeBlock —— 末端手柄为什么不能拖", () => {
    it("普通片段能拖（null）", () => {
        expect(resolveItemEndResizeBlock(resolve())).toBeNull();
    });

    it("只读 take / 宿主不可写：原因是 host", () => {
        expect(resolveItemEndResizeBlock(resolve({ takeReadonly: true }))).toBe("host");
        expect(resolveItemEndResizeBlock(resolve({ hostWritable: false }))).toBe("host");
    });

    /*
     * 【第六轮改判，推翻第四轮】Loop 片段**不能**拖。
     *
     * 第四轮的理由（"长度是裁剪窗，拖了有用"）对**非 Loop** 片段完全正确：
     * 长度 = 这条片段取用 take 的多长一段，那是内容侧的事。
     *
     * 但对 Loop 片段，同一个把手改的是「播几遍」—— 那是**放置**语义，只在这份
     * take 被放进片段之后才存在。MIDI 编辑器编辑的是 take，因此它不提供任何
     * 「多播一遍」的控件（见方案 §16：循环语义整体撤出编辑器）。
     */
    it("倒放片段能拖（长度 = 从右缘往回消费多少）", () => {
        const target = resolve({ clip: { ...CLIP, reversed: true } });
        expect(resolveItemEndResizeBlock(target)).toBeNull();
    });

    it("★ Loop 片段不能拖（长度 = 播几遍，那是放置语义）", () => {
        const target = resolve({
            clip: { ...CLIP, loopEnabled: true, sourceEndSec: 4 },
        });
        expect(resolveItemEndResizeBlock(target)).toBe("loop");
    });

    it("倒放 + Loop 同样不能拖（Loop 优先）", () => {
        const target = resolve({ clip: { ...CLIP, reversed: true, loopEnabled: true } });
        expect(resolveItemEndResizeBlock(target)).toBe("loop");
    });

    it("不可写优先于 Loop（两个原因不叠加，只报第一个）", () => {
        for (const clip of [
            { ...CLIP, reversed: true },
            { ...CLIP, loopEnabled: true, sourceEndSec: 4 },
        ]) {
            expect(resolveItemEndResizeBlock(resolve({ clip, takeReadonly: true }))).toBe("host");
        }
    });

    it("草稿始终能拖（长度还没有写进任何片段）", () => {
        expect(resolveItemEndResizeBlock(resolve({ clip: null, isMidiClip: false }))).toBeNull();
    });
});

describe("clip 长度的非法值", () => {
    it("走 `clampMidiItemLength` 的同一条夹取（长度会写回宿主）", () => {
        const target = resolve({ clip: { ...CLIP, lengthSec: Number.NaN } });
        if (target.kind !== "item") throw new Error("unreachable");
        expect(target.lengthSec).toBe(MIDI_ITEM_LENGTH.min);
    });
});

describe("草稿片段的默认长度", () => {
    it("是 4 小节，不是 4 秒（同一个数在 60/180 BPM 下是两种东西）", () => {
        expect(MIDI_DRAFT_ITEM_BARS).toBe(4);
        expect(midiBarSec(120, 4)).toBeCloseTo(2, 9);
        expect(midiDraftLengthSec(midiBarSec(120, 4))).toBe(8);
        expect(midiDraftLengthSec(midiBarSec(60, 4))).toBe(16);
        expect(midiDraftLengthSec(midiBarSec(120, 3))).toBe(6);
    });

    it("非法 BPM / 拍号退回 120 BPM 的 4/4", () => {
        expect(midiBarSec(Number.NaN, Number.NaN)).toBeCloseTo(2, 9);
        expect(midiBarSec(0, 0)).toBeCloseTo(2, 9);
    });
});
