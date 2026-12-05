/**
 * MIDI 设置片的**归一化**门禁。
 *
 * 【为什么值得单独一条】持久化载荷来自磁盘：任何字段都可能是旧版本写下的、
 * 手改过的、或者干脆不存在。归一化的契约只有一句 —— **读一份坏设置永远退化成
 * 默认值，而不是让渲染期拿到一个不存在的模式**。这条契约没有测试，就只能靠人读。
 */
import { describe, expect, it } from "vitest";

import {
    DEFAULT_MIDI_EDITOR_SETTINGS,
    MIDI_ITEM_LENGTH,
    clampMidiItemLength,
    isPreviewScope,
    normalizeMidiEditorSettings,
    readMidiEditorSettings,
} from "./settings";

describe("normalizeMidiEditorSettings", () => {
    it("空载荷 = 出厂默认值", () => {
        expect(readMidiEditorSettings(null)).toEqual(DEFAULT_MIDI_EDITOR_SETTINGS);
        expect(readMidiEditorSettings({})).toEqual(DEFAULT_MIDI_EDITOR_SETTINGS);
    });

    it("previewScope 只接受 focused / track，其余一律退回 base（D-13）", () => {
        expect(isPreviewScope("focused")).toBe(true);
        expect(isPreviewScope("track")).toBe(true);
        expect(isPreviewScope("all")).toBe(false);
        expect(isPreviewScope(undefined)).toBe(false);
        expect(isPreviewScope(1)).toBe(false);

        expect(
            normalizeMidiEditorSettings(DEFAULT_MIDI_EDITOR_SETTINGS, { previewScope: "track" })
                .previewScope,
        ).toBe("track");
        // 坏值不得穿透：旧版本 / 手改过的 JSON 里什么都可能有。
        expect(
            normalizeMidiEditorSettings(DEFAULT_MIDI_EDITOR_SETTINGS, {
                previewScope: "everything",
            } as never).previewScope,
        ).toBe(DEFAULT_MIDI_EDITOR_SETTINGS.previewScope);
    });

    it("previewFollowsChannelFilter 缺省为 true，且只认布尔（N-01）", () => {
        expect(DEFAULT_MIDI_EDITOR_SETTINGS.previewFollowsChannelFilter).toBe(true);
        expect(
            normalizeMidiEditorSettings(DEFAULT_MIDI_EDITOR_SETTINGS, {
                previewFollowsChannelFilter: false,
            }).previewFollowsChannelFilter,
        ).toBe(false);
        expect(
            normalizeMidiEditorSettings(DEFAULT_MIDI_EDITOR_SETTINGS, {
                previewFollowsChannelFilter: "no",
            } as never).previewFollowsChannelFilter,
        ).toBe(true);
    });

    it("局部补丁只改给出的字段，其余沿用 base", () => {
        const base = { ...DEFAULT_MIDI_EDITOR_SETTINGS, previewScope: "track" as const };
        const next = normalizeMidiEditorSettings(base, { previewFollowsChannelFilter: false });
        expect(next.previewScope).toBe("track");
        expect(next.previewFollowsChannelFilter).toBe(false);
        expect(next.grid).toBe(base.grid);
    });
});
describe("clampMidiItemLength", () => {
    it("夹进值域并去掉浮点尾巴（长度会写回宿主）", () => {
        expect(clampMidiItemLength(0.1 + 0.2)).toBe(0.3);
        expect(clampMidiItemLength(0)).toBe(MIDI_ITEM_LENGTH.min);
        expect(clampMidiItemLength(-5)).toBe(MIDI_ITEM_LENGTH.min);
        expect(clampMidiItemLength(1e9)).toBe(MIDI_ITEM_LENGTH.max);
        expect(clampMidiItemLength(Number.NaN)).toBe(MIDI_ITEM_LENGTH.min);
    });

    it("1ms 取整是**双向**的（宿主右缘不会比网格差一点点）", () => {
        expect(clampMidiItemLength(0.3004)).toBe(0.3);
        expect(clampMidiItemLength(0.3006)).toBe(0.301);
    });
});
