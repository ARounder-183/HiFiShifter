// @vitest-environment jsdom
/**
 * MIDI chip 的颜色必须来自主题 token（N-06）。
 *
 * 【为什么这条门禁读的是 CSS 变量而不是常量】chip 的三笔颜色是时间轴上唯一还写死
 * rgba 的控件：换主题 / 换强调色后，别的控件都跟着变，只有它停在旧色上。这条用例
 * 把 token 写成可辨认的值，再断言 chip 的三笔颜色**就是**那三个值 —— 任何一处退回
 * 硬编码都会让它失败。
 */
import { afterEach, describe, expect, it } from "vitest";

import { buildTimelineClipVisualStyle } from "./timelineCanvasStyle.js";

const TOKENS = {
    "--qt-accent": "#112233",
    "--qt-accent-subtle": "#445566",
    "--qt-accent-text": "#778899",
    "--qt-text": "#aabbcc",
    "--qt-border": "#ddeeff",
    "--qt-subtle-3": "#001122",
} as const;

function installTokens(): void {
    for (const [name, value] of Object.entries(TOKENS)) {
        document.documentElement.style.setProperty(name, value);
    }
}

function clearTokens(): void {
    for (const name of Object.keys(TOKENS)) {
        document.documentElement.style.removeProperty(name);
    }
    document.documentElement.removeAttribute("data-theme");
}

/** 一条"是音高来源"的片段样式：chip 走 accent 三笔。 */
function sourceStyle() {
    return buildTimelineClipVisualStyle({
        widthPx: 200,
        trackColor: "#ff7a00",
        selected: false,
        muted: false,
        gain: 1,
        playbackRate: 1,
        name: "Source",
        identityKind: "midiPitchSource",
    });
}

/** 一条"普通 MIDI"片段：chip 走中性三笔。 */
function notesStyle() {
    return buildTimelineClipVisualStyle({
        widthPx: 200,
        trackColor: "#ff7a00",
        selected: false,
        muted: false,
        gain: 1,
        playbackRate: 1,
        name: "Notes",
        identityKind: "midiNotes",
    });
}

afterEach(() => {
    clearTokens();
});

describe("MIDI chip 的主题 token（N-06）", () => {
    it("音高来源：底色 / 描边 / 图形分别取 accent-subtle / accent / accent-text", () => {
        installTokens();
        const style = sourceStyle();
        expect(style.identityBadgeFill).toBe(TOKENS["--qt-accent-subtle"]);
        expect(style.identityBadgeStroke).toBe(TOKENS["--qt-accent"]);
        expect(style.identityBadgeGlyph).toBe(TOKENS["--qt-accent-text"]);
    });

    it("普通 MIDI：底色 / 描边 / 图形分别取 subtle-3 / border / text", () => {
        installTokens();
        const style = notesStyle();
        expect(style.identityBadgeFill).toBe(TOKENS["--qt-subtle-3"]);
        expect(style.identityBadgeStroke).toBe(TOKENS["--qt-border"]);
        expect(style.identityBadgeGlyph).toBe(TOKENS["--qt-text"]);
    });
});
