/**
 * 显示名：内部身份永远不上屏（I630）。
 *
 * 三条规则：真名原样、空名 / `ara-item-{GUID}` / 纯 GUID 一律按无名处理、
 * 无名时用**位置**兜底（MIDI 1 / Take 1 / Track 1），不编身份。
 */
import { describe, expect, it } from "vitest";

import { enUS } from "../../../i18n/en-US";
import {
    isInternalMidiName,
    midiClipDisplayName,
    midiTakeDisplayName,
    midiTrackDisplayName,
} from "./midiDisplayName";

const tVars = (key: keyof typeof enUS, vars: Record<string, string | number>) =>
    String(enUS[key]).replace(/\{(\w+)\}/g, (_, name: string) => String(vars[name] ?? ""));

describe("MIDI 显示名", () => {
    it("内部身份判定覆盖前缀、花括号 GUID 与裸 GUID", () => {
        for (const name of [
            "",
            "   ",
            "ara-item-{11111111-1111-1111-1111-111111111111}",
            "host-item-{11111111-1111-1111-1111-111111111111}",
            "{11111111-1111-1111-1111-111111111111}",
            "11111111-1111-1111-1111-111111111111",
        ]) {
            expect(isInternalMidiName(name), name).toBe(true);
        }
        expect(isInternalMidiName("Verse")).toBe(false);
        expect(isInternalMidiName("MIDI 1")).toBe(false);
    });

    it("无名片段 / Take / 轨道用位置兜底，不显示 GUID", () => {
        expect(midiClipDisplayName({ name: "" }, 0, tVars)).toBe("MIDI 1");
        expect(midiClipDisplayName({ name: "ara-item-{A}" }, 2, tVars)).toBe("MIDI 3");
        expect(midiTakeDisplayName({ name: "" }, 1, tVars)).toBe("Take 2");
        expect(midiTrackDisplayName({ name: "host-item-{A}" }, 0, tVars)).toBe("Track 1");
    });

    it("有真名时原样显示（不追加序号）", () => {
        expect(midiClipDisplayName({ name: "Verse" }, 4, tVars)).toBe("Verse");
        expect(midiTakeDisplayName({ name: "Comp" }, 2, tVars)).toBe("Comp");
        expect(midiTrackDisplayName({ name: "Vocal" }, 7, tVars)).toBe("Vocal");
    });

    it("不在清单里时只说「未命名」，不编第 0 条", () => {
        expect(midiClipDisplayName({ name: "" }, null, tVars)).toBe(enUS.midi_target_clip_unnamed);
        expect(midiTakeDisplayName({ name: "" }, null, tVars)).toBe(enUS.midi_target_take_unnamed);
    });
});
