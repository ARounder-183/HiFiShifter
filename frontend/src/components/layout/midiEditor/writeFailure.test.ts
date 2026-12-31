import { describe, expect, it } from "vitest";

import { classifyMidiWriteFailure } from "./writeFailure";

describe("classifyMidiWriteFailure", () => {
    it("冲突是可恢复的：重基一次", () => {
        expect(classifyMidiWriteFailure("midi_take_conflict")).toBe("rebase");
        expect(classifyMidiWriteFailure("midi_take_conflict", true)).toBe("rebase");
    });

    it("非法补丁是致命的：重试必然再失败", () => {
        expect(classifyMidiWriteFailure("invalid_patch: missing field `lengthSec`")).toBe("fatal");
        expect(classifyMidiWriteFailure("invalid_quantize_grid")).toBe("fatal");
        expect(classifyMidiWriteFailure("transpose_out_of_range")).toBe("fatal");
    });

    it("带快照的未知错误也是致命的（后端明确拒绝了这笔补丁）", () => {
        expect(classifyMidiWriteFailure("something_new", true)).toBe("fatal");
    });

    it("没有快照的未知错误是传输层：报错并重读", () => {
        expect(classifyMidiWriteFailure("something_new", false)).toBe("transport");
        expect(classifyMidiWriteFailure(undefined)).toBe("transport");
        expect(classifyMidiWriteFailure("")).toBe("transport");
    });

    it("大小写不敏感（后端两种都有）", () => {
        expect(classifyMidiWriteFailure("INVALID_PATCH: x")).toBe("fatal");
        expect(classifyMidiWriteFailure("MIDI_TAKE_CONFLICT")).toBe("rebase");
    });
});
