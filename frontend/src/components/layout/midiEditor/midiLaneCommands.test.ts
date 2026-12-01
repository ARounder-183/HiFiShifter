import { describe, expect, it } from "vitest";

import { isMidiLaneCommand, MIDI_LANE_COMMANDS } from "./midiLaneCommands";

describe("isMidiLaneCommand", () => {
    it("九条 lane 命令全部认领", () => {
        expect(MIDI_LANE_COMMANDS.size).toBe(9);
        for (const command of MIDI_LANE_COMMANDS) {
            expect(isMidiLaneCommand(command), command).toBe(true);
        }
    });

    it("普通菜单命令不被 lane 层吞掉（角色 / 复制 / 量化 / 删除）", () => {
        for (const command of ["rolePitchReference", "copy", "quantize", "delete"] as const) {
            expect(isMidiLaneCommand(command), command).toBe(false);
        }
    });
});
