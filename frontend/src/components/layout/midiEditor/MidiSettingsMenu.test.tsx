// @vitest-environment jsdom
/**
 * 齿轮右键菜单：**只有两项**。
 *
 * 【它此前是什么】九项 —— 其中四项（Swing / 着色模式 / 在音符上显示时值 / 跟随
 * 时间轴网格）与设置对话框里的开关**完全重复**，而本项目在别处已经明确禁止这件事：
 * 「一个开关只留一个入口，否则'面板里关了、工具条上还亮着'这类分叉迟早出现。」
 *
 * 另外三项（和弦印章 / 事件列表 / 快捷键）与"设置"无关，它们只是"没别处可去"
 * 才落在这里。现在各有自己的家：音符 ▸ 更多 ▸ 变换、空白 ▸ 视图。
 */
import { describe, expect, it, vi } from "vitest";

import { zhCN } from "../../../i18n/zh-CN";
import { buildMidiSettingsMenu, type MidiSettingsMenuArgs } from "./midiSettingsMenuModel";

/** 一份最小输入：文案回落到键名，命令只记账。 */
function menuArgs(): MidiSettingsMenuArgs {
    return {
        t: (key) => key,
        runCommand: vi.fn<(command: string, payload?: string | number) => void>(),
    };
}

describe("齿轮右键菜单", () => {
    it("只有两项：打开设置 / 恢复默认设置", () => {
        expect(buildMidiSettingsMenu(menuArgs()).map((entry) => entry.key)).toEqual([
            "settings",
            "reset",
        ]);
    });

    it("没有任何就地开关（那些只住在设置对话框里）", () => {
        const keys = buildMidiSettingsMenu(menuArgs()).map((entry) => entry.key);
        for (const key of ["swing", "color-mode", "note-length", "follow-grid"]) {
            expect(keys).not.toContain(key);
        }
    });

    it("确认文案说清楚**恢复哪些节**（行栈不在其中）", () => {
        /*
         * 旧文案是"确定把所有 MIDI 设置恢复为默认值？"—— 而它当时真的会连行栈一起
         * 抹掉。文案与作用范围必须说同一件事：行栈是**工作区**，不是偏好。
         */
        expect(zhCN.midi_settings_reset_confirm).toMatch(/网格|音符|通道/);
        expect(zhCN.midi_settings_reset_confirm).toContain("控制器行");
    });

    it("两项都走 runCommand（菜单里只有命令，没有内联动作）", () => {
        const input = menuArgs();
        const items = buildMidiSettingsMenu(input);
        items[0]!.onSelect!();
        items[1]!.onSelect!();
        expect(input.runCommand).toHaveBeenNthCalledWith(1, "openSettings");
        expect(input.runCommand).toHaveBeenNthCalledWith(2, "resetSettings");
    });
});
