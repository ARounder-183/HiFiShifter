/**
 * MIDI 编辑器的**停靠落点**回归测试。
 *
 * 【它防的是什么】面板没有声明 `defaultPlacement.tabWith` 时，
 * `openPanelInLayout` 取 `{ side: "center" }`，`placeForm` 于是并入**主标签组**
 * （独立 App 里就是时间轴那一组）—— 用户双击 MIDI 片段后，编辑器出现在
 * "时间轴"旁边。这是纯元数据缺失，任何类型检查都抓不到。
 */

import { describe, expect, it, beforeAll } from "vitest";

import {
    PANEL_MIDI_EDITOR,
    PANEL_PARAM_EDITOR,
    registerBuiltinPanels,
} from "../../components/dock/registerBuiltinPanels";
import { getPanel, resetPanelRegistryForTests } from "../../features/dock/panelRegistry";

describe("MIDI 音符编辑器的默认落点", () => {
    beforeAll(() => {
        resetPanelRegistryForTests();
        registerBuiltinPanels();
    });

    it("与参数编辑器同组（tabWith）", () => {
        const panel = getPanel(PANEL_MIDI_EDITOR);
        expect(panel).not.toBeNull();
        expect(panel?.defaultPlacement?.side).toBe("center");
        expect(panel?.defaultPlacement?.tabWith).toBe(PANEL_PARAM_EDITOR);
    });

    it("面板 id 稳定（持久化布局里它就是键）", () => {
        expect(PANEL_MIDI_EDITOR).toBe("midiEditor");
    });

    it("可多实例、可拆独立窗口", () => {
        const panel = getPanel(PANEL_MIDI_EDITOR);
        expect(panel?.singleton).toBe(false);
        expect(panel?.detachable).toBe(true);
    });
});
