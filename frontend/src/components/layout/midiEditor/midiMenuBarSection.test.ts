/**
 * 菜单栏「编辑 ▸ MIDI 音符」段：**命令面完备性**（G9）。
 *
 * 【为什么必须完备】同一批命令有三个表面（音符右键 / 空白右键 / 菜单栏）。少了
 * 一条，那条命令就只存在于"用户恰好会去的那一个"里。完备性无法靠类型保证：
 * `MidiEditCommand` 上加一个成员，三处都不会报错。
 *
 * 【为什么禁用条件只测"结构性"的那几条】与 `midiMenuModel` 同一条纪律：
 * 能力不可用 ⇒ 整段消失；情境不满足 ⇒ 只禁用。这里钉住两种，避免菜单栏出现
 * "永远灰着"或"永远亮着"的项。
 */
import { describe, expect, it } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { MIDI_EDIT_COMMANDS, type MidiEditCommand, type MidiMenuShortcuts } from "./midiMenuModel";
import {
    MIDI_MENU_BAR_EXCLUDED,
    midiMenuBarEntries,
    type MidiMenuBarEntry,
    type MidiMenuBarInput,
} from "./midiMenuBarSection";
import type { MidiEditorUiState } from "../../../features/session/sessionSlice/types";

const t = (key: keyof typeof enUS) => String(enUS[key]);

/** 全选中的"最乐观"状态：任何一条命令都该出现。 */
const READY_UI: MidiEditorUiState = {
    active: true,
    canWrite: true,
    selectionCount: 2,
    playheadInClip: true,
    clipboardCount: 1,
    itemResizable: true,
    pitchSource: false,
    pitchSourceOptions: null,
    selectionChannels: [0],
    common: { channel: 0, muted: false },
    selectionMixed: { pitch: false, channel: false, velocity: false, muted: false },
    view: { ghostNotes: false, showMidiLayer: false },
    noteCount: 2,
    midiSnapEnabled: true,
    midiGrid: "1/16",
};

const SHORTCUTS: MidiMenuShortcuts = { copy: "Ctrl+C", paste: "Ctrl+V" };

function build(ui: Partial<MidiEditorUiState> = {}): MidiMenuBarInput {
    return {
        ui: { ...READY_UI, ...ui },
        shortcuts: SHORTCUTS,
        t,
        tVars: (key: keyof typeof enUS, vars: Record<string, string | number>) =>
            String(enUS[key]) + JSON.stringify(vars),
    };
}

/** 拍平（含子菜单）：菜单栏与右键菜单共用一棵树，因此命令可能住在容器里。 */
function flatten(entries: readonly MidiMenuBarEntry[]): MidiMenuBarEntry[] {
    const out: MidiMenuBarEntry[] = [];
    for (const entry of entries) {
        out.push(entry);
        if (entry.items) out.push(...flatten(entry.items));
    }
    return out;
}

function commandsOf(input: MidiMenuBarInput): MidiEditCommand[] {
    return flatten(midiMenuBarEntries(input))
        .map((entry) => entry.command)
        .filter((command): command is MidiEditCommand => command != null);
}

/** 某条命令在给定状态下的禁用态（不存在的命令返回 `undefined`）。 */
function disabled(ui: Partial<MidiEditorUiState>, command: MidiEditCommand): boolean | undefined {
    return flatten(midiMenuBarEntries(build(ui))).find((entry) => entry.command === command)
        ?.disabled;
}

describe("菜单栏 MIDI 段", () => {
    it("每一条命令要么出现在段里，要么在豁免表里写明理由", () => {
        const emitted = new Set(commandsOf(build()));
        const missing = MIDI_EDIT_COMMANDS.filter(
            (command) => !emitted.has(command) && !(command in MIDI_MENU_BAR_EXCLUDED),
        );
        expect(missing, "这些命令既没进菜单栏也没写豁免理由").toEqual([]);
        // 豁免的每一条都要有非空理由 —— 空字符串等于把门禁关掉一格。
        for (const [command, reason] of Object.entries(MIDI_MENU_BAR_EXCLUDED)) {
            expect(reason.trim().length, command + " 的豁免理由为空").toBeGreaterThan(0);
        }
        // 反向：豁免表里不许混进"其实进了段里"的命令。
        for (const command of emitted) {
            expect(command in MIDI_MENU_BAR_EXCLUDED, command + " 既在段里又在豁免表里").toBe(
                false,
            );
        }
        // 段里出现的命令必须都是词表成员（拼错一个字母就是"点了没反应"）。
        for (const command of commandsOf(build())) {
            expect(MIDI_EDIT_COMMANDS).toContain(command);
        }
    });

    it("来源 / 收口 / 静音三项反映面板的真实状态（F-04）", () => {
        /*
         * 这三项曾经被写死成常量，于是三条可推演的谎话：
         * 音高参考片段上"MIDI Take"打勾、倒放片段上"收口到内容"可点、
         * 全选静音之后"静音音符"没有勾（再点一次会把它取消）。
         */
        const asSource = build({
            pitchSource: true,
            pitchSourceOptions: { channels: 0xffff, flatten: "highest", fillGaps: false },
        });
        const entries = flatten(midiMenuBarEntries(asSource));
        expect(entries.find((entry) => entry.command === "pitchSourceEnabled")?.checked).toBe(true);
        /*
         * 取最高音 / 取最低音**永远可点**：来源关着时点它 = 以这条规则打开来源。
         * 上一版让它们跟着 `pitchSource` 灰，于是冷启动时 9 项有 8 项点不动。
         */
        expect(disabled({ pitchSource: false }, "pitchSourceHighest")).toBe(false);
        expect(disabled({ pitchSource: true }, "pitchSourceHighest")).toBe(false);
        expect(disabled({ pitchSource: false }, "pitchSourceLowest")).toBe(false);
        // "恢复全部通道 / 填空隙 / 设置" 仍然只在来源开着时才有意义。
        expect(disabled({ pitchSource: false }, "pitchSourceAllChannels")).toBe(true);
        expect(disabled({ pitchSource: true }, "pitchSourceAllChannels")).toBe(false);
        expect(disabled({ itemResizable: false }, "fitLength")).toBe(true);
        expect(disabled({ itemResizable: true }, "fitLength")).toBe(false);
        expect(disabled({ common: { channel: 0, muted: true } }, "mute")).toBe(false);
        expect(disabled({ selectionCount: 0 }, "mute")).toBe(true);
    });

    it("只读形态下段仍在，写入项消失、读操作可用（F-05）", () => {
        /*
         * 旧实现让整段在只读时**消失**，而同一个只读 take 上右键菜单仍然显示
         * "选择 / 视图 / 缩放 / 复制"。两个表面对"只读"给出相反的答案。
         */
        const readonly = commandsOf(build({ canWrite: false }));
        expect(readonly).not.toContain("cut");
        expect(readonly).not.toContain("delete");
        expect(readonly).not.toContain("quantize");
        expect(readonly).not.toContain("transpose");
        expect(readonly).toContain("selectAll");
        expect(readonly).toContain("zoomToFit");
        expect(readonly).toContain("selectPreviousNote");
        // 面板没激活（焦点不在 MIDI 上）时仍然不该出现一个指向空实例的段。
        expect(midiMenuBarEntries(build({ active: false }))).toEqual([]);

        expect(disabled({}, "paste")).toBeFalsy();
        expect(disabled({ clipboardCount: 0 }, "paste")).toBe(true);
        // 合并不是"有选区"就够：单枚音符没有可合并的对象。
        expect(disabled({ selectionCount: 2 }, "join")).toBe(false);
        expect(disabled({ selectionCount: 1 }, "join")).toBe(true);
        expect(disabled({ selectionCount: 1 }, "copy")).toBe(false);
        expect(disabled({ selectionCount: 0 }, "copy")).toBe(true);
        // 分割需要播放头落在片段内（否则"在播放头处"没有意义）。
        expect(disabled({}, "split")).toBe(false);
        expect(disabled({ playheadInClip: false }, "split")).toBe(true);
        // 没有选区时"取消选择"没有对象。
        expect(disabled({ selectionCount: 0 }, "deselect")).toBe(true);

        const entries = flatten(midiMenuBarEntries(build()));
        // 快捷键文本来自键位系统，不是在这里写死的。
        expect(entries.find((entry) => entry.command === "copy")?.shortcut).toBe("Ctrl+C");
        // 标签走翻译函数（英文环境里不该出现中文）。
        expect(entries.every((entry) => /^[\x20-\x7e]+$/.test(entry.label))).toBe(true);
    });
});
