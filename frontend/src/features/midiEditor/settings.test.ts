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
    MIDI_PALETTE_RECENT_MAX,
    pushPaletteRecent,
    clampMidiItemLength,
    midiSettingsDefaultsForReset,
    normalizeMidiEditorSettings,
    readMidiEditorSettings,
} from "./settings";

describe("normalizeMidiEditorSettings", () => {
    it("空载荷 = 出厂默认值", () => {
        expect(readMidiEditorSettings(null)).toEqual(DEFAULT_MIDI_EDITOR_SETTINGS);
        expect(readMidiEditorSettings({})).toEqual(DEFAULT_MIDI_EDITOR_SETTINGS);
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
        const base = { ...DEFAULT_MIDI_EDITOR_SETTINGS, showGhosts: true };
        const next = normalizeMidiEditorSettings(base, { previewFollowsChannelFilter: false });
        expect(next.showGhosts).toBe(true);
        expect(next.previewFollowsChannelFilter).toBe(false);
        expect(next.grid).toBe(base.grid);
    });

    it("旧载荷里的 previewScope 被忽略（参数编辑器改为映射全部 MIDI）", () => {
        // 字段已经不存在；读到它既不能崩，也不能把它带回状态里。
        const next = normalizeMidiEditorSettings(DEFAULT_MIDI_EDITOR_SETTINGS, {
            previewScope: "track",
        } as never);
        expect("previewScope" in next).toBe(false);
    });
});
/*
 * 「恢复默认设置」的**作用范围**。
 *
 * 【它此前修的是什么】旧实现写的是 `{...DEFAULT_MIDI_EDITOR_SETTINGS}` —— 于是
 * 用户一条一条搭出来的四条控制器行（源 / 通道 / 高度）被一次点击抹掉，而确认文案
 * 只说"恢复所有 MIDI 设置"。行栈是**工作区**，不是**偏好**：它没有"默认值"可言，
 * 而且删改它在行头菜单里是一条一行、可撤销的。
 */
/*
 * 字段名必须与它的**消费者**一致（I131）。
 *
 * 【这条修的是什么】`channelMask` 的注释写的是"**试听**通道掩码（1 = 试听该通道）"，
 * 而全仓只有一处读它：`toggleChannelFilter` 把它当作"上一次的试听掩码"记忆位。
 * 试听控制器根本不看通道（`audition.start(pitch, 100, null)`）。
 *
 * 一个"注释说 A、代码做 B"的字段比没有这个字段更糟：下一个人会照着注释去写一个
 * 消费者，然后发现同一个数被两处按两种语义解释。
 */
describe("设置字段的真实性", () => {
    it("记住的试听掩码叫 lastAudibleChannels（不叫 channelMask）", () => {
        expect(Object.keys(DEFAULT_MIDI_EDITOR_SETTINGS)).toContain("lastAudibleChannels");
        expect(Object.keys(DEFAULT_MIDI_EDITOR_SETTINGS)).not.toContain("channelMask");
    });

    it("从磁盘读的也是同一个字段名", () => {
        // 走真实的读盘路径（`readMidiEditorSettings` 收的是 `unknown`）。
        expect(readMidiEditorSettings({ lastAudibleChannels: 0b101 }).lastAudibleChannels).toBe(
            0b101,
        );
        // 夹进 16 位。
        expect(readMidiEditorSettings({ lastAudibleChannels: 0x1ffff }).lastAudibleChannels).toBe(
            0xffff,
        );
        // 旧字段名不再被读（改名的意义就在这里：一个名字对应一个语义）。
        expect(readMidiEditorSettings({ channelMask: 0b101 }).lastAudibleChannels).toBe(0xffff);
    });
});

describe("midiSettingsDefaultsForReset", () => {
    const cc11Lane = {
        id: "lane-cc11",
        source: { kind: "expression", controller: 11 } as never,
        channel: 2,
        heightPx: 96,
    };

    it("不动行栈与行栈显隐", () => {
        const current = {
            ...DEFAULT_MIDI_EDITOR_SETTINGS,
            lanes: [cc11Lane],
            laneVisible: false,
        };
        const next = midiSettingsDefaultsForReset(current);
        expect(next.lanes).toBe(current.lanes);
        expect(next.laneVisible).toBe(false);
    });

    it("设置片里的字段确实回到出厂值", () => {
        const current = {
            ...DEFAULT_MIDI_EDITOR_SETTINGS,
            grid: "1/4" as const,
            defaultVelocity: 40,
            showGhosts: true,
            noteColorMode: "pitch" as const,
        };
        const next = midiSettingsDefaultsForReset(current);
        expect(next.grid).toBe(DEFAULT_MIDI_EDITOR_SETTINGS.grid);
        expect(next.defaultVelocity).toBe(DEFAULT_MIDI_EDITOR_SETTINGS.defaultVelocity);
        expect(next.showGhosts).toBe(DEFAULT_MIDI_EDITOR_SETTINGS.showGhosts);
        expect(next.noteColorMode).toBe(DEFAULT_MIDI_EDITOR_SETTINGS.noteColorMode);
    });

    it("不改动传进来的对象（纯函数）", () => {
        const current = { ...DEFAULT_MIDI_EDITOR_SETTINGS, grid: "1/4" as const };
        const snapshot = { ...current };
        midiSettingsDefaultsForReset(current);
        expect(current).toEqual(snapshot);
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

/*
 * ★ 2026-12-09：**25 → 23 字段**的迁移（I311）。
 *
 * 四个字段合成两个：`auditionWhileDrawing` + `auditionWhileDragging` ⇒
 * `auditionWhileEditing`；`showChannelBadge` + `showNoteLength` ⇒ `noteLabels`。
 * 迁移必须**保住用户的意图**，而不是退回默认值 —— 旧载荷落盘在用户机器上，
 * 一次"读不懂就重置"等于把他调过的设置悄悄清空。
 */
describe("设置字段收敛（25 → 23）", () => {
    it("旧的绘制 / 拖动试听任一为 true ⇒ 编辑时试听为 true", () => {
        const base = { ...DEFAULT_MIDI_EDITOR_SETTINGS, auditionWhileEditing: false };
        expect(
            normalizeMidiEditorSettings(base, { auditionWhileDrawing: true } as never)
                .auditionWhileEditing,
        ).toBe(true);
        expect(
            normalizeMidiEditorSettings(base, { auditionWhileDragging: true } as never)
                .auditionWhileEditing,
        ).toBe(true);
        expect(
            normalizeMidiEditorSettings(base, {
                auditionWhileDrawing: false,
                auditionWhileDragging: false,
            } as never).auditionWhileEditing,
        ).toBe(false);
    });

    it("旧字段都缺省时沿用 base（缺省 ≠ 关掉）", () => {
        const base = { ...DEFAULT_MIDI_EDITOR_SETTINGS, auditionWhileEditing: true };
        expect(normalizeMidiEditorSettings(base, {}).auditionWhileEditing).toBe(true);
    });

    it("旧的通道号 / 时值两个开关 ⇒ 四值标签", () => {
        const base = { ...DEFAULT_MIDI_EDITOR_SETTINGS, noteLabels: "none" as const };
        const cases: Array<[boolean, boolean, string]> = [
            [true, true, "both"],
            [true, false, "channel"],
            [false, true, "length"],
            [false, false, "none"],
        ];
        for (const [channel, length, expected] of cases) {
            expect(
                normalizeMidiEditorSettings(base, {
                    showChannelBadge: channel,
                    showNoteLength: length,
                } as never).noteLabels,
                String(channel) + "/" + String(length),
            ).toBe(expected);
        }
    });

    it("新字段优先于旧字段", () => {
        const base = { ...DEFAULT_MIDI_EDITOR_SETTINGS };
        expect(
            normalizeMidiEditorSettings(base, {
                noteLabels: "length",
                showChannelBadge: true,
                showNoteLength: true,
            } as never).noteLabels,
        ).toBe("length");
        expect(
            normalizeMidiEditorSettings(base, {
                auditionWhileEditing: false,
                auditionWhileDrawing: true,
            } as never).auditionWhileEditing,
        ).toBe(false);
    });

    it("坏标签值退回 base（不写进一个 UI 选不出来的值）", () => {
        const base = { ...DEFAULT_MIDI_EDITOR_SETTINGS, noteLabels: "channel" as const };
        expect(normalizeMidiEditorSettings(base, { noteLabels: "bogus" } as never).noteLabels).toBe(
            "channel",
        );
    });

    it("字段表恰好 25 个（多一个少一个都要改文档与后端）", () => {
        /*
         * 23 → 25：新增 `maximizeOnOpen`（打开即给足，I300/I311）与
         * `paletteRecent`（命令带的 MRU）。两者都不是"又加了一个开关"，而是把两个
         * **此前无处表达的偏好**落成数据：一个原本写死在 `openMidiEditor` 里
         * （用户改不了），一个原本根本不存在（MRU 只能记在内存里，重启就没了）。
         */
        expect(Object.keys(DEFAULT_MIDI_EDITOR_SETTINGS)).toHaveLength(25);
    });

    it("paletteRecent 归一化：去重、截断、丢掉非字符串", () => {
        const next = normalizeMidiEditorSettings(DEFAULT_MIDI_EDITOR_SETTINGS, {
            paletteRecent: ["quantize", "quantize", 3 as never, "", "transpose"],
        });
        expect(next.paletteRecent).toEqual(["quantize", "transpose"]);
        const long = normalizeMidiEditorSettings(DEFAULT_MIDI_EDITOR_SETTINGS, {
            paletteRecent: Array.from({ length: 20 }, (_value, index) => "cmd-" + String(index)),
        });
        expect(long.paletteRecent).toHaveLength(MIDI_PALETTE_RECENT_MAX);
    });

    it("pushPaletteRecent 把命令提到最前，且不重复", () => {
        expect(pushPaletteRecent(["a", "b", "c"], "b")).toEqual(["b", "a", "c"]);
        expect(pushPaletteRecent(["a"], "b")).toEqual(["b", "a"]);
        const full = Array.from({ length: MIDI_PALETTE_RECENT_MAX }, (_v, i) => "c" + String(i));
        expect(pushPaletteRecent(full, "new")).toHaveLength(MIDI_PALETTE_RECENT_MAX);
        expect(pushPaletteRecent(full, "new")[0]).toBe("new");
    });

    it("maximizeOnOpen 缺省为 true（否则新用户要先配一次才看得见音符）", () => {
        expect(DEFAULT_MIDI_EDITOR_SETTINGS.maximizeOnOpen).toBe(true);
        expect(
            normalizeMidiEditorSettings(DEFAULT_MIDI_EDITOR_SETTINGS, {
                maximizeOnOpen: "no",
            } as never).maximizeOnOpen,
        ).toBe(true);
        expect(
            normalizeMidiEditorSettings(DEFAULT_MIDI_EDITOR_SETTINGS, { maximizeOnOpen: false })
                .maximizeOnOpen,
        ).toBe(false);
    });
});
