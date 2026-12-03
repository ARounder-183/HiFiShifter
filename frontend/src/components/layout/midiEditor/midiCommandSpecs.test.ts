/**
 * 命令注册表的门禁（方案 §10.3 的五条）。
 *
 * 【为什么这组测试比实现更重要】四份手写清单互相校验"靠人"：菜单能做、快捷键
 * 不能；能力关了但按钮还在；新命令只进了右键菜单 —— 这三类缺陷每加一条命令都会
 * 复发一次。这里把"一条命令必须写全六件事"变成机器判据。
 */
import { describe, expect, it } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { DEFAULT_KEYBINDINGS } from "../../../features/keybindings/defaultKeybindings";
import type { ActionId } from "../../../features/keybindings/types";
import { ALL_ACTION_IDS } from "../../../features/keybindings/defaultKeybindings";
import {
    MIDI_COMMANDS,
    MIDI_COMMAND_ACTION_IDS,
    MIDI_EDIT_COMMANDS,
    MIDI_MENU_BAR_EXCLUDED,
    isMidiEditCommand,
    midiCommandLabelKey,
    midiCommandSpec,
    type MidiCommandSurface,
} from "./midiCommandSpecs";
import { buildEmptyMenu, buildNoteMenu, midiMenuTree, type MidiMenuInput } from "./midiMenuModel";

const t = (key: keyof typeof enUS): string => String(enUS[key]);

/** 最乐观的状态：所有能力都开、有选区、剪贴板非空、播放头在片段内。 */
function readyInput(): MidiMenuInput {
    return {
        surface: "note",
        canWrite: true,
        caps: {
            canWrite: true,
            canCopyMidi: true,
            canExportMidi: true,
            canOpenHostEditor: true,
            canChangePitchSource: true,
            canMuteOthers: true,
            canShowInfo: true,
            canBakePitchSource: true,
        },
        selectionCount: 2,
        noteCount: 8,
        clipboardCount: 3,
        playheadInClip: true,
        selectionMixed: { pitch: false, channel: false, velocity: false, muted: false },
        single: { pitch: 60, startSec: 1, lengthSec: 0.5, velocity: 100, channel: 0, muted: false },
        common: { channel: 0, muted: false },
        pitchSource: false,
        pitchSourceOptions: null,
        selectionChannels: [0],
        view: { ghostNotes: true, showMidiLayer: true },
        midiSnapEnabled: true,
        midiGrid: "1/16",
        itemResizable: true,
        laneValue: null,
        laneBend: false,
        pointer: { sec: 1, pitch: 60 },
        shortcuts: {},
        onCommand: () => undefined,
        t,
        tVars: (key: keyof typeof enUS, vars: Record<string, string | number>) =>
            String(enUS[key]) + JSON.stringify(vars),
    };
}

/** 拍平（含子项）。 */
function flattenCommands(input: MidiMenuInput): string[] {
    /*
     * 菜单项的 `key` 就是命令名（通道子菜单的子项是值域，`channel-0`… 不是命令）。
     * 用词表过滤，因此这条断言同时验证"菜单里的每一项都是注册过的命令"。
     */
    const out: string[] = [];
    const walk = (items: ReturnType<typeof buildNoteMenu>): void => {
        for (const item of items) {
            /*
             * 容器与命令的键都是命令名（值域子菜单的键是 `setChannel`，子项键是
             * `channel-0`…）—— 值域由构建器展开，见 `midiMenuModel`。
             */
            if (isMidiEditCommand(item.key)) out.push(item.key);
            if (item.items) walk(item.items);
        }
    };
    walk(input.surface === "note" ? buildNoteMenu(input) : buildEmptyMenu(input));
    return out;
}

const SURFACES: readonly MidiCommandSurface[] = [
    "noteMenu",
    "emptyMenu",
    "menuBar",
    "laneVelocityBar",
    "laneVelocityEmpty",
    "laneExprPoint",
    "laneExprEmpty",
    "toolbarOverflow",
];

describe("§10.3 门禁 1：覆盖", () => {
    it("词表由注册表生成，且与表的键完全一致", () => {
        expect(MIDI_EDIT_COMMANDS).toEqual(Object.keys(MIDI_COMMANDS));
        expect(new Set(MIDI_EDIT_COMMANDS).size).toBe(MIDI_EDIT_COMMANDS.length);
        // 运行时守卫只认词表里的成员（快捷键后缀与事件载荷都过它）。
        for (const command of MIDI_EDIT_COMMANDS) expect(isMidiEditCommand(command)).toBe(true);
        expect(isMidiEditCommand("midiEditor.copy")).toBe(false);
        expect(isMidiEditCommand("")).toBe(false);
    });

    it("每条命令都能按名字取到自己的声明", () => {
        for (const command of MIDI_EDIT_COMMANDS) {
            expect(midiCommandSpec(command)).toBe(MIDI_COMMANDS[command]);
        }
    });
});

describe("§10.3 门禁 2：有家", () => {
    it("每条命令要么出现在某个表面，要么写明理由", () => {
        const homeless = MIDI_EDIT_COMMANDS.filter((command) => {
            const spec = midiCommandSpec(command);
            return spec.surfaces.length === 0 && !spec.excludedReason;
        });
        expect(homeless, "这些命令没有任何入口，也没写理由").toEqual([]);
    });

    it("不在菜单栏段的每一条都写明了理由（豁免表由注册表生成）", () => {
        for (const command of MIDI_EDIT_COMMANDS) {
            const spec = midiCommandSpec(command);
            if (spec.surfaces.includes("menuBar")) continue;
            expect(
                MIDI_MENU_BAR_EXCLUDED[command],
                command + " 既不在菜单栏段里，也没有理由",
            ).toBeTruthy();
            expect(MIDI_MENU_BAR_EXCLUDED[command]!.trim().length).toBeGreaterThan(0);
        }
        // 反向：豁免表里不许混进"其实进了菜单栏"的命令。
        for (const command of Object.keys(MIDI_MENU_BAR_EXCLUDED)) {
            expect(midiCommandSpec(command as never).surfaces).not.toContain("menuBar");
        }
    });

    it("表面名只有五个（拼错一个字母就是一条永远不会出现的命令）", () => {
        for (const command of MIDI_EDIT_COMMANDS) {
            for (const surface of midiCommandSpec(command).surfaces) {
                expect(SURFACES, command + " 的表面名不合法：" + surface).toContain(surface);
            }
        }
    });
});

describe("§10.3 门禁 3：有键位就有标签", () => {
    it("每个 actionId 都真实存在，且有默认绑定", () => {
        for (const command of MIDI_EDIT_COMMANDS) {
            const actionId = midiCommandSpec(command).actionId;
            if (!actionId) continue;
            expect(ALL_ACTION_IDS, actionId + " 不在键位表里").toContain(actionId);
            expect(DEFAULT_KEYBINDINGS[actionId as ActionId], actionId).toBeDefined();
        }
    });

    it("键位映射表由注册表生成（没有第二份手写清单）", () => {
        const expected = Object.fromEntries(
            MIDI_EDIT_COMMANDS.filter((command) => midiCommandSpec(command).actionId).map(
                (command) => [command, midiCommandSpec(command).actionId],
            ),
        );
        expect(MIDI_COMMAND_ACTION_IDS).toEqual(expected);
    });
});

describe("§10.3 门禁 4：共享族同构", () => {
    /*
     * 旧门禁是"同一命令不得同时出现在音符菜单与空白菜单"。它编码的是一个**错误**的
     * 设计：选择族在音符菜单里 4 项、在空白菜单里 5 项，于是用户在两处看到两张不同
     * 的选择菜单（S-04）。命令只有一个 `run`，"两个入口"本身不是问题 ——
     * **成员不一致**才是。
     *
     * 现在门禁改成正向断言：凡是两个右键菜单都有的盒子，成员集合必须**完全相同**。
     */
    it("同一族在音符菜单与空白菜单里成员完全一致", () => {
        const ready = readyInput();
        const membersOf = (surface: "note" | "empty", kind: string): string[] => {
            const node = midiMenuTree(surface, ready).find(
                (entry) => entry.kind === "submenu" && entry.submenu === kind,
            );
            if (!node || node.kind !== "submenu") return [];
            return node.members.map((member) =>
                member.kind === "command" ? member.command : member.kind,
            );
        };
        for (const kind of ["select", "pitchSource"] as const) {
            expect(membersOf("empty", kind), kind + " 在两个右键菜单里不同构").toEqual(
                membersOf("note", kind),
            );
        }
    });
});

describe("§10.3 门禁 5：文案齐全", () => {
    it("每条命令的 labelKey 在英文词典里都有文本（含按表面覆盖的那一份）", () => {
        for (const command of MIDI_EDIT_COMMANDS) {
            for (const surface of SURFACES) {
                const key = midiCommandLabelKey(command, surface);
                expect(
                    String(enUS[key] ?? ""),
                    command + " / " + surface + " 的 labelKey 没有文案：" + key,
                ).not.toBe("");
            }
        }
    });
});

describe("菜单确实由注册表生成", () => {
    it("音符菜单的命令集合 = 声明了 noteMenu 且此刻可见的命令", () => {
        const input = readyInput();
        const declared = MIDI_EDIT_COMMANDS.filter((command) => {
            const spec = midiCommandSpec(command);
            if (!spec.surfaces.includes("noteMenu")) return false;
            return !spec.visible || spec.visible(input);
        });
        // 通道子菜单把 setChannel 展开成 16 项，按**命令集合**比较。
        expect([...new Set(flattenCommands(input))].sort()).toEqual([...declared].sort());
    });

    it("空白菜单的命令集合 = 声明了 emptyMenu 且此刻可见的命令", () => {
        const input = { ...readyInput(), surface: "empty" as const };
        const declared = MIDI_EDIT_COMMANDS.filter((command) => {
            const spec = midiCommandSpec(command);
            if (!spec.surfaces.includes("emptyMenu")) return false;
            return !spec.visible || spec.visible(input);
        });
        expect([...new Set(flattenCommands(input))].sort()).toEqual([...declared].sort());
    });

    it("只读时写入类命令整体消失，属性类仍然出现但被禁用", () => {
        const input: MidiMenuInput = {
            ...readyInput(),
            canWrite: false,
            caps: { ...readyInput().caps, canWrite: false },
        };
        const commands = flattenCommands(input);
        for (const command of ["cut", "copy", "delete", "quantize", "velocityUp"]) {
            expect(commands, command + " 在只读形态下应当消失").not.toContain(command);
        }
        expect(commands).toContain("noteProperties");
        // 静音是写入：只读时它**消失**（F-06 / I8），不是灰着。
        expect(commands).not.toContain("mute");
    });
});
