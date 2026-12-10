/**
 * 命令注册表的门禁（方案 §10.3 的五条）。
 *
 * 【为什么这组测试比实现更重要】四份手写清单互相校验"靠人"：菜单能做、快捷键
 * 不能；能力关了但按钮还在；新命令只进了右键菜单 —— 这三类缺陷每加一条命令都会
 * 复发一次。这里把"一条命令必须写全六件事"变成机器判据。
 */
import { readFileSync } from "node:fs";

import { describe, expect, it } from "vitest";

import { enUS } from "../../../i18n/en-US";
import { DEFAULT_KEYBINDINGS } from "../../../features/keybindings/defaultKeybindings";
import type { ActionId } from "../../../features/keybindings/types";
import { ALL_ACTION_IDS } from "../../../features/keybindings/defaultKeybindings";
import {
    MIDI_COMMANDS,
    MIDI_COMMAND_ACTION_IDS,
    MIDI_EDIT_COMMANDS,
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
        // 循环：片段比内容长 ⇒ 开关可用（I307）。
        loopEnabled: false,
        loopAvailable: true,
        pitchSourceOptions: null,
        selectionChannels: [0],
        view: { ghostNotes: true, showMidiLayer: true },
        midiSnapEnabled: true,
        midiGrid: "1/16",
        laneValue: null,
        laneBend: false,
        pointerPitch: null,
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
    // 第九个表面：琴键列右键（它此前是手写的三项，不在注册表里）。
    "keysMenu",
    "laneVelocityBar",
    "laneVelocityEmpty",
    "laneExprPoint",
    "laneExprEmpty",
    "toolbarOverflow",
    // 控件菜单：源选择器 / 行栈 / 通道 / 设置按钮的右键（手写菜单，动作在注册表里）。
    "handwrittenMenu",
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

/*
 * 门禁 6：**没有"有实现、无人派发"的命令**（I135）。
 *
 * 【为什么这条必须存在】`togglePreview` / `previewSettings` 声明了
 * `surfaces: ["toolbarOverflow"]`，但工具条从来只调 `patchPreview` /
 * `openDialog("preview")`。注册表里那两条的 `run` 是 **IPC 往返**
 * （`paramsApi.setMidiPreview(...).then(refreshTake)`），与工具条的乐观写
 * **语义不同** —— 同一个开关两份实现，其中一份永远不跑。
 *
 * 更糟的是"有家"门禁当时是绿的：它只问"有没有表面"，不问"有没有人真的派发它"。
 */
describe("门禁 6：没有无人派发的命令", () => {
    it("注册表里没有 togglePreview / previewSettings", () => {
        expect(MIDI_EDIT_COMMANDS).not.toContain("togglePreview");
        expect(MIDI_EDIT_COMMANDS).not.toContain("previewSettings");
    });

    it("试听开关只有一份实现：工具条的 patchPreview", () => {
        const toolbar = readFileSync(new URL("./MidiEditorToolbar.tsx", import.meta.url), "utf8");
        expect(toolbar).toContain("patchPreview(");
        expect(toolbar).not.toContain('runCommand("togglePreview")');
        expect(toolbar).not.toContain('runCommand("previewSettings")');
    });
});

/*
 * 门禁 7：`excludedReason` 是**死字段**（有表面时没人读它）。
 *
 * 【它此前是什么】14 条 `lane*` 命令**同时**有 `surfaces` 和 `excludedReason`。
 * 判据只在 `surfaces` 为空时才读这个字段 —— 于是那 14 条是一堆**没人读的文本**，
 * 而它们的内容还在说"菜单栏没有"。菜单栏早就删除了。
 *
 * 死文本的代价不是"代码不好看"：下一个人会读它，然后以为菜单栏还在。
 */
describe("门禁 7：excludedReason 只在没有表面时存在", () => {
    it("有表面的命令不得再写 excludedReason", () => {
        for (const command of MIDI_EDIT_COMMANDS) {
            const spec = midiCommandSpec(command);
            if (spec.surfaces.length === 0) continue;
            expect(spec.excludedReason, command + " 同时有表面与理由").toBeUndefined();
        }
    });

    it("excludedReason 不再提到菜单栏", () => {
        for (const command of MIDI_EDIT_COMMANDS) {
            expect(midiCommandSpec(command).excludedReason ?? "", command).not.toMatch(/菜单栏/);
        }
    });

    it("留下来的理由都说的是事实（键位专用 / 输入形态不匹配）", () => {
        const reasons = MIDI_EDIT_COMMANDS.map((command) => midiCommandSpec(command))
            .map((spec) => spec.excludedReason)
            .filter((reason): reason is string => reason != null);
        expect(reasons.length).toBeGreaterThan(0);
        for (const reason of reasons) expect(reason.length).toBeGreaterThan(4);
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

    it("表面名都在词表里（拼错一个字母就是一条永远不会出现的命令）", () => {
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
        const findSubmenu = (
            nodes: readonly ReturnType<typeof midiMenuTree>[number][],
            kind: string,
        ): Extract<ReturnType<typeof midiMenuTree>[number], { kind: "submenu" }> | null => {
            for (const node of nodes) {
                if (node.kind !== "submenu") continue;
                if (node.submenu === kind) return node;
                const nested = findSubmenu(node.members, kind);
                if (nested) return nested;
            }
            return null;
        };
        const membersOf = (surface: "note" | "empty", kind: string): string[] => {
            const node = findSubmenu(midiMenuTree(surface, ready), kind);
            if (!node) return [];
            return node.members.map((member) =>
                member.kind === "command" ? member.command : member.kind,
            );
        };
        /*
         * 【只在**两个菜单都有**这个盒子时要求同构】2026-12-10 起，「文件」与
         * 「音高来源」两族只住在空白菜单（音符右键里再摆一份会把「更多」撑长，
         * 并把"导出"推成三级路径）。"成员一致"对一个不存在的盒子没有意义 ——
         * 但**只要两边都有**，成员就必须逐项相同。
         */
        const families = ["select", "pitchSource", "file", "view"] as const;
        let shared = 0;
        for (const kind of families) {
            const inNote = findSubmenu(midiMenuTree("note", ready), kind);
            const inEmpty = findSubmenu(midiMenuTree("empty", ready), kind);
            if (!inNote || !inEmpty) continue;
            shared += 1;
            expect(membersOf("empty", kind), kind + " 在两个右键菜单里不同构").toEqual(
                membersOf("note", kind),
            );
        }
        // 至少有一族两边都有 —— 否则上面那条循环是空转。
        expect(shared, "没有任何共享盒子：门禁失效了").toBeGreaterThan(0);
        // 而这两族确实只住在空白菜单（"消失"必须是**被决定**的，不是被漏掉的）。
        expect(membersOf("note", "pitchSource")).toEqual([]);
        expect(membersOf("empty", "pitchSource").length).toBeGreaterThan(0);
    });
});

/*
 * 门禁 8：G-HANDWRITTEN-MENU-ACTIONS（I309）——**手写菜单只能摆命令**。
 *
 * 【它防的是什么】工具条上的四个常驻控件（源 / 行栈 / 通道 / 设置）与控制器行头部
 * 的菜单是手写的：每一项都在 `onSelect` 里内联一段回调。内联之后这些动作对注册表
 * **隐形** —— 没有键位、不进「有家」检查、命令带的「位置」列里根本没有它们。
 * 用户查「添加控制器行」，命令带里没有这一条，而它明明就在工具条上。
 *
 * 【判据为什么看形状而不是看行为】"这一项点下去会做什么"无法从源码里逐项判断；
 * 但"它写的是命令名还是内联回调"可以。窗口取到**下一个 onSelect** 为止 —— prettier
 * 会把长载荷折成四行，而折行不是换了动作。
 */
describe("门禁 8：手写菜单只摆命令（I309）", () => {
    /** 五个手写菜单：每一项的 `onSelect` 必须直接写 `runCommand(…)`。 */
    const HANDWRITTEN = [
        "MidiSourceMenu.tsx",
        "midiLaneMenu.ts",
        "midiChannelMenu.tsx",
        "takeLengthMenu.ts",
        "midiSettingsMenuModel.ts",
    ];
    /** 两个「条目由注册表生成」的控件：它们连 `onSelect` 都不该出现。 */
    const REGISTRY_ONLY = ["MidiPitchSourceButton.tsx", "MidiChannelMatrix.tsx"];

    it("手写菜单的每个 onSelect 都只写 runCommand(命令名, 载荷)", () => {
        let checked = 0;
        const offenders: string[] = [];
        for (const name of HANDWRITTEN) {
            const code = readFileSync(new URL("./" + name, import.meta.url), "utf8");
            expect(code, name + " 里一条 runCommand 都没有：动作还是内联的").toContain(
                "runCommand(",
            );
            let from = 0;
            for (;;) {
                const at = code.indexOf("onSelect:", from);
                if (at < 0) break;
                from = at + 1;
                checked += 1;
                const next = code.indexOf("onSelect:", at + 1);
                const end = next < 0 ? at + 240 : Math.min(next, at + 240);
                if (!code.slice(at, end).includes("runCommand(")) {
                    offenders.push(name + ":" + String(code.slice(0, at).split("\n").length));
                }
            }
        }
        // 扫描下界：五个手写菜单合起来至少 20 项（少于此数说明正则失效了）。
        expect(checked, "一个 onSelect 都没扫到：判据失效了").toBeGreaterThanOrEqual(20);
        expect(offenders, "这些菜单项还在内联动作").toEqual([]);
    });

    it("条目由注册表生成的两个控件里没有 onSelect", () => {
        for (const name of REGISTRY_ONLY) {
            const code = readFileSync(new URL("./" + name, import.meta.url), "utf8");
            expect(code, name + " 自己摆了一份条目清单").not.toContain("onSelect");
        }
    });
});

/*
 * 门禁 9：交互补齐的两条键位（I310）。
 *
 * 【为什么它们要单独钉】两条都是"一个动作、两种落点"的形状，而注册表里一条命令
 * 只有一个 `actionId`。写错的表现是"按了 Ctrl+D 什么都没变"或者"菜单里出现两条
 * 一模一样的「重复」"—— 两种都不会崩。
 */
describe("门禁 9：F2 与两条重复键位", () => {
    it("F2 打开音符属性（检查器的「音符」页）", () => {
        expect(midiCommandSpec("noteProperties").actionId).toBe("midiEditor.noteProperties");
        expect(DEFAULT_KEYBINDINGS["midiEditor.noteProperties"]).toEqual([{ key: "f2" }]);
    });

    it("重复有两条键位：默认按网格，Ctrl+Shift+D 按选区跨度", () => {
        expect(midiCommandSpec("duplicate").actionId).toBe("midiEditor.duplicate");
        expect(DEFAULT_KEYBINDINGS["midiEditor.duplicate"]).toEqual([{ key: "d", ctrl: true }]);
        expect(midiCommandSpec("duplicateSpan").actionId).toBe("midiEditor.duplicateSpan");
        expect(DEFAULT_KEYBINDINGS["midiEditor.duplicateSpan"]).toEqual([
            { key: "d", ctrl: true, shift: true },
        ]);
        // 按跨度那条**只有键位**：菜单里不许出现两条「重复」。
        expect(midiCommandSpec("duplicateSpan").surfaces).toEqual([]);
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
        /*
         * 【为什么这条不许有"某些组豁免"的例外】豁免是**上一版缺陷的化石**：`clip` /
         * `info` 两组当时被排版表丢掉，于是测试把这两组排除掉，让红变成绿。现在
         * 判据是纯粹的"声明了就必须摆出来"——它同时是 G-COMMAND-HOME 的单测形态。
         *
         * 通道子菜单把 setChannel 展开成 16 项，按**命令集合**比较。
         */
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
