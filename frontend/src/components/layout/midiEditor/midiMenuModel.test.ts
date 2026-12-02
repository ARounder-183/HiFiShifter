/**
 * 菜单纯模型的单测。
 *
 * 断言的是**可见性与禁用条件**（纯数据），不涉及任何 DOM —— 这正是把它做成
 * 纯模型的目的：能力位关闭时"写入项确实消失"这件事，必须能在不渲染的情况下验证。
 */
import { describe, expect, it } from "vitest";

import type { MessageKey } from "../../../i18n/messages";
import { MIDI_GRID_SIZE_CHOICES } from "../../../features/midiEditor/settings";
import {
    MIDI_MENU_TOP_LIMIT,
    buildEmptyMenu,
    buildMidiMenu,
    buildNoteMenu,
    midiMenuTree,
    type MidiMenuInput,
    type MidiMenuNode,
} from "./midiMenuModel";
import type { AppMenuItemSpec } from "../../../ui/Menu";

/**
 * 拍平（含子项）。
 *
 * 【为什么测试里自带一份】它曾经是 `midiMenuModel` 的导出，但产品代码零消费者 ——
 * 一条只服务测试的导出会把"模块的公开面"和"测试的需要"绑在一起。测试自己拍平即可。
 */
function flatten(entries: readonly AppMenuItemSpec[]): AppMenuItemSpec[] {
    const out: AppMenuItemSpec[] = [];
    for (const entry of entries) {
        out.push(entry);
        if (entry.items) out.push(...flatten(entry.items));
    }
    return out;
}

const t = (key: MessageKey): string => key;

function input(overrides: Partial<MidiMenuInput> = {}): MidiMenuInput {
    return {
        surface: "note",
        selectionCount: 1,
        selectionMixed: { pitch: false, channel: false, velocity: false, muted: false },
        single: {
            pitch: 60,
            startSec: 1,
            lengthSec: 0.5,
            velocity: 100,
            channel: 0,
            muted: false,
        },
        common: { channel: 0, muted: false },
        pointer: { sec: 1, pitch: 60 },
        playheadInClip: true,
        canWrite: true,
        caps: {
            canWrite: true,
            canCopyMidi: true,
            canExportMidi: true,
            canOpenHostEditor: false,
            canChangeRole: true,
            canShowInfo: true,
            canExtractPitchReference: true,
        },
        view: { ghostNotes: false, showMidiLayer: true },
        midiSnapEnabled: true,
        midiGrid: "1/16",
        itemResizable: true,
        role: "midi_take",
        clipboardCount: 2,
        noteCount: 4,
        shortcuts: { copy: "Ctrl+C", paste: "Ctrl+V" },
        onCommand: () => undefined,
        t,
        ...overrides,
    };
}

function keys(entries: readonly AppMenuItemSpec[]): string[] {
    return entries.map((entry) => entry.key);
}

function find(entries: readonly AppMenuItemSpec[], key: string): AppMenuItemSpec | undefined {
    return flatten(entries).find((entry) => entry.key === key);
}

describe("能力位决定可见性", () => {
    it("只读形态下所有写入项消失（不是禁用，是消失）", () => {
        const menu = buildNoteMenu(
            input({ canWrite: false, caps: { ...input().caps, canWrite: false } }),
        );
        expect(find(menu, "cut")).toBeUndefined();
        expect(find(menu, "paste")).toBeUndefined();
        expect(find(menu, "delete")).toBeUndefined();
        expect(find(menu, "quantize")).toBeUndefined();
        expect(find(menu, "velocityUp")).toBeUndefined();
        // 属性对话框仍可用：它不写数据（提交时才写）。
        expect(find(menu, "noteProperties")).toBeDefined();
        // 音符菜单里没有全选 / 取消选择 —— 它们属于空白菜单与全局编辑菜单。
        expect(find(menu, "selectAll")).toBeUndefined();
    });

    it("只读形态下静音仍然出现但被禁用（它属于属性而不是写入）", () => {
        const menu = buildNoteMenu(
            input({ canWrite: false, caps: { ...input().caps, canWrite: false } }),
        );
        const mute = find(menu, "mute");
        expect(mute).toBeDefined();
        expect(mute!.disabled).toBe(true);
    });

    it("不能复制 MIDI / 导出 / 打开宿主编辑器时，那几项整体消失", () => {
        const menu = buildEmptyMenu(
            input({
                surface: "empty",
                caps: {
                    canWrite: true,
                    canCopyMidi: false,
                    canExportMidi: false,
                    canOpenHostEditor: false,
                    canChangeRole: false,
                    canShowInfo: false,
                    canExtractPitchReference: false,
                },
            }),
        );
        expect(find(menu, "copyMidiToClipboard")).toBeUndefined();
        expect(find(menu, "exportMidi")).toBeUndefined();
        expect(find(menu, "openHostEditor")).toBeUndefined();
        expect(find(menu, "roleMidiTake")).toBeUndefined();
        // 整个"角色"子菜单随之消失
        expect(find(menu, "role")).toBeUndefined();
    });

    it("能打开宿主编辑器时该项出现", () => {
        const menu = buildEmptyMenu(
            input({ surface: "empty", caps: { ...input().caps, canOpenHostEditor: true } }),
        );
        expect(find(menu, "openHostEditor")).toBeDefined();
    });
});

describe("情境决定禁用（不写原因）", () => {
    it("播放头不在片段内时分割只被禁用", () => {
        const menu = buildNoteMenu(input({ playheadInClip: false }));
        const split = find(menu, "split")!;
        expect(split.disabled).toBe(true);
        // 菜单项**不解释**为什么点不了（与 ClipContextMenu 同一条约定）。
        expect("hint" in split).toBe(false);
    });

    it("选区为空时剪贴板与变换项禁用", () => {
        const menu = buildNoteMenu(input({ selectionCount: 0, single: null }));
        for (const key of [
            "cut",
            "copy",
            "duplicate",
            "delete",
            "quantize",
            "transpose",
            "legato",
        ]) {
            expect(find(menu, key)?.disabled, key).toBe(true);
        }
    });

    it("剪贴板为空时粘贴只被禁用", () => {
        const menu = buildNoteMenu(input({ clipboardCount: 0 }));
        const paste = find(menu, "paste")!;
        expect(paste.disabled).toBe(true);
        expect("hint" in paste).toBe(false);
    });

    it("音高不同时连接音符被禁用", () => {
        const menu = buildNoteMenu(
            input({
                selectionCount: 3,
                selectionMixed: { pitch: true, channel: false, velocity: false, muted: false },
            }),
        );
        const join = find(menu, "join")!;
        expect(join.disabled).toBe(true);
        expect("hint" in join).toBe(false);
    });

    it("选中两枚以上同音高音符时连接可用", () => {
        const menu = buildNoteMenu(input({ selectionCount: 2 }));
        expect(find(menu, "join")!.disabled).toBe(false);
    });

    it("混合通道时不勾选任何通道项", () => {
        const menu = buildNoteMenu(
            input({
                selectionCount: 2,
                selectionMixed: { pitch: false, channel: true, velocity: false, muted: false },
            }),
        );
        const channelItems = find(menu, "setChannel")!.items!;
        expect(channelItems).toHaveLength(16);
        expect(channelItems.every((item) => item.checked !== true)).toBe(true);
    });

    it("单枚音符时勾选它所属的通道", () => {
        const menu = buildNoteMenu(input());
        const channelItems = find(menu, "setChannel")!.items!;
        expect(
            channelItems.filter((item) => item.checked === true).map((item) => item.key),
        ).toEqual(["channel-0"]);
    });
});

describe("勾选态与视图开关", () => {
    it("空白菜单里没有网格 / 控制器行 / 试听（它们是工具条上的常驻开关）", () => {
        const menu = buildEmptyMenu(input({ surface: "empty" }));
        expect(find(menu, "togglePreview")).toBeUndefined();
        expect(find(menu, "previewSettings")).toBeUndefined();
        for (const grid of MIDI_GRID_SIZE_CHOICES)
            expect(find(menu, `grid-${grid}`)).toBeUndefined();
        for (const lane of ["none", "velocity", "expression"]) {
            expect(find(menu, `lane-${lane}`)).toBeUndefined();
        }
    });

    it("鬼影 / MIDI 音符层两个开关反映当前值（跟随播放头已并入全局自动滚屏）", () => {
        const menu = buildEmptyMenu(
            input({
                surface: "empty",
                view: {
                    ghostNotes: true,
                    showMidiLayer: false,
                },
            }),
        );
        expect(find(menu, "toggleGhosts")!.checked).toBe(true);
        expect(find(menu, "toggleMidiLayer")!.checked).toBe(false);
    });

    it("角色子菜单勾选当前角色", () => {
        const menu = buildEmptyMenu(input({ surface: "empty", role: "pitch_reference" }));
        expect(find(menu, "rolePitchReference")!.checked).toBe(true);
        expect(find(menu, "roleMidiTake")!.checked).toBe(false);
    });
});

describe("菜单不解释原因", () => {
    it("没有任何条目带 hint（三个表面都查）", () => {
        for (const menu of [
            buildNoteMenu(input()),
            buildEmptyMenu(input({ surface: "empty" })),
            buildEmptyMenu(input({ surface: "empty", canWrite: false })),
        ]) {
            for (const entry of flatten(menu)) {
                expect(Object.keys(entry)).not.toContain("hint");
            }
        }
    });

    it("「粘贴到指针处」不显示 Ctrl+V（那个键执行的是另一个命令）", () => {
        const menu = buildEmptyMenu(input({ surface: "empty" }));
        const pasteAtPointer = find(menu, "pasteAtPointer")!;
        expect(pasteAtPointer.shortcut).toBeUndefined();
    });

    it("音符菜单的通道子菜单用「MIDI 通道」，不是试听过滤的文案", () => {
        const menu = buildNoteMenu(input());
        expect(find(menu, "setChannel")!.label).toBe("midi_note_channel");
    });

    it("空白菜单里没有「跟随播放头」（那是全局自动滚屏）", () => {
        const menu = buildEmptyMenu(input({ surface: "empty" }));
        expect(find(menu, "toggleFollow")).toBeUndefined();
    });
});

describe("按表面构建", () => {
    it("音符菜单不含视图/网格/试听/片段组", () => {
        const menu = buildNoteMenu(input());
        expect(find(menu, "toggleFollow")).toBeUndefined();
        expect(find(menu, "grid-1/16")).toBeUndefined();
        expect(find(menu, "previewSettings")).toBeUndefined();
        expect(find(menu, "role")).toBeUndefined();
    });

    it("空白菜单不含剪贴板以外的结构编辑", () => {
        const menu = buildEmptyMenu(input({ surface: "empty" }));
        expect(find(menu, "split")).toBeUndefined();
        expect(find(menu, "join")).toBeUndefined();
        expect(find(menu, "newNoteHere")).toBeDefined();
        expect(find(menu, "pasteAtPointer")).toBeDefined();
    });

    it("buildMidiMenu 按 surface 分派", () => {
        expect(keys(buildMidiMenu(input()))).toEqual(keys(buildNoteMenu(input())));
        expect(keys(buildMidiMenu(input({ surface: "empty" })))).toEqual(
            keys(buildEmptyMenu(input({ surface: "empty" }))),
        );
    });

    it("只读形态的空白菜单仍保留选择与视图", () => {
        const menu = buildEmptyMenu(
            input({
                surface: "empty",
                canWrite: false,
                caps: { ...input().caps, canWrite: false },
            }),
        );
        expect(find(menu, "newNoteHere")).toBeUndefined();
        expect(find(menu, "selectAll")).toBeDefined();
        expect(find(menu, "toggleGhosts")).toBeDefined();
    });
});

describe("片段内音符导航", () => {
    it("空白菜单里两条导航项都在，且快捷键来自传入的映射", () => {
        const menu = buildEmptyMenu(
            input({
                surface: "empty",
                noteCount: 3,
                shortcuts: { selectPreviousNote: "[", selectNextNote: "]" },
            }),
        );
        const previous = find(menu, "selectPreviousNote");
        const next = find(menu, "selectNextNote");
        expect(previous).toBeDefined();
        expect(next).toBeDefined();
        expect(previous!.shortcut).toBe("[");
        expect(next!.shortcut).toBe("]");
    });

    it("片段里没有音符时两条导航项禁用（不是消失）", () => {
        const menu = buildEmptyMenu(input({ surface: "empty", noteCount: 0 }));
        expect(find(menu, "selectPreviousNote")!.disabled).toBe(true);
        expect(find(menu, "selectNextNote")!.disabled).toBe(true);
    });
});

/*
 * ★ 2026-12-08：菜单**形状**（I16 / §9.5）。
 *
 * 用户报告的第 2 条是"上下文菜单太长了"。这三条断言把"长度"变成可检查的事实：
 * 顶层项数有上限、子菜单至少两项、层级不超过两层（值域除外）。
 */
describe("菜单形状（G-MENU-SHAPE）", () => {
    const TREE_SURFACES = ["note", "empty", "menuBar"] as const;

    /** 树的深度（子菜单 = 2；值域子菜单里的值不算一层）。 */
    function depth(nodes: readonly MidiMenuNode[]): number {
        let deepest = 1;
        for (const node of nodes) {
            if (node.kind !== "submenu") continue;
            deepest = Math.max(deepest, 1 + depth(node.members));
        }
        return deepest;
    }

    it("每个表面的顶层项数不超过上限", () => {
        for (const surface of TREE_SURFACES) {
            const nodes = midiMenuTree(
                surface,
                input({ surface: surface === "menuBar" ? "note" : surface }),
            );
            expect(nodes.length, surface + " 的顶层项数").toBeLessThanOrEqual(
                MIDI_MENU_TOP_LIMIT[surface],
            );
            // 上限不是"刚好够用"：至少要有一项，否则这张菜单是空的。
            expect(nodes.length, surface + " 至少一项").toBeGreaterThan(0);
        }
    });

    it("每个子菜单至少两项（只有一项时已被提升到父级）", () => {
        for (const surface of TREE_SURFACES) {
            const nodes = midiMenuTree(
                surface,
                input({ surface: surface === "menuBar" ? "note" : surface }),
            );
            for (const node of nodes) {
                // 值域节点不是子菜单：它自己展开成 16 个取值（见 VALUE_SUBMENUS）。
                if (node.kind !== "submenu") continue;
                expect(node.members.length, surface + "/" + node.submenu).toBeGreaterThanOrEqual(2);
            }
        }
    });

    it("层级不超过两层（除值域外）", () => {
        for (const surface of TREE_SURFACES) {
            const nodes = midiMenuTree(
                surface,
                input({ surface: surface === "menuBar" ? "note" : surface }),
            );
            expect(depth(nodes), surface + " 的深度").toBeLessThanOrEqual(2);
        }
    });

    it("G-MENU-LIMITS：上限是设计常量，不是「刚好等于当前项数」", () => {
        expect(MIDI_MENU_TOP_LIMIT).toEqual({ note: 10, empty: 7, menuBar: 12 });
        for (const surface of TREE_SURFACES) {
            const nodes = midiMenuTree(
                surface,
                input({ surface: surface === "menuBar" ? "note" : surface }),
            );
            expect(nodes.length, surface).toBeLessThanOrEqual(MIDI_MENU_TOP_LIMIT[surface]);
        }
    });

    it("渲染出的菜单同样满足上限（拍平后顶层就是顶层）", () => {
        const note = buildNoteMenu(input());
        expect(note.length).toBeLessThanOrEqual(MIDI_MENU_TOP_LIMIT.note);
        const empty = buildEmptyMenu(input({ surface: "empty" }));
        expect(empty.length).toBeLessThanOrEqual(MIDI_MENU_TOP_LIMIT.empty);
        // 子菜单容器带 items，顶层命令不带；值域容器展开成 16 个通道。
        for (const entry of note) {
            if (!entry.items) continue;
            if (entry.key === "setChannel") expect(entry.items).toHaveLength(16);
            else expect(entry.items.length).toBeGreaterThanOrEqual(2);
        }
    });
});

/*
 * ★ 2026-12-08：勾选态读"整批共同值"（F-21 / G-COMMON-CHECK）。
 *
 * 勾选态问的是"这一批是不是都在通道 3"，不是"唯一那一枚是不是通道 3"。
 * 旧实现只有 single，于是选中 3 枚同通道音符时通道子菜单一个勾都没有。
 */
describe("多选同值的勾选（G-COMMON-CHECK）", () => {
    it("两枚同通道音符：通道子菜单勾住该通道", () => {
        const menu = buildNoteMenu(
            input({
                selectionCount: 2,
                single: null,
                common: { channel: 3, muted: false },
            }),
        );
        expect(
            find(menu, "setChannel")!
                .items!.filter((item) => item.checked === true)
                .map((item) => item.key),
        ).toEqual(["channel-3"]);
    });

    it("混合通道：一个都不勾（common 的 channel 为 null）", () => {
        const menu = buildNoteMenu(
            input({
                selectionCount: 2,
                single: null,
                selectionMixed: { pitch: false, channel: true, velocity: false, muted: false },
                common: { channel: null, muted: false },
            }),
        );
        expect(find(menu, "setChannel")!.items!.every((item) => item.checked !== true)).toBe(true);
    });

    it("倒放 / Loop 片段：收口到内容被禁用（与末端手柄同一判据）", () => {
        const menu = buildNoteMenu(input({ itemResizable: false }));
        expect(find(menu, "fitLength")!.disabled).toBe(true);
        expect(find(buildNoteMenu(input()), "fitLength")!.disabled).toBe(false);
    });

    it("整批静音时 Mute 带勾，部分静音时不带", () => {
        const allMuted = buildNoteMenu(
            input({ selectionCount: 2, single: null, common: { channel: 0, muted: true } }),
        );
        expect(find(allMuted, "mute")!.checked).toBe(true);
        const someMuted = buildNoteMenu(
            input({
                selectionCount: 2,
                single: null,
                selectionMixed: { pitch: false, channel: false, velocity: false, muted: true },
                common: { channel: 0, muted: null },
            }),
        );
        expect(find(someMuted, "mute")!.checked).toBe(false);
    });
});

/*
 * ★ 2026-12-08：只读 take 上角色项整体消失（F-22 / G-READONLY-ROLE）。
 */
describe("只读 take 的角色项（G-READONLY-ROLE）", () => {
    const READONLY_CAPS = {
        canWrite: false,
        canCopyMidi: true,
        canExportMidi: true,
        canOpenHostEditor: false,
        canChangeRole: false,
        canShowInfo: true,
        canExtractPitchReference: false,
    };

    it("音符菜单没有音高参考子菜单（角色 / 提取 / 设置都写）", () => {
        const menu = buildNoteMenu(input({ canWrite: false, caps: READONLY_CAPS }));
        expect(find(menu, "pitchReference")).toBeUndefined();
        expect(find(menu, "roleMidiTake")).toBeUndefined();
        expect(find(menu, "rolePitchReference")).toBeUndefined();
        expect(find(menu, "extractFromSelection")).toBeUndefined();
    });

    it("空白菜单同样没有（角色是写入，不是视图）", () => {
        const menu = buildEmptyMenu(
            input({ surface: "empty", canWrite: false, caps: READONLY_CAPS }),
        );
        expect(find(menu, "pitchReference")).toBeUndefined();
        expect(find(menu, "rolePitchReference")).toBeUndefined();
        expect(find(menu, "pitchReferenceSettings")).toBeUndefined();
    });

    it("可写形态下这些项都在（否则上面两条断言是空的）", () => {
        // 角色两条只住在空白菜单；提取两条只住在音符菜单 / 菜单栏。
        const note = buildNoteMenu(input());
        expect(find(note, "pitchReference")).toBeDefined();
        expect(find(note, "extractFromSelection")).toBeDefined();
        const empty = buildEmptyMenu(input({ surface: "empty" }));
        expect(find(empty, "pitchReference")).toBeDefined();
        expect(find(empty, "rolePitchReference")).toBeDefined();
    });
});

/*
 * ★ 2026-12-08：草稿态不显示片段级命令（F-06 / G-DRAFT-CAPS）。
 *
 * 空编辑器里右键曾经能看到"角色 ▸ 音高参考""复制 MIDI""导出 MIDI""信息"，
 * 点下去**静默不动** —— 草稿还没有 clip。I8：能力不可用 ⇒ 整项消失。
 */
describe("草稿态的能力位（G-DRAFT-CAPS）", () => {
    const DRAFT_CAPS = {
        canWrite: true,
        canCopyMidi: false,
        canExportMidi: false,
        canOpenHostEditor: false,
        canChangeRole: false,
        canShowInfo: false,
        canExtractPitchReference: false,
    };

    it("空白菜单没有角色 / 复制 MIDI / 导出 / 信息", () => {
        const menu = buildEmptyMenu(input({ surface: "empty", caps: DRAFT_CAPS }));
        expect(find(menu, "roleMidiTake")).toBeUndefined();
        expect(find(menu, "rolePitchReference")).toBeUndefined();
        expect(find(menu, "pitchReferenceSettings")).toBeUndefined();
        expect(find(menu, "copyMidiToClipboard")).toBeUndefined();
        expect(find(menu, "exportMidi")).toBeUndefined();
        expect(find(menu, "midiInfo")).toBeUndefined();
        // 整个"片段"子菜单随之消失（没有成员就不该留一个空箭头）。
        expect(find(menu, "clip")).toBeUndefined();
    });

    it("空白菜单仍然可编辑：在此粘贴 / 在此新建 / 全选 / 鬼影", () => {
        const menu = buildEmptyMenu(input({ surface: "empty", caps: DRAFT_CAPS }));
        expect(find(menu, "newNoteHere")).toBeDefined();
        expect(find(menu, "pasteAtPointer")).toBeDefined();
        expect(find(menu, "selectAll")).toBeDefined();
        expect(find(menu, "toggleGhosts")).toBeDefined();
    });
});
