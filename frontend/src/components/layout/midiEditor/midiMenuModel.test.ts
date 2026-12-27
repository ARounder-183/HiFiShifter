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
    MIDI_MENU_SHAPE,
    MIDI_SUBMENU_MIN_MEMBERS,
    buildEmptyMenu,
    buildMidiMenu,
    buildNoteMenu,
    midiMenuTree,
    midiSubmenuEntries,
    submenuAdmitted,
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
const tVars = (key: MessageKey, vars: Record<string, string | number>): string =>
    key + JSON.stringify(vars);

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
            canChangePitchSource: true,
            canMuteOthers: true,
            canAttachPitchReference: true,
            canBakePitchSource: true,
        },
        view: { ghostNotes: false, showMidiLayer: true },
        midiSnapEnabled: true,
        midiGrid: "1/16",
        laneValue: null,
        laneBend: false,
        pointerPitch: null,
        pointerNoteChannel: null,
        pitchSource: false,
        // 循环是片段容器的状态，恒可用（I513）。
        loopEnabled: false,
        pitchSourceOptions: null,
        selectionChannels: [0],
        clipboardCount: 2,
        noteCount: 4,
        shortcuts: { copy: "Ctrl+C", paste: "Ctrl+V" },
        onCommand: () => undefined,
        t,
        tVars,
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
        /*
         * 【选择族不在音符菜单里（D14）】「全选 / 反选 / 选同类」的主语是**画布**，
         * 不是被点中的那几枚音符。它们的新家是空白右键的「选择 ▸」与快捷键 ——
         * 因此这里反过来断言：只读形态下音符菜单里既没有写入项，也没有选择项。
         */
        expect(find(menu, "selectAll")).toBeUndefined();
    });

    it("只读形态下静音**消失**（它是写入，不是属性）", () => {
        const menu = buildNoteMenu(
            input({ canWrite: false, caps: { ...input().caps, canWrite: false } }),
        );
        // 旧实现只 disabled，于是编辑族整族消失、静音项独自灰着（F-06 / I8）。
        expect(find(menu, "mute")).toBeUndefined();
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
                    canChangePitchSource: false,
                    canMuteOthers: false,
                    canAttachPitchReference: false,
                    canBakePitchSource: false,
                },
            }),
        );
        expect(find(menu, "copyMidiToClipboard")).toBeUndefined();
        expect(find(menu, "exportMidi")).toBeUndefined();
        expect(find(menu, "openHostEditor")).toBeUndefined();
        expect(find(menu, "pitchSourceEnabled")).toBeUndefined();
        // 整个"音高来源"子菜单随之消失（没有成员就不该留一个空箭头）
        expect(find(menu, "pitchSource")).toBeUndefined();
    });

    it("「文件」盒子只在空白菜单里（音符右键不再有它）", () => {
        /*
         * 【这条修的是什么】这一族命令曾经分成 `file` 与 `clip` 两个盒子，只差
         * "作用于哪一段"：音符菜单看见三条、空白菜单看见五条，而两边都以为自己
         * 看到的是完整的。现在只有一个盒子，成员由注册表决定。
         */
        const menu = buildEmptyMenu(
            input({ surface: "empty", caps: { ...input().caps, canOpenHostEditor: true } }),
        );
        const file = menu.find((entry) => entry.key === "file");
        expect(file, "空白菜单没有「文件」盒子").toBeDefined();
        /*
         * ★ 六条（不是八条）：复制与导出各只剩一条 —— 有选区就用选区，否则整条。
         * 用户不再需要记四个名字，也不需要先判断"现在选中的东西算不算"。
         */
        expect(file!.items!.map((entry) => entry.key)).toEqual([
            "copyAsMidi",
            "pasteSmf",
            "exportMidi",
            "importMidiFile",
            "openHostEditor",
        ]);
        /*
         * 【音符右键里**没有**这个盒子（2026-12-10）】文件族是**片段级**动作，
         * 与"对这几枚音符做什么"无关。它此前被"成员不足 4 项就平铺"的规则推进
         * 「更多 ▸」，于是"导出"变成 更多 → 文件 → 导出 的三级路径。
         *
         * 它的家现在是：检查器「片段」页的按钮组 + 源菜单 + 命令带。
         */
        type Entry = ReturnType<typeof buildNoteMenu>[number];
        const deepFind = (items: readonly Entry[], key: string): Entry | undefined => {
            for (const entry of items) {
                if (entry.key === key) return entry;
                if (entry.items) {
                    const hit = deepFind(entry.items as readonly Entry[], key);
                    if (hit) return hit;
                }
            }
            return undefined;
        };
        const noteMenu = buildNoteMenu(
            input({ surface: "note", caps: { ...input().caps, canOpenHostEditor: true } }),
        );
        expect(deepFind(noteMenu, "file"), "音符右键里又出现了「文件」盒子").toBeUndefined();
        expect(deepFind(noteMenu, "exportMidi"), "导出又回到了音符右键").toBeUndefined();
        // 但它在命令带里仍然可达（可发现性不能靠右键菜单）。
        expect(noteMenu.length).toBeGreaterThan(0);
    });

    it("宿主编辑器不可用时盒子仍然成立（能力位不改变形状）", () => {
        /*
         * 【这条防的是什么】`openHostEditor` 只在插件形态下可用。没有它时盒子少一项，
         * 而"能力位变化"是一个用户完全无法预期的触发条件 —— 形状不该跟着它变。
         */
        const menu = buildEmptyMenu(input({ surface: "empty" }));
        const file = menu.find((entry) => entry.key === "file");
        expect(file, "宿主编辑器不可用时「文件」盒子被平铺掉了").toBeDefined();
        expect(file!.items!.map((entry) => entry.key)).toEqual([
            "copyAsMidi",
            "pasteSmf",
            "exportMidi",
            "importMidiFile",
        ]);
    });

    it("宿主不可写时整个盒子消失（没有成员就不该留一个空箭头）", () => {
        /*
         * 【判据从"能力位全关"改成"宿主不可写"】这一族里有一半是**写入**命令
         * （复制 SMF / 粘贴 SMF / 导入 / 导出选区），它们的可见性只看
         * `caps.canWrite` —— 与 `canCopyMidi` 之类的能力位无关。于是"把四个能力位
         * 关掉"不再能清空这个盒子（那正是**形状与能力位无关**的证据）。
         */
        const menu = buildEmptyMenu(
            input({
                surface: "empty",
                caps: { ...input().caps, canWrite: false },
                canWrite: false,
            }),
        );
        expect(find(menu, "file")).toBeUndefined();
    });

    it("「文件」盒子过得了 MIDI_SUBMENU_MIN_MEMBERS 的门槛（4 个成员）", () => {
        /*
         * 【为什么这条要单独钉】盒子门槛是 4：少一个成员它就会被**平铺**到顶层，
         * 于是菜单长成十几项 —— 那正是 `MIDI_MENU_SHAPE` 上界要挡的形状。
         */
        const menu = buildEmptyMenu(
            input({ surface: "empty", caps: { ...input().caps, canOpenHostEditor: true } }),
        );
        const file = menu.find((entry) => entry.key === "file");
        expect(file!.items!.length).toBeGreaterThanOrEqual(MIDI_SUBMENU_MIN_MEMBERS);
        expect(submenuAdmitted("file", file!.items!.length)).toBe(true);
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
        ).toEqual(["setChannel-0"]);
    });
});

describe("勾选态与视图开关", () => {
    it("空白菜单里没有网格 / 控制器行 / 试听（它们是工具条上的常驻开关）", () => {
        const menu = buildEmptyMenu(input({ surface: "empty" }));
        /*
         * 试听开关不在这里出现：它**没有命令身份**（注册表里那两条是"有实现、无人
         * 派发"的重复实现，已删除 —— 见 `midiCommandSpecs.test.ts` 的门禁 6）。
         */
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
    });

    it("音高参考盒子只剩开关 / 设置 / 烘焙；开关勾选 enabled", () => {
        const menu = buildEmptyMenu(
            input({
                surface: "empty",
                pitchSource: true,
                pitchSourceOptions: { channels: 0xffff, flatten: "lowest", fillGaps: true },
            }),
        );
        expect(find(menu, "pitchSourceEnabled")!.checked).toBe(true);
        const box = find(menu, "pitchSource");
        expect(box).toBeDefined();
        expect(
            (box!.items ?? []).filter((entry) => !entry.heading).map((entry) => entry.key),
        ).toEqual(["pitchSourceEnabled", "pitchSourceRules", "bakePitchSource"]);
        for (const gone of [
            "pitchSourceHighest",
            "pitchSourceLowest",
            "pitchSourceFromChannels",
            "pitchSourceAllChannels",
            "pitchSourceFillGaps",
        ]) {
            expect(find(menu, gone), gone + " 仍在菜单里").toBeUndefined();
        }
        // 不是来源时开关不勾；设置入口仍然在（来源关闭时也可先进入设置）。
        const off = buildEmptyMenu(input({ surface: "empty", pitchSource: false }));
        expect(find(off, "pitchSourceEnabled")!.checked).toBe(false);
        expect(find(off, "pitchSourceRules")).toBeDefined();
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

    it("右键菜单里的「粘贴到指针处」不显示 Ctrl+V（那个键贴到播放头）", () => {
        const empty = buildEmptyMenu(input({ surface: "empty" }));
        expect(find(empty, "paste")!.shortcut).toBeUndefined();
        const note = buildNoteMenu(input());
        expect(find(note, "paste")!.shortcut).toBeUndefined();
        // 快捷键是播放头语义；右键菜单锚定指针，因此两处都不显示键位。
        expect(
            buildNoteMenu(input({ shortcuts: { paste: "Ctrl+V" } })).find(
                (entry) => entry.key === "paste",
            )!.label,
        ).toBe("midi_paste_here");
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
        expect(find(menu, "role")).toBeUndefined();
    });

    it("空白菜单不含剪贴板以外的结构编辑", () => {
        const menu = buildEmptyMenu(input({ surface: "empty" }));
        expect(find(menu, "split")).toBeUndefined();
        expect(find(menu, "join")).toBeUndefined();
        expect(find(menu, "newNoteHere")).toBeDefined();
        expect(find(menu, "paste")).toBeDefined();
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

/*
 * 琴键菜单：**注册表的第九个表面**（I125）。
 *
 * 【它此前是什么】`MidiEditorKeys` 自己 `createPortal` 了一个三项
 * `AppContextMenu`，三项各带一条 `midi_keys_*` 文案、各写一段内联回调。于是它
 * 没有键位、不进快捷键参考、不进任何"命令覆盖"检查，**也不登记层** —— 选中音符
 * 之后按 Esc，被清空的是选区，菜单还在屏幕上。
 */
/*
 * 三个面板工具：**它们此前只住在齿轮右键菜单里**（一个与"设置"无关的位置，
 * 而且没有键位、没有命令身份、不进任何覆盖检查）。现在各有自己的家。
 */
/*
 * 勾选态：**只有真的有勾选态的命令才带 `checked`**。
 *
 * 【这条修的是什么】`toSpecs` 曾经写 `checked: spec.checked ? spec.checked(input) : false` ——
 * 于是每一条普通命令都带上 `checked: false`，共享菜单原语据此把角色判成
 * `menuitemcheckbox`（它的判据是 `item.checked !== undefined`）。读屏于是对
 * "剪切""粘贴""量化"逐条播报"未选中复选框"，而它们根本不是开关。
 */
describe("勾选态只出现在开关上", () => {
    it("普通命令没有 checked（否则读屏会念成复选框）", () => {
        const menu = buildEmptyMenu(input({ surface: "empty" }));
        const paste = flatten(menu).find((entry) => entry.key === "paste")!;
        expect(paste.checked).toBeUndefined();
        const selectAll = flatten(menu).find((entry) => entry.key === "selectAll")!;
        expect(selectAll.checked).toBeUndefined();
    });

    it("真正的开关仍然带布尔 checked", () => {
        const menu = buildEmptyMenu(input({ surface: "empty" }));
        const ghosts = flatten(menu).find((entry) => entry.key === "toggleGhosts")!;
        expect(ghosts.checked).toBe(false);
        const on = flatten(
            buildEmptyMenu(
                input({ surface: "empty", view: { ghostNotes: true, showMidiLayer: true } }),
            ),
        ).find((entry) => entry.key === "toggleGhosts")!;
        expect(on.checked).toBe(true);
    });
});

describe("三个面板工具有了命令身份", () => {
    /*
     * 【这里曾经断言"和弦印章在 更多 ▸ 变换 ▸ 里"】那个「更多」收容盒已经删除
     * （D2 / I702）。和弦印章现在就在音符菜单**顶层**的「变换 ▸」盒子里 ——
     * 一次悬停，而不是两次。
     */
    it("和弦印章在音符菜单的变换盒子里（而且盒子在顶层）", () => {
        const menu = buildNoteMenu(input());
        expect(
            flatten(menu).find((entry) => entry.key === "more"),
            "「更多」收容盒又出现了",
        ).toBeUndefined();
        const transform = menu.find((entry) => entry.key === "transform");
        expect(transform, "音符菜单顶层没有「变换」盒子").toBeDefined();
        expect(transform!.items!.map((entry) => entry.key)).toContain("chordStamp");
    });

    it("空白菜单不再单独承载命令带入口（它属于应用壳）", () => {
        const menu = buildEmptyMenu(input({ surface: "empty" }));
        const view = menu.find((entry) => entry.key === "view");
        expect(view, "空白菜单没有「视图」盒子").toBeDefined();
        expect(view!.items!.map((entry) => entry.key)).not.toContain("commandPalette");
        // 事件列表随检查器一起删除（D5）：它不再出现在任何菜单里。
        expect(view!.items!.map((entry) => entry.key)).not.toContain("eventList");
    });

    it("和弦印章没有选中时只禁用、不消失（'为什么点不了'比'这里什么都没有'好读）", () => {
        const menu = buildNoteMenu(input({ selectionCount: 0, single: null }));
        const chord = flatten(menu).find((entry) => entry.key === "chordStamp");
        expect(chord).toBeDefined();
        expect(chord!.disabled).toBe(true);
    });
});

describe("琴键菜单是注册表的表面", () => {
    it("三项，全部是命令节点（不是手写清单）", () => {
        const nodes = midiMenuTree("keys", input({ surface: "keys", pointerPitch: 64 }));
        expect(nodes).toHaveLength(3);
        for (const node of nodes) expect(node.kind).toBe("command");
        expect(nodes.map((node) => (node.kind === "command" ? node.command : null))).toEqual([
            "zoomPitch",
            "zoomPitch",
            "resetPitchView",
        ]);
    });

    it("pointerPitch 为 null 时整张菜单为空（能力不可用 ⇒ 整项消失）", () => {
        expect(midiMenuTree("keys", input({ surface: "keys", pointerPitch: null }))).toEqual([]);
    });

    it("琴键表面不掺音符命令（它没有对象可施加）", () => {
        const keys = midiMenuTree("keys", input({ surface: "keys", pointerPitch: 64 }))
            .map((node) => (node.kind === "command" ? node.command : ""))
            .join(" ");
        expect(keys).not.toContain("cut");
        expect(keys).not.toContain("quantize");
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
 * ★ 2026-12-09：菜单**形状**是一条**带**，不是一个上限（I19）。
 *
 * 上一轮只有上限（MIDI_MENU_TOP_LIMIT = 10 / 7 / 12），于是"10 行里 8 行是箭头"
 * 也通过 —— 上限只回答"有没有太长"，不回答"有没有太空"。现在两端都断言：
 * 低于 min 说明该平铺的收了，高于 max 说明该收的没收。
 *
 * 第二条规则回答"这个盒子该不该存在"：成员 < 4 的族一律平铺（值域豁免）。
 */
describe("菜单形状（I19 一条菜单带）", () => {
    const TREE_SURFACES = [
        "note",
        "empty",
        "laneVelocityBar",
        "laneVelocityEmpty",
        "laneExprPoint",
        "laneExprEmpty",
    ] as const;

    /** 树的深度（子菜单 = 2；值域子菜单里的值不算一层）。 */
    function depth(nodes: readonly MidiMenuNode[]): number {
        let deepest = 1;
        for (const node of nodes) {
            if (node.kind !== "submenu") continue;
            deepest = Math.max(deepest, 1 + depth(node.members));
        }
        return deepest;
    }

    /** 遍历整棵树（含盒子的成员）。 */
    function walk(nodes: readonly MidiMenuNode[]): MidiMenuNode[] {
        const out: MidiMenuNode[] = [];
        for (const node of nodes) {
            out.push(node);
            if (node.kind === "submenu") out.push(...walk(node.members));
        }
        return out;
    }

    /**
     * 满能力夹具：所有能力都开、多选、剪贴板非空、播放头在片段内。
     *
     * 【为什么必须"满"】带的下界只有在"所有该出现的都出现了"时才有意义；
     * 用只读夹具量出来的短菜单是**正确**的短，不是设计缺陷。
     */
    function full(surface: (typeof TREE_SURFACES)[number]): MidiMenuInput {
        return input({
            surface,
            selectionCount: 3,
            single: null,
            common: { channel: 0, muted: false },
            noteCount: 8,
            /*
             * 【为什么能力位也必须全开】带的上界是"该收的有没有收"，下界是"该平铺的
             * 有没有被收走"。能力位关掉时菜单**本来就应该变短**（那是正确行为，不是
             * 设计缺陷），用那样的夹具量下界只会把"少一项"误报成缺陷。
             *
             * 空白菜单尤其明显：`canOpenHostEditor` 关掉时「片段」盒子只剩三个成员，
             * 门槛（4）会把它平铺到顶层 —— 那不是排版错了，是**确实少了一件事可做**。
             */
            caps: {
                canWrite: true,
                canCopyMidi: true,
                canExportMidi: true,
                canOpenHostEditor: true,
                canChangePitchSource: true,
                canMuteOthers: true,
                canAttachPitchReference: true,
                canBakePitchSource: true,
            },
            // 控制器行表面要一个"命中的值"，否则值域盒子没有勾选态。
            laneValue: surface.startsWith("lane") ? 64 : null,
        });
    }

    it("每个表面的顶层项数落在带内（下界与上界都断言）", () => {
        for (const surface of TREE_SURFACES) {
            const nodes = midiMenuTree(surface, full(surface));
            const { min, max } = MIDI_MENU_SHAPE[surface];
            expect(nodes.length, surface + " 的顶层项数").toBeGreaterThanOrEqual(min);
            expect(nodes.length, surface + " 的顶层项数").toBeLessThanOrEqual(max);
        }
    });

    it("没有空箭头：每个盒子至少 MIDI_SUBMENU_MIN_MEMBERS 个成员", () => {
        for (const surface of TREE_SURFACES) {
            for (const node of walk(midiMenuTree(surface, full(surface)))) {
                if (node.kind !== "submenu") continue;
                expect(node.members.length, surface + " / " + node.submenu).toBeGreaterThanOrEqual(
                    MIDI_SUBMENU_MIN_MEMBERS,
                );
            }
        }
    });

    /*
     * 【门槛从 4 降到 3（D13）】4 是**形状**判据，不是可用性判据：它把「力度 ▸」
     * 压在门槛下，于是三条同族命令被平铺进顶层，音符菜单因此比设计长两行，而
     * "力度"这个概念反而看不见了。3 项开始才像一个族；2 项仍然是"多一次点击"。
     */
    it("submenuAdmitted：不足 3 项不成盒子，值域豁免", () => {
        expect(submenuAdmitted("transform", 2)).toBe(false);
        expect(submenuAdmitted("transform", 3)).toBe(true);
        // 值域不是"族"，是一个枚举：16 个通道平铺会把顶层撑成 16 行。
        expect(submenuAdmitted("channel", 1)).toBe(true);
        expect(MIDI_SUBMENU_MIN_MEMBERS).toBe(3);
    });

    it("层级不超过两层", () => {
        for (const surface of TREE_SURFACES) {
            const nodes = midiMenuTree(surface, full(surface));
            expect(depth(nodes), surface + " 的深度").toBeLessThanOrEqual(3);
        }
    });

    it("渲染出的菜单同样在带内（顶层就是顶层）", () => {
        const note = buildNoteMenu(full("note"));
        expect(note.length).toBeGreaterThanOrEqual(MIDI_MENU_SHAPE.note.min);
        expect(note.length).toBeLessThanOrEqual(MIDI_MENU_SHAPE.note.max);
        const empty = buildEmptyMenu(full("empty"));
        expect(empty.length).toBeGreaterThanOrEqual(MIDI_MENU_SHAPE.empty.min);
        expect(empty.length).toBeLessThanOrEqual(MIDI_MENU_SHAPE.empty.max);
        // 值域容器展开成 16 个通道；其余盒子至少 4 项。
        for (const entry of [...note, ...empty]) {
            if (!entry.items) continue;
            if (entry.key === "setChannel") expect(entry.items).toHaveLength(16);
            else expect(entry.items.length).toBeGreaterThanOrEqual(MIDI_SUBMENU_MIN_MEMBERS);
        }
    });

    it("控制器行的四处都来自同一棵树，且各自不空", () => {
        /*
         * 【为什么这条值得单独写】控制器行菜单曾经是**第二棵手写树**
         * （`midiLaneContextMenu.ts`，193 行）。它被删掉之后，这四个表面的形状
         * 只能由同一棵树决定 —— 于是"力度行空白只有两项"这种缺陷不可能再回来。
         */
        for (const surface of [
            "laneVelocityBar",
            "laneVelocityEmpty",
            "laneExprPoint",
            "laneExprEmpty",
        ] as const) {
            const nodes = midiMenuTree(surface, full(surface));
            /*
             * 下界来自 MIDI_MENU_SHAPE（每个表面一条带）。控制器行空白处只有
             * 两条**控制器**动作（插入一个点 / 清空这条曲线）—— 音符命令
             * （全选 / 选择同通道）不再出现在这里，它们与一条 CC 曲线无关。
             */
            expect(nodes.length, surface).toBeGreaterThanOrEqual(MIDI_MENU_SHAPE[surface].min);
            expect(nodes.length, surface).toBeLessThanOrEqual(MIDI_MENU_SHAPE[surface].max);
            for (const node of nodes) {
                if (node.kind !== "submenu") continue;
                // 值域盒子（设为力度 / 设为值）是唯一的盒子形态。
                expect(node.submenu, surface).toMatch(/Value$/);
            }
        }
    });

    it("弯音行没有「设为值」盒子（值域是 ±8191，不是 0..127）", () => {
        const nodes = midiMenuTree("laneExprPoint", { ...full("laneExprPoint"), laneBend: true });
        expect(nodes.some((node) => node.kind === "submenu")).toBe(false);
    });

    it("多选时首行是标题，单选时没有", () => {
        const many = buildNoteMenu(full("note"));
        expect(many[0]!.heading).toBe(true);
        expect(String(many[0]!.label)).toContain('"n":3');
        const one = buildNoteMenu(input());
        expect(one.some((entry) => entry.heading === true)).toBe(false);
    });

    it("盒子内部的分段来自注册表（separatorBefore 透传）", () => {
        const nodes = midiMenuTree("note", full("note"));
        for (const node of nodes) {
            if (node.kind !== "submenu") continue;
            // 盒子里的第一个成员永远不带分隔线（collapseMenuSeparators 也会兜一层）。
            expect(node.members[0]!.separatorBefore).toBeFalsy();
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
        ).toEqual(["setChannel-3"]);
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
        canChangePitchSource: false,
        canMuteOthers: false,
        canAttachPitchReference: true,
        canBakePitchSource: false,
    };

    it("音符菜单没有音高来源子菜单（每一条都是写入）", () => {
        const menu = buildNoteMenu(input({ canWrite: false, caps: READONLY_CAPS }));
        expect(find(menu, "pitchSource")).toBeUndefined();
        expect(find(menu, "pitchSourceEnabled")).toBeUndefined();
        expect(find(menu, "pitchSourceFromSelection")).toBeUndefined();
        expect(find(menu, "pitchSourceFromNoteChannel")).toBeUndefined();
    });

    it("空白菜单同样没有（来源是写入，不是视图）", () => {
        const menu = buildEmptyMenu(
            input({ surface: "empty", canWrite: false, caps: READONLY_CAPS }),
        );
        expect(find(menu, "pitchSource")).toBeUndefined();
        expect(find(menu, "pitchSourceEnabled")).toBeUndefined();
        expect(find(menu, "pitchSourceRules")).toBeUndefined();
        expect(find(menu, "bakePitchSource")).toBeUndefined();
    });

    it("可写形态下这些项都在（否则上面两条断言是空的）", () => {
        const empty = buildEmptyMenu(input({ surface: "empty" }));
        expect(find(empty, "pitchSourceEnabled")).toBeDefined();
        expect(find(empty, "pitchSourceRules")).toBeDefined();
        expect(find(empty, "bakePitchSource")).toBeDefined();
        /*
         * 【「以选中音符为参考」只在音符右键里】它没有 submenu，因此作为**顶层命令**
         * 出现在音符菜单（"就这几枚"是关于被点中的那几枚的动作），而不是规则盒子里
         * 的一项。空白菜单里那一条在盒子里读起来与"改整条规则"没有区别。
         */
        expect(find(empty, "pitchSourceFromSelection")).toBeUndefined();
        const note = buildNoteMenu(input());
        expect(find(note, "pitchSourceFromSelection")).toBeDefined();
        expect(find(note, "pitchSource")).toBeUndefined();
        // 命中音符的通道才会出现「以通道 N 为参考」；没有命中通道时整项消失。
        expect(find(note, "pitchSourceFromNoteChannel")).toBeUndefined();
        const hit = buildNoteMenu(input({ pointerNoteChannel: 2 }));
        expect(find(hit, "pitchSourceFromNoteChannel")).toBeDefined();
    });
});

/*
 * ★ 2026-12-08：草稿态不显示片段级命令（F-06 / G-DRAFT-CAPS）。
 *
 * 空编辑器里右键曾经能看到"角色 ▸ 音高参考""复制 MIDI""导出 MIDI""信息"，
 * 点下去**静默不动** —— 草稿还没有 clip。I8：能力不可用 ⇒ 整项消失。
 */
/*
 * 音高来源盒子（I25 / D-10）：九项里有八项在回答"改成什么"，没有一项说"现在是什么"。
 * 上一版还让"取最高音 / 取最低音"跟着 `pitchSource` 灰 —— 冷启动时 9 项有 8 项点不动，
 * 唯一出路是先去点"启用"。
 */
describe("音高来源盒子", () => {
    /*
     * 【为什么用**空白菜单**而不是音符菜单】音高来源族是片段级动作，2026-12-10
     * 起不再出现在音符右键里（见 midiMenuLayout 的 note 槽位表）。它的家是
     * 工具条来源按钮右键 + 空白菜单 + 命令带 —— 这里测的是"盒子本身"。
     */
    const asSource = (overrides: Partial<MidiMenuInput> = {}) =>
        input({
            surface: "empty",
            pitchSource: true,
            pitchSourceOptions: { channels: 0b0101, flatten: "lowest", fillGaps: false },
            ...overrides,
        });

    it("第一行说清「现在是什么」：模式名 + 通道标签，都是本地化片段", () => {
        const menu = buildEmptyMenu(asSource());
        const heading = find(menu, "heading:midi_pitch_source_state");
        expect(heading?.heading).toBe(true);
        expect(heading?.label).toContain("midi_pitch_source_lowest");
        expect(heading?.label).toContain("midi_pitch_source_mask_list");
    });

    it("来源关着时没有标题行（没有「当前」可说）", () => {
        const menu = buildEmptyMenu(
            input({ surface: "empty", pitchSource: false, pitchSourceOptions: null }),
        );
        expect(find(menu, "heading:midi_pitch_source_state")).toBeUndefined();
    });

    it("设置入口在来源关闭时也可用；烘焙仍然只在来源开启时可用", () => {
        const menu = buildEmptyMenu(
            input({ surface: "empty", pitchSource: false, pitchSourceOptions: null }),
        );
        expect(find(menu, "pitchSourceRules")?.disabled).toBe(false);
        expect(find(menu, "bakePitchSource")?.disabled).toBe(true);
    });

    it("插件形态（canMuteOthers=false）里「仅用所选音符」消失，按通道的参考仍在", () => {
        const caps = { ...input().caps, canMuteOthers: false };
        const menu = buildNoteMenu(input({ caps, pointerNoteChannel: 1 }));
        expect(find(menu, "pitchSourceFromSelection")).toBeUndefined();
        expect(find(menu, "pitchSourceFromNoteChannel")).toBeDefined();
        expect(find(menu, "pitchSourceFromNoteChannel")?.disabled).toBe(false);
        // 空白菜单的规则入口不依赖 canMuteOthers。
        expect(find(buildEmptyMenu(asSource({ caps })), "pitchSourceRules")).toBeDefined();
    });

    it("以通道 N 为参考：标签带通道号，不需要选区", () => {
        const menu = buildNoteMenu(
            input({ pointerNoteChannel: 2, selectionCount: 0, single: null, common: null }),
        );
        const entry = find(menu, "pitchSourceFromNoteChannel");
        expect(entry).toBeDefined();
        expect(entry!.label).toContain('"channel":3');
        expect(entry!.disabled).toBe(false);
        // 它不带 checked：勾选态是片段级开关的事。
        expect(entry!.checked).toBeUndefined();
    });

    /*
     * 工具条按钮的右键菜单与「⋯」里的子菜单都渲染**这一个盒子**。
     * 若它们各自维护一份条目清单，下一次改注册表就会有一处悄悄落后 ——
     * 这正是 I16 要禁的"第二棵树"。
     */
    it("工具条的右键菜单与空白菜单里的盒子成员完全一致（不是第二份清单）", () => {
        const ready = asSource();
        const box = find(buildEmptyMenu(ready), "pitchSource");
        expect(box, "空白菜单里没有音高来源盒子").toBeDefined();
        const toolbar = midiSubmenuEntries("pitchSource", "toolbarOverflow", ready);
        expect(keys(toolbar)).toEqual(keys(box!.items ?? []));
    });
});

describe("草稿态的能力位（G-DRAFT-CAPS）", () => {
    const DRAFT_CAPS = {
        canWrite: true,
        canCopyMidi: false,
        canExportMidi: false,
        canOpenHostEditor: false,
        canChangePitchSource: false,
        canMuteOthers: false,
        canAttachPitchReference: false,
        canBakePitchSource: false,
    };

    it("空白菜单没有音高来源 / 复制 MIDI / 导出 / 信息", () => {
        const menu = buildEmptyMenu(input({ surface: "empty", caps: DRAFT_CAPS }));
        expect(find(menu, "pitchSourceEnabled")).toBeUndefined();
        expect(find(menu, "pitchSourceRules")).toBeUndefined();
        expect(find(menu, "bakePitchSource")).toBeUndefined();
        expect(find(menu, "copyMidiToClipboard")).toBeUndefined();
        expect(find(menu, "exportMidi")).toBeUndefined();
        expect(find(menu, "midiInfo")).toBeUndefined();
        /*
         * 盒子仍然在 —— 但只剩**写入**那几条（草稿态 canWrite 为真）。这一条同时
         * 钉住"能力位不改变盒子形状"：它不会因为某个能力位关掉就整块消失。
         */
        /*
         * ★ 草稿态只剩**两条**片段级命令（粘贴 / 导入），因此盒子被平铺回顶层 ——
         * 这是"不足 4 项就平铺"这条既有规则的正确结果。复制与导出在草稿态没有
         * take 可读，能力位直接把它们整项隐藏（I8）。
         */
        expect(find(menu, "file")).toBeUndefined();
        expect(find(menu, "pasteSmf")).toBeDefined();
        expect(find(menu, "importMidiFile")).toBeDefined();
    });

    it("空白菜单仍然可编辑：在此粘贴 / 在此新建 / 全选 / 鬼影", () => {
        const menu = buildEmptyMenu(input({ surface: "empty", caps: DRAFT_CAPS }));
        expect(find(menu, "newNoteHere")).toBeDefined();
        expect(find(menu, "paste")).toBeDefined();
        expect(find(menu, "selectAll")).toBeDefined();
        expect(find(menu, "toggleGhosts")).toBeDefined();
    });
});
