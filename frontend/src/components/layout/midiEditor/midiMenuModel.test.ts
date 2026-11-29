/**
 * 菜单纯模型的单测。
 *
 * 断言的是**可见性与禁用条件**（纯数据），不涉及任何 DOM —— 这正是把它做成
 * 纯模型的目的：能力位关闭时"写入项确实消失"这件事，必须能在不渲染的情况下验证。
 */
import { describe, expect, it } from "vitest";

import type { MessageKey } from "../../../i18n/messages";
import {
    MIDI_GRID_CHOICES,
    buildEmptyMenu,
    buildMidiMenu,
    buildNoteMenu,
    collapseMidiMenuEntries,
    flattenMidiMenuEntries,
    midiLaneLabelKey,
    type MidiMenuEntry,
    type MidiMenuInput,
} from "./midiMenuModel";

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
        pointer: { sec: 1, pitch: 60 },
        playheadInClip: true,
        grid: "1/16",
        canWrite: true,
        caps: {
            canWrite: true,
            canCopyMidi: true,
            canExportMidi: true,
            canOpenHostEditor: false,
            canChangeRole: true,
        },
        view: { followPlayhead: false, ghostNotes: false, showMidiLayer: true, lane: "velocity" },
        previewEnabled: true,
        role: "midi_take",
        clipboardCount: 2,
        shortcuts: { copy: "Ctrl+C", paste: "Ctrl+V" },
        t,
        ...overrides,
    };
}

function keys(entries: readonly MidiMenuEntry[]): string[] {
    return entries.map((entry) => entry.key);
}

function find(entries: readonly MidiMenuEntry[], key: string): MidiMenuEntry | undefined {
    return flattenMidiMenuEntries(entries).find((entry) => entry.key === key);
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
        // 选择与属性仍可用：它们不写数据
        expect(find(menu, "selectAll")).toBeDefined();
        expect(find(menu, "noteProperties")).toBeDefined();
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
                },
            }),
        );
        expect(find(menu, "copyMidiToClipboard")).toBeUndefined();
        expect(find(menu, "exportMidi")).toBeUndefined();
        expect(find(menu, "openHostEditor")).toBeUndefined();
        expect(find(menu, "role-midi-take")).toBeUndefined();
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

describe("情境决定禁用与说明", () => {
    it("播放头不在片段内时分割禁用，并给出原因", () => {
        const menu = buildNoteMenu(input({ playheadInClip: false }));
        const split = find(menu, "split")!;
        expect(split.disabled).toBe(true);
        expect(split.hint).toBe("midi_split_playhead_outside");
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

    it("剪贴板为空时粘贴禁用，并说明原因", () => {
        const menu = buildNoteMenu(input({ clipboardCount: 0 }));
        const paste = find(menu, "paste")!;
        expect(paste.disabled).toBe(true);
        expect(paste.hint).toBe("midi_paste_empty");
    });

    it("音高不同时合并禁用，并说明原因", () => {
        const menu = buildNoteMenu(
            input({
                selectionCount: 3,
                selectionMixed: { pitch: true, channel: false, velocity: false, muted: false },
            }),
        );
        const join = find(menu, "join")!;
        expect(join.disabled).toBe(true);
        expect(join.hint).toBe("midi_join_need_same_pitch");
    });

    it("选中两枚以上同音高音符时合并可用", () => {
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
        const channelItems = find(menu, "channel")!.items!;
        expect(channelItems).toHaveLength(16);
        expect(channelItems.every((item) => item.checked !== true)).toBe(true);
    });

    it("单枚音符时勾选它所属的通道", () => {
        const menu = buildNoteMenu(input());
        const channelItems = find(menu, "channel")!.items!;
        expect(
            channelItems.filter((item) => item.checked === true).map((item) => item.payload),
        ).toEqual([0]);
    });
});

describe("勾选态与视图开关", () => {
    it("网格项勾选当前值且是单选", () => {
        const menu = buildEmptyMenu(input({ surface: "empty", grid: "1/8" }));
        const gridItems = MIDI_GRID_CHOICES.map((grid) => find(menu, `grid-${grid}`)!);
        expect(gridItems.filter((item) => item.checked === true)).toHaveLength(1);
        expect(gridItems[0]!.radio).toBe(true);
        expect(find(menu, "grid-1/8")!.checked).toBe(true);
    });

    it("lane 项勾选当前 lane 且是单选", () => {
        const menu = buildEmptyMenu(input({ surface: "empty" }));
        const velocity = find(menu, "lane-velocity")!;
        expect(velocity.checked).toBe(true);
        expect(velocity.radio).toBe(true);
        expect(find(menu, "lane-none")!.checked).toBe(false);
    });

    it("跟随 / 鬼影 / MIDI 音符层三个开关反映当前值", () => {
        const menu = buildEmptyMenu(
            input({
                surface: "empty",
                view: {
                    followPlayhead: true,
                    ghostNotes: true,
                    showMidiLayer: false,
                    lane: "none",
                },
            }),
        );
        expect(find(menu, "toggleFollow")!.checked).toBe(true);
        expect(find(menu, "toggleGhosts")!.checked).toBe(true);
        expect(find(menu, "toggleMidiLayer")!.checked).toBe(false);
    });

    it("试听开关的标签随状态取反", () => {
        expect(
            find(
                buildEmptyMenu(input({ surface: "empty", previewEnabled: true })),
                "togglePreview",
            )!.label,
        ).toBe("midi_preview_off");
        expect(
            find(
                buildEmptyMenu(input({ surface: "empty", previewEnabled: false })),
                "togglePreview",
            )!.label,
        ).toBe("midi_preview_on");
    });

    it("角色子菜单勾选当前角色", () => {
        const menu = buildEmptyMenu(input({ surface: "empty", role: "pitch_reference" }));
        expect(find(menu, "role-pitch-reference")!.checked).toBe(true);
        expect(find(menu, "role-midi-take")!.checked).toBe(false);
    });
});

describe("分隔线收敛", () => {
    it("首项永远不带分隔线", () => {
        const menu = buildEmptyMenu(input({ surface: "empty" }));
        expect(menu[0]!.separatorBefore).toBe(false);
    });

    it("不出现连续两条分隔线", () => {
        for (const entries of [
            buildNoteMenu(input()),
            buildEmptyMenu(input({ surface: "empty" })),
            buildNoteMenu(input({ canWrite: false, caps: { ...input().caps, canWrite: false } })),
        ]) {
            for (let index = 1; index < entries.length; index += 1) {
                expect(
                    entries[index]!.separatorBefore && entries[index - 1]!.separatorBefore,
                    `${entries[index - 1]!.key} 与 ${entries[index]!.key} 之间有两条分隔线`,
                ).toBe(false);
            }
        }
    });

    it("空子菜单被整体丢弃（不会留下一个点不开的箭头）", () => {
        const collapsed = collapseMidiMenuEntries([
            { key: "a", label: "A" },
            { key: "empty", label: "E", items: [] },
            { key: "b", label: "B" },
        ]);
        expect(keys(collapsed)).toEqual(["a", "b"]);
    });

    it("嵌套的空子菜单也会被丢弃", () => {
        const collapsed = collapseMidiMenuEntries([
            { key: "a", label: "A" },
            { key: "outer", label: "O", items: [{ key: "inner", label: "I", items: [] }] },
        ]);
        expect(keys(collapsed)).toEqual(["a"]);
    });

    it("段首分隔线被清掉", () => {
        const collapsed = collapseMidiMenuEntries([
            { key: "a", label: "A", separatorBefore: true },
            { key: "b", label: "B", separatorBefore: true },
        ]);
        expect(collapsed.map((entry) => entry.separatorBefore)).toEqual([false, true]);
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
        expect(find(menu, "toggleFollow")).toBeDefined();
    });
});

describe("lane 标签", () => {
    it("三种 lane 各有自己的文案键", () => {
        expect(midiLaneLabelKey("none")).toBe("midi_lane_none");
        expect(midiLaneLabelKey("velocity")).toBe("midi_velocity_lane");
        expect(midiLaneLabelKey("expression")).toBe("midi_expression_lane");
    });
});
