/**
 * 工具条「⋯」：**只收控件，不收命令**（I128）。
 *
 * 【这条判据此前是什么】它是一张 16 项的手写清单，混着两类完全不同的东西：
 * 让位的控件（网格 / 吸附 / 行栈 / 试听…）与**没有别处可去的命令**（复制 MIDI /
 * 导出 / 在宿主编辑器里打开 / 片段信息）。后一类是注册表缺家，却在这里被当成了家
 * —— 于是"这条命令到底在哪"只能靠通读工具条的 JSX 回答。
 *
 * 判据现在是可执行的：条目 key 的集合必须**逐一等于** `MIDI_OVERFLOW_CONTROL_KEYS`
 * 这张白名单。加一项新控件要同时改白名单；顺手塞一条命令会立刻红。
 */
import { readFileSync } from "node:fs";

import { describe, expect, it, vi } from "vitest";

import { enUS } from "../../../i18n/en-US";
import {
    MIDI_OVERFLOW_CONTROL_KEYS,
    buildMidiOverflowMenu,
    type MidiOverflowMenuArgs,
} from "./midiOverflowMenu";

function args(over: Partial<MidiOverflowMenuArgs> = {}): MidiOverflowMenuArgs {
    return {
        t: (key: keyof typeof enUS) => String(enUS[key] ?? key),
        grid: "1/16",
        followArrangeGrid: false,
        noteLength: "1/16",
        snapEnabled: true,
        previewEnabled: true,
        laneLabel: "Lane",
        laneVisible: true,
        contentEndSec: 8,
        selectionEndSec: 6,
        takeLengthWritable: true,
        laneStackItems: [{ key: "lane-0", label: "lane" }],
        pitchSourceItems: [{ key: "pitchSourceEnabled", label: "src" }],
        channelItems: [{ key: "channel-0", label: "ch" }],
        actions: {
            locate: vi.fn(),
            setGrid: vi.fn(),
            setNoteLength: vi.fn(),
            takeLengthToContent: vi.fn(),
            takeLengthFromSelection: vi.fn(),
            takeLengthToPlayhead: vi.fn(),
            toggleSnap: vi.fn(),
            toggleLane: vi.fn(),
            togglePreview: vi.fn(),
            openPreviewSettings: vi.fn(),
            openSettings: vi.fn(),
        },
        ...over,
    };
}

describe("工具条「⋯」", () => {
    it("条目 key 与控件白名单**逐一相等**", () => {
        expect(buildMidiOverflowMenu(args()).map((entry) => entry.key)).toEqual([
            ...MIDI_OVERFLOW_CONTROL_KEYS,
        ]);
    });

    it("里面没有任何命令条目", () => {
        const keys = buildMidiOverflowMenu(args()).map((entry) => entry.key);
        for (const command of [
            "midiInfo",
            "copyMidiToClipboard",
            "exportMidi",
            "openHostEditor",
            "togglePreview",
            "previewSettings",
        ]) {
            expect(keys, command + " 又进了溢出").not.toContain(command);
        }
        expect(keys).toContain("settings");
    });

    it("工具条自己不再手写这四条命令", () => {
        /*
         * 【为什么要查源码】`buildMidiOverflowMenu` 正确、但组件仍用手写清单时，
         * 上面两条会全绿而产品毫无变化 —— 这正是"两份清单"的经典形态。
         */
        const toolbar = readFileSync(new URL("./MidiEditorToolbar.tsx", import.meta.url), "utf8");
        for (const key of ["midi-info", "copy-midi", "export-midi", "open-host-editor"]) {
            expect(toolbar, "工具条又手写了 " + key).not.toContain('key: "' + key + '"');
        }
        expect(toolbar).toContain("buildMidiOverflowMenu(");
    });

    it("跟随时间轴网格时手改 MIDI 网格的项被禁用（不是消失）", () => {
        const grid = buildMidiOverflowMenu(args({ followArrangeGrid: true })).find(
            (entry) => entry.key === "grid",
        )!;
        expect(grid.items!.every((entry) => entry.disabled === true)).toBe(true);
    });

    it("内容长度子菜单只有三条落点（「编辑…」已退役）", () => {
        /*
         * 同一个数已经有"直接操作（标尺手柄）+ 数值输入（工具条字段）"。第四项
         * 「编辑…」打开的是一个只读写同一个值的模态框 —— 它被删掉之后，这个子菜单
         * 在工具条与标尺右键两处**完全相同**。
         */
        const items = buildMidiOverflowMenu(args({ takeLengthWritable: false })).find(
            (entry) => entry.key === "take-length",
        )!;
        expect(items.items!.map((entry) => entry.key)).toEqual([
            "take-length-to-content",
            "take-length-from-selection",
            "take-length-to-playhead",
        ]);
    });
});
