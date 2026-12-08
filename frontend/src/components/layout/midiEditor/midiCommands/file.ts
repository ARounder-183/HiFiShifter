/**
 * 片段级（文件）动作：SMF 复制 / 粘贴、系统剪贴板、导入 / 导出 .mid、宿主编辑器、片段信息。
 *
 * 八条命令都作用于「这条片段本身」，与画布上的音符无关 —— 这也是它们能共用一个盒子的原因。
 */
import type { MidiCommandSpec, MidiEditCommand } from "../midiCommandSpecs";
import { noSelection, writeOnly } from "./common";
import {
    copyMidiToClipboard,
    copySelectionAsSmf,
    exportMidi,
    exportSelectionMidi,
    importMidiFile,
    openHostEditor,
    pasteFromSmf,
} from "../midiCommandActions";

/** 这一族的条目。键集合由 `Partial` 约束：拼错一条命令名编译不过。 */
export const fileCommands = {
    copySmf: {
        group: "file",
        labelKey: "midi_copy_smf",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "file",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            void copySelectionAsSmf(ctx);
        },
    },
    pasteSmf: {
        group: "file",
        labelKey: "midi_paste_smf",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "file",
        visible: writeOnly,
        run: (ctx) => {
            void pasteFromSmf(ctx);
        },
    },
    copyMidiToClipboard: {
        group: "file",
        labelKey: "ctx_copy_midi",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "file",
        visible: (state) => state.caps.canCopyMidi,
        run: (ctx) => {
            void copyMidiToClipboard(ctx);
        },
    },
    exportMidi: {
        group: "file",
        labelKey: "midi_export",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "file",
        visible: (state) => state.caps.canExportMidi,
        run: (ctx) => {
            void exportMidi(ctx);
        },
    },
    /*
     * 导入 MIDI 文件：**片段级**动作，与复制 / 导出 / 片段信息同一个盒子。
     *
     * 【为什么不在音符菜单里】它不是"对这几枚音符做什么"，而是"往这条片段里装一份
     * 内容"。放在音符菜单的 `file` 盒子里时，它最终只被"不足 4 项就平铺"的规则推进
     * 了「更多 ▸」—— 一条与选区无关的命令藏在一个关于选区的菜单里。
     *
     * 【它顺便让「片段」盒子**永远成立**】片段盒子有一个成员依赖能力位
     * （`openHostEditor` 只在插件形态下可用）。没有它时盒子只剩三项，门槛（4）会
     * 把整个盒子平铺掉 —— 空白菜单于是变成 8 项，与设计形状不一致。加上这一条之后
     * 盒子最少也是四项，**形状与能力位无关**。
     */
    importMidiFile: {
        group: "file",
        labelKey: "midi_import_file",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "file",
        visible: writeOnly,
        run: (ctx) => {
            void importMidiFile(ctx);
        },
    },
    exportSelectionMidi: {
        group: "file",
        labelKey: "midi_export_selection",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "file",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => {
            void exportSelectionMidi(ctx);
        },
    },
    openHostEditor: {
        group: "file",
        labelKey: "midi_open_host_editor",
        actionId: "midiEditor.openHostEditor",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "file",
        visible: (state) => state.caps.canOpenHostEditor,
        run: (ctx) => {
            void openHostEditor(ctx);
        },
    },

    /*
     * 片段信息：**片段级**动作，与复制 / 导出 / 宿主编辑器同族（见 `MidiCommandGroup`）。
     *
     * 【它此前为什么从不出现在菜单里】它的组是 `"info"`、没有 `submenu`，而
     * `MENU_LAYOUT.empty` 既没有 `info` 组的命令槽、也没有同名盒子 —— 于是这条
     * 命令"声明了表面、却永远摆不出来"。归到 `clip` 盒子里之后它与其他三条
     * 一起出现，也一起消失（能力位关掉时）。
     */
    midiInfo: {
        group: "file",
        labelKey: "midi_info",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "file",
        visible: (state) => state.caps.canShowInfo,
        run: (ctx) => ctx.dialogs.open("info"),
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
