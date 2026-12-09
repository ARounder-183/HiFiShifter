/**
 * 片段级（文件）动作：复制 / 粘贴 / 导入 / 导出 .mid、宿主编辑器、片段信息。
 *
 * 六条命令都作用于「这条片段本身」，与画布上的音符无关 —— 这也是它们能共用一个盒子的原因。
 *
 * # 为什么"复制"与"导出"各只有一条
 *
 * 它们此前各有两条：一条作用于选区、一条作用于整条 take。用户要记四个名字，而
 * 区别只是"现在有没有选中东西"。现在一条命令自己回答这个问题 —— **有选区就用
 * 选区，否则整条**。这不是"少两条命令"，是"同一个动词只有一个名字"。
 */
import type { MidiCommandSpec, MidiEditCommand } from "../midiCommandSpecs";
import { writeOnly } from "./common";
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
    /*
     * 复制为 MIDI：**有选区就复制选区，否则复制整条**。
     *
     * 【为什么两条合成一条】旧实现是 `copySmf`（选区）+ `copyMidiToClipboard`
     * （整条）。用户要记住"现在选中的东西算不算"，而界面从来不告诉他 —— 两条
     * 命令各自灰着的时候，唯一能做的判断是"点一下看看"。
     *
     * 【为什么能力位读 canCopyMidi】草稿态没有 take 可复制（也就没有 SMF 可写）。
     */
    copyAsMidi: {
        group: "file",
        labelKey: "ctx_copy_midi",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "file",
        visible: (state) => state.caps.canCopyMidi,
        run: (ctx) => {
            if (ctx.selectedIndices().length > 0) void copySelectionAsSmf(ctx);
            else void copyMidiToClipboard(ctx);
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
    /*
     * 导出 .mid：**有选区就导出选区，否则导出整条**（与复制同一条规则）。
     */
    exportMidi: {
        group: "file",
        labelKey: "midi_export",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "file",
        visible: (state) => state.caps.canExportMidi,
        run: (ctx) => {
            if (ctx.selectedIndices().length > 0) void exportSelectionMidi(ctx);
            else void exportMidi(ctx);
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
     *
     * 【为什么它打开的是右轨而不是对话框】整张表 13 行全是"这条 take 是什么"的
     * 事实 —— 只读的内容不该用模态挡住它描述的东西（I304）。右轨的「片段」页
     * 与事件列表共用同一个落点：`openInspector("clip")`。
     */
    midiInfo: {
        group: "file",
        labelKey: "midi_info",
        surfaces: ["noteMenu", "emptyMenu"],
        submenu: "file",
        visible: (state) => state.caps.canShowInfo,
        run: (ctx) => ctx.openInspector("clip"),
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
