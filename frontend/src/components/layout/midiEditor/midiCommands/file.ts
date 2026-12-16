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
        scope: "clip",
        labelKey: "ctx_copy_midi",
        surfaces: ["emptyMenu"],
        submenu: "file",
        visible: (state) => state.caps.canCopyMidi,
        run: (ctx) => {
            if (ctx.selectedIndices().length > 0) void copySelectionAsSmf(ctx);
            else void copyMidiToClipboard(ctx);
        },
    },
    pasteSmf: {
        group: "file",
        scope: "clip",
        labelKey: "midi_paste_smf",
        surfaces: ["emptyMenu"],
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
        scope: "clip",
        labelKey: "midi_export",
        surfaces: ["emptyMenu"],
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
        scope: "clip",
        labelKey: "midi_import_file",
        surfaces: ["emptyMenu"],
        submenu: "file",
        visible: writeOnly,
        run: (ctx) => {
            void importMidiFile(ctx);
        },
    },
    openHostEditor: {
        group: "file",
        scope: "clip",
        labelKey: "midi_open_host_editor",
        actionId: "midiEditor.openHostEditor",
        surfaces: ["emptyMenu"],
        submenu: "file",
        visible: (state) => state.caps.canOpenHostEditor,
        run: (ctx) => {
            void openHostEditor(ctx);
        },
    },

    /*
     * 取自 MIDI 片段：把**另一条片段的一条 take** 挂到这条片段上，作为音高参考
     * （§3.4 / D8）。
     *
     * 【为什么它是片段级】它的主语是"这条片段"，宾语是"另一条片段"；音符一个都
     * 不参与。载荷是**片段清单**，因此它 `payloadOnly`：命令带没有值域可摆
     * （项目里可能有几十条 MIDI 片段）。
     *
     * 【为什么不是"把参考块放到上面那条轨"】那条规则隐式、不可见、重叠时谁赢
     * 不可预测。参考必须是指名的。
     */
    pitchReferenceFromClip: {
        group: "file",
        scope: "clip",
        labelKey: "midi_reference_attach_from",
        /*
         * 【它的表面在**时间轴**上，不在面板里】入口是片段右键菜单的
         * 「音高参考 ▸ 取自 MIDI 片段 ▸ …」—— 那张菜单提供候选片段作为载荷，
         * 而 MIDI 面板的命令面没有片段清单可摆。因此它声明"面板内没有表面"，
         * 而不是在文件盒子里放一个点了没反应的条目。
         */
        surfaces: [],
        excludedReason: "入口在时间轴的片段右键菜单（它提供候选片段作为载荷）",
        payloadOnly: "值域是「同一组里每一条含 MIDI 的片段」，摆进命令带就是一张项目清单",
        visible: (state) => state.caps.canAttachPitchReference,
        run: (ctx, payload) => {
            if (typeof payload !== "string" || payload.length === 0) return;
            void ctx.attachPitchReference(payload);
        },
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
