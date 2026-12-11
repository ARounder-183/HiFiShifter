/**
 * 视图与导航：缩放、音高视图、内容长度工具、鬼影与通道可见性、事件列表、命令索引、播放头步进。
 *
 * 它们不改音符，只改「看见什么」。菜单里因此没有一条会进撤销栈。
 */
import type { MidiCommandSpec, MidiEditCommand } from "../midiCommandSpecs";
import { clipLoopEnabled, toggleClipLoop } from "../../../../features/session/clipLoop";
import { noSelection, writeOnly } from "./common";
import {
    hideUnselectedChannels,
    seekByGridStep,
    patchMidiSettings,
    fitPitchRange,
    showAllChannels,
    takeLengthFromSelection,
    takeLengthToContent,
    takeLengthToPlayhead,
    zoomToFit,
    zoomToSelection,
} from "../midiCommandActions";

/** 这一族的条目。键集合由 `Partial` 约束：拼错一条命令名编译不过。 */
export const viewCommands = {
    /*
     * 力度缩放 / 渐变：整批操作。
     *
     * 【为什么值得有】`planVelocityRamp` 早就有渐变算术，但它只有**拖动**一个入口。
     * 用户想"把这一小节整体压到 80%"或"从 40 渐强到 110"，只能一根根拖。
     */
    /*
     * 长度工具（M-03）。
     *
     * 【为什么是两条命令而不是连奏对话框的一个模式】DAW 里这是**一键**动作：
     * "把这几枚的尾巴接到下一个"与"整段铺满"。连奏对话框仍然在（它一次能改整批
     * 并加重叠量），但最高频的两个动作不该藏在模态里。
     */
    /*
     * 播放头按网格步进（M-07 / D-44）。
     *
     * 【为什么没有菜单入口】它是**键位**动作：菜单里已经有"定位到片段头 / 尾"，
     * 再加两条"按格挪"只会把菜单撑长。注册表要求每条不进菜单的命令说明理由 ——
     * 这就是理由。
     */
    seekByGridLeft: {
        group: "view",
        labelKey: "midi_seek_by_grid",
        actionId: "midiEditor.seekByGridLeft",
        surfaces: [],
        /* 导航不是编辑：菜单里没有"对象"可以指向它。 */
        excludedReason: "只有键位：网格跳转是导航，菜单里没有可指向的对象",
        run: (ctx) => seekByGridStep(ctx, -1),
    },
    seekByGridRight: {
        group: "view",
        labelKey: "midi_seek_by_grid",
        actionId: "midiEditor.seekByGridRight",
        surfaces: [],
        /* 同上：两个方向是同一个动作的两侧。 */
        excludedReason: "只有键位：网格跳转是导航，菜单里没有可指向的对象",
        run: (ctx) => seekByGridStep(ctx, 1),
    },

    // ── 视图 ────────────────────────────────────────────────────
    zoomIn: {
        group: "view",
        labelKey: "midi_zoom_in",
        actionId: "midiEditor.zoomIn",
        surfaces: ["emptyMenu"],
        submenu: "view",
        run: (ctx) => ctx.viewportRef.current.zoomBy(1.25),
    },
    zoomOut: {
        group: "view",
        labelKey: "midi_zoom_out",
        actionId: "midiEditor.zoomOut",
        surfaces: ["emptyMenu"],
        submenu: "view",
        run: (ctx) => ctx.viewportRef.current.zoomBy(1 / 1.25),
    },
    zoomToSelection: {
        group: "view",
        labelKey: "midi_zoom_to_selection",
        surfaces: ["emptyMenu"],
        submenu: "view",
        disabled: noSelection,
        run: (ctx) => zoomToSelection(ctx),
    },
    zoomToFit: {
        group: "view",
        labelKey: "midi_zoom_to_fit",
        actionId: "midiEditor.zoomToFit",
        surfaces: ["emptyMenu"],
        submenu: "view",
        run: (ctx) => zoomToFit(ctx),
    },
    /*
     * 适配音域：与「适配宽度」并列 —— 两者是同一组取景动作的两个轴。
     * 没有音符时停用（没有任何"音域"可以适配）。
     */
    fitPitchRange: {
        group: "view",
        labelKey: "midi_fit_pitch_range",
        actionId: "midiEditor.fitPitchRange",
        surfaces: ["emptyMenu"],
        submenu: "view",
        disabled: (state) => state.noteCount === 0,
        run: (ctx) => fitPitchRange(ctx),
    },
    /*
     * 琴键列的三条（第九个表面）。
     *
     * 【为什么它们不是 `fitPitchRange` 的别名】名字很像、语义不同：
     * `fitPitchRange` 是"把**音符表**的音域铺满视口"（它读音符）；这三条是
     * "把**指针下的那个音高**放到某个位置"（它读指针）。琴键列上没有音符表可读，
     * 用户右键一根琴键要的是"看这一带"。
     *
     * 【为什么载荷是音高】命令在派发时才知道用户指的是哪一根键（见
     * `MidiEditorKeys`）。把音高写进状态（`pointerPitch`）是为了**可见性**
     * —— 没有命中音高时三项整项消失。
     */
    zoomPitch: {
        group: "view",
        labelKey: "midi_keys_zoom_to_pitch",
        surfaces: ["keysMenu"],
        visible: (state) => state.pointerPitch != null,
        /*
         * 【一个动作，两个落点】"缩放到这一带"与"把这一带放到中间"读的是同
         * 一根琴键、同一个视口，只有最后一步不同。两条命令会让键位表、命令带
         * 与联合各多一条只差一个参数的记录；变体把差异留在菜单层。
         */
        variants: [
            { id: "fit", labelKey: "midi_keys_zoom_to_pitch" },
            { id: "center", labelKey: "midi_keys_center_pitch" },
        ],
        run: (ctx, payload) => {
            const pitch = ctx.menuPointerRef.current.pitch;
            if (payload === "center") ctx.viewportRef.current.centerOnPitch(pitch);
            else ctx.viewportRef.current.zoomToPitchRange(pitch - 6, pitch + 6);
        },
    },
    resetPitchView: {
        group: "view",
        labelKey: "midi_keys_reset_pitch_view",
        surfaces: ["keysMenu"],
        visible: (state) => state.pointerPitch != null,
        run: (ctx) => {
            /*
             * 复位 = 两个八度、以 C4 为中心。
             *
             * 【为什么先缩放再居中】顺序反了会得到"先居中到 C4、再缩放到两个八度"
             * —— 而缩放会改 rowHeightPx，居中就落在一个刚被改掉的视口上。
             */
            ctx.viewportRef.current.zoomToPitchRange(48, 72);
            ctx.viewportRef.current.centerOnPitch(60);
        },
    },
    /*
     * 内容长度（take 的内容长度 / 循环周期）。
     *
     * 【为什么放在「视图」而不是「变换」】它不是对音符的变换 —— 它改的是这份
     * take 自己的时间事实。放在视图组与"适配 / 取景"并列，用户在找"这段到底
     * 有多长"时会先看那里；真正的写入口是工具条字段与标尺手柄，这里只是两条
     * 常用的一键整理。
     */
    takeLengthToContent: {
        group: "view",
        labelKey: "midi_take_length_to_content",
        surfaces: ["emptyMenu"],
        submenu: "view",
        visible: writeOnly,
        disabled: (state) => state.noteCount === 0,
        run: (ctx) => takeLengthToContent(ctx),
    },
    takeLengthFromSelection: {
        group: "view",
        labelKey: "midi_take_length_from_selection",
        surfaces: ["emptyMenu"],
        submenu: "view",
        visible: writeOnly,
        disabled: noSelection,
        run: (ctx) => takeLengthFromSelection(ctx),
    },
    takeLengthToPlayhead: {
        group: "view",
        labelKey: "midi_take_length_to_playhead",
        surfaces: ["emptyMenu"],
        submenu: "view",
        visible: writeOnly,
        // 播放头不在片段里时没有"哪一秒"可言。
        disabled: (state) => !state.playheadInClip,
        run: (ctx) => takeLengthToPlayhead(ctx),
    },
    toggleGhosts: {
        group: "view",
        labelKey: "midi_ghost_notes",
        surfaces: ["emptyMenu"],
        submenu: "view",
        checked: (state) => state.view.ghostNotes,
        run: (ctx) => patchMidiSettings(ctx, { showGhosts: !ctx.showGhosts }),
    },
    /*
     * ── 通道可见性（M-05）─────────────────────────────────────────
     *
     * 【为什么是"隐藏其余"而不是一个 16 位矩阵】用户想说的永远是"我只想编这条
     * 贝斯"，而选区已经表达了"这条贝斯是哪几路"。矩阵是查表工具，不是动作。
     */
    hideUnselectedChannels: {
        group: "view",
        labelKey: "midi_hide_unselected_channels",
        surfaces: ["emptyMenu"],
        submenu: "view",
        disabled: (state) => state.selectionChannels.length === 0,
        run: (ctx) => hideUnselectedChannels(ctx),
    },
    showAllChannels: {
        group: "view",
        labelKey: "midi_show_all_channels",
        surfaces: ["emptyMenu"],
        submenu: "view",
        run: (ctx) => showAllChannels(ctx),
    },
    /*
     * 循环开关（I307）：**一个事实**，两个入口（工具条按钮 + 视图盒子）。
     *
     * 【为什么编辑器里要它】改循环此前只能回时间轴的片段右键菜单 —— 而用户调循环
     * 的时机永远是"我正在这个面板里听它"。
     *
     * 【为什么它不持有状态】写的是**片段自己的** `clip.loopEnabled`，走时间轴既有的
     * 批量写通道（`toggleClipLoop`，同一条撤销步、同一段窗口归一）。编辑器里多一份
     * `loopEnabled` 就会在时间轴改过之后说谎。
     */
    toggleLoop: {
        group: "view",
        labelKey: "midi_loop",
        surfaces: ["emptyMenu", "toolbarOverflow"],
        submenu: "view",
        checked: (state) => state.loopEnabled,
        /*
         * 【为什么没有 `disabled`】循环是片段容器的**状态**：开不开是用户的事。
         * 旧实现拿"片段比内容长"当判据，于是"内容正好填满片段"时这个开关点不动 ——
         * 而"先画满内容、再打开循环"是完全正常的顺序。用户自己会判断有没有第二次。
         */
        run: (ctx) => {
            const clip = ctx.clip;
            if (!clip) return;
            toggleClipLoop({
                clips: [clip],
                ids: [clip.id],
                loopEnabled: !clipLoopEnabled(clip),
                dispatch: ctx.dispatch,
            });
        },
    },
    /*
     * 两个**查询类**面板工具。
     *
     * 【它们此前住在哪里】齿轮按钮的右键菜单里 —— 一个与"设置"毫无关系的位置。
     * 它们没有键位、没有命令身份，也不进任何覆盖检查。现在它们是「视图」盒子的
     * 成员：与"我要看什么"同族，而「视图」本来就住在空白右键。
     *
     * 【为什么不是工具条按钮】它们都是"偶尔看一眼"的东西（事件列表用来找画布上
     * 点不到的 3ms 音符；快捷键参考用来查一条命令）。常驻槽位会挤掉每十秒用一次
     * 的控件。
     *
     * 【为什么打开的是右轨而不是对话框】只读的内容不该用模态挡住它描述的东西
     * （I304）：用户读「事件列表」时，判断"这一行是不是我要找的那一枚"的唯一办法
     * 就是看画布。两条命令因此落在同一个右轨的「片段」页上。
     */
    eventList: {
        group: "view",
        labelKey: "midi_event_list",
        surfaces: ["emptyMenu"],
        submenu: "view",
        run: (ctx) => ctx.openInspector("clip"),
    },
    /*
     * 命令带：菜单栏删除之后，"这个编辑器能做什么"的唯一**可执行**答案。
     *
     * 【为什么它取代了"命令索引"】旧实现列全了 81 条命令却**不能执行** —— 用户
     * 查到"人性化"没有键位，接下来仍然要去右键菜单里翻三层。索引的职责是
     * "找到并执行"，只读只完成了前半。
     *
     * 【为什么它不在工具条「⋯」里】「⋯」的每一项都必须是**某个被收走的控件的
     * 菜单形态**（I128）。命令带不是控件形态 —— 它有自己的键位（`Ctrl+K`）
     * 与这里的菜单入口；塞进「⋯」会让那条判据从"结构"退化成"清单"。
     */
    commandPalette: {
        group: "view",
        labelKey: "midi_command_palette",
        actionId: "midiEditor.commandPalette",
        surfaces: ["emptyMenu"],
        submenu: "view",
        separatorBefore: true,
        run: (ctx) => ctx.dialogs.open("commandPalette"),
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
