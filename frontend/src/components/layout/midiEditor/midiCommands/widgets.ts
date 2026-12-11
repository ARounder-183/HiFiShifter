/**
 * 控件菜单的**动作登记**（I309）。
 *
 * # 这一族为什么存在
 *
 * 工具条上有四个「右键还有东西」的按钮（源选择器 / 行栈 / 通道矩阵 / 设置）与
 * 控制器行头部，它们的菜单是**手写**的 —— 每一项都在 `onSelect` 里内联一段回调。
 * 后果不是"代码不好看"，而是这些动作对注册表**隐形**：没有键位、不进「有家」检查、
 * 在命令带的「位置」列里根本不存在。用户查「添加控制器行」，命令带里没有这一条，
 * 而它明明就在工具条上。
 *
 * 现在它们是命令：`midiLaneMenu` / `midiSettingsMenuModel` / `MidiSourceMenu` /
 * `midiChannelMenu` 只摆命令，动作只有这一份。
 *
 * # 为什么它们大多是「载荷专用」
 *
 * 「绑定到片段」需要**先选一个片段**，「加一条行」需要**先选一个源**。命令带没有
 * 值域可摆（片段清单有几十条，摆进命令带就成了一张项目清单），因此这几条标
 * `payloadOnly`：它们仍然有「位置」（控件菜单），但命令带不列 —— 列出来只会是一个
 * 点了没反应的条目。
 */
import { MIDI_CHANNEL_ALL, toggleChannelBit } from "../../../../features/midiEditor/channels";
import {
    midiChannelStateOf,
    patchChannelState,
} from "../../../../features/midiEditor/channelState";
import type { MidiCommandSpec, MidiEditCommand } from "../midiCommandSpecs";
import { setClipActiveTakeRemote } from "../../../../features/session/thunks/timelineThunks";
import { setMidiEditorBinding } from "../../../../features/session/sessionSlice";
import {
    addLane,
    patchMidiSettings,
    patchPreview,
    removeLane,
    setLaneChannel,
    setLaneSource,
    setLaneVisible,
    type MidiCommandContext,
} from "../midiCommandActions";
import { decodeChannelState, decodeLaneSource, decodeLaneTarget } from "../midiCommandPayloads";

/** 三个「全选 / 全不选 / 某一位」落点的共同算术。 */
function nextChannelMask(current: number, target: number | "all" | "none"): number {
    if (target === "all") return MIDI_CHANNEL_ALL;
    if (target === "none") return 0;
    return toggleChannelBit(current, target);
}

/**
 * 通道矩阵的一格。
 *
 * 【为什么三列共用一条命令】听 / 看 / 写是**同一张表的三列**（I305），一个格子
 * 的点击永远是「改这一列的这一位」。三列各写一条命令的代价是三个 `run`、三份
 * 禁用判据，而用户在命令带里会读到三条几乎同名的条目。
 *
 * 【为什么 `write` 不是掩码】它是"新音符写进哪个通道"（单值）。同一个矩阵里
 * 前两列是开关、第三列是单选 —— 这件事由 `MidiChannelColumn` 说明。
 */
function setChannelState(ctx: MidiCommandContext, payload?: string | number) {
    const decoded = decodeChannelState(payload);
    if (!decoded) return;
    const { column, target } = decoded;
    /*
     * 三列都从**同一个模型**读（I305）：听来自快照的预览草稿，看与写来自设置。
     * 各自读各自的字段是旧形状 —— 那样"这一格现在是什么"会有三个答案。
     */
    const state = midiChannelStateOf({
        previewChannels:
            ctx.previewDraft?.channels ?? ctx.snapshotRef.current?.data.preview.channels ?? null,
        visibleChannels: ctx.midiSettings.visibleChannels,
        defaultChannel: ctx.midiSettings.defaultChannel,
    });
    const next =
        column === "write"
            ? typeof target === "number"
                ? target
                : null
            : nextChannelMask(state[column], target);
    if (next == null) return;
    /*
     * 拆分由模型回答（"哪一列属于哪个袋子"），命令只负责把两个袋子各自交出去：
     * 听走预览的乐观写，看 / 写走 UI 设置。空袋子不发写。
     */
    const patch = patchChannelState(state, { [column]: next });
    if (Object.keys(patch.settings).length > 0) patchMidiSettings(ctx, patch.settings);
    if (Object.keys(patch.preview).length > 0) patchPreview(ctx, patch.preview);
}

/** 这一族的条目。键集合由 `Partial` 约束：拼错一条命令名编译不过。 */
export const widgetCommands = {
    // ── 源选择器（`MidiSourceMenu`）──────────────────────────────
    bindSource: {
        group: "view",
        scope: "canvas",
        labelKey: "midi_cmd_bind_source",
        surfaces: ["handwrittenMenu"],
        payloadOnly: "值域是「项目里的每一条 MIDI 片段」，摆进命令带就是一张项目清单",
        run: (ctx, payload) => {
            if (typeof payload !== "string") return;
            /*
             * 【空串 = 解绑】源选择器的下拉里有一项叫「没有可编辑的 MIDI 片段」，
             * 它唯一合理的语义就是"什么都不绑"。把"解绑"写成第二条命令会让同一个
             * 下拉的两个分支各走一条路 —— 而它们改的是同一个字段。
             */
            if (payload.length === 0) {
                ctx.dispatch(setMidiEditorBinding(null));
                return;
            }
            /*
             * 【为什么 takeId 传 null】null = "跟这条片段的活动 take 走"（读侧解析），
             * 而活动 take 是**目标片段**的事实 —— 命令层手里只有旧绑定的那一条，
             * 没有目标片段的那份。传 null 比在这里猜一个 id 更诚实。
             */
            ctx.dispatch(setMidiEditorBinding({ clipId: payload, takeId: null }));
        },
    },
    bindTake: {
        group: "view",
        scope: "canvas",
        labelKey: "midi_cmd_bind_take",
        surfaces: ["handwrittenMenu"],
        payloadOnly: "值域是「当前片段的每一条 take」",
        run: (ctx, payload) => {
            if (typeof payload !== "string" || payload.length === 0) return;
            if (!ctx.clip) return;
            ctx.dispatch(setMidiEditorBinding({ clipId: ctx.clip.id, takeId: payload }));
        },
    },
    activateTake: {
        group: "view",
        scope: "canvas",
        labelKey: "midi_take_activate",
        surfaces: ["handwrittenMenu"],
        payloadOnly: "值域是「当前片段的每一条 take」",
        run: (ctx, payload) => {
            if (typeof payload !== "string" || payload.length === 0) return;
            if (!ctx.clip) return;
            /*
             * 宿主只允许写**活动 take**：把某条 take 变成活动是一次真实写入
             * （带落库与撤销步），不能只改本地绑定。
             */
            void ctx.dispatch(setClipActiveTakeRemote({ clipId: ctx.clip.id, takeId: payload }));
        },
    },
    toggleFollowSelection: {
        group: "view",
        scope: "canvas",
        labelKey: "midi_editor_follow_selection",
        surfaces: ["handwrittenMenu"],
        run: (ctx) =>
            patchMidiSettings(ctx, { followSelection: !ctx.midiSettings.followSelection }),
    },

    // ── 行栈（`midiLaneMenu`）────────────────────────────────────
    laneAdd: {
        group: "lane",
        scope: "canvas",
        labelKey: "midi_lane_add",
        surfaces: ["handwrittenMenu"],
        payloadOnly: "值域是「源 × 通道」，而菜单已经把它展开成四页 CC 子菜单",
        run: (ctx, payload) => {
            const source = decodeLaneSource(payload);
            if (!source) return;
            addLane(ctx, source);
        },
    },
    laneRemove: {
        group: "lane",
        scope: "canvas",
        labelKey: "midi_lane_remove",
        surfaces: ["handwrittenMenu"],
        payloadOnly: "载荷是行 id：删哪一行只有菜单知道",
        run: (ctx, payload) => {
            if (typeof payload !== "string" || payload.length === 0) return;
            removeLane(ctx, payload);
        },
    },
    laneSetSource: {
        group: "lane",
        scope: "canvas",
        labelKey: "midi_cmd_set_lane_source",
        surfaces: ["handwrittenMenu"],
        payloadOnly: "载荷是「行 id + 源」：改哪一行只有行菜单知道",
        run: (ctx, payload) => {
            const target = decodeLaneTarget(payload);
            if (!target) return;
            const source = decodeLaneSource(target.value);
            if (!source) return;
            setLaneSource(ctx, target.laneId, source);
        },
    },
    laneSetChannel: {
        group: "lane",
        scope: "canvas",
        labelKey: "midi_cmd_set_lane_channel",
        surfaces: ["handwrittenMenu"],
        payloadOnly: "载荷是「行 id + 通道」：改哪一行只有行菜单知道",
        run: (ctx, payload) => {
            const target = decodeLaneTarget(payload);
            if (!target) return;
            /*
             * 空字符串 = 「全部通道」（只有力度行的通道是显示过滤，它可以是 null）。
             * 控制器行的菜单里根本没有这一项（见 `midiLaneMenu` 的通道段）。
             */
            const channel = target.value === "" ? null : Number(target.value);
            if (channel != null && !Number.isInteger(channel)) return;
            setLaneChannel(ctx, target.laneId, channel);
        },
    },
    laneToggleVisible: {
        group: "lane",
        scope: "canvas",
        labelKey: "midi_cmd_lane_visible",
        surfaces: ["handwrittenMenu"],
        run: (ctx) => setLaneVisible(ctx, !ctx.midiSettings.laneVisible),
    },

    // ── 通道矩阵（`midiChannelMenu`）────────────────────────────
    setChannelState: {
        group: "view",
        scope: "canvas",
        labelKey: "midi_cmd_channel_state",
        surfaces: ["handwrittenMenu"],
        payloadOnly: "载荷是「列 + 通道」：矩阵把 16 位展开成 16 项，命令带没有这一格",
        run: (ctx, payload) => setChannelState(ctx, payload),
    },

    // ── 设置按钮（`midiSettingsMenuModel`）──────────────────────
    openSettings: {
        group: "toolbar",
        scope: "canvas",
        labelKey: "midi_settings",
        surfaces: ["handwrittenMenu", "toolbarOverflow"],
        run: (ctx) => ctx.dialogs.open("settings"),
    },
    resetSettings: {
        group: "toolbar",
        scope: "canvas",
        labelKey: "midi_settings_reset",
        surfaces: ["handwrittenMenu"],
        run: (ctx) => ctx.dialogs.open("resetSettings"),
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
