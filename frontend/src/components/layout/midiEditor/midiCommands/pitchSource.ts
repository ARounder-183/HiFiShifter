/**
 * 音高参考：开关、设置、按音符的通道取参考、按所选音符取参考、烘焙。
 *
 * 规则（通道掩码 / 压平 / 填隙）的**唯一编辑表面**是设置窗口；菜单只负责开关、
 * 打开设置与烘焙。音符右键有两条按音符取参考的动作：以命中音符的通道为参考
 * （不改静音），或仅用所选音符为参考（其余静音，文案写明后果）。
 */
import type { MidiCommandSpec, MidiEditCommand } from "../midiCommandSpecs";
import { normalizePitchSourceState } from "../../../../features/midiEditor/pitchSource";
import { noSelection } from "./common";
import {
    setPitchSourceFromNoteChannel,
    setPitchSourceFromSelection,
    togglePitchSource,
} from "../midiCommandActions";

/** 这一族的条目。键集合由 `Partial` 约束：拼错一条命令名编译不过。 */
export const pitchSourceCommands = {
    // ── 音高参考（I20）──────────────────────────────────────────
    /*
     * 【为什么是「参考」而不是「角色」】参考是内容上的一个**可选派生**：一条 take
     * 可以既是可编辑的 MIDI，又是人声音高线的来源。开关只改 `enabled`，规则原样
     * 保留（关掉再开拿回同一份通道 / 压平 / 填隙）。
     */
    pitchSourceEnabled: {
        group: "pitchSource",
        scope: "clip",
        labelKey: "midi_pitch_source_enabled",
        surfaces: ["emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        visible: (state) => state.caps.canChangePitchSource,
        checked: (state) => state.pitchSource,
        run: (ctx) => {
            void togglePitchSource(ctx);
        },
    },
    /*
     * 以命中音符的通道为参考：不改 muted，不用 keep_indices。
     *
     * 【为什么需要它】旧流程只有「先全选整轨、再以选中音符为参考」—— 那条路径会
     * 静音其余音符，而用户想回答的问题只是「用我指着的这枚音符的通道」。
     */
    pitchSourceFromNoteChannel: {
        group: "pitchSource",
        scope: "note",
        labelKey: "midi_pitch_source_from_note_channel",
        surfaces: ["noteMenu"],
        labelVars: (state) => ({ channel: (state.pointerNoteChannel ?? 0) + 1 }),
        visible: (state) => state.caps.canChangePitchSource && state.pointerNoteChannel != null,
        payloadFor: (state) => state.pointerNoteChannel ?? undefined,
        run: (ctx, payload) => {
            if (typeof payload !== "number") return;
            void setPitchSourceFromNoteChannel(ctx, payload);
        },
    },
    /*
     * 仅以选中音符为来源（路径 B）。
     *
     * 【为什么用静音表达「只要这几枚」】静音是已有的、可见的、可撤销的、可编辑的
     * 内容属性，而 flatten 本来就跳过静音音符。用一个新的「是否参与派生」标志会造出
     * 第二个「音符是否有效」的概念，而它与静音的区别用户永远说不清。
     *
     * 【为什么文案必须写「其余静音」】这是唯一会改音符的参考动作；副作用必须在
     * 点击之前写在动作名称里。
     */
    pitchSourceFromSelection: {
        group: "pitchSource",
        scope: "note",
        labelKey: "midi_pitch_source_from_selection",
        surfaces: ["noteMenu", "toolbarOverflow"],
        separatorBefore: true,
        visible: (state) => state.caps.canChangePitchSource && state.caps.canMuteOthers,
        disabled: noSelection,
        run: (ctx) => {
            void setPitchSourceFromSelection(ctx);
        },
    },
    /*
     * 音高参考设置：**一次提交三条规则**（通道 / 压平 / 填隙）。
     *
     * 【为什么它必须存在】掩码 / 压平 / 填充是三个互相独立的开关，而它们只在
     * 一起才有意义（「取最高音 + 只要通道 3 + 填充」）。逐条即时生效会把一次调整
     * 拆成三个撤销步，而用户在中间那一步听到的是错的。
     */
    pitchSourceRules: {
        group: "pitchSource",
        scope: "clip",
        labelKey: "midi_pitch_source_rules",
        surfaces: ["emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        visible: (state) => state.caps.canChangePitchSource,
        run: (ctx) =>
            ctx.dialogs.openWith({
                kind: "pitchSourceRules",
                options: normalizePitchSourceState(ctx.snapshotRef.current?.pitchSource).options,
            }),
    },
    bakePitchSource: {
        group: "pitchSource",
        scope: "clip",
        labelKey: "midi_pitch_source_bake",
        surfaces: ["emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        visible: (state) => state.caps.canBakePitchSource,
        disabled: (state) => !state.pitchSource,
        run: (ctx) => ctx.dialogs.open("pitchSourceBake"),
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
