/**
 * 音高来源：开关、上下限、按选区 / 按通道 / 全通道、填补空隙、设置、烘焙。
 *
 * 九条命令共同描述一件东西 —— 这条 take 的音高从哪里来。
 */
import type { MidiCommandSpec, MidiEditCommand } from "../midiCommandSpecs";
import { normalizePitchSourceState } from "../../../../features/midiEditor/pitchSource";
import { noSelection } from "./common";
import {
    setPitchSourceAllChannels,
    setPitchSourceFlatten,
    togglePitchSource,
    togglePitchSourceFillGaps,
    setPitchSourceFromChannels,
    setPitchSourceFromSelection,
} from "../midiCommandActions";

/** 这一族的条目。键集合由 `Partial` 约束：拼错一条命令名编译不过。 */
export const pitchSourceCommands = {
    // ── 音高来源（I20）──────────────────────────────────────────
    /*
     * 【为什么是"来源"而不是"角色"】来源是内容上的一个**可选派生**：一条 take
     * 可以既是可编辑的 MIDI，又是人声音高线的来源。因此这里的每一项都只改一条
     * 派生规则，**没有任何一项会改动音符** —— 唯一的例外是"仅以选中音符为来源"，
     * 它把其余音符静音（可见、可撤销、可编辑，见 `useSelectionAsPitchSource`）。
     */
    pitchSourceEnabled: {
        group: "pitchSource",
        scope: "note",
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
     * 【为什么压平方式是两项而不是一个下拉】它是二选一，而且用户改它的原因永远是
     * "这条线上现在挑错了音"。两项平铺 = 一次点击；下拉 = 两次。
     */
    pitchSourceHighest: {
        group: "pitchSource",
        scope: "note",
        labelKey: "midi_pitch_source_highest",
        surfaces: ["emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        separatorBefore: true,
        visible: (state) => state.caps.canChangePitchSource,
        // 没有 disabled：来源关着时点它 = 以"取最高音"打开来源（一次点击、一个撤销步）。
        checked: (state) => state.pitchSourceOptions?.flatten === "highest",
        run: (ctx) => {
            void setPitchSourceFlatten(ctx, "highest");
        },
    },
    pitchSourceLowest: {
        group: "pitchSource",
        scope: "note",
        labelKey: "midi_pitch_source_lowest",
        surfaces: ["emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        visible: (state) => state.caps.canChangePitchSource,
        // 同上：没有 disabled。
        checked: (state) => state.pitchSourceOptions?.flatten === "lowest",
        run: (ctx) => {
            void setPitchSourceFlatten(ctx, "lowest");
        },
    },
    /*
     * 【三条"以谁为来源"】它们各自回答一个不同的问题：整条 take、选中的通道、
     * 选中的音符。三条都**不建任何东西** —— 旧实现的"提取"会建片段 + 建轨道，
     * 于是改源音符不会更新参考线（两份数据）。
     */
    pitchSourceFromSelection: {
        group: "pitchSource",
        scope: "note",
        labelKey: "midi_pitch_source_from_selection",
        /*
         * 【为什么它没有 submenu】它是音符右键里唯一一条参考动作："就这几枚"是
         * 用户指着几枚音符问的问题，不是"我要改一条规则"。没有 submenu ⇒ 它作为
         * 顶层命令出现在音符菜单，而空白菜单里的完整规则盒子不受影响（同一族里
         * 其余成员仍然住在盒子里）。
         */
        surfaces: ["noteMenu", "toolbarOverflow"],
        separatorBefore: true,
        /*
         * 它**改动音符**（把其余音符静音），而插件形态下音符的权威在宿主 ——
         * 那条写入路径没有接。I8：能力不可用 ⇒ 整项消失，不再"点下去只写半套"。
         */
        visible: (state) => state.caps.canChangePitchSource && state.caps.canMuteOthers,
        disabled: noSelection,
        run: (ctx) => {
            void setPitchSourceFromSelection(ctx);
        },
    },
    pitchSourceFromChannels: {
        group: "pitchSource",
        scope: "note",
        labelKey: "midi_pitch_source_from_channels",
        surfaces: ["emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        visible: (state) => state.caps.canChangePitchSource,
        disabled: (state) => state.selectionChannels.length === 0,
        run: (ctx) => {
            void setPitchSourceFromChannels(ctx);
        },
    },
    pitchSourceAllChannels: {
        group: "pitchSource",
        scope: "note",
        labelKey: "midi_pitch_source_all_channels",
        surfaces: ["emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        visible: (state) => state.caps.canChangePitchSource,
        disabled: (state) => !state.pitchSource,
        run: (ctx) => {
            void setPitchSourceAllChannels(ctx);
        },
    },
    pitchSourceFillGaps: {
        group: "pitchSource",
        scope: "note",
        labelKey: "midi_pitch_source_fill_gaps",
        surfaces: ["emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        separatorBefore: true,
        visible: (state) => state.caps.canChangePitchSource,
        disabled: (state) => !state.pitchSource,
        checked: (state) => state.pitchSourceOptions?.fillGaps === true,
        run: (ctx) => {
            void togglePitchSourceFillGaps(ctx);
        },
    },
    /*
     * 规则：**一次提交三条**（D3）。
     *
     * 【为什么它必须存在】掩码 / 压平 / 填充是三个互相独立的开关，而它们只在
     * 一起才有意义（"取最高音 + 只要通道 3 + 填充"）。逐条即时生效会把一次调整
     * 拆成三个撤销步，而用户在中间那一步听到的是错的。
     */
    pitchSourceRules: {
        group: "pitchSource",
        scope: "note",
        labelKey: "midi_pitch_source_rules",
        /*
         * 【为什么不在音符菜单里】规则盒子住在空白右键与工具条的源按钮右键；
         * 音符菜单里那一条是「以选中音符为参考」（`pitchSourceFromSelection`，
         * 它没有 submenu，因此作为顶层命令出现）。把「规则...」也塞进音符菜单，
         * 等于让两条参考动作并排，而它们一个是"就这几枚"、一个是"改整条规则"。
         */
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
        scope: "note",
        labelKey: "midi_pitch_source_bake",
        surfaces: ["emptyMenu", "toolbarOverflow"],
        submenu: "pitchSource",
        visible: (state) => state.caps.canBakePitchSource,
        disabled: (state) => !state.pitchSource,
        run: (ctx) => ctx.dialogs.open("pitchSourceBake"),
    },
} as const satisfies Partial<Record<MidiEditCommand, MidiCommandSpec>>;
