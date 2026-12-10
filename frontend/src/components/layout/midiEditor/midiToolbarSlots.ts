/**
 * MIDI 工具条的**让位档位表**（纯常量，node 可测）。
 *
 * 【它不做什么】它不算宽度、不测量、不渲染。宽度怎么变成档位由共享的
 * `useToolbarOverflowTier` 决定（与参数编辑器同一台 gauge）；这里只声明
 * "第几级收走哪个槽位"。
 *
 * # 铁律：层级只能决定"显不显示"，**不能**决定"有什么"
 *
 * 判据是"给定宽度 ⇒ 挑一级"，因此它要求内容本身与层级无关：同一份状态、同一档位下，
 * 第 0 级与第 10 级的 DOM 必须一模一样，只是部分槽位 `display: none`。一旦某个控件
 * "到了某一级就不渲染了"，判据立刻变成自反馈并开始振荡（见 `shared/toolbarOverflow`
 * 模块头）。渲染侧因此**一律**写成 `<ToolbarSlot hideAt={…} tier={tier}>`，
 * 没有任何 `tier < N ? … : …`。
 *
 * # 为什么让位顺序是"最可替代的先走"
 *
 * | 级 | 收走 | 为什么它先走 |
 * |---|---|---|
 * | 3 | 源的**名字形态** | 源换成图标形态仍然常挂 |
 * | 4 | 定位键 | 定位键在「⋯」与片段右键里都有 |
 * | 5 | 网格字段 | 吸附菜单里有同一份划分 |
 * | 6 | 默认长度字段 | 设置对话框与「⋯」里有 |
 * | 7 | 内容长度字段 | 标尺手柄 + 「⋯」的三个落点仍然可达 |
 * | 8 | 吸附 | 「⋯」里有开关与划分 |
 * | 9 | 循环 | 「⋯」与片段右键里都有 |
 * | 10 | 行栈 | 「⋯」里有行菜单 |
 * | 11 | 音高来源 | 按钮右键 / 「⋯」/ 空白右键的「音高来源」盒子三处可达 |
 * | 12 | 试听 | 「⋯」里有 |
 * | 13 | 通道 | 「⋯」里有矩阵 |
 * | 14 | 设置 | 最后一个 |
 *
 * # 为什么「⋯」从第 3 级起就在
 *
 * 第 3 级收走的是源的**名字形态** —— 从这一级开始，行里第一次出现"某个命令
 * 没有按钮了"。让位表因此必须与「⋯」的出现层级对齐：**第一个槽位离开行的位置，
 * 就是「⋯」出现的位置**。
 */
import type { MessageKey } from "../../../i18n/messages";

export const MIDI_TOOLBAR_TIERS = {
    /** 源的名字形态（图标形态常挂）。 */
    sourceName: 3,
    /**
     * 定位到片段头。
     *
     * 【为什么这里只有一枚传输键】播放 / 停止属于**全局工具条**：那个组在每一个
     * 面板上都可见，而参数编辑器工具条一枚传输键都没有。MIDI 面板重复它们，等于
     * 同一个应用里两个编辑器两种结构。定位是这个面板**自己的**动作 —— 它滚到
     * take 的窗口起点，全局工具条上没有对应项。
     */
    transportLocate: 4,
    grid: 5,
    /** 默认长度：与网格同属时值设置，紧随其后让位。 */
    noteLength: 6,
    /** 内容长度：第三个时值字段；标尺手柄与「⋯」是它的第二个入口。 */
    takeLength: 7,
    snap: 8,
    /** 循环是片段属性，与吸附同级；「⋯」与片段右键都有。 */
    loop: 9,
    laneStack: 10,
    /**
     * 音高来源（D-09）。
     *
     * 【为什么排在试听 / 通道之前】它是**内容属性**："这条 take 是不是参考"与
     * "现在挑哪条线"是编辑时一直在看的事；试听与通道过滤是偶尔调一次的开关。
     * 让位顺序因此按"多久看一次"排，而不是按控件类型排。
     */
    pitchSource: 11,
    preview: 12,
    channel: 13,
    settings: 14,
    /** 「⋯」出现层级（见模块头最后一段）。 */
    overflowShowAt: 3,
    max: 14,
} as const;

/** 让位档位的合法范围（供门禁断言）。 */
export const MIDI_TOOLBAR_MAX_TIER = MIDI_TOOLBAR_TIERS.max;

/**
 * 工具条上的**控件清单**（显示顺序）。
 *
 * 【为什么它必须存在】用户手册的「面板长什么样」一节要逐行列出这 13 个控件。
 * 手写那份清单的代价是它会在下一次加控件时静默落后 —— 而"手册少一个按钮"
 * 这类缺陷没人会报，用户只会以为那个功能不存在（I312）。
 *
 * 因此：这里是**唯一**的清单，手册的表逐行与它比对（见
 * `tests/manualMidiChapter.test.ts`），标签文案取自同一份词典。
 */
export interface MidiToolbarControl {
    /** 稳定键（门禁与测试用它，不进 UI）。 */
    readonly key: string;
    /** 这一枚控件叫什么（词典键；手册的表读同一份文案）。 */
    readonly labelKey: MessageKey;
}

export const MIDI_TOOLBAR_CONTROLS: readonly MidiToolbarControl[] = [
    { key: "transportLocate", labelKey: "midi_transport_locate" },
    { key: "source", labelKey: "midi_editor_source" },
    { key: "grid", labelKey: "midi_toolbar_grid" },
    { key: "noteLength", labelKey: "midi_settings_note_length" },
    { key: "takeLength", labelKey: "midi_take_length" },
    { key: "snap", labelKey: "midi_snap" },
    { key: "loop", labelKey: "midi_loop" },
    { key: "laneStack", labelKey: "midi_lane_menu" },
    { key: "pitchSource", labelKey: "midi_pitch_source" },
    { key: "preview", labelKey: "midi_settings_section_audition" },
    { key: "channel", labelKey: "midi_channel_filter" },
    { key: "settings", labelKey: "midi_settings" },
    { key: "overflow", labelKey: "midi_more_actions" },
];
