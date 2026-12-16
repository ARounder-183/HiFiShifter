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
 * | 3 | 目标的**面包屑形态** | 换成图标形态仍然常挂 |
 * | 4 | 定位键 | 定位键在「⋯」与片段右键里都有 |
 * | 5 | 网格字段 | 吸附菜单里有同一份划分 |
 * | 6 | 默认长度字段 | 设置对话框与「⋯」里有 |
 * | 7 | 吸附 | 「⋯」里有开关与划分 |
 * | 8 | 循环 | 「⋯」与片段右键里都有 |
 * | 9 | 行栈 | 「⋯」里有行菜单 |
 * | 10 | 通道 | 「⋯」里有矩阵 |
 * | 11 | 监听 | 「⋯」里有 |
 * | 12 | 设置 | 最后一个 |
 *
 * # 为什么「⋯」从第 3 级起就在
 *
 * 第 3 级收走的是目标的**面包屑形态** —— 从这一级开始，行里第一次出现"某个命令
 * 没有按钮了"。让位表因此必须与「⋯」的出现层级对齐：**第一个槽位离开行的位置，
 * 就是「⋯」出现的位置**。
 */
import type { MessageKey } from "../../../i18n/messages";

export const MIDI_TOOLBAR_TIERS = {
    /** 目标的面包屑形态（图标形态常挂）。 */
    targetName: 3,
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
    snap: 7,
    /** 循环是片段属性，与吸附同级；「⋯」与片段右键都有。 */
    loop: 8,
    laneStack: 9,
    /**
     * 通道过滤。
     *
     * 【为什么比监听更早让位】它是**内容属性**："现在听/看哪几个通道"是编辑时
     * 一直在看的事；监听是偶尔关一次的开关。让位顺序按"多久看一次"排，而不是
     * 按控件类型排。
     */
    channel: 10,
    monitor: 11,
    settings: 12,
    /** 「⋯」出现层级（见模块头最后一段）。 */
    overflowShowAt: 3,
    max: 12,
} as const;

/** 让位档位的合法范围（供门禁断言）。 */
export const MIDI_TOOLBAR_MAX_TIER = MIDI_TOOLBAR_TIERS.max;

/**
 * 工具条上的**控件清单**（显示顺序）。
 *
 * 【为什么它必须存在】用户手册的「面板长什么样」一节要逐行列出这 11 行（10 个控件
 * 加「⋯」）。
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

/**
 * 顺序 = 渲染顺序（从左到右）。手册那张表逐行与它比对，因此顺序也是契约的一部分。
 *
 * 【为什么 newClip 在第三位】它紧跟在"这条片段是谁"后面：没有绑定时它是**唯一**
 * 的出路（没有片段就没有画布），有绑定时它不出现。位置与"目标的右侧、编辑控件的
 * 左侧"一致 —— 它是"换一个对象"，不是"改这个对象"。
 */
export const MIDI_TOOLBAR_CONTROLS: readonly MidiToolbarControl[] = [
    { key: "target", labelKey: "midi_editor_target" },
    { key: "transportLocate", labelKey: "midi_transport_locate" },
    /*
     * 【它是有条件的】只在没有绑定 MIDI 片段时出现（面板外壳永远渲染，而"新建"
     * 是空外壳唯一的行动入口）。清单仍然列它：手册必须写"没有片段时这里有一个
     * 新建按钮"，而"清单漏一个按钮"正是这条不变量要防的那类缺陷（D16 / I712）。
     */
    { key: "newClip", labelKey: "midi_new_clip_title" },
    { key: "grid", labelKey: "midi_toolbar_grid" },
    { key: "noteLength", labelKey: "midi_settings_note_length" },
    { key: "snap", labelKey: "midi_snap" },
    { key: "loop", labelKey: "midi_loop" },
    { key: "laneStack", labelKey: "midi_lane_menu" },
    { key: "monitor", labelKey: "midi_monitor" },
    { key: "channel", labelKey: "midi_channel_filter" },
    { key: "settings", labelKey: "midi_settings" },
    { key: "overflow", labelKey: "midi_more_actions" },
];
