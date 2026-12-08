/**
 * 内容长度的**菜单条目**（标尺手柄右键与工具条「⋯」共用同一份）。
 *
 * # 为什么必须只有一份
 *
 * 同一个量曾经有两个不同构的菜单：手柄右键 2 条（贴合内容 / 对齐播放头），工具条 4 条
 * （多出「设为选中末端」与「编辑…」）。用户在同一件事上看到两份不同的清单，而"同一份
 * 清单"这件事在测试里看不出来 —— 它们都"能打开一个菜单"。
 *
 * 与 `buildMidiLaneStackMenu` 同一条纪律：两处各写一遍必然分叉。
 *
 * # 为什么动作是注入的，数值不是
 *
 * 条目的**形状**（键 / 文案 / 顺序 / 分隔 / 禁用判据）由这里唯一决定；而"点下去做什么"
 * 两处确实不同 —— 工具条走命令层（`runCommand("takeLengthToContent")`，它自己会重算
 * 内容末端），手柄走本地的显示值（`applyLength(内容末端)`，它要立第三层显示值）。
 *
 * 因此这里收的是**四个动作**与**三个数**：数决定"能不能点"（一个判据），动作决定
 * "点了做什么"（两种接线）。
 */
import type { AppMenuItemSpec } from "../../../ui/Menu";
import type { MessageKey } from "../../../i18n/messages";

export interface TakeLengthMenuArgs {
    readonly t: (key: MessageKey) => string;
    /** 内容末端（最后一个音符的 `endSec`）；0 = 没有内容。 */
    readonly contentEndSec: number;
    /** 选中音符的末端；`null` = 没有选中（这一项禁用）。 */
    readonly selectionEndSec: number | null;
    /**
     * 播放头在源域的秒。
     *
     * 【三种写法，三种含义】`number` = 有值；`null` = 这条片段里没有播放头（禁用）；
     * **省略** = 这个表面回答不了（不禁用，交给命令自己判）。
     *
     * 最后一种是工具条：它只拿得到 render 时刻的镜像，而播放头每帧都在动 —— 用一个
     * 会过期的数把菜单项灰掉，比让它可点（点下去没播放头时是空操作）更糟。
     */
    readonly playheadSec?: number | null;
    /** 把内容长度收口到内容末端。 */
    readonly onToContent: () => void;
    /** 把内容长度设为选中音符的末端。 */
    readonly onFromSelection: () => void;
    /** 把内容长度对齐到播放头。 */
    readonly onToPlayhead: () => void;
}

/**
 * 构建内容长度的菜单条目。
 *
 * 三条"对齐到某个东西"永远按这个顺序：内容末端 → 选中末端 → 播放头。它们是同一个
 * 动作的三条落点，顺序变了就等于换了一套优先级。
 *
 * 【为什么只有三条】这里曾经还有第四项「编辑…」（打开数值编辑器）。删掉它是因为
 * 同一个数已经有"直接操作（标尺手柄）+ 数值输入（工具条字段）"两条路 —— 再开一个
 * 模态对话框只是把同一个值抄第三遍。菜单因此**两个表面完全相同**，没有注入开关。
 */
export function buildTakeLengthMenu(args: TakeLengthMenuArgs): AppMenuItemSpec[] {
    const { t } = args;
    const items: AppMenuItemSpec[] = [
        {
            key: "take-length-to-content",
            label: t("midi_take_length_to_content"),
            disabled: !(args.contentEndSec > 0),
            onSelect: args.onToContent,
        },
        {
            key: "take-length-from-selection",
            label: t("midi_take_length_from_selection"),
            disabled: args.selectionEndSec == null || !(args.selectionEndSec > 0),
            onSelect: args.onFromSelection,
        },
        {
            key: "take-length-to-playhead",
            label: t("midi_take_length_to_playhead"),
            /*
             * 省略（undefined）= "这个表面回答不了" ⇒ 不禁用；null = 真的没有播放头。
             */
            disabled:
                args.playheadSec !== undefined &&
                (args.playheadSec == null || !(args.playheadSec > 0)),
            onSelect: args.onToPlayhead,
        },
    ];
    return items;
}
