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
 * # 为什么动作是命令，数值不是
 *
 * 条目的**形状**（键 / 文案 / 顺序 / 分隔 / 禁用判据）由这里唯一决定；点下去做什么
 * 也只有一份 —— 三条落点都是注册表里的命令（`takeLengthToContent` /
 * `FromSelection` / `ToPlayhead`，见 `midiCommands/view.ts`）。
 *
 * 而**三个数**仍然由调用方给：菜单要能回答"现在能不能点"，而这三个数两个表面
 * 拿到的来源不同（手柄读自己的显示层，工具条读 render 时刻的镜像）。
 */
import type { AppMenuItemSpec } from "../../../ui/Menu";
import type { MessageKey } from "../../../i18n/messages";
import type { MidiRunCommand } from "./midiCommandSpecs";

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
    /** 命令分发（与右键菜单、命令带同一条路径）。 */
    readonly runCommand: MidiRunCommand;
}

/**
 * 构建内容长度的菜单条目。
 *
 * 三条"对齐到某个东西"永远按这个顺序：内容末端 → 选中末端 → 播放头。它们是同一个
 * 动作的三条落点，顺序变了就等于换了一套优先级。
 *
 * 【为什么第四条「长度...」回来了】它此前被删掉，理由是"同一个数已经有直接操作
 * （标尺手柄）+ 数值输入（检查器里的常驻字段）两条路"。检查器删除之后（D1），
 * 常驻字段没有了 —— 而手柄拖不到"正好 8 小节"。于是这个数重新回到三条入口：
 * **一个直接操作（手柄）+ 一个对话框（这一条）+ 一个读数（工具条）**，
 * 而没有一条是常驻字段（D4）。菜单仍然**两个表面完全相同**，没有注入开关。
 */
export function buildTakeLengthMenu(args: TakeLengthMenuArgs): AppMenuItemSpec[] {
    const { runCommand, t } = args;
    const items: AppMenuItemSpec[] = [
        {
            key: "take-length-to-content",
            label: t("midi_take_length_to_content"),
            disabled: !(args.contentEndSec > 0),
            onSelect: () => runCommand("takeLengthToContent"),
        },
        {
            key: "take-length-from-selection",
            label: t("midi_take_length_from_selection"),
            disabled: args.selectionEndSec == null || !(args.selectionEndSec > 0),
            onSelect: () => runCommand("takeLengthFromSelection"),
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
            onSelect: () => runCommand("takeLengthToPlayhead"),
        },
        {
            key: "take-length-edit",
            label: t("midi_take_length_edit"),
            separatorBefore: true,
            onSelect: () => runCommand("takeLengthEdit"),
        },
    ];
    return items;
}
