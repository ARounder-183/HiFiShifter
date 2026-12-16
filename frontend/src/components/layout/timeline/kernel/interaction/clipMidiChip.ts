/**
 * 时间轴 MIDI 身份 chip 的**几何与命中**（报告 4）。
 *
 * # 为什么徽标必须是控件
 *
 * 旧实现把 `MIDI` / `SRC` 画成两段文字（26 / 30px 宽）—— 它看起来像按钮，
 * 却不可点。用户的第一反应"点它打开编辑器"必然落空；而唯一的入口是右键菜单，
 * 一条需要先知道才找得到的路径。
 *
 * 现在它是一个 16×14 的图标 chip（三段琴键 + 来源下划线 + 监听圆点）：
 * - 左键 = 打开 MIDI 编辑器；
 * - 右键 = 片段菜单（里面已经有全部 MIDI 项）；
 * - 命中区 20×18（四周各 2px slop），与其它 header 控件同一套 `inRect` 约定。
 *
 * # 为什么几何单独成模块
 *
 * 绘制端（`timelineCanvasRenderer`）与命中端（`clipHeaderControls`）必须读
 * **同一份**矩形。抄两份的代价是"看到的"与"可点的"分叉 —— 这种缺陷在截图里
 * 看不出来，只有用户点空时才知道。
 */

/** chip 的视觉尺寸（CSS px）。 */
export const MIDI_CHIP_WIDTH_PX = 16;
export const MIDI_CHIP_HEIGHT_PX = 14;

/** 命中区外扩（CSS px）：上下左右各 2px。 */
export const MIDI_CHIP_HIT_SLOP_PX = 2;

/** chip 的身份取值（与 `MidiPreviewIdentityKind` 一一对应，但不依赖它）。 */
export type MidiChipKind = "midiNotes" | "midiPitchSource" | "midiPitchReference" | "audio" | "";

/** 几何来源：样式解析给出的四个字段（绘制与命中共用）。 */
export interface MidiChipStyle {
    readonly showIdentityBadge: boolean;
    readonly identityBadgeOffsetX: number;
    readonly identityBadgeOffsetY: number;
    readonly identityBadgeWidth: number;
    readonly identityBadgeHeight: number;
}

/** chip 在**片段局部坐标**里的矩形。 */
export interface MidiChipGeometry {
    readonly x: number;
    readonly y: number;
    readonly width: number;
    readonly height: number;
    readonly visible: boolean;
}

/** 一段竖条（局部坐标）。 */
export interface MidiChipBar {
    readonly x: number;
    readonly y: number;
    readonly width: number;
    readonly height: number;
}

/** 解析 chip 矩形。 */
export function midiChipGeometry(style: MidiChipStyle): MidiChipGeometry {
    const width = Number.isFinite(style.identityBadgeWidth)
        ? Math.max(0, style.identityBadgeWidth)
        : 0;
    const height = Number.isFinite(style.identityBadgeHeight)
        ? Math.max(0, style.identityBadgeHeight)
        : 0;
    return {
        x: Number.isFinite(style.identityBadgeOffsetX) ? style.identityBadgeOffsetX : 0,
        y: Number.isFinite(style.identityBadgeOffsetY) ? style.identityBadgeOffsetY : 0,
        width,
        height,
        visible: style.showIdentityBadge === true && width > 0 && height > 0,
    };
}

/**
 * 命中 chip（局部坐标）。
 *
 * @param style 样式（与绘制同一份）。
 * @param localX 以片段左缘为 0 的 x。
 * @param localY 以片段顶边为 0 的 y。
 */
export function hitMidiChip(style: MidiChipStyle, localX: number, localY: number): boolean {
    const chip = midiChipGeometry(style);
    if (!chip.visible) return false;
    const slop = MIDI_CHIP_HIT_SLOP_PX;
    return (
        localX >= chip.x - slop &&
        localX <= chip.x + chip.width + slop &&
        localY >= chip.y - slop &&
        localY <= chip.y + chip.height + slop
    );
}

/**
 * 三段竖条（钢琴键的抽象）：x 相对 chip 左缘 3 / 7 / 11，宽 1.5，高 8。
 *
 * @param chip chip 矩形。
 * @param kind 身份：`reference` 用"断开的键"（两段），其余整段。
 */
export function midiChipBars(chip: MidiChipGeometry, kind: MidiChipKind): readonly MidiChipBar[] {
    const barWidth = 1.5;
    const top = chip.y + 3;
    const fullHeight = Math.min(8, Math.max(0, chip.height - 6));
    const bars: MidiChipBar[] = [];
    for (const offset of [3, 7, 11]) {
        const x = chip.x + Math.min(offset, Math.max(0, chip.width - barWidth));
        if (kind === "midiPitchReference") {
            // 虚线键：上下各一段，中间留 2px 空 —— 与"实心键"在不看颜色时也能区分。
            const segment = Math.max(1, (fullHeight - 2) / 2);
            bars.push({ x, y: top, width: barWidth, height: segment });
            bars.push({
                x,
                y: top + segment + 2,
                width: barWidth,
                height: Math.max(1, fullHeight - segment - 2),
            });
        } else {
            bars.push({ x, y: top, width: barWidth, height: fullHeight });
        }
    }
    return bars;
}
