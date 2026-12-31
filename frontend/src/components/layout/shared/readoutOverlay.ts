/**
 * 参数读数气泡的**共享原语**：一份类名、一份定位数学。
 *
 * # 为什么必须共享
 *
 * 参数编辑器（pianoRoll/panel/EditorArea）与 MIDI 编辑器（midiEditor/MidiReadout）
 * 各有一个跟随指针的读数气泡。它们曾经是两份手写实现：
 *
 * - 样式：一边 `bg-qt-panel border ... text-qt-xs`，另一边容易少一个 `rounded`；
 * - 定位：一边把气泡锚在**指针 X**，另一边锚在**左列右缘**。
 *
 * 结果是"两个面板并排时，同一个开关的气泡从两条不同的竖线起跳"。把类名与锚点数学
 * 收进这里之后，两个面板的读数在视觉与定位上是同一个东西。
 *
 * # 为什么不是 AppTooltip
 *
 * 这是一枚跟随指针的**参数读数**：它必须即时出现（无 500ms 延迟）、随手势更新、
 * 且不带 `aria-describedby`（它不是对某个控件的说明）。AppTooltip 的语义与延迟
 * 都不属于这一类。
 */
import { pointerOverlayStyle } from "../pointerOverlayStyle";

/** 两个面板共用的气泡类名（逐字相同）。 */
export const READOUT_OVERLAY_CLASS =
    "pointer-events-none bg-qt-panel border border-qt-border rounded px-2 py-1 text-qt-xs leading-none text-qt-text";

/** 读数的锚点：**指针所在的客户端坐标**（不是某条列的右缘）。 */
export interface ReadoutAnchor {
    readonly clientX: number;
    readonly clientY: number;
}

/**
 * 把锚点换算成气泡的定位样式（位移全部在合成层 `transform` 上）。
 *
 * @param anchor 指针的客户端坐标。
 * @param container 气泡所在容器的 rect（两个面板各用自己的根节点）。
 *
 * 容器坐标系用于 MIDI 编辑器的读数层（它的节点住在面板容器内）。
 * 视口 / portal 坐标系请用 viewportReadoutTransform。
 */
export function readoutTransform(
    anchor: ReadoutAnchor,
    container: { readonly left: number; readonly top: number },
): {
    left: number;
    top: number;
    transform: string;
    willChange: "transform";
} {
    return pointerOverlayStyle(anchor, container);
}

/**
 * 视口坐标（position: fixed / portal）的读数定位：直接以 clientX/clientY 为锚。
 *
 * 【为什么不减 rect】portal 已经脱离被裁切的滚动视口，读数挂在主题容器里、
 * 以视口为坐标系；再减容器 rect 反而会把锚点错移一个容器偏移。
 */
export function viewportReadoutTransform(anchor: ReadoutAnchor): {
    left: number;
    top: number;
    transform: string;
    willChange: "transform";
} {
    const x = Number.isFinite(anchor.clientX) ? anchor.clientX : 0;
    const y = Number.isFinite(anchor.clientY) ? anchor.clientY : 0;
    return {
        left: 0,
        top: 0,
        // 位移走合成层 transform：HiDPI 的小数 clientX/Y 直接写 left/top 会让
        // 文字每帧换一次次像素相位、被反复重栅格化（"文字在抖"）。
        transform: `translate3d(${x}px, ${y}px, 0) translateY(-100%)`,
        willChange: "transform",
    };
}
