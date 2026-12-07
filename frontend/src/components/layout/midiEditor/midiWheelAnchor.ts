/**
 * 滚轮缩放的**锚点解析**（纯函数，node 可测）。
 *
 * # 为什么需要它
 *
 * 缩放的锚点必须是"指针下面那一秒 / 那一行"。而六个滚轮表面里只有**卷帘主体**
 * 的坐标系与滚动容器重合：
 *
 * | 表面 | 相对 scroller | 直接拿 clientX/Y 的后果 |
 * |---|---|---|
 * | 卷帘 | 重合 | 正确 |
 * | 标尺 | 在上方 | 纵向锚点落在视口**上方**（负数） |
 * | 琴键列 | 在左侧 | 横向锚点落在 0 秒附近（负数） |
 * | 控制器行 | 在下方 | 纵向锚点落在面板**底部** |
 * | 滚动条 | 在右 / 下 | 同上 |
 *
 * 三处都不是"缩放不生效"，而是"缩放生效但画面往一个用户没指的地方跑"。
 *
 * # 规则：只在**该轴真的存在**时用指针
 *
 * 标尺只有横向刻度、琴键列只有纵向行、控制器行只有横向时间轴 —— 它们在与自己
 * 无关的那一轴上给不出"指针指着哪个值"，因此锚到视口中心。这不是妥协：中心是
 * 那一轴上唯一有意义的默认值，也是 DAW 里滚动条缩放的做法。
 */
import type { MidiWheelSurface } from "./midiWheelMatrix";

/** 一个滚轮事件的缩放锚点（客户端坐标）。 */
export interface MidiWheelAnchor {
    readonly clientX: number;
    readonly clientY: number;
}

/** 滚动容器的矩形（与 `getBoundingClientRect` 同形，便于纯函数单测）。 */
export interface MidiWheelAnchorRect {
    readonly left: number;
    readonly top: number;
    readonly width: number;
    readonly height: number;
}

/**
 * 把指针解析成**滚动容器坐标系内**的合法锚点。
 *
 * 结果恒落在 rect 内：越界的指针（拖到面板外、滚轮事件来自别的窗口）不会把缩放
 * 中心推到画面之外。
 */
export function resolveMidiWheelAnchor(args: {
    readonly surface: MidiWheelSurface;
    readonly event: { readonly clientX: number; readonly clientY: number };
    readonly rect: MidiWheelAnchorRect;
}): MidiWheelAnchor {
    const { event, rect, surface } = args;
    const clampX = (value: number) => Math.max(rect.left, Math.min(rect.left + rect.width, value));
    const clampY = (value: number) => Math.max(rect.top, Math.min(rect.top + rect.height, value));
    const centerX = rect.left + rect.width / 2;
    const centerY = rect.top + rect.height / 2;

    switch (surface) {
        case "roll":
            // 卷帘与滚动容器同坐标系：指针指哪就锚哪。
            return { clientX: clampX(event.clientX), clientY: clampY(event.clientY) };
        case "ruler":
            // 标尺在卷帘上方：横向按指针，纵向缩放锚在视口中心。
            return { clientX: clampX(event.clientX), clientY: centerY };
        case "keys":
            // 琴键列在卷帘左侧：纵向按指针，横向缩放锚在视口中心。
            return { clientX: centerX, clientY: clampY(event.clientY) };
        case "controllerLane":
            // 控制器行在卷帘下方：横向按指针，纵向缩放锚在视口中心。
            return { clientX: clampX(event.clientX), clientY: centerY };
        case "hScrollbar":
            return { clientX: clampX(event.clientX), clientY: centerY };
        case "vScrollbar":
            return { clientX: centerX, clientY: clampY(event.clientY) };
        default:
            return { clientX: centerX, clientY: centerY };
    }
}
