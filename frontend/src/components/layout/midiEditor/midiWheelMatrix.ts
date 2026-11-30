/**
 * MIDI 卷帘的**滚轮矩阵**（纯函数，node 可测）。
 *
 * # 为什么不是又一份“修饰键 → 动作”表
 *
 * 本项目已经有一份完整的滚轮解析（wheelGesture.ts 的 getParamEditorWheelAction /
 * getTimelineWheelAction）。这里复用它**判据与累积器**（isModifierActive /
 * normalizeWheelDelta / resolveWheelZoomStep），但**语义必须按表面分派**：
 *
 * - 卷帘主体 = 参数编辑器主画布 / 时间轴画布：无修饰键横向缩放、Shift 横向滚动、
 *   Ctrl 纵向缩放、Alt 纵向滚动；
 * - 琴键列 = 参数编辑器左轴：无修饰键纵向滚动、Alt 纵向缩放、Shift 横向滚动，
 *   另加 Ctrl 横向缩放（modifier.pianoKeysHorizontalZoom）——“琴键上滚轮什么都不发生”
 *   是这一轮必须消灭的缺陷；
 * - 标尺 = 时间轴标尺：无修饰键横向缩放、Shift 横向滚动、Ctrl 纵向缩放、Alt 纵向滚动；
 * - 控制器行转发卷帘；
 * - 两条自绘滚动条 = “悬停即该轴”：无修饰键轴滚动、scollbarZoom 轴缩放。
 *
 * 旧实现（midiWheel.ts）明确写着“无修饰键必须纵向滚动”，于是同一台机器上
 * 时间轴与卷帘的无修饰键滚轮做的是**相反的事**。这份文件取代它。
 *
 * # 顺序即优先级
 *
 * 1. **滚动条悬停优先**：指针在原生滚动条上（scrollbarZone 非空）时，意图只属于
 *    该轴，任何绑定都不改变轴语义；
 * 2. **缩放 > 滚动**：同一组修饰键同时命中缩放与滚动时只交出一个意图；
 * 3. **纵向 > 横向**：同一轴内先纵向；
 * 4. **自由滚动**：横向滚动 + 纵向滚动同时按下 = free-scroll（双轴）；
 * 5. **未命中 → none**：调用方**不得** preventDefault，触摸板惯性因此保持原生。
 *
 * # “无修饰键”不是一个绑定
 *
 * modifier.horizontalZoom 的出厂绑定是 none（时间轴用它表达“无修饰键滚轮”），而
 * isModifierActive 对 none 恒返回 false。因此矩阵里把“无修饰键”显式写成
 * “none”规则，由 `noModifiersPressed` 判定 —— 而不是让一个恒 false 的绑定
 * 去承担语义。
 */

import { isModifierActive, isNoneBinding } from "../../../features/keybindings/keybindingsSlice";
import { modifierView } from "../../../features/keybindings/modifierState";
import type { Keybinding } from "../../../features/keybindings/types";

/** 六个滚轮表面。 */
export type MidiWheelSurface =
    "ruler" | "keys" | "roll" | "controllerLane" | "hScrollbar" | "vScrollbar";

/** 一次滚轮手势在卷帘里的语义。 */
export type MidiWheelIntent =
    | "horizontal-zoom"
    | "vertical-zoom"
    | "horizontal-scroll"
    | "vertical-scroll"
    | "free-scroll"
    | "none";

/** 卷帘消费的八个修饰键绑定（全部来自键位设置，不硬编码 Ctrl/Alt/Shift）。 */
export interface MidiWheelBindings {
    readonly horizontalZoom: Keybinding;
    readonly verticalZoom: Keybinding;
    readonly scrollHorizontal: Keybinding;
    readonly scrollVertical: Keybinding;
    readonly keysVerticalScroll: Keybinding;
    readonly keysVerticalZoom: Keybinding;
    readonly keysHorizontalZoom: Keybinding;
    readonly scrollbarZoom: Keybinding;
}

/** 判定所需的事件形状（原生 WheelEvent 天然满足；测试可构造）。 */
export interface MidiWheelEventLike {
    readonly ctrlKey: boolean;
    readonly shiftKey: boolean;
    readonly altKey: boolean;
    readonly metaKey?: boolean;
}

/** 规则的“何时命中”：none = 没有任何修饰键按下，否则读对应绑定。 */
type ModifierWhen = "none" | keyof MidiWheelBindings;

interface WheelRule {
    readonly intent: MidiWheelIntent;
    readonly when: ModifierWhen;
}

interface SurfaceRules {
    /** 缩放规则（按优先级排列，先纵向后横向）。 */
    readonly zoom: readonly WheelRule[];
    /** 滚动规则（按优先级排列，先纵向后横向）。 */
    readonly scroll: readonly WheelRule[];
    /** 全部规则都未命中时的兜底意图。 */
    readonly fallback: MidiWheelIntent;
}

/**
 * 出厂矩阵。
 *
 * | 表面 | 无修饰键 | Shift | Ctrl / ⌘ | Alt | Shift+Alt |
 * |---|---|---|---|---|---|
 * | 标尺 | 横向缩放 | 横向滚动 | 纵向缩放 | 纵向滚动 | 自由滚动 |
 * | 琴键列 | 纵向滚动 | 横向滚动 | 横向缩放 | 纵向缩放 | 自由滚动 |
 * | 卷帘主体 | 横向缩放 | 横向滚动 | 纵向缩放 | 纵向滚动 | 自由滚动 |
 * | 控制器行 | 横向缩放 | 横向滚动 | 纵向缩放 | 纵向滚动 | 自由滚动 |
 * | 水平滚动条 | 横向滚动 | 横向滚动 | 横向滚动 | 横向缩放 | （缩放） |
 * | 垂直滚动条 | 纵向滚动 | 纵向滚动 | 纵向滚动 | 纵向缩放 | （缩放） |
 */
const SURFACE_RULES: Record<MidiWheelSurface, SurfaceRules> = {
    ruler: {
        zoom: [
            { intent: "vertical-zoom", when: "verticalZoom" },
            { intent: "horizontal-zoom", when: "horizontalZoom" },
        ],
        scroll: [
            { intent: "vertical-scroll", when: "scrollVertical" },
            { intent: "horizontal-scroll", when: "scrollHorizontal" },
        ],
        fallback: "none",
    },
    keys: {
        zoom: [
            { intent: "horizontal-zoom", when: "keysHorizontalZoom" },
            { intent: "vertical-zoom", when: "keysVerticalZoom" },
        ],
        scroll: [
            { intent: "vertical-scroll", when: "keysVerticalScroll" },
            { intent: "horizontal-scroll", when: "scrollHorizontal" },
        ],
        fallback: "none",
    },
    roll: {
        zoom: [
            { intent: "vertical-zoom", when: "verticalZoom" },
            { intent: "horizontal-zoom", when: "horizontalZoom" },
        ],
        scroll: [
            { intent: "vertical-scroll", when: "scrollVertical" },
            { intent: "horizontal-scroll", when: "scrollHorizontal" },
        ],
        fallback: "none",
    },
    controllerLane: {
        zoom: [
            { intent: "vertical-zoom", when: "verticalZoom" },
            { intent: "horizontal-zoom", when: "horizontalZoom" },
        ],
        scroll: [
            { intent: "vertical-scroll", when: "scrollVertical" },
            { intent: "horizontal-scroll", when: "scrollHorizontal" },
        ],
        fallback: "none",
    },
    hScrollbar: {
        zoom: [{ intent: "horizontal-zoom", when: "scrollbarZoom" }],
        scroll: [],
        fallback: "horizontal-scroll",
    },
    vScrollbar: {
        zoom: [{ intent: "vertical-zoom", when: "scrollbarZoom" }],
        scroll: [],
        fallback: "vertical-scroll",
    },
};

/** 是否所有修饰键都松开了（虚拟修饰键并入 ctrl，与 isModifierActive 同源）。 */
export function noModifiersPressed(event: MidiWheelEventLike): boolean {
    const view = modifierView(event);
    return !view.ctrlKey && !view.shiftKey && !view.altKey && !view.metaKey;
}

function ruleHits(
    rule: WheelRule,
    event: MidiWheelEventLike,
    bindings: MidiWheelBindings,
): boolean {
    if (rule.when === "none") return noModifiersPressed(event);
    // 虚拟修饰键锁存（modifierView）必须并入判定：移动端没有物理修饰键，
    // 只有“点一下芯片 = 下一次手势生效”这一条路径。
    const binding = bindings[rule.when];
    // 【关键】“无修饰键”是一种**绑定值**（出厂 horizontalZoom / keysVerticalScroll
    // 都是 none），而 isModifierActive 对 none 恒返回 false。若在这里直接交给它，
    // 卷帘的无修饰键滚轮就永远落到 fallback = none —— 也就是“滚了没反应”。
    if (isNoneBinding(binding)) return noModifiersPressed(event);
    return isModifierActive(binding, modifierView(event));
}

/** 滚动条悬停：意图只属于该轴（滚动 / 缩放）。 */
function scrollbarIntent(
    zone: "horizontal" | "vertical",
    event: MidiWheelEventLike,
    bindings: MidiWheelBindings,
): MidiWheelIntent {
    const zoom = isModifierActive(bindings.scrollbarZoom, modifierView(event));
    if (zone === "horizontal") return zoom ? "horizontal-zoom" : "horizontal-scroll";
    return zoom ? "vertical-zoom" : "vertical-scroll";
}

/**
 * 分类一次滚轮手势。
 *
 * @returns 意图；`none` 表示没有任何规则命中 —— 调用方**不得** preventDefault。
 */
export function resolveMidiWheel(input: {
    readonly surface: MidiWheelSurface;
    readonly event: MidiWheelEventLike;
    readonly bindings: MidiWheelBindings;
    readonly scrollbarZone?: "horizontal" | "vertical" | null;
}): MidiWheelIntent {
    const { surface, event, bindings } = input;
    if (input.scrollbarZone) return scrollbarIntent(input.scrollbarZone, event, bindings);

    const rules = SURFACE_RULES[surface];
    /*
     * 自由滚动：横向滚动 + 纵向滚动**恰好**同时按下（出厂 = Shift + Alt）。
     *
     * 【为什么必须在缩放之前判定】琴键列上 Alt 同时是 keysVerticalZoom，Shift+Alt
     * 会命中“Alt 子集”从而被判成纵向缩放 —— 但用户按的是两个滚动修饰键。
     * 判据里加“恰好两个修饰键”保证 Ctrl+Shift（缩放 + 横向滚动）仍然走缩放，
     * 而 Shift+Alt 这种“两个都是滚动键”的组合走自由滚动。
     */
    if (rules !== SURFACE_RULES.hScrollbar && rules !== SURFACE_RULES.vScrollbar) {
        const pressed =
            (modifierView(event).ctrlKey ? 1 : 0) +
            (modifierView(event).shiftKey ? 1 : 0) +
            (modifierView(event).altKey ? 1 : 0) +
            (modifierView(event).metaKey ? 1 : 0);
        if (
            pressed === 2 &&
            isModifierActive(bindings.scrollHorizontal, modifierView(event)) &&
            isModifierActive(bindings.scrollVertical, modifierView(event))
        ) {
            return "free-scroll";
        }
    }
    for (const rule of rules.zoom) {
        if (ruleHits(rule, event, bindings)) return rule.intent;
    }
    for (const rule of rules.scroll) {
        if (ruleHits(rule, event, bindings)) return rule.intent;
    }
    return rules.fallback;
}

/** 该意图是否要拦下浏览器默认行为（none 是唯一的“放行”）。 */
export function midiWheelConsumesIntent(intent: MidiWheelIntent): boolean {
    return intent !== "none";
}

/** 双轴增量（CSS px，已归一化到像素量纲）。 */
export interface MidiWheelPixels {
    readonly x: number;
    readonly y: number;
}

/**
 * 一次滚轮手势的**有效位移**。
 *
 * 【为什么横向优先看 deltaX】触摸板横向滑动只给 deltaX；鼠标的倾斜滚轮也是。
 * 两者都应当只滚横向。竖向滚动的位移取 deltaY（触摸板纵向滑动的唯一来源）。
 */
export function midiWheelDelta(intent: MidiWheelIntent, pixels: MidiWheelPixels): number {
    if (intent === "horizontal-scroll") {
        return Math.abs(pixels.x) > Math.abs(pixels.y) ? pixels.x : pixels.y;
    }
    if (intent === "free-scroll") return pixels.y;
    return pixels.y;
}
