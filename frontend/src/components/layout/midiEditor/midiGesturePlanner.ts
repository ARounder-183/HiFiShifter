/**
 * 卷帘手势的**判定纯函数**：按下之后到底发生了什么。
 *
 * # 为什么需要一层判定
 *
 * 旧实现把"单击"与"拖拽"当成两个不同的动作，在 pointerdown 里就把音符建好：
 * 于是**一次单击也会创建一枚音符**。用户明确纠正过：单击只移动播放光标，
 * 只有真的拖出来才允许创建。
 *
 * 正确的模型只有一句话：**按下时什么都不做；越过阈值才决定做什么。**
 * 这条判定同时被 pointermove（要不要升级）与 pointerup（要不要提交）消费，
 * 写成纯函数之后，"3px / 5px / 只读 / 片段外"这些边界都能在 node 里断言。
 */

import type { MidiAnyGestureKind } from "./midiGestureState";

/** 点击 vs 拖拽的分界（CSS px）。与 Clip 的 4px 同一口径。 */
export const MIDI_GESTURE_DRAG_THRESHOLD_PX = 4;

/**
 * 空手势越过阈值时的结局。
 *
 * 【为什么**只有两态**】这里曾经有第三态 `ignored-beyond-item`：按下点在"片段末端"
 * 之后就不创建音符，并弹一句「超出可编辑范围」。而那个"末端"是**画布长度**
 * （max(内容, 工程, 4 小节) + 1 小节）—— 用户从没设过它，它还会跟着工程里别的片段
 * 变长。于是"把内容接长"这个最正常的动作被一个派生的数拒绝了。
 *
 * 上界只剩 `MIDI_TIME_MAX_SEC`（24 小时，物理），而它由 planner 自己夹，不需要
 * 在手势判定里再判一次。
 */
export type MidiEmptyUpgrade = "draw" | "ignored-readonly";

/**
 * 空手势要不要在这一帧升级成绘制。
 *
 * @param args.canWrite 当前 take 是否可写。只读不是"不能移动播放头"，
 *   但确实不能创建音符 —— 手势本身继续存在，只是永远不升级。
 */
export function planEmptyGestureUpgrade(args: { readonly canWrite: boolean }): MidiEmptyUpgrade {
    if (!args.canWrite) return "ignored-readonly";
    return "draw";
}

/**
 * 按下时的**手势种类判定**（纯函数）。
 *
 * # 为什么单独抽出来
 *
 * 它是"按了什么 → 开哪种手势"的唯一真源，而它有三条**顺序**规则，写在一串 `if`
 * 里时只能靠读代码确认：
 *
 * 1. **右键优先于左键**：右键永远是菜单 / 框选，绝不移动音符；
 * 2. **中键不进入手势表**：中键平移由共享的 `middlePan` 原语独立管理；
 * 3. **擦除修饰键旁路选择修饰键**：按住 Alt 时即使同时按着多选键，也是擦除。
 *
 * 这三条在 `midiGesturePlanner.test.ts` 里各有一条顺序单测。
 *
 * @returns 手势种类；`null` = 这个按键不开始任何手势（侧键 / 第四键）。
 */
export function resolveMidiGestureKind(args: {
    /** `PointerEvent.button`：0 左、1 中、2 右。 */
    readonly button: number;
    /** 按下时是否按着「擦除」修饰键（`modifier.noteErase`）。 */
    readonly eraseModifier: boolean;
    /** 按下时是否按着「复制拖动」修饰键（`modifier.noteCopyDrag`）。 */
    readonly copyModifier: boolean;
    /** 命中的音符（含命中的边缘）；`null` = 空白。 */
    readonly hit: { readonly edge: "left" | "right" | null } | null;
}):
    | "menu"
    | "erase"
    | "empty"
    | "draw"
    | "copy-move"
    | "resize-left"
    | "resize-right"
    | "stretch"
    | "move"
    | null {
    if (args.button === 1) return null;
    if (args.button === 2) return "menu";
    if (args.button !== 0) return null;
    /*
     * 【Alt 在右缘上是伸缩，不是擦除】两个动作共用一个修饰键是刻意的：
     * "我要改这一枚的音符"（擦掉）与"我要改这一段的时间"（拉伸）都是**按住 Alt
     * 再动**，区别只在按下的位置 —— 边缘是伸缩，主体是擦除。
     */
    if (args.eraseModifier) return args.hit?.edge === "right" ? "stretch" : "erase";
    if (args.hit == null) return "empty";
    if (args.copyModifier) return "copy-move";
    if (args.hit.edge === "left") return "resize-left";
    if (args.hit.edge === "right") return "resize-right";
    return "move";
}

/**
 * 这一种手势**会不会把内容推到文档末端之外**。
 *
 * 【为什么必须是一门判据，而不是"每处都调一下"】手势期间内核把可滚上限临时推远
 * （见 `extendContentTo`），好让边缘自动滚屏真的能继续走。而"推远"这件事只有
 * **会产生更远内容**的手势才需要：
 *
 * - 绘制 / 移动 / 拉伸 / 复制拖动：内容可能被推到右缘之外 ⇒ 需要；
 * - 描点 / 拖点：控制器点可能被画 / 拖到右缘之外 ⇒ 需要；
 * - 擦除：删除只会让内容变短 ⇒ 不需要；
 * - 右键框选：选择不产生内容 ⇒ 不需要；
 * - 力度（柱 / 斜坡 / 涂抹）：只改纵向值，时间一点不动 ⇒ **完全不需要**；
 * - 空白按下（还没决定）：决定之后再升级 ⇒ 不需要。
 *
 * 旧实现在每一次 move 里无条件调用它，于是"拖力度柱"这种纯纵向手势也会把可滚
 * 上限推来推去。上限本身不进滚动条几何（那是文档宽的事），但"推了又放"会让
 * 原生 spacer 每一帧改一次宽度 —— 那是可见的抖动来源。
 */
export function midiGestureExtendsTime(kind: MidiAnyGestureKind): boolean {
    switch (kind) {
        case "draw":
        case "move":
        case "resize-left":
        case "resize-right":
        case "stretch":
        case "copy-move":
        case "expression-stroke":
        case "expression-point":
            return true;
        default:
            return false;
    }
}

/**
 * 这一种手势**会不会自己产生指针读数**。
 *
 * 【为什么需要这条判据】读数气泡只有一个，悬停与手势共用（见 `midiReadoutOwner`）。
 * 按下的一刻，屏上那枚悬停读数描述的**正是**指针下这一枚东西，而手势读数要到第一次
 * 移动才产生。于是"按下"必须二选一：
 *
 * - **有读数** ⇒ 把悬停读数原地**移交**给手势（不藏、不动内容），第一次移动再换成
 *   手势读数。若在这里先藏掉，用户看到的就是"按住鼠标读数消失、一动又回来"。
 * - **没有读数** ⇒ 立刻藏掉。擦除要删的那一枚、右键框选与空白按下都不会产生读数，
 *   把悬停读数留在屏上等于让一枚已经不存在的东西继续说话。
 *
 * 【为什么是穷尽的 Record 而不是一串 case】新增一种手势时必须回答这个问题；写成
 * switch + default 的话，漏掉的那一种会静默地归入"没有读数"。
 */
const MIDI_GESTURE_SHOWS_READOUT: Record<MidiAnyGestureKind, boolean> = {
    // 空白按下：升级成绘制之后才有读数（那时它已经是 `draw`）。
    empty: false,
    move: true,
    "resize-left": true,
    "resize-right": true,
    stretch: true,
    "copy-move": true,
    draw: true,
    // 擦除：读数要描述的那一枚正被删掉 ⇒ 没有读数。
    erase: false,
    // 右键：菜单 / 框选都不产生读数。
    menu: false,
    velocity: true,
    "velocity-ramp": true,
    "velocity-paint": true,
    // 空白起笔：按下点这一刻的曲线值就是读数（升级成描点之前也成立）。
    "expression-empty": true,
    "expression-stroke": true,
    "expression-point": true,
    // 擦点：同 `erase`。
    "expression-erase": false,
};

/** 这一次手势会不会自己产生指针读数（见上）。 */
export function midiGestureShowsReadout(kind: MidiAnyGestureKind): boolean {
    return MIDI_GESTURE_SHOWS_READOUT[kind];
}

/** 松手时的结局。 */
export type MidiGestureRelease = "seek" | "commit-draw" | "commit-edit" | "discard";

/**
 * 松手该做什么。
 *
 * - 空手势且未越过阈值 ⇒ `seek`（只移动播放光标）；
 * - 绘制且真的有一枚草稿 ⇒ `commit-draw`；
 * - 其他越过了阈值的手势 ⇒ `commit-edit`（移动 / 拉伸 / 擦除各自收尾）；
 * - 空手势却越过了阈值（只读）⇒ `discard`：既不 seek 也不创建。
 */
export function planMidiGestureRelease(args: {
    readonly kind: "empty" | "draw" | "other";
    readonly dragging: boolean;
    readonly hasDraftNote: boolean;
}): MidiGestureRelease {
    if (args.kind === "empty") {
        if (args.dragging) return "discard";
        return "seek";
    }
    if (args.kind === "draw") {
        return args.dragging && args.hasDraftNote ? "commit-draw" : "discard";
    }
    return args.dragging ? "commit-edit" : "discard";
}
