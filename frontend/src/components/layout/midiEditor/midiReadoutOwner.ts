/**
 * 读数气泡的**优先级表**：谁现在持有气泡，以及每条请求会不会被采纳。
 *
 * # 为什么必须是一张表
 *
 * 旧实现把优先级写成三处隐式判据：
 *
 * 1. `flush` 里的 `suppressed = kind === "hover" && gestureActive`；
 * 2. `hideHover` 里的 `if (lastShownKindRef.current !== "hover") return;`
 * 3. `showHover` 里的 `if (gestureActiveRef.current) return;`
 *
 * 三处各自成立，合起来却漏了一条**收尾路径**：手势读数上屏后 `lastShownKind` 是
 * `"gesture"`，于是手势结束后 `hideHover()` 什么都不做 —— 气泡停在原地，直到下一次
 * 读数把它顶掉。这正是用户报的"拖拽结束后弹出展示参数不消失"。
 *
 * 现在只有一个事实：**当前持有者**。每一条请求（显示 / 隐藏）在表里查一格，
 * 结果是"采纳之后的持有者"或 `null`（忽略）。24 格全部可以在 node 里逐条断言
 * （见 `midiReadoutOwner.test.ts`）。
 *
 * # 为什么 `axis` 也在表里
 *
 * 左列琴键的气泡是**另一个节点**，但它与指针气泡共享同一个"现在谁在说话"：
 * 拖音符时指针不可能同时在琴键列上，若发生了（触摸双指），手势赢。因此
 * `gesture` 行对 `showAxis` 是"忽略"，而 `axis` 行对 `hideAxis` 才是"清空持有者"。
 */

/** 当前持有指针读数的东西。 */
export type MidiReadoutOwner = "none" | "gesture" | "hover" | "axis";

/** 一条对读数层的请求。 */
export type MidiReadoutRequest =
    "showGesture" | "showHover" | "showAxis" | "hideHover" | "hidePointer" | "hideAxis";

/**
 * 一条请求被采纳之后的持有者；`null` = 忽略这一条。
 *
 * 【为什么隐藏请求也返回持有者】"隐藏"不是"什么都不做"：它必须把持有者交还给
 * `none`，否则下一次 `showHover` 会被上一轮的 `gesture` 挡住。返回 `null` 的那
 * 几格（`gesture` 行）才是真正的"忽略"。
 */
export type MidiReadoutAdoption = MidiReadoutOwner | null;

/**
 * 24 格的优先级表。
 *
 * 读法：`MIDI_READOUT_OWNER_TABLE[当前持有者][请求]` = 采纳之后的持有者。
 */
export const MIDI_READOUT_OWNER_TABLE = {
    none: {
        showGesture: "gesture",
        showHover: "hover",
        showAxis: "axis",
        hideHover: "none",
        hidePointer: "none",
        hideAxis: "none",
    },
    gesture: {
        showGesture: "gesture",
        // 手势期间悬停读数被压制（指针在拖的同时也可能压在某枚音符上）。
        showHover: null,
        // 指针不可能同时压在琴键列上；真发生了（触摸双指），手势赢。
        showAxis: null,
        // 【这一格就是 F-01 的修法】收尾之前不允许"只藏悬停"，否则它会提前返回，
        // 把刚上屏的手势读数留在画布上。
        hideHover: null,
        hidePointer: "none",
        // 轴列是独立节点：采纳（藏掉那个节点），但不改持有者。
        hideAxis: "gesture",
    },
    hover: {
        showGesture: "gesture",
        showHover: "hover",
        // 悬停读数在指针气泡上；轴列气泡不能在同一时刻再抢一次。
        showAxis: null,
        hideHover: "none",
        hidePointer: "none",
        hideAxis: "hover",
    },
    axis: {
        showGesture: "gesture",
        showHover: "hover",
        showAxis: "axis",
        hideHover: "none",
        hidePointer: "none",
        hideAxis: "none",
    },
} satisfies Record<MidiReadoutOwner, Record<MidiReadoutRequest, MidiReadoutAdoption>>;

/** 查一格表。 */
export function decideMidiReadoutOwner(
    owner: MidiReadoutOwner,
    request: MidiReadoutRequest,
): MidiReadoutAdoption {
    return MIDI_READOUT_OWNER_TABLE[owner][request];
}

/**
 * 这条请求被采纳之后要立刻藏掉哪个节点。
 *
 * 【为什么不是"由调用方自己 hideNode"】隐藏请求与它作用在哪个节点上必须写在一起：
 * `hideHover` 藏的是指针气泡（悬停读数住在那里），`hideAxis` 藏的是轴列气泡。
 * 分开放之后，"加一条新的隐藏请求但忘了藏节点"不会有任何报错。
 */
export function readoutNodeHiddenBy(request: MidiReadoutRequest): "pointer" | "axis" | null {
    if (request === "hideAxis") return "axis";
    if (request === "hidePointer" || request === "hideHover") return "pointer";
    return null;
}
