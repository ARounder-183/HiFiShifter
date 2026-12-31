/**
 * 内容长度手柄的**显示值**（三层：拖动 → 待回执 → 事实）。
 *
 * # 为什么需要第三层
 *
 * 手柄是一条**位置连续**的线。它的横坐标只有两个来源时（`draft ?? committed`），
 * 松手那一帧会出现一张"谁都不想要"的中间帧：
 *
 * | 时刻 | 草稿 | 事实 | 屏幕 |
 * |---|---|---|---|
 * | 拖动中 | 新值 | 旧值 | 新位置 |
 * | **松手瞬间**（草稿已清、回执未到） | null | 旧值 | **旧位置** |
 * | 回执到达 | null | 新值 | 新位置 |
 *
 * 用户看到的就是"先闪回原位、再闪到新位"。修法不是"再快一帧"（IPC 的往返时间
 * 不由我们决定），而是承认**松手与回执之间有一段时间**，这段时间里屏幕上必须
 * 有一个值 —— 就是用户刚放下的那个值。
 *
 * 三层各回答一个问题：
 *
 * | 层 | 谁写 | 存在多久 | 语义 |
 * |---|---|---|---|
 * | `drag` | 拖动 | 按下 → 松手 | "我正把线拖到这里" |
 * | `pending` | 松手 / 键盘 / 菜单 | 松手 → 回执 | "我已经请宿主把它设成这个值" |
 * | `committed` | `takeLengthSec` | 一直 | "宿主确认的事实" |
 *
 * **显示值 = `drag ?? pending ?? committed`。**
 *
 * # 为什么 `pending` 由"回执到了"来收口，而不是由"回执说了什么"来收口
 *
 * `commitTakeLength` 会在提交前用 `resolveTakeLength` 夹一次，后端 `normalize()`
 * 再夹一次（逐字同构）。因此回执里的值与请求的值**可以不同**：用户拖到 2 秒、
 * 内容末端在 8 秒，回执是 8 秒。若按"回执值 == 请求值才清 pending"收口，这条线
 * 会**永远**停在 2 秒 —— 一个不存在的位置。按"回执到了就清"收口，线落在 8 秒，
 * 与提示「不能短于内容末端」说的是同一件事。
 *
 * # 为什么这里没有 `committed`
 *
 * 这个模块不持有事实层：事实层是 `takeLengthSec`（已经包含 pending 的投影）。
 * 它只在两个入口需要事实层，作为 `committed` 参数传进来 —— "从当前显示值起步"
 * 与"松手时判断这一下有没有真的动过"。
 */
import { MIDI_TAKE_LENGTH } from "./takeLength";

/** 两个长度算"同一个数"的容差（秒）。与 `commitTakeLength` 的判据同一个量级。 */
const SAME_LENGTH_EPS = 1e-6;

/** 内容长度手柄的**显示值**状态。三层见文件头注。 */
export interface TakeLengthDisplay {
    /** 拖动中的草稿；`null` = 没在拖。 */
    readonly drag: number | null;
    /** 已提交、等回执的值；`null` = 没有在途。 */
    readonly pending: number | null;
}

export const EMPTY_TAKE_LENGTH_DISPLAY: TakeLengthDisplay = { drag: null, pending: null };

/** 把一个请求值夹进内容长度的物理范围（显示层不该画到范围之外）。 */
function clampTakeLength(value: number): number {
    if (!Number.isFinite(value)) return MIDI_TAKE_LENGTH.min;
    return Math.min(MIDI_TAKE_LENGTH.max, Math.max(MIDI_TAKE_LENGTH.min, value));
}

/**
 * 把请求值变成**待回执**状态。
 *
 * 【为什么它单独存在】"待回执"有三个生产者（松手 / 键盘 / 菜单），它们必须得到
 * 逐字相同的状态；而"夹进物理范围"只有这一个地方做。
 */
export function beginTakeLengthPending(value: number): TakeLengthDisplay {
    return { drag: null, pending: clampTakeLength(value) };
}

/** 屏幕上应该显示哪一个数。 */
export function takeLengthDisplayValue(display: TakeLengthDisplay, committed: number): number {
    return display.drag ?? display.pending ?? committed;
}

/**
 * 按下：草稿从**当前显示值**起步。
 *
 * 【为什么不是从 `committed` 起步】上一次提交可能还在途（`pending` 非空）。从事实层
 * 起步会让线在按下的瞬间**跳一下**，而用户按下的位置就是他看到的那个位置。
 */
export function beginTakeLengthDrag(
    display: TakeLengthDisplay,
    committed: number,
): TakeLengthDisplay {
    return { drag: takeLengthDisplayValue(display, committed), pending: null };
}

/**
 * 拖动：只改草稿。
 *
 * 没有在拖时原样返回 —— 指针事件可能在松手之后才到（见 `registerDragAbort`）。
 */
export function moveTakeLengthDrag(display: TakeLengthDisplay, value: number): TakeLengthDisplay {
    if (display.drag == null) return display;
    const next = clampTakeLength(value);
    if (next === display.drag) return display;
    return { drag: next, pending: null };
}

/**
 * 松手：草稿变成待回执，并给出要提交的值。
 *
 * @param committed 事实层的当前值（用来判断"这一下有没有真的动过"）。
 * @returns `commit === null` = 这一下没有产生新值（按下没动），调用方不要提交。
 */
export function endTakeLengthDrag(
    display: TakeLengthDisplay,
    committed: number,
): { readonly display: TakeLengthDisplay; readonly commit: number | null } {
    const drag = display.drag;
    if (drag == null) return { display, commit: null };
    if (Math.abs(drag - committed) <= SAME_LENGTH_EPS) {
        return { display: EMPTY_TAKE_LENGTH_DISPLAY, commit: null };
    }
    return { display: beginTakeLengthPending(drag), commit: drag };
}

/**
 * 回执到了（`takeLengthSec` 变了）：清掉待回执。
 *
 * 没有在途时原样返回，因此这个函数可以在每一次 `takeLengthSec` 变化时无脑调用。
 */
export function settleTakeLengthDisplay(display: TakeLengthDisplay): TakeLengthDisplay {
    if (display.pending == null) return display;
    return EMPTY_TAKE_LENGTH_DISPLAY;
}

/**
 * 提交被拒（`commitTakeLength` 返回 `false`）：清掉待回执，屏幕回到事实。
 *
 * 【为什么与 `settle` 是两个名字】它们的**后果一样、原因相反**：一个是"宿主确认了"，
 * 一个是"宿主没收下"。合成一个函数会让调用点读不出自己在处理哪条路径，而这个文件
 * 存在的意义就是让"线为什么在这里"永远只有一个答案。
 */
export function abandonTakeLengthDisplay(display: TakeLengthDisplay): TakeLengthDisplay {
    if (display.drag == null && display.pending == null) return display;
    return EMPTY_TAKE_LENGTH_DISPLAY;
}
