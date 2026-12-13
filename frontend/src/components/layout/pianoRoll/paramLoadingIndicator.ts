/*
 * 状态栏「参数曲线取数中」提示的**唯一**状态机。
 *
 * 【为什么单独成一个模块】这个提示只在时间上成立，而它有三条互相牵制的规则：
 *
 *   1. **显示要延迟**：取数由水平缩放 / 滚动逐帧驱动，IPC 往返通常 1~5 ms。短于
 *      这个窗口的取数完全不该让状态栏闪一下 —— 那是正常交互的一部分，不是用户
 *      需要知道的"加载"。
 *   2. **熄灭也要延迟**：一次手势里是一串短请求，前后两个之间只隔几毫秒。只有
 *      显示延迟时，那个空隙足以把提示关掉，而下一个请求又会在延迟后把它点亮 ——
 *      用户看到的就是状态栏一直在闪"加载中"。提示的语义是"这一段还没画完"；一次
 *      手势没结束，它就没结束。
 *   3. **在途计数**：主曲线 / 副参数 / 参考线是并发取数，只要还有一条没回来，
 *      提示就不该灭。
 *
 * 三条规则都只体现在"定时器在什么时候被取消、被续上"，写在组件里就只能靠肉眼
 * 回归。抽成纯状态机（定时器由调用方注入）之后，每一拍都能被逐条断言。
 */

/** 定时器句柄；由调用方决定它是什么（浏览器里是 `number`）。 */
export type ParamLoadingTimer = number;

export interface ParamLoadingIndicatorDeps {
    /** 起一个定时器。 */
    setTimer: (callback: () => void, ms: number) => ParamLoadingTimer;
    /** 取消一个定时器。 */
    clearTimer: (handle: ParamLoadingTimer) => void;
    /** 可见性变化。**只在真的翻转时**调用（等值短路，见 `setVisible`）。 */
    onChange: (visible: boolean) => void;
    /** 显示延迟，默认 150 ms。 */
    delayMs?: number;
    /** 熄灭延迟，默认 350 ms。 */
    releaseMs?: number;
}

export interface ParamLoadingIndicator {
    /** 一次取数开始。 */
    begin(): void;
    /** 一次取数结束（与 `begin` 一一对应，含失败路径）。 */
    end(): void;
    /** 当前是否可见（供断言；不触发渲染）。 */
    readonly visible: boolean;
    /** 卸载：取消所有悬挂定时器。 */
    dispose(): void;
}

export const PARAM_LOADING_DELAY_MS = 150;
export const PARAM_LOADING_RELEASE_MS = 350;

export function createParamLoadingIndicator(
    deps: ParamLoadingIndicatorDeps,
): ParamLoadingIndicator {
    const delayMs = deps.delayMs ?? PARAM_LOADING_DELAY_MS;
    const releaseMs = deps.releaseMs ?? PARAM_LOADING_RELEASE_MS;
    /** 在途取数数。 */
    let inFlight = 0;
    let visible = false;
    let showTimer: ParamLoadingTimer | null = null;
    let hideTimer: ParamLoadingTimer | null = null;

    function setVisible(next: boolean): void {
        if (visible === next) return;
        visible = next;
        deps.onChange(next);
    }

    return {
        begin() {
            inFlight += 1;
            // 新的取数接上了上一轮 ⇒ 撤销"即将熄灭"，提示保持点亮。
            if (hideTimer !== null) {
                deps.clearTimer(hideTimer);
                hideTimer = null;
            }
            if (inFlight !== 1 || showTimer !== null) return;
            showTimer = deps.setTimer(() => {
                showTimer = null;
                // 到点时若已无在途取数，说明是"刚清零又被取消"的竞态，不点亮。
                if (inFlight > 0) setVisible(true);
            }, delayMs);
        },
        end() {
            inFlight = Math.max(0, inFlight - 1);
            if (inFlight > 0) return;
            if (showTimer !== null) {
                // 还没到点亮时刻就结束了：这一次取数足够快，用户不该看到任何东西。
                deps.clearTimer(showTimer);
                showTimer = null;
                setVisible(false);
                return;
            }
            if (!visible || hideTimer !== null) return;
            hideTimer = deps.setTimer(() => {
                hideTimer = null;
                if (inFlight === 0) setVisible(false);
            }, releaseMs);
        },
        get visible() {
            return visible;
        },
        dispose() {
            if (showTimer !== null) {
                deps.clearTimer(showTimer);
                showTimer = null;
            }
            if (hideTimer !== null) {
                deps.clearTimer(hideTimer);
                hideTimer = null;
            }
            inFlight = 0;
        },
    };
}
