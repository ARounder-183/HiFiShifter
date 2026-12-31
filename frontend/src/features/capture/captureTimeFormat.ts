/**
 * 捕获计时器的唯一显示格式。
 *
 * 读数是传输栏上的固定槽位，不能每次都按自然宽度重排；统一的 mm:ss.t 让长度在
 * 0 到 99:59.9 之间完全固定，同时比旧的裸秒数更容易读懂。这里只有纯计算：
 * 10 Hz 的 UI 刷新不经过 i18n 插值，本地化只用于整秒的无障碍标签。
 */

/** 把秒数格式化为 `mm:ss.t`（十分之一秒，向下截断）。 */
export function formatCaptureElapsed(seconds: number): string {
    const safe = Number.isFinite(seconds) && seconds > 0 ? seconds : 0;
    // 用整数十分位做唯一舍入点：59.999 不能先四舍五入成 60.0，再跳到下一分钟。
    const tenths = Math.floor(safe * 10 + 1e-6);
    const minutes = Math.floor(tenths / 600);
    const secs = Math.floor((tenths % 600) / 10);
    const tenth = tenths % 10;
    return `${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenth}`;
}
