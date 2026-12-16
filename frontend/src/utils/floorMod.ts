/**
 * floor_mod（欧几里得模）：结果恒落在 [0, n)。
 *
 * # 为什么它必须是一个**叶**模块
 *
 * 引擎的回绕数学是 floor_mod —— 锚点可为负 / 超界，渲染端必须用同一归一化方式
 * （而不是 clamp），否则存储在域外的锚点会让波形相位与实际播放错位。
 *
 * 这条规则今天有两个消费者，而它们分居两层：`utils/loopRender`（时间轴渲染）
 * 与 `features/timeline/clipConsumption`（唯一的源域↔工程域换算）。把实现留在
 * 任何一边，另一边就得 import 一个"上层"模块，形成环。所以它单独一层，两边都
 * 从同一行代码取。
 *
 * @param a 被归一化的值（可为负、可为任意大）。
 * @param n 模数；非正数时原样返回 `a`（调用方已经在别处保证 n > 0）。
 */
export function floorMod(a: number, n: number): number {
    if (!(n > 0)) return a;
    return ((a % n) + n) % n;
}
