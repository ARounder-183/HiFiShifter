/**
 * 滚轮归属判据 —— 「控件 × 所在容器」。
 *
 * 【为什么需要】滚轮对取值控件（下拉换项 / 数字步进 / 滑块步进）是一个双刃剑：
 *   - 没有可滚动祖先时，滚轮改值是最顺手的桌面手感（工具栏 BPM、菜单里的滑块）；
 *   - 控件嵌在**自己需要滚轮滚动**的容器里（对话框正文、轨道列表）时，同一只滚轮
 *     应当先滚容器 —— 否则用户想往下翻，指针刚好停在某个数字框上，数值被悄悄改掉。
 *
 * 因此「有没有歧义」不是控件的属性，而是「控件 × 容器」的属性：同一个 AppSlider
 * 在 no-scroll 菜单里没有歧义，在 AppDialog 的 overflow-y-auto body 里就有。
 * 判据必须**运行时**算出来（不能靠调用点逐个写 prop —— 那一定会漏）。
 *
 * 三值策略：
 *   - "auto"（默认）：没有可纵向滚动的祖先 → 允许（等价于今天的 always）；
 *     有 → 只有控件自己拥有焦点时才允许（点过它 / Tab 到它 → 滚轮改值）。
 *   - "always"：显式要求永远接管（给「聚焦也难用」的例外场景）。
 *   - "never"：显式要求永不接管（轨道头算法下拉：即便聚焦也不该换算法）。
 *
 * 【必须在任何 preventDefault 之前调用】拒绝时不得改事件 —— 事件要原样冒泡给
 * 滚动容器，否则「列表滚不动」会替代「数值被误改」。
 *
 * 【为什么不能塞进 useNonPassiveWheel 统一处理】那里只有 event，而原生监听里的
 * event.currentTarget 只在派发期间有效；判据要拿「挂监听的那个元素」来算。
 * 由每个处理器自己拿闭包里的元素或 event.currentTarget 调这个函数。
 */

export type WheelPolicy = "auto" | "always" | "never";

/** 哪些 overflow-y 值算「这个盒子自己会滚」。 */
const SCROLLABLE_OVERFLOW = new Set(["auto", "scroll", "overlay"]);

/**
 * 祖先里是否存在「真的能纵向滚」的容器。
 *
 * 先比 scrollHeight - clientHeight（多数祖先第一次比较就失败，不必读样式），
 * 再读 getComputedStyle(node).overflowY。走到 document.body / documentElement 就停：
 * 整页滚动不算「容器」。
 */
export function hasVerticalScrollableAncestor(el: Element): boolean {
    let node: Element | null = el.parentElement;
    while (node && node !== document.body && node !== document.documentElement) {
        if (node.scrollHeight - node.clientHeight > 1) {
            const overflowY = getComputedStyle(node).overflowY;
            if (SCROLLABLE_OVERFLOW.has(overflowY)) return true;
        }
        node = node.parentElement;
    }
    return false;
}

/** 焦点是否在控件内（AppNumberField 的 input、AppSlider 的 thumb 都是后代）。 */
export function ownsFocus(el: Element): boolean {
    const active = document.activeElement;
    return active !== null && (active === el || el.contains(active));
}

/** 这次 wheel 该不该由控件处理（必须在任何 preventDefault 之前调用）。 */
export function wheelPolicyAllows(el: Element, policy: WheelPolicy): boolean {
    if (policy === "always") return true;
    if (policy === "never") return false;
    // auto：没有可滚动祖先 ⇒ 没有歧义，允许；有 ⇒ 只在控件拥有焦点时允许。
    return !hasVerticalScrollableAncestor(el) || ownsFocus(el);
}
