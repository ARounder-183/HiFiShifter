/**
 * 键盘归属的 DOM 判据：**文本录入**与**原生范围滑块**分开。
 *
 * 【为什么必须分开】全局快捷键此前把一切 `<input>` 都当"可编辑"，于是聚焦在
 * `<input type="range">`（平滑度滑块等）上时，Space 不派发播放、方向键也被挡住。
 * 但 range 的原生语义只拥有**方向键**，不拥有 Space / Enter —— 把两者拆成
 * 两个判据后：「文本录入」让路给所有按键，「range」只让路给方向键。
 *
 * 菜单和全局分发器共用这里的口径，避免一处放行另一处拦下的分裂行为。
 */

/** 文本类 input 的 type（缺省 type 也是 text）。 */
const TEXT_INPUT_TYPES = new Set([
    "text",
    "search",
    "url",
    "tel",
    "email",
    "password",
    "number",
    "date",
    "datetime-local",
    "month",
    "time",
    "week",
]);

/** 焦点是否在文本录入控件上（输入框 / 多行文本 / 下拉 / 内容可编辑）。 */
export function isTextEntryTarget(target: EventTarget | null): boolean {
    if (!(target instanceof HTMLElement)) return false;
    if (target.isContentEditable) return true;
    const tag = target.tagName;
    if (tag === "TEXTAREA" || tag === "SELECT") return true;
    if (tag === "INPUT") {
        const type = (target.getAttribute("type") ?? "text").toLowerCase();
        return TEXT_INPUT_TYPES.has(type);
    }
    return target.closest('[contenteditable="true"], [contenteditable=""]') !== null;
}

/** 焦点是否在原生范围滑块上（拥有方向键，但不拥有 Space / Enter）。 */
export function isNativeRangeTarget(target: EventTarget | null): boolean {
    if (!(target instanceof HTMLElement)) return false;
    if (
        target.tagName === "INPUT" &&
        (target.getAttribute("type") ?? "").toLowerCase() === "range"
    ) {
        return true;
    }
    return target.closest('input[type="range"]') !== null;
}
