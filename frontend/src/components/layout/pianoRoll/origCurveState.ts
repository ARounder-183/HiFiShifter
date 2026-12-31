//! 原线（虚线）该按哪种降级画。
// 见后端 `models::ParamOrigState`：三态取代了"analysis_pending 一个布尔"的旧口径。

/** 原线三态。缺省（旧后端 / 非 pitch）按 `ready` 解释。 */
export type ParamOrigStateKind = "absent" | "stale" | "ready";

/**
 * 判定一条视图里的原线该画成什么样。
 *
 * 【为什么需要这个函数】三态与旧布尔在绘制侧必须收敛成**同一套**规则，否则
 * Canvas2D 与 WebGL 两条渲染路径会各写一份判断，而它们在上一轮就是这样分叉的
 * （一条降透明度、另一条不降）。判断只此一处。
 *
 * 【为什么 `origState` 优先于 `analysisPending`】后者回答的是"重组装还在跑吗"，
 * 前者回答的是"手上这条属于哪份布局"。前者有值时它是**结论**，后者只说明过程
 * 未收敛 —— 过程未收敛但结论仍是 Ready（全量命中的那种）不该降透明度。
 */
export function resolveOrigState(view: {
    readonly origState?: ParamOrigStateKind;
    readonly analysisPending?: boolean;
}): ParamOrigStateKind {
    if (view.origState !== undefined) return view.origState;
    return view.analysisPending === true ? "stale" : "ready";
}
