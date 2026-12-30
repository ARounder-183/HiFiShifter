/**
 * 参数编辑器「拖拽响度映射」的**收尾判定**（纯函数，便于单测）。
 *
 * ## 背景
 *
 * 拖拽 clip 几何（移动 / 裁切 / 拉伸 / 增益…）期间，后端几何被冻结，参数编辑器
 * 用一份「按下时几何 → 当前几何」的映射（`loudnessGeometryWarp`）把旧快照的基线
 * 搬到新位置。松手提交之后，映射必须保留到**反映新几何的权威快照**落地为止，
 * 再由 `warpSettled` 与快照落地在同一个渲染里撤下。
 *
 * ## 为什么基准键不能无条件跟随最新快照
 *
 * 手势结束的 dispatch 在提交回包、清试听的 await 之后才发出；提交回包本身已经
 * 推进 `paramsEpoch` 并发起新的快照取数 —— **反映新几何的快照完全可能先于
 * 手势结束落地**。旧实现此时把基准键重定到新键上，于是手势结束后
 * `warpSettled`（新键 ≠ 基准键）永远为假：映射一直留在新快照上，把已含新增益
 * 的基线**再乘一次**增益比（`gainScale²`），`levelCeilingOverWindow` 也随之被
 * 压到 `gainScale` 倍 —— 用户看到的就是「松手后波形比拖拽时小很多，保存重进
 * 才恢复」。
 *
 * 因此：**手势在飞（含提交后、手势尚未收尾的窗口）期间，键一旦变了就不许
 * 重定基准**；同键的快照（拖拽期间后端几何被冻结时的重取）仍可安全接任基准。
 *
 * ## 为什么收尾必须看「快照键变了」而不是「手势结束」
 *
 * 增益试听在拖拽过程中就可能把后端 `dyn_orig` 重算成提交后的口径，因此新键
 * 可能**早在松手之前**就落地了；松手后权威快照完全可以带着这同一个键抵达。
 * 若以「手势结束」为撤下条件，那一帧就会把已含新增益的基线再乘一次 `gainScale`
 * ⇒ 波形比拖拽时小很多（`gainScale²`），直到下一次重取才恢复 —— 正是原问题。
 * 而一旦快照键相对冻结基准变化，这份基线已经反映新几何，必须在**同一个渲染**
 * 里撤下映射：既不留「新基线 × 旧映射」的闪烁帧，也不等结束 dispatch 的下一帧。
 */

/**
 * 这份快照能否成为拖拽映射的新基准。
 *
 * @param args.basisKey 已锚定的基准键（`null` = 后端未提供）。
 * @param args.snapshotKey 当前快照的溯源键（`null` = 后端未提供）。
 * @param args.settling 手势已结束、正在等权威快照追上。
 * @param args.gestureInFlight 仍有几何手势在飞（含 preview 尚未清掉的收尾窗口）。
 */
export function shouldRebaseWarpBasis(args: {
    basisKey: string | null;
    snapshotKey: string | null;
    settling: boolean;
    gestureInFlight: boolean;
}): boolean {
    if (args.settling) return false;
    if (!args.gestureInFlight) return true;
    if (args.basisKey !== null && args.snapshotKey !== null && args.snapshotKey !== args.basisKey) {
        // 手势在飞期间键变了（增益试听重算 / 提交先落地）⇒ 冻结基准，绝不能重定。
        return false;
    }
    return true;
}

/**
 * 映射是否已可撤下：快照溯源键不同于按下时的冻结基准即撤下
 * （键不可用时退化为快照对象身份变化）。
 *
 * 【为什么不需要再等 `settling`】提交回包与结束 dispatch 竞争时，新键快照
 * 可能先于结束 dispatch 落地；若等到 settling 才撤，就会先渲染一帧
 * 「新基线 × 旧映射」= `gainScale²` 的错误波形，再闪回正确大小。键变本身就是
 * 「这份基线已经反映新几何」的事实判据，与快照同批撤下才能消除这一帧。
 */
export function isWarpSettled(args: {
    settling: boolean;
    basisKey: string | null;
    snapshotKey: string | null;
    basisSnapshot: unknown;
    snapshot: unknown;
}): boolean {
    if (args.basisKey !== null && args.snapshotKey !== null) {
        return args.snapshotKey !== args.basisKey;
    }
    return args.snapshot !== args.basisSnapshot;
}
