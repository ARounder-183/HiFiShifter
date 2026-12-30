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
    /** 键不可用（后端未提供）时退化为对象身份比较用。 */
    basisSnapshot?: unknown;
    snapshot?: unknown;
    settling: boolean;
    gestureInFlight: boolean;
}): boolean {
    if (args.settling) return false;
    if (!args.gestureInFlight) return true;
    if (args.basisKey !== null && args.snapshotKey !== null) {
        // 手势在飞期间键变了（增益试听重算 / 提交先落地）⇒ 冻结基准，绝不能重定。
        return args.snapshotKey === args.basisKey;
    }
    // 键不可用：身份变了就是「新几何已落地」的唯一证据。此时也必须冻结基准，
    // 否则同一次渲染里先把基准重定成新快照，`isWarpSettled` 的身份比较立刻变假，
    // 映射永远撤不下来（松手后波形一直套着旧映射）。
    return args.snapshot === args.basisSnapshot;
}

/**
 * 「拖拽映射窗口」是否仍开着（判据供 `shouldRebaseWarpBasis` 的 gestureInFlight 使用）。
 *
 * 【为什么不能只看 Redux 的 preview】手势结束的 dispatch 一执行 `clipGeometryPreview`
 * 就变 null，而体现新几何的权威快照是异步取数、通常更晚才落地。这中间仍是
 * "映射还挂着"的窗口：必须继续冻结基准，等快照的键（或身份）变了才能由
 * `isWarpSettled` 同批撤下。若只看 preview，窗口里会把基准重定到新快照上
 * ⇒ `warpSettled` 永远为假，映射一直套在新基线上 ⇒ 松手瞬间波形严重跳变。
 *
 * `originHeld` = 本地保存的手势起点快照（`clipGeometryPreviewOrigin`）仍在：它
 * 正是"映射还活着"的渲染期事实，直到 `warpSettled` 才清掉。
 */
export function isWarpWindowOpen(args: {
    previewActive: boolean;
    previewWasActive: boolean;
    originHeld: boolean;
}): boolean {
    return args.previewActive || args.previewWasActive || args.originHeld;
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
