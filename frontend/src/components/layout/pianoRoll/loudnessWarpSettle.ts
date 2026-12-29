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
 * 旧实现只在 `!warpSettlingRef.current` 时把基准键更新为最新快照的 `baselineKey`。
 * 但「手势结束」的 dispatch 在提交回包之后、清试听的 await 之后才发出，而提交
 * 回包本身已经推进 `paramsEpoch` 并发起了新的快照取数 —— **新几何的快照完全
 * 可能先于手势结束落地**。那一刻旧判据会把基准键重定到新键上，于是手势结束后
 * `warpSettled`（新键 ≠ 基准键）永远为假：映射一直留在新快照上，把已含新增益
 * 的基线**再乘一次**增益比（`gainScale²`），`levelCeilingOverWindow` 也随之被
 * 压到 `gainScale` 倍 —— 用户看到的就是「松手后波形比拖拽时小很多，保存重进
 * 才恢复」。
 *
 * 因此：**手势在飞（含提交后、手势尚未收尾的窗口）期间，键一旦变了就不许
 * 重定基准**；同键的快照（拖拽期间的重取）仍可安全接任基准。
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
    if (
        args.gestureInFlight &&
        args.basisKey !== null &&
        args.snapshotKey !== null &&
        args.snapshotKey !== args.basisKey
    ) {
        // 键变了 = 提交已经写回后端（新几何的基线已落地）。绝不能把它重定为
        // 基准，否则收尾判据永远不成立，映射会把新基线再搬一次。
        return false;
    }
    return true;
}

/**
 * 收尾是否已完成：手势结束之后才落地的一份快照带回了不同的溯源键
 * （= 它反映的是新几何）。
 *
 * 键不可用（后端从未组装过基线）时退化为「快照换了对象即算追上」—— 该路径下
 * 后端没有可比对的几何信息，且基线本身也多半为空（映射在画面上无作用）。
 */
export function isWarpSettled(args: {
    settling: boolean;
    basisKey: string | null;
    snapshotKey: string | null;
    basisSnapshot: unknown;
    snapshot: unknown;
}): boolean {
    if (!args.settling) return false;
    if (args.basisKey !== null && args.snapshotKey !== null) {
        return args.snapshotKey !== args.basisKey;
    }
    return args.snapshot !== args.basisSnapshot;
}
